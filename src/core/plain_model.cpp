// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/core/plain_model.cpp - an MoE model with one residual stream, run from its GGUF (plain_model.hpp).
//
// The block follows llama.cpp's qwen35moe graph (src/models/qwen35moe.cpp at de7fa0a3) step for step:
//
//   GDN:        qkv = attn_qkv(h), z = attn_gate(h), beta = sigmoid(ssm_beta(h)), alpha = ssm_alpha(h)
//               conv over [history | qkv], SiLU on all of it; q, k l2-normalized (v head j reads q/k head j % h_k)
//               gate = softplus(alpha + dt) * ssm_a; the delta rule; y = rms_norm(o) * ssm_norm * silu(z)
//               out = ssm_out(y)
//   attention:  [q | gate] per head = attn_q(h), k = attn_k(h), v = attn_v(h); q, k rms-normed per head, then
//               rotated in their first 64 dims (text positions: every IMRoPE section at the same position)
//               softmax(q k / sqrt(d)) v over every cell, times sigmoid(gate); out = attn_output(.)
//   MoE:        softmax over the experts, top-k, the k weights renormalized; sum of w_j expert_j(h)
//               + sigmoid(ffn_gate_inp_shexp . h) * shared(h)
//
// and qwen3moe's (llm-jp-4.1, src/models/qwen3moe.cpp): every block a full attention without the gate, rotated over the
// whole head; the MoE without the shared expert; the second norm named ffn_norm.  qwen35's (Qwen3.5-9B,
// src/models/qwen35.cpp at de7fa0a3) is qwen35moe's with the MoE replaced by a dense SwiGLU, down(silu(gate(h)) * up(h)),
// in every block and in the MTP layer: no experts, so none of the tiers, the CPU pool or the window protocol.
#include "strata/core/plain_model.hpp"
#include "strata/hybrid/segment.hpp"

#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/device.hpp"
#include "strata/core/expert_tier.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gdn.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/iq_mmq.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_gdn_preprocess.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/minimax.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qwen4.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/kernels/draft_head.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <type_traits>
#include <thread>
#include <utility>

namespace strata::core {
namespace {

namespace k = strata::kernels;

constexpr int kQ6K = 14;
constexpr int kQ80 = 8;
constexpr int kBF16 = 30;   // a BF16 file's projections: bf16_gemv_fp32_mmvf_multi on the FP32 rows
constexpr int kF32 = 0;

bool mapped(size_t bytes, void** h, void** d) {
    if (!strata::gpu::alloc_host(h, bytes)) return false;
    std::memset(*h, 0, bytes);
    return strata::gpu::device_pointer(d, *h);
}

k::QsaShapes attn_shapes(const ModelSpec& s, int64_t n_head_kv) {
    k::QsaShapes q = k::qsa_real_shapes();
    q.n_head = s.n_head;
    q.n_head_kv = n_head_kv;
    q.head_dim = s.key_length;
    q.n_rot = s.rope_dims;
    return q;
}

}  // namespace

PlainModel::PlainModel() = default;

std::vector<int32_t> PlainModel::pregate_ranked_guesses(int64_t ml, int input, int rows) const {
    using Stats = PregateStats;
    std::vector<int32_t> candidates;
    if (!pregate_.enabled || ml < 1 || ml >= pregate_.moe_layers) return candidates;
    const int64_t E = spec_.n_expert;
    const size_t rows_per_layer = (size_t) opt_.max_t;
    const int32_t* lists = pregate_.guesses_host +
                           ((size_t) ml * Stats::kInputs + (size_t) input) * rows_per_layer * Stats::kGuessesPerInput;
    std::vector<int> guess_rank((size_t) E, 0);
    for (int row = 0; row < rows; ++row) {
        const int32_t* top_16 = lists + (size_t) Stats::kGuessSizes[0] * rows + (size_t) row * Stats::kGuessSizes[1];
        // the top 8: their own list when counting, else the top 16's first 8 (the selection writes best first)
        const int32_t* top_8 = pregate_.counting ? lists + (size_t) row * Stats::kGuessSizes[0] : top_16;
        // (an id out of range would be a stale or torn read: skipped)
        for (int index = 0; index < Stats::kGuessSizes[0]; ++index)
            if (top_8[index] >= 0 && top_8[index] < E) guess_rank[(size_t) top_8[index]] += 2;
        for (int index = 0; index < Stats::kGuessSizes[1]; ++index)
            if (top_16[index] >= 0 && top_16[index] < E) guess_rank[(size_t) top_16[index]] += 1;
    }
    for (int32_t expert = 0; expert < (int32_t) E; ++expert)
        if (guess_rank[(size_t) expert] > 0 && res_[(size_t) (ml * E + expert)] < 0) candidates.push_back(expert);
    std::stable_sort(candidates.begin(), candidates.end(), [&](int32_t left, int32_t right) {
        return guess_rank[(size_t) left] > guess_rank[(size_t) right];
    });
    return candidates;
}

const void* PlainModel::guess_copy_source(int64_t ml, int32_t expert, size_t blob_bytes) const {
    const uint8_t* blob = src_->blob(ml, expert);
    if (blob != nullptr &&
        (strata::gpu::kernels_read_host(blob) || (dev_ >= 0 && src_->copy_registered(dev_, blob, blob_bytes))))
        return blob;
    // the same RAM as the GPU addresses it (the PCIe share's alias of the pinned RAM copy), where the host pointer
    // is not one this GPU's copies take
    return src_->device_alias(ml, expert);
}

bool PlainModel::guess_start(int64_t ml, int rows, std::string& err) {
    const int64_t next = ml + 1;
    if (guess_.per_layer == 0 || next >= pregate_.moe_layers || spec_.n_dense_lead + next >= (int64_t) gblocks_.size() ||
        guess_.slots[(size_t) next].empty())
        return true;
    const std::vector<int32_t> guesses = pregate_ranked_guesses(next, 0, rows);
    const size_t blob_bytes = (size_t) k::cpu::expert_layout().blob_bytes(next);
    auto& copies = guess_.copies[(size_t) next];
    auto slot_holding = [&](int32_t expert) {
        for (size_t index = 0; index < copies.size(); ++index)
            if (copies[index].expert == expert) return (int) index;
        return -1;
    };
    // the experts wanted: the best guesses that are in a guess slot already, or can be copied from pinned RAM the
    // GPU's copy engine reads (as the adaptive tier's async copies; never a file read on this thread)
    std::vector<int32_t> wanted;
    for (size_t index = 0; index < guesses.size() && wanted.size() < copies.size(); ++index) {
        const int32_t expert = guesses[index];
        if (slot_holding(expert) >= 0) { wanted.push_back(expert); continue; }
        // (a diagnostic while the experiment runs: why a guess could not be copied, counted by reason)
        static int64_t not_pinned = 0, transient = 0, not_readable = 0;  // NOLINT (diagnostic)
        static const bool explain = std::getenv("STRATA_GUESS_EXPLAIN") != nullptr;
        if (!src_->pinned(next, expert)) { ++not_pinned; }
        else if (src_->transient(next, expert)) { ++transient; }
        else {
            if (guess_copy_source(next, expert, blob_bytes) != nullptr)
                wanted.push_back(expert);
            else
                ++not_readable;
        }
        if (explain && (not_pinned + transient + not_readable) % 2000 == 1)
            std::fprintf(stderr, "strata plain: guess slots skipped: not pinned %lld, transient %lld, not readable %lld\n",
                         (long long) not_pinned, (long long) transient, (long long) not_readable);
    }
    // a slot whose expert is not wanted takes a wanted expert no slot holds
    std::vector<char> slot_kept(copies.size(), 0);
    for (int32_t expert : wanted)
        if (const int index = slot_holding(expert); index >= 0) slot_kept[(size_t) index] = 1;
    size_t free_index = 0;
    for (int32_t expert : wanted) {
        if (slot_holding(expert) >= 0) continue;
        while (free_index < copies.size() && slot_kept[free_index]) ++free_index;
        if (free_index >= copies.size()) break;
        auto& copy = copies[free_index];
        slot_kept[free_index] = 1;
        // (a diagnostic while the experiment runs: STRATA_GUESS_NO_COPY=1 makes the guesses but sends nothing)
        static const bool no_copy = std::getenv("STRATA_GUESS_NO_COPY") != nullptr;
        if (no_copy) continue;
        if (!strata::gpu::copy_async_after(cache_.device_slot(copy.slot), guess_copy_source(next, expert, blob_bytes), blob_bytes,
                                           guess_.stream, nullptr, copy.landed)) {
            err = std::string("plain model: a guess slot's copy: ") + strata::gpu::last_error();
            return false;
        }
        copy.expert = expert;
        ++guess_.sent;
    }
    return true;
}

void PlainModel::guess_overlay(int64_t ml, const int32_t* ids, int64_t entries, std::vector<int32_t>& overlaid) {
    overlaid.clear();
    if (guess_.per_layer == 0 || ml < 0 || ml >= (int64_t) guess_.copies.size()) return;
    const int64_t E = spec_.n_expert;
    for (const auto& copy : guess_.copies[(size_t) ml]) {
        if (copy.expert < 0 || res_[(size_t) (ml * E + copy.expert)] >= 0) continue;
        bool used = false;
        for (int64_t entry = 0; entry < entries; ++entry) used = used || ids[entry] == copy.expert;
        if (!used) continue;   // only the experts the window routes to need a slot in its plan
        if (!strata::gpu::event_query(copy.landed)) continue;   // not landed: the CPU computes it, as before
        res_[(size_t) (ml * E + copy.expert)] = copy.slot;
        overlaid.push_back(copy.expert);
        ++guess_.landed_in_time;
        ++guess_.used;
        for (int64_t entry = 0; entry < entries; ++entry) guess_.entries_served += ids[entry] == copy.expert;
    }
}

void PlainModel::guess_report() const {
    if (guess_.per_layer == 0) return;
    std::fprintf(stderr, "strata plain: STRATA_GUESS_SLOTS=%d: %lld copies started, %lld used in time (%.1f%%), "
                         "%lld routed entries served from the guess slots\n",
                 guess_.per_layer, (long long) guess_.sent, (long long) guess_.used,
                 guess_.sent ? 100.0 * guess_.used / guess_.sent : 0.0, (long long) guess_.entries_served);
}

void PlainModel::pregate_count(int rows) {
    using Stats = PregateStats;
    const int64_t K = spec_.n_expert_used;
    const size_t rows_per_layer = (size_t) opt_.max_t;
    // layer ml's guesses were written by layer ml - 1; inputs 1 to 3 need a layer before that, so from ml = 2
    for (int64_t ml = 2; ml < pregate_.moe_layers && spec_.n_dense_lead + ml < (int64_t) gblocks_.size(); ++ml) {
        const int32_t* layer_actual = pregate_.actual_host + (size_t) ml * rows_per_layer * (size_t) K;
        for (int row = 0; row < rows; ++row) {
            const int32_t* row_actual = layer_actual + (size_t) row * (size_t) K;
            for (int input = 0; input < Stats::kInputs; ++input) {
                const int32_t* lists = pregate_.guesses_host +
                                       ((size_t) ml * Stats::kInputs + (size_t) input) * rows_per_layer *
                                           Stats::kGuessesPerInput;
                int list_offset = 0;
                for (int list = 0; list < 3; ++list) {
                    const int guess_size = Stats::kGuessSizes[list];
                    const int32_t* row_guesses = lists + (size_t) list_offset * rows + (size_t) row * guess_size;
                    for (int64_t chosen = 0; chosen < K; ++chosen)
                        if (std::find(row_guesses, row_guesses + guess_size, row_actual[chosen]) !=
                            row_guesses + guess_size)
                            ++pregate_.found[input][list];
                    list_offset += guess_size;
                }
            }
            pregate_.actual_count += K;
        }
        // the guess slots
        const int64_t E = spec_.n_expert;
        auto in_vram = [&](int32_t expert) { return res_[(size_t) (ml * E + expert)] >= 0; };
        std::vector<char> used_on_cpu((size_t) E, 0);
        for (int row = 0; row < rows; ++row)
            for (int64_t chosen = 0; chosen < K; ++chosen) {
                const int32_t expert = layer_actual[(size_t) row * (size_t) K + (size_t) chosen];
                if (!in_vram(expert)) used_on_cpu[(size_t) expert] = 1;
            }
        const std::vector<int32_t> one_ahead_guesses = pregate_ranked_guesses(ml, 0, rows),
                                   two_ahead_guesses = pregate_ranked_guesses(ml, 1, rows);
        for (int32_t expert = 0; expert < (int32_t) E; ++expert) pregate_.cpu_experts += used_on_cpu[(size_t) expert];
        for (int plan = 0; plan < 6; ++plan) {
            std::vector<char> sent((size_t) E, 0);
            auto send_best = [&](const std::vector<int32_t>& guesses, int slots) {
                for (size_t index = 0; index < guesses.size() && slots > 0; ++index)
                    if (!sent[(size_t) guesses[index]]) {
                        sent[(size_t) guesses[index]] = 1;
                        --slots;
                        ++pregate_.slot_sent[plan];
                        pregate_.slot_found[plan] += used_on_cpu[(size_t) guesses[index]];
                    }
            };
            send_best(two_ahead_guesses, Stats::kSlotPlans[plan].two_ahead);
            send_best(one_ahead_guesses, Stats::kSlotPlans[plan].one_ahead);
        }
        ++pregate_.layer_windows;
    }
}

void PlainModel::pregate_report() const {
    if (!pregate_.enabled || !pregate_.counting || pregate_.actual_count == 0) return;
    static const char* const input_names[PregateStats::kInputs] = {
        "this layer's input (one layer early)", "the layer before's input (two layers early)",
        "2 x this - before (the change carried on)", "the mean of the two"};
    std::fprintf(stderr, "strata plain: STRATA_PREGATE_STATS: %lld actual experts; the next layer's router on\n",
                 (long long) pregate_.actual_count);
    for (int input = 0; input < PregateStats::kInputs; ++input)
        std::fprintf(stderr, "strata plain:   %-44s top 8 %.1f%%, top 16 %.1f%%, top 32 %.1f%%\n", input_names[input],
                     100.0 * pregate_.found[input][0] / pregate_.actual_count,
                     100.0 * pregate_.found[input][1] / pregate_.actual_count,
                     100.0 * pregate_.found[input][2] / pregate_.actual_count);
    if (pregate_.layer_windows == 0 || pregate_.cpu_experts == 0) return;
    const double windows = (double) pregate_.layer_windows;
    std::fprintf(stderr, "strata plain:   guess slots: %.2f experts not in VRAM a layer and window (the CPU's)\n",
                 pregate_.cpu_experts / windows);
    for (int plan = 0; plan < 6; ++plan)
        std::fprintf(stderr, "strata plain:     %2d two ahead + %2d one ahead: sent %.2f a layer and window, held %.1f%% of "
                             "the CPU's, %.1f%% of those sent were used\n",
                     PregateStats::kSlotPlans[plan].two_ahead, PregateStats::kSlotPlans[plan].one_ahead,
                     pregate_.slot_sent[plan] / windows, 100.0 * pregate_.slot_found[plan] / pregate_.cpu_experts,
                     pregate_.slot_sent[plan] ? 100.0 * pregate_.slot_found[plan] / pregate_.slot_sent[plan] : 0.0);
}

PlainModel::~PlainModel() {
    pregate_report();
    guess_report();
    if (guess_.stream != nullptr) strata::gpu::stream_sync(guess_.stream);
    for (auto& layer_copies : guess_.copies)
        for (auto& copy : layer_copies) strata::gpu::event_destroy(copy.landed);
    if (pregate_.guesses_host != nullptr) strata::gpu::free(pregate_.guesses_host);
    if (pregate_.actual_host != nullptr) strata::gpu::free(pregate_.actual_host);
    // (the scratch buffers are in allocs_, freed with the window's other buffers)
    d_eng_place_.reset();   // the Engram table's background read stops before its mapping goes
    next_.clear();   // the later stages read the root's experts and pool
    const OnDevice on(dev_);
    if (route_dump_ != nullptr && root_ == this) std::fclose(route_dump_);
    if (swap_cs_ != nullptr) strata::gpu::stream_sync(swap_cs_);
    if (cs_ != nullptr) strata::gpu::stream_sync(cs_);
    prompt_gemm_.reset();   // the products' state before the stream
    strata::gpu::free(prompt_host_);
    for (auto* g : exec_) strata::gpu::graph_destroy(g);
    for (auto& v : segs_)
        for (auto* g : v) strata::gpu::graph_destroy(g);
    for (auto* g : mexec_) strata::gpu::graph_destroy(g);
    for (auto& v : msegs_)
        for (auto* g : v) strata::gpu::graph_destroy(g);
    for (void* p : allocs_) strata::gpu::free(p);
    for (void* p : {(void*) h_emb_, (void*) h_step_, (void*) h_pos_, (void*) h_out_, (void*) h_prob_, (void*) fill_tmp_, (void*) fill_batch_,
                    (void*) h_dids_,
                    (void*) hand_host_})
        strata::gpu::free(p);
    if (swap_ev_ != nullptr) strata::gpu::event_destroy(swap_ev_);
    if (swap_cs_ != nullptr) strata::gpu::stream_destroy(swap_cs_);
    if (cs_ != nullptr) strata::gpu::stream_destroy(cs_);
}

bool PlainModel::upload(const GgufModel& m, const std::string& name, W& w, std::string& err, bool f32) {
    size_t at = 0;
    const TensorInfo* t = m.find(name, &at);
    if (t == nullptr || t->shape.size() < 2 || !m.in_bounds(*t, at)) {
        err = "plain model: " + name + " is missing, not a matrix, or truncated";
        return false;
    }
    w.type = (int) t->type;
    w.n_in = (int) t->shape[0];
    uint64_t rows = 1;
    for (size_t i = 1; i < t->shape.size(); ++i) rows *= t->shape[i];
    w.n_out = (int) rows;
    if (!k::native_mmvq_supported(w.type) && !((w.type == kBF16 || (f32 && w.type == kF32)) && w.n_in % 2 == 0)) {
        err = "plain model: " + name + " is " + t->type_name() + ", which the native matrix-vector kernels do not take";
        return false;
    }
    const uint64_t bytes = tensor_payload_bytes(*t);
    if (stream_into_ != nullptr) {   // a streamed block's: left in the file, laid out as below when it is copied
        stream_into_->push_back({&w, {m.shard(at).tensor_data(*t), bytes}, 0});
        if (w.type == kQ6K && k::native_q6_k_rows_ok(w.n_in)) w.type = k::kNativeQ6KRows;
        else if (w.type == kQ80 && k::native_q8_0_rows_ok(w.n_in)) w.type = k::kNativeQ8Rows;
        w.data = nullptr;
        return true;
    }
    void* d = nullptr;
    if (!strata::gpu::alloc_device(&d, bytes)) {
        err = "plain model: no VRAM for " + name;
        return false;
    }
    allocs_.push_back(d);
    if (!strata::gpu::copy(d, m.shard(at).tensor_data(*t), bytes)) {
        err = "plain model: uploading " + name + " failed";
        return false;
    }
    if (w.type == kQ6K && k::native_q6_k_rows_ok(w.n_in)) {   // the same results, each row's loads aligned
        k::native_q6_k_to_rows(d, w.n_in, w.n_out, cs_);
        w.type = k::kNativeQ6KRows;
    } else if (w.type == kQ80 && k::native_q8_0_rows_ok(w.n_in)) {   // as Qwen3.8's dense weights (native_dense)
        k::native_q8_0_to_rows(d, w.n_in, w.n_out, cs_);
        w.type = k::kNativeQ8Rows;
    }
    w.data = d;
    return true;
}

bool PlainModel::upload_f32(const GgufModel& m, const std::string& name, uint64_t elements, const float*& out,
                            std::string& err) {
    size_t at = 0;
    const TensorInfo* t = m.find(name, &at);
    // Q8_0 too (XeMaya: Project Maya's GLM-5.3-Flash files keep indexer.proj in Q8_0), widened exactly on the host
    constexpr int kQ8_0 = 8, kF16 = 1;
    if (t == nullptr ||
        (t->type != kF32 && t->type != kBF16 && t->type != kF16 && !(t->type == kQ8_0 && elements % 32 == 0)) ||
        t->elements() != elements || !m.in_bounds(*t, at)) {
        err = "plain model: " + name + " is missing, not F32, BF16, F16 or Q8_0, or not " + std::to_string(elements) +
              " values";
        return false;
    }
    const void* src = m.shard(at).tensor_data(*t);
    std::vector<float> wide;
    if (t->type == kBF16) {
        wide.resize(elements);
        const auto* h = static_cast<const uint16_t*>(src);
        for (uint64_t i = 0; i < elements; ++i) {
            const uint32_t u = (uint32_t) h[i] << 16;
            std::memcpy(&wide[i], &u, 4);
        }
        src = wide.data();
    } else if (t->type == kF16) {   // XeMaya: Qwen 4's PLE conv, widened exactly
        wide.resize(elements);
        const auto* h = static_cast<const uint16_t*>(src);
        for (uint64_t i = 0; i < elements; ++i) wide[i] = k::f32_from_f16(h[i]);
        src = wide.data();
    } else if (t->type == kQ8_0) {
        wide.resize(elements);
        const auto* q = static_cast<const uint8_t*>(src);
        for (uint64_t b = 0; b < elements / 32; ++b) strata::dequantize_q8_0(q + b * 34, wide.data() + b * 32);
        src = wide.data();
    }
    void* d = nullptr;
    if (!strata::gpu::alloc_device(&d, elements * 4)) {
        err = "plain model: no VRAM for " + name;
        return false;
    }
    allocs_.push_back(d);
    if (!strata::gpu::copy(d, src, elements * 4)) {
        err = "plain model: uploading " + name + " failed";
        return false;
    }
    out = (const float*) d;
    return true;
}

bool PlainModel::load_block(const GgufModel& m, int64_t l, Block& b, std::string& err) {
    if (q4_) return load_q4_block(m, l, b, err);   // XeMaya: Qwen 4 (plain_qwen4.cpp)
    const ModelSpec& s = spec_;
    const bool q35 = s.arch == ModelArch::Qwen35Moe || s.arch == ModelArch::Qwen35;
    const uint64_t N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert;
    const std::string p = "blk." + std::to_string(l) + ".";
    if (!upload_f32(m, p + "attn_norm.weight", N, b.attn_norm, err) ||
        !upload_f32(m, p + (q35 ? "post_attention_norm.weight" : "ffn_norm.weight"), N, b.post_norm, err))
        return false;
    if (b.recurrent) {
        const uint64_t C = (uint64_t) (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner);
        if (!upload(m, p + "attn_qkv.weight", b.qkv, err) || !upload(m, p + "attn_gate.weight", b.z, err) ||
            !upload(m, p + "ssm_alpha.weight", b.alpha, err, true) ||
            !upload(m, p + "ssm_beta.weight", b.beta, err, true) ||
            !upload(m, p + "ssm_out.weight", b.ssm_out, err) ||
            !upload_f32(m, p + "ssm_conv1d.weight", C * (uint64_t) s.ssm_d_conv, b.conv, err) ||
            !upload_f32(m, p + "ssm_dt.bias", (uint64_t) s.ssm_dt_rank, b.dt, err) ||
            !upload_f32(m, p + "ssm_a", (uint64_t) s.ssm_dt_rank, b.a, err) ||
            !upload_f32(m, p + "ssm_norm.weight", (uint64_t) s.ssm_d_state, b.ssm_norm, err))
            return false;
        if ((uint64_t) b.qkv.n_out != C || b.z.n_out != s.ssm_d_inner || b.alpha.n_out != s.ssm_dt_rank ||
            b.beta.n_out != s.ssm_dt_rank || b.ssm_out.n_in != s.ssm_d_inner) {
            err = "plain model: block " + std::to_string(l) + "'s GDN projections have other shapes";
            return false;
        }
    } else {
        const int64_t nkv = s.n_head_kv[(size_t) l], hd = s.key_length;
        if (!upload(m, p + "attn_q.weight", b.q, err) || !upload(m, p + "attn_k.weight", b.k, err) ||
            !upload(m, p + "attn_v.weight", b.v, err) || !upload(m, p + "attn_output.weight", b.o, err) ||
            !upload_f32(m, p + "attn_q_norm.weight", (uint64_t) hd, b.q_norm, err) ||
            !upload_f32(m, p + "attn_k_norm.weight", (uint64_t) hd, b.k_norm, err))
            return false;
        if (b.q.n_out != (has_gate_ ? 2 : 1) * s.n_head * hd || b.k.n_out != nkv * hd || b.v.n_out != nkv * hd ||
            b.o.n_in != s.n_head * hd || nkv <= 0 || s.n_head % nkv != 0 || (nkv_ != 0 && nkv != nkv_)) {
            err = "plain model: block " + std::to_string(l) + "'s attention projections have other shapes";
            return false;
        }
        nkv_ = nkv;
    }
    b.dense_ffn = mm_ && l < s.n_dense_lead;
    if (dense_ || b.dense_ffn) {   // qwen35's FFN (MiniMax-M3's leading blocks'), in the shared expert's fields (the
                                   // same products, without the gate or the router)
        if (!upload(m, p + "ffn_gate.weight", b.sh_gate, err) || !upload(m, p + "ffn_up.weight", b.sh_up, err) ||
            !upload(m, p + "ffn_down.weight", b.sh_down, err))
            return false;
        if (b.sh_gate.n_in != s.n_embd || b.sh_gate.n_out != s.n_ff || b.sh_up.n_in != s.n_embd ||
            b.sh_up.n_out != s.n_ff || b.sh_down.n_in != s.n_ff || b.sh_down.n_out != s.n_embd) {
            err = "plain model: block " + std::to_string(l) + "'s FFN has other shapes";
            return false;
        }
        return true;
    }
    if (!upload_f32(m, p + "ffn_gate_inp.weight", N * E, b.router, err)) return false;
    if (mm_) {   // the selection bias, and the sparse attention's indexer
        const int64_t ID = s.idx_key_length;
        if (!upload_f32(m, p + "exp_probs_b.bias", E, b.router_b, err) ||
            !upload(m, p + "indexer.q_proj.weight", b.idx_q, err) ||
            !upload(m, p + "indexer.k_proj.weight", b.idx_k, err) ||
            !upload_f32(m, p + "indexer.q_norm.weight", (uint64_t) ID, b.idx_q_norm, err) ||
            !upload_f32(m, p + "indexer.k_norm.weight", (uint64_t) ID, b.idx_k_norm, err))
            return false;
        if (b.idx_q.n_in != s.n_embd || b.idx_q.n_out != s.idx_n_head * ID || b.idx_k.n_in != s.n_embd ||
            b.idx_k.n_out != ID) {
            err = "plain model: block " + std::to_string(l) + "'s indexer has other shapes";
            return false;
        }
    }
    if (!has_shared_) return true;
    if ((!mm_ && !upload_f32(m, p + "ffn_gate_inp_shexp.weight", N, b.sh_gate_inp, err)) ||
        !upload(m, p + "ffn_gate_shexp.weight", b.sh_gate, err) ||
        !upload(m, p + "ffn_up_shexp.weight", b.sh_up, err) ||
        !upload(m, p + "ffn_down_shexp.weight", b.sh_down, err))
        return false;
    if (b.sh_gate.type != b.sh_up.type || b.sh_gate.n_out != s.n_ff_shexp || b.sh_down.n_in != s.n_ff_shexp) {
        err = "plain model: block " + std::to_string(l) + "'s shared expert has other shapes";
        return false;
    }
    return true;
}

std::vector<PlainModel::HostSpan> PlainModel::block_spans(int64_t l) const {
    std::vector<HostSpan> out;
    if (l >= 0 && l < (int64_t) streamed_.size())
        for (const Streamed& st : streamed_[(size_t) l]) out.push_back(st.span);
    return out;
}

void PlainModel::set_block_source(BlockSource* src, std::vector<std::vector<uint64_t>> offsets) {
    block_src_ = src;
    for (size_t l = 0; l < streamed_.size() && l < offsets.size(); ++l)
        for (size_t i = 0; i < streamed_[l].size() && i < offsets[l].size(); ++i) streamed_[l][i].offset = offsets[l][i];
}

void PlainModel::prepare_block(int64_t l, uint8_t* region) {
    for (const Streamed& st : streamed_[(size_t) l]) {
        void* d = region + st.offset;
        if (st.w->type == k::kNativeQ6KRows) k::native_q6_k_to_rows(d, st.w->n_in, st.w->n_out, cs_);
        else if (st.w->type == k::kNativeQ8Rows) k::native_q8_0_to_rows(d, st.w->n_in, st.w->n_out, cs_);
    }
}

void PlainModel::bind_block(int64_t l) {
    if (block_src_ == nullptr || l < 0 || l >= (int64_t) streamed_.size()) return;
    const uint8_t* region = block_src_->begin((int) l);
    for (Streamed& st : streamed_[(size_t) l]) st.w->data = region + st.offset;
}

void PlainModel::unbind_block(int64_t l) {
    if (block_src_ != nullptr && l >= 0 && l < (int64_t) streamed_.size()) block_src_->end((int) l);
}

std::vector<PlainModel*> PlainModel::chain() {
    std::vector<PlainModel*> c{this};
    for (auto& n : next_) c.push_back(n.get());
    return c;
}

bool PlainModel::load(const PlainOptions& opt, std::string& err) {
    opt_ = opt;
    if (!opt_.dump_routing.empty()) {
        route_dump_ = std::fopen(opt_.dump_routing.c_str(), "wb");
        if (route_dump_ == nullptr) {
            err = "plain model: cannot write " + opt_.dump_routing;
            return false;
        }
    }
    if (opt_.max_t < 1 || opt_.max_t > k::cpu::MAXT || opt_.max_cells < 16) {
        err = "plain model: the window or the context is out of range";
        return false;
    }
    // the processor's own graphics through Level Zero: the first Level Zero adapter only (plain_generate.cpp's
    // linkless_gpu_adapter chooses it before the devices are listed; a user's SYCL_UR_USE_LEVEL_ZERO_V2=1 is refused)
    if (const sycl::device& dev = Runtime::get().device();
        integrated_gpu(dev) && dev.get_backend() == sycl::backend::ext_oneapi_level_zero) {
        const char* v2 = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
        if (v2 == nullptr || std::strcmp(v2, "0") != 0) {
            err = "plain model: on the processor's own graphics this model needs SYCL_UR_USE_LEVEL_ZERO_V2=0 (the "
                  "driver aborts with the other Level Zero adapter)";
            return false;
        }
    }
    // On Level Zero (xe) the device's allocations need free RAM beside them, and the file cache does not count as free
    // there: the model's files left in the cache by a program that read them just before refused the VRAM tier's
    // allocation (B70, 2026-10-19).  So the model's own files leave the cache first; they are read from the drive.
    // XeMaya: not the Engram table's shard - the CPU reads it from RAM (it never goes to VRAM), and another engine
    // sharing the same table file (--ple) would lose the pages it has in the cache
    try {
        model_ = std::make_unique<GgufModel>(GgufModel::open(opt_.gguf));
        if (Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero) {
            size_t table = SIZE_MAX;
            (void) model_->find("per_layer_token_embd.weight", &table);
            for (size_t i = 0; i < model_->size(); ++i)
                if (i != table || model_->find("per_layer_token_embd.weight") == nullptr)
                    strata::platform::drop_file_cache(model_->shard(i).path());
        }
    } catch (const std::exception& e) {
        err = std::string("plain model: ") + e.what();
        return false;
    }
    if (!read_model_spec(model_->meta(), spec_, err)) return false;
    // the layer split: its points (given, or from the GPUs' memory), each rising inside the trunk, a GPU each
    const int64_t nl = spec_.n_layer;
    // the GPUs a split takes, as generate.cpp's: the runtime's first, then the ones --split-device names, else the
    // other cards (the processor's own graphics only by name: its memory is the RAM, which holds the experts already)
    if (opt_.split_auto || !opt_.split_at.empty()) {
        split_devs_.assign(1, 0);
        if (!opt_.split_devices.empty())
            split_devs_.insert(split_devs_.end(), opt_.split_devices.begin(), opt_.split_devices.end());
        else
            for (int d = 1; d < Runtime::count(); ++d)
                if (!device_info(d).integrated) split_devs_.push_back(d);
        // XeMaya, for tests: XEMAYA_SPLIT_ONE_DEVICE=1 runs every stage of a given split on the first device, so the
        // stages' hand-off is checked where there is one device (the OpenCL CPU device)
        const char* one = std::getenv("XEMAYA_SPLIT_ONE_DEVICE");
        const bool one_dev = one != nullptr && std::strcmp(one, "1") == 0 && !opt_.split_at.empty();
        if (one_dev) split_devs_.assign(opt_.split_at.size() + 1, 0);
        for (size_t i = 1; i < split_devs_.size() && !one_dev; ++i)
            if (split_devs_[i] <= 0 || split_devs_[i] >= Runtime::count() ||
                std::count(split_devs_.begin(), split_devs_.end(), split_devs_[i]) > 1) {
                err = "plain model: --split-device names GPU " + std::to_string(split_devs_[i]) +
                      ", not another usable one";
                return false;
            }
    }
    // XeMaya, the hybrid segment: this engine's blocks [s0, s1) of the model's nl
    const int64_t s0 = opt_.seg_first, s1 = opt_.seg_last < 0 ? nl : opt_.seg_last;
    const bool partial = s0 != 0 || s1 != nl;
    if (s0 < 0 || s0 >= s1 || s1 > nl) {
        err = "plain model: the segment's blocks are not inside the model's " + std::to_string(nl);
        return false;
    }
    if (!opt_.remote.empty() && s1 == nl) {
        err = "plain model: a remote segment takes the blocks after --segment-last, which is not given";
        return false;
    }
    if (partial) {
        // The other blocks' experts are never read: in place, a staged copy of the files needs only this segment's
        // tensors.  (The RAM copy of every expert would read them all; one of this segment's alone is not built.)
        if (!opt_.mmap_experts)
            std::fprintf(stderr, "strata plain: a segment of the model (blocks %lld..%lld of %lld): its experts are "
                                 "read in place\n", (long long) s0, (long long) s1 - 1, (long long) nl);
        opt_.mmap_experts = true;
        opt_.spec = 0;   // the drafts' windows go through every block: not over the link
    }
    if (opt_.split_auto && !split_auto_points(err)) return false;
    const std::vector<int64_t>& at = opt_.split_at;
    for (size_t i = 0; i < at.size(); ++i)
        if (at[i] <= s0 || at[i] >= s1 || (i > 0 && at[i] <= at[i - 1])) {
            err = "plain model: --layer-split takes rising blocks from " + std::to_string(s0 + 1) + " to " +
                  std::to_string(s1 - 1);
            return false;
        }
    if (!at.empty() && at.size() + 1 > split_devs_.size()) {
        err = "plain model: --layer-split needs " + std::to_string(at.size() + 1) + " GPUs, " +
              std::to_string(split_devs_.size()) + " are there for it";
        return false;
    }
    lb_ = s0;
    le_ = at.empty() ? s1 : at[0];
    dev_ = at.empty() ? -1 : split_devs_[0];
    {
        const OnDevice on(dev_);
        if (!load_arch(err)) return false;
    }
    for (size_t i = 0; i < at.size(); ++i) {
        auto st = std::make_unique<PlainModel>();
        const int64_t lb = at[i], le = i + 1 < at.size() ? at[i + 1] : s1;
        if (!st->load_stage(opt_, this, lb, le, split_devs_[i + 1], err)) return false;
        next_.push_back(std::move(st));
    }
    finish_experts();
    strata::gpu::pin_reserve_release();   // loaded: the pinned memory's last reserve goes back
    set_adapt_period(4 * (int64_t) opt_.adapt_every);
    adapt_auto_ = adapt_period_ > 0 && !opt_.adapt_every_given;
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->reset(err)) return false;
    }
    if (!next_.empty()) {
        std::string where;
        for (PlainModel* st : chain())
            where += (where.empty() ? "" : ", ") + strata::gpu::device_name(st->dev_) + " blocks " +
                     std::to_string(st->lb_) + ".." + std::to_string(st->le_ - 1);
        std::fprintf(stderr, "strata plain: a layer split: %s\n", where.c_str());
    }
    if (q4_ && (partial || !next_.empty())) {
        // XeMaya: Qwen 4 hands its streams (hc n_embd floats a row) from stage to stage, which the prompt path's
        // hand-off (n_embd a row) does not carry yet: a layer split reads its prompts through the windows
        for (PlainModel* st : chain()) st->opt_.prompt_chunk = 0;
        std::fprintf(stderr, "strata plain: Qwen 4 over a layer split: prompts are read through the decode windows\n");
    }
    if (partial && ds_) {
        // DeepSeek-V4.1's cut carries more than rows in a prompt chunk (DsCarry: sections laid out by each stage's
        // chunk capacity), which the link does not repack yet: its prompts go through the windows, whose hand-off is
        // one block of hand_width() floats a row
        for (PlainModel* st : chain()) st->opt_.prompt_chunk = 0;
        std::fprintf(stderr, "strata plain: DeepSeek-V4.1 over a segment link: prompts are read through the decode "
                             "windows\n");
    }
    if (!opt_.remote.empty()) {
        auto link = std::make_unique<strata::hybrid::RemoteSegment>();
        // the carry holds integers beside the rows: halves would round them
        const bool f16 = opt_.remote_f16 && !ds_;
        if (!link->connect(opt_.remote, opt_.remote_token, f16, err)) return false;
        const strata::hybrid::Shape& w = link->shape();
        const char* why = w.fingerprint != fingerprint() ? "holds another model (its tensor directory differs)"
                          : w.seg_first != s1 || w.seg_last != nl ? "does not hold the blocks after this engine's"
                          : w.hand_w != tail().hand_w_ || w.n_vocab != n_vocab_ ? "cuts the model's rows another way"
                          : w.max_t < opt_.max_t || w.max_cells < opt_.max_cells ? "takes a shorter window or context"
                          : nullptr;
        if (why != nullptr) {
            err = "plain model: the remote segment at " + opt_.remote + " " + why + " (blocks " +
                  std::to_string(w.seg_first) + ".." + std::to_string(w.seg_last - 1) + ", window " +
                  std::to_string(w.max_t) + ", context " + std::to_string(w.max_cells) + ")";
            return false;
        }
        if (!link->reset(err)) return false;
        std::fprintf(stderr, "strata plain: a remote segment: blocks %lld..%lld and the head on %s at %s, %lld floats a "
                             "row in %s\n", (long long) w.seg_first, (long long) w.seg_last - 1, w.device.c_str(),
                     opt_.remote.c_str(), (long long) w.hand_w, f16 ? "halves" : "FP32");
        remote_ = std::move(link);
    }
    return true;
}

uint64_t PlainModel::fingerprint() const {
    strata::hybrid::Fnv f;
    const ModelSpec& s = spec_;
    for (const int64_t v : {(int64_t) s.arch, s.n_layer, s.n_embd, n_vocab_, s.n_head, s.n_expert, s.n_expert_used,
                            s.n_ff_exp, s.key_length})
        f.add((uint64_t) v);
    for (size_t k = 0; k < model_->size(); ++k)
        for (const TensorInfo& t : model_->shard(k).tensors()) {
            f.add(t.name);
            f.add((uint64_t) t.type);
            f.add(t.offset);
            for (const uint64_t d : t.shape) f.add(d);
        }
    return f.h;
}

bool PlainModel::load_stage(const PlainOptions& opt, PlainModel* root, int64_t lb, int64_t le, int dev,
                            std::string& err) {
    opt_ = opt;
    root_ = root;
    lb_ = lb;
    le_ = le;
    dev_ = dev;
    route_dump_ = root->route_dump_;
    const OnDevice on(dev_);
    try {
        model_ = std::make_unique<GgufModel>(GgufModel::open(opt_.gguf));
    } catch (const std::exception& e) {
        err = std::string("plain model: ") + e.what();
        return false;
    }
    if (!read_model_spec(model_->meta(), spec_, err)) return false;
    return load_arch(err);
}

bool PlainModel::load_arch(std::string& err) {
    if (spec_.arch == ModelArch::DeepSeek41) return load_ds41(err);   // XeMaya
    return spec_.arch == ModelArch::Glm5Next ? load_glm5(err) : load_qwen(err);
}

// The points from the GPUs' memory and links.  Each GPU's share of the MoE layers is in proportion to the memory it has
// for them (its free memory, less its reserve, and the head on the last), so that each GPU's tier holds about the same
// part of its layers' experts; except a GPU whose link from the host is less than half the first's: it takes only the
// layers its tier holds whole, since a prompt chunk copies each of its layers' missed experts over that link.  GLM-5.3-
// Flash on a B70 and an RTX 4070 behind the chipset (Gen4 x4, 4.3x slower): a 4K prompt 100 tok/s with the 4070's
// share by memory (11 layers), 149 with the 2 layers and the MTP layer it holds whole, 165 on the B70 alone; the
// decode 12.0, 11.3 and 10.8 tok/s (2026-10-20).
bool PlainModel::split_auto_points(std::string& err) {
    opt_.split_at.clear();
    int n = (int) split_devs_.size();
    if (n < 2) return true;
    const ModelSpec& s = spec_;
    // XeMaya: a segment's blocks only (the whole model's without one)
    const int64_t seg0 = opt_.seg_first, seg1 = opt_.seg_last < 0 ? s.n_layer : opt_.seg_last;
    int64_t M = 0;
    for (int64_t l = seg0; l < seg1; ++l) M += s.layer_routes(l) ? 1 : 0;
    if (M < n) return true;
    uint64_t head = 0;
    if (size_t at = 0; const TensorInfo* t = seg1 == s.n_layer ? model_->find("output.weight", &at) : nullptr)
        head = tensor_payload_bytes(*t);
    // a MoE layer's experts (the largest layer's three tensors: a file's layers can differ in type), and whether the
    // last GPU runs the MTP layer as well
    uint64_t layer_b = 0;
    for (int64_t l = seg0; l < seg1; ++l) {
        if (!s.layer_routes(l)) continue;
        uint64_t b = 0;
        for (const char* w : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"})
            if (size_t at = 0; const TensorInfo* t = model_->find("blk." + std::to_string(l) + "." + w + ".weight", &at))
                b += tensor_payload_bytes(*t);
        layer_b = std::max(layer_b, b);
    }
    const bool mtp = opt_.spec >= 2 && model_->find("blk." + std::to_string(s.n_layer) + ".nextn.eh_proj.weight") != nullptr;
    // XeMaya: a routed block's mean bytes, its experts and the rest of its weights, for the whole layers a slow-link GPU
    // takes (GLM-5.3-Flash Maya-S v2 on a B60: the largest layer at 80% of the room gave 7 layers where 10 fit, 283 of
    // 288 experts each, and the B70 and B65 kept 77% of theirs)
    double block_mean = 0;
    {
        std::vector<uint64_t> per((size_t) s.n_layer, 0);
        for (size_t k = 0; k < model_->size(); ++k)
            for (const TensorInfo& t : model_->shard(k).tensors()) {
                if (t.name.rfind("blk.", 0) != 0) continue;
                const long long l = std::strtoll(t.name.c_str() + 4, nullptr, 10);
                if (l >= seg0 && l < seg1 && s.layer_routes(l)) per[(size_t) l] += tensor_payload_bytes(t);
            }
        uint64_t sum = 0;
        for (int64_t l = seg0; l < seg1; ++l) sum += s.layer_routes(l) ? per[(size_t) l] : 0;
        block_mean = M > 0 ? (double) sum / (double) M : 0.0;
    }
    std::vector<double> room((size_t) n, 0.0), link((size_t) n, 0.0);
    for (int d = 0; d < n; ++d) {
        const OnDevice on(split_devs_[(size_t) d]);
        size_t f = 0, t = 0;
        if (!strata::gpu::mem_info(&f, &t)) { err = "plain model: a GPU's memory is unknown"; return false; }
        uint64_t free_b = f, total_b = t;
        apply_vram_limit(free_b, total_b);
        const uint64_t reserve = std::clamp<uint64_t>(total_b / 32, 192ull << 20, 768ull << 20) + (1ull << 30) +
                                 (d == n - 1 ? head : 0);
        room[(size_t) d] = free_b > reserve ? (double) (free_b - reserve) : 0.0;
        // the link: the best of three 64 MiB copies from pinned host memory
        constexpr size_t kProbe = 64ull << 20;
        void *h = nullptr, *g = nullptr;
        if (strata::gpu::alloc_host(&h, kProbe) && strata::gpu::alloc_device(&g, kProbe)) {
            std::memset(h, 0, kProbe);
            double best = 0;
            for (int r = 0; r < 3; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                if (!strata::gpu::copy(g, h, kProbe)) break;
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                best = std::max(best, (double) kProbe / std::max(sec, 1e-9));
            }
            link[(size_t) d] = best;
        }
        strata::gpu::free(g);
        strata::gpu::free(h);
    }
    // XeMaya: a GPU whose host link is under half the first's (on the development host the B60 behind the chipset, whose one
    // uplink the 5 GbE NICs, SATA and USB share) is left out of an automatic split unless the GPUs were named
    // (--split-device) or XEMAYA_SLOW_LINK_GPUS=1: streaming the experts its VRAM misses kept that uplink full for
    // minutes in 64K / 128K prompts, and the NIC beside it timed out twice and the host lost its network (2026-11-09)
    static const bool slow_ok = [] {
        const char* v = std::getenv("XEMAYA_SLOW_LINK_GPUS");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    if (!slow_ok && opt_.split_devices.empty() && link[0] > 0) {
        std::vector<int> devs;
        std::vector<double> room2, link2;
        for (int d = 0; d < n; ++d) {
            if (d > 0 && link[(size_t) d] < link[0] / 2) {
                std::fprintf(stderr, "strata plain: --layer-split auto leaves out %s (%.1f GB/s from the host, the first "
                                     "GPU %.1f): a slow link's traffic can starve the devices beside it; "
                                     "XEMAYA_SLOW_LINK_GPUS=1 or --split-device takes it\n",
                             device_info(split_devs_[(size_t) d]).name.c_str(), link[(size_t) d] / 1e9, link[0] / 1e9);
                continue;
            }
            devs.push_back(split_devs_[(size_t) d]);
            room2.push_back(room[(size_t) d]);
            link2.push_back(link[(size_t) d]);
        }
        if ((int) devs.size() != n) {
            split_devs_ = devs;
            room = room2;
            link = link2;
            n = (int) devs.size();
            if (n < 2 || M < n) return true;
        }
    }
    std::vector<int64_t> count((size_t) n, 0);
    int64_t left = M;
    double fast_room = 0;
    for (int d = 0; d < n; ++d) {
        const bool slow = d > 0 && link[0] > 0 && link[(size_t) d] < link[0] / 2 && layer_b > 0;
        if (!slow) { fast_room += room[(size_t) d]; continue; }
        // whole blocks at their mean size (experts and the rest of the block) in 97% of the room; without that mean, a
        // fifth of the room for the blocks' own weights, K/V and buffers (the RTX 4070's tier took 8.4 of 9.6 GiB)
        const int64_t whole = (block_mean > 0 ? (int64_t) (room[(size_t) d] * 0.97 / block_mean)
                                              : (int64_t) (room[(size_t) d] * 0.8 / (double) layer_b)) -
                              (d == n - 1 && mtp ? 1 : 0);
        count[(size_t) d] = std::clamp<int64_t>(whole, 1, left - 1);
        left -= count[(size_t) d];
    }
    if (left < 1 || fast_room <= 0) return true;
    {   // the rest by memory among the others
        double acc = 0;
        int64_t given = 0;
        int last_fast = 0;
        for (int d = 0; d < n; ++d)
            if (count[(size_t) d] == 0) last_fast = d;
        for (int d = 0; d < n; ++d) {
            if (count[(size_t) d] != 0) continue;
            acc += room[(size_t) d];
            const int64_t upto = d == last_fast ? left : (int64_t) std::llround((double) left * acc / fast_room);
            count[(size_t) d] = std::max<int64_t>(1, upto - given);
            given += count[(size_t) d];
        }
    }
    int64_t seen = 0, l = seg0, want = 0;
    for (int d = 0; d + 1 < n; ++d) {
        want += count[(size_t) d];
        while (l < seg1 && seen < want) seen += s.layer_routes(l++) ? 1 : 0;
        if (l >= seg1) break;
        opt_.split_at.push_back(l);
    }
    if ((int) opt_.split_at.size() != n - 1) opt_.split_at.clear();
    for (int d = 0; d < n; ++d)
        std::fprintf(stderr, "strata plain: --layer-split auto: %s, %.1f GiB for experts, %.1f GB/s from the host: %lld "
                             "MoE layers\n", strata::gpu::device_name(split_devs_[(size_t) d]).c_str(),
                     room[(size_t) d] / 1073741824.0, link[(size_t) d] / 1e9, (long long) count[(size_t) d]);
    return true;
}

bool PlainModel::load_qwen(std::string& err) {
    const ModelSpec& s = spec_;
    if (s.arch != ModelArch::Qwen35Moe && s.arch != ModelArch::Qwen3Moe && s.arch != ModelArch::Qwen35 &&
        s.arch != ModelArch::MiniMaxM3 && s.arch != ModelArch::Qwen4Exp) {
        err = "plain model: " + s.arch_name + " is not run by this engine yet";
        return false;
    }
    // XeMaya: Qwen 4 (a qwen4exp file of another shape than the native engine's) is qwen35moe's blocks inside
    // hyper-connections (plain_qwen4.cpp)
    q4_ = s.arch == ModelArch::Qwen4Exp;
    const bool q35 = s.arch == ModelArch::Qwen35Moe || s.arch == ModelArch::Qwen35 || q4_;
    dense_ = s.arch == ModelArch::Qwen35;
    // a dense model's decode windows with a graph or straight onto the stream, whichever is faster on this GPU: timed
    // on the first decode windows (stage_forward).  The graph is not always faster (Qwen3.5-9B's decode, 2026-10-27:
    // the B70 46.9 tok/s with it, 52.7 without; the RTX 4070 79.9 and 77.1, the RX 9060 XT 47.5 and 41.4).
    // STRATA_PLAIN_EAGER=1 runs without (a profiler that cannot take the graphs, rocprofv3, sees the decode's kernels),
    // 0 with.  The other models keep their graphs: their windows answer the CPU's rings between graph segments
    if (dense_) {
        const char* e = std::getenv("STRATA_PLAIN_EAGER");
        eager_ = e != nullptr && (e[0] == '0' || e[0] == '1') ? e[0] - '0' : -1;
    }
    if ((opt_.encoder || opt_.stream_blocks) &&
        (!opt_.encoder || !dense_ || !opt_.split_at.empty() || opt_.split_auto)) {
        err = "plain model: an encoder (streamed or not) is a dense model (qwen35) on one GPU";
        return false;
    }
    if (opt_.encoder) opt_.spec = 0;   // no decode: no MTP layer, no drafts
    if (q4_ && !q4_check(err)) return false;   // XeMaya: Qwen 4: its shapes, QSA selection past top_k cells
    mm_ = s.arch == ModelArch::MiniMaxM3;   // XeMaya
    has_gate_ = q35;
    has_shared_ = (q35 && !dense_) || mm_;
    bool shape_ok = s.key_length == s.value_length && (s.key_length == 128 || s.key_length == 256) &&
                    (s.rope_dims == 64 || s.rope_dims == s.key_length) && s.n_expert_used <= 15 &&
                    (s.n_dense_lead == 0 || mm_);
    if (mm_) shape_ok = shape_ok && s.n_ff_shexp > 0 && s.n_expert_used <= 32;
    if (q35)
        shape_ok = shape_ok && s.ssm_d_state == 128 && s.ssm_d_conv == 4 && s.ssm_n_group > 0 &&
                   s.ssm_dt_rank % s.ssm_n_group == 0 && s.ssm_d_inner == s.ssm_dt_rank * s.ssm_d_state &&
                   (dense_ ? s.n_ff > 0 : s.n_ff_shexp > 0);
    if (!shape_ok) {
        err = "plain model: a shape this engine's kernels are not built for";
        return false;
    }
    cs_ = strata::gpu::stream_create();
    if (cs_ == nullptr) { err = "plain model: stream create failed"; return false; }
    // process constants, before any graph: the rotation (its base, and the scaling the options or the file ask for, as
    // generate.cpp resolves it), and the GDN output gate (SiLU in qwen35moe)
    {
        using RST = k::RopeScalingType;
        k::RopeScaling rs;
        rs.freq_base = opt_.rope_freq_base > 0 ? opt_.rope_freq_base : s.rope_base;
        const std::string type = !opt_.rope_scaling.empty() ? opt_.rope_scaling : s.rope_scaling_type;
        rs.type = type == "yarn" ? RST::YaRN : type == "linear" ? RST::Linear : RST::None;
        if (rs.type != RST::None) {
            rs.factor = opt_.rope_scale > 0 ? opt_.rope_scale : s.rope_scaling_factor > 1.0 ? s.rope_scaling_factor : 1.0;
            rs.orig_ctx = opt_.yarn_orig_ctx > 0 ? opt_.yarn_orig_ctx
                          : s.rope_scaling_orig_ctx >= 1 ? s.rope_scaling_orig_ctx : (double) s.context_length;
            rs.ext_factor = rs.type == RST::YaRN ? 1.0 : 0.0;
        }
        if (opt_.rope_freq_scale > 0 && rs.type == RST::None) {   // llama.cpp: a linear scaling of 1 / scale
            rs.type = RST::Linear;
            rs.factor = 1.0 / opt_.rope_freq_scale;
        }
        if (const char* why = k::rope_scaling_invalid(rs)) {
            err = std::string("plain model: the rope scaling: ") + why;
            return false;
        }
        k::rope_scaling_set(rs);
    }
    k::gdn_set_silu_gate(q35 && !q4_);   // XeMaya: Qwen 4's is a sigmoid (qwen4exp.cpp build_norm_gated)
    // XeMaya: MiniMax-M3's FFNs are llama.cpp's swiglu-oai (LLM_FFN_SWIGLU_OAI_MOE: alpha 1.702, limit 7); the routed
    // experts' kernels read it as a process setting (swiglu_clamp.hpp), before any graph
    if (mm_) k::expert_swiglu_set_oai(k::kSwigluOaiLimit);
    if (mm_ && opt_.kv_int8) {
        std::fprintf(stderr, "strata plain: --kv int8 is not built for MiniMax-M3's sparse attention: the K/V cache stays FP16\n");
        opt_.kv_int8 = false;
    }
    if (mm_ && (s.idx_key_length != s.key_length || s.idx_key_length > 256)) {
        err = "plain model: MiniMax-M3's indexer key is not the attention's key length";
        return false;
    }

    const GgufModel& m = *model_;
    // the embedding stays in the mapping: a token's row is dequantized on the host
    {
        size_t at = 0;
        const TensorInfo* t = m.find("token_embd.weight", &at);
        if (t == nullptr || t->shape.size() != 2 || t->shape[0] != (uint64_t) s.n_embd || !m.in_bounds(*t, at)) {
            err = "plain model: token_embd.weight is missing or of another width";
            return false;
        }
        emb_type_ = (int) t->type;
        n_vocab_ = (int64_t) t->shape[1];
        emb_row_ = k::cpu::native_row_bytes(emb_type_, s.n_embd);
        if (emb_row_ == 0) { err = "plain model: token_embd.weight's type has no host dequantizer"; return false; }
        emb_ = m.shard(at).tensor_data(*t);
    }
    if (last()) {   // the head: the last stage's (an encoder's states end at the final norm: no head)
        if ((!opt_.encoder && !upload(m, "output.weight", head_, err)) ||
            (!q4_ && !upload_f32(m, "output_norm.weight", (uint64_t) s.n_embd, out_norm_, err)))   // Qwen 4: load_q4
            return false;
        if (!opt_.encoder && (head_.n_in != s.n_embd || head_.n_out != n_vocab_)) {
            err = "plain model: output.weight's shape";
            return false;
        }
    }

    const uint64_t N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert;
    blocks_.resize((size_t) s.n_layer);
    // the attention's K/V heads, the same in every block (checked as the blocks load)
    for (int64_t l = 0; l < s.n_layer && nkv_ == 0; ++l)
        if (!s.recurrent[(size_t) l]) nkv_ = s.n_head_kv[(size_t) l];
    int64_t n_gdn = 0, n_attn = 0;
    for (int64_t l = 0; l < s.n_layer; ++l) {   // the indices count every block; this stage loads its own
        Block& b = blocks_[(size_t) l];
        b.recurrent = s.recurrent[(size_t) l];
        if (b.recurrent) b.gdn = n_gdn++;
        else b.attn = n_attn++;
        if (opt_.stream_blocks) {
            streamed_.resize((size_t) s.n_layer);
            stream_into_ = &streamed_[(size_t) l];
        }
        const bool ok = l < lb_ || l >= le_ || load_block(m, l, b, err);
        stream_into_ = nullptr;
        if (!ok) return false;
    }
    // the MTP layer, when the window checks drafts and the file has it (its K/V the last attention block's): the last
    // stage's
    {
        const std::string p = "blk." + std::to_string(s.n_layer) + ".nextn.";
        // (XeMaya: Qwen 4's MTP layer reads the trunk's streams: plain_qwen4.cpp)
        model_mtp_ = opt_.spec >= 2 && q35 && s.n_nextn == 1 && m.find(p + "eh_proj.weight") != nullptr;
        has_mtp_ = model_mtp_ && last();
    }
    if (has_mtp_) {
        const std::string p = "blk." + std::to_string(s.n_layer) + ".nextn.";
        mtp_.attn = n_attn++;
        if (!load_block(m, s.n_layer, mtp_, err) || !upload(m, p + "eh_proj.weight", mtp_eh_, err) ||
            !upload_f32(m, p + "enorm.weight", N, mtp_enorm_, err) ||
            !upload_f32(m, p + "hnorm.weight", q4_ ? (uint64_t) (q4_hc_ * s.n_embd) : N, mtp_hnorm_, err) ||
            (q4_ && !load_q4_mtp(m, p, err)))
            return false;
        if (mtp_eh_.n_in != 2 * s.n_embd || mtp_eh_.n_out != s.n_embd) {
            err = "plain model: the MTP layer's eh_proj has another shape";
            return false;
        }
        mtp_head_norm_ = out_norm_;
        if (!q4_ && m.find(p + "shared_head_norm.weight") != nullptr &&
            !upload_f32(m, p + "shared_head_norm.weight", N, mtp_head_norm_, err))
            return false;
    }

    if (nkv_ == 0) { err = "plain model: the model has no attention block"; return false; }
    // the BF16 projections' two GEMV forms timed for each shape a window takes, before any graph is recorded; the
    // head is left to the default form (its timing would allocate a second copy of it)
    try {
        auto tune = [&](const Block& b) {
            for (const W* w : {&b.qkv, &b.z, &b.alpha, &b.beta, &b.ssm_out, &b.q, &b.k, &b.v, &b.o, &b.sh_gate, &b.sh_up,
                               &b.sh_down, &b.qkvz, &b.hc_attn.up, &b.hc_ffn.up, &b.ple_key, &b.ple_value})
                if (w->type == kBF16) k::bf16_gemv_fp32_mmvf_multi_tune(w->n_in, w->n_out, cs_);
        };
        for (int64_t l = lb_; l < le_; ++l) tune(blocks_[(size_t) l]);
        if (has_mtp_) {
            tune(mtp_);
            if (mtp_eh_.type == kBF16) k::bf16_gemv_fp32_mmvf_multi_tune(mtp_eh_.n_in, mtp_eh_.n_out, cs_);
        }
    } catch (const std::exception& e) {
        err = std::string("plain model: timing the BF16 products: ") + e.what();
        return false;
    }
    // per-sequence state
    const int64_t C = 2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner;
    state_bytes_ = (size_t) (s.ssm_d_state * s.ssm_dt_rank * s.ssm_d_state) * 4;
    conv_bytes_ = (size_t) (C * (s.ssm_d_conv - 1)) * 4;
    const k::QsaShapes qs = attn_shapes(s, nkv_);
    gdn_state_.assign((size_t) n_gdn, nullptr);
    gdn_conv_.assign((size_t) n_gdn, nullptr);
    for (int64_t l = lb_; l < le_; ++l) {
        const Block& b = blocks_[(size_t) l];
        if (b.recurrent) {
            float *st = nullptr, *cv = nullptr;
            if (!strata::gpu::alloc_device(&st, (size_t) (s.ssm_d_state * s.ssm_dt_rank * s.ssm_d_state) * 4) ||
                !strata::gpu::alloc_device(&cv, (size_t) (C * (s.ssm_d_conv - 1)) * 4)) {
                err = "plain model: no VRAM for the recurrent states";
                return false;
            }
            allocs_.push_back(st);
            allocs_.push_back(cv);
            gdn_state_[(size_t) b.gdn] = st;
            gdn_conv_[(size_t) b.gdn] = cv;
        }
    }
    // the states after a window's rows but its last, for going back to the last accepted draft: a window checks up to
    // spec - 1 drafts (at most the window kernel's snapshots); every stage's recurrent blocks
    if (model_mtp_) {
        opt_.spec = std::min({opt_.spec, opt_.max_t, k::kNativeGdnMaxSnaps + 1});
        n_snap_ = opt_.spec - 1;
        gdn_snap_.assign(gdn_state_.size(), {});
        conv_snap_.assign(gdn_state_.size(), {});
        for (size_t g = 0; g < gdn_state_.size(); ++g)
            for (int t = 0; t < n_snap_ && gdn_state_[g] != nullptr; ++t) {
                float *st = nullptr, *cv = nullptr;
                if (!strata::gpu::alloc_device(&st, (size_t) (s.ssm_d_state * s.ssm_dt_rank * s.ssm_d_state) * 4) ||
                    !strata::gpu::alloc_device(&cv, (size_t) (C * (s.ssm_d_conv - 1)) * 4)) {
                    err = "plain model: no VRAM for the recurrent states' copies (--spec)";
                    return false;
                }
                allocs_.push_back(st);
                allocs_.push_back(cv);
                gdn_snap_[g].push_back(st);
                conv_snap_[g].push_back(cv);
            }
    }
    // the drafts' head over a token subset (Qwen3.8's draft head, mtp.cpp): on the RX 9060 XT the whole Q8_0 head of
    // Qwen3.6's 248,320 tokens took 1.7 ms a draft, at the card's bandwidth, 2026-10-15.  The engine's row layouts
    // (upload) rewrite each row in place, so a row keeps its GGUF type's size.
    if (has_mtp_ && n_snap_ > 0 && !opt_.draft_vocab.empty()) {
        const int gguf_type = head_.type == k::kNativeQ8Rows    ? kQ80
                              : head_.type == k::kNativeQ6KRows ? kQ6K
                                                                : head_.type;
        const size_t row = head_.type == kBF16 ? (size_t) head_.n_in * 2
                                               : k::cpu::native_row_bytes(gguf_type, head_.n_in);
        subset_ = std::make_unique<DraftSubset>();   // the shared part (core/draft_head), as Qwen3.8's drafter's
        if (!subset_->load(opt_.draft_vocab, n_vocab_, head_.data, row, cs_, "strata plain", err)) return false;
        if (subset_->size() > 0) {
            dhead_ = const_cast<uint8_t*>(subset_->rows());
            dvocab_ = subset_->ids();
            n_dvocab_ = subset_->size();
        }
    }
    n_pages_ = (opt_.max_cells + qs.page_size - 1) / qs.page_size;
    opt_.max_cells = n_pages_ * qs.page_size;
    // the decode attention's form for this GPU (an fp16 cache), timed before any graph is recorded and before the cache
    // takes its VRAM (an encoder does not decode)
    if (!opt_.kv_int8 && !opt_.encoder && !mm_) {
        try {
            k::qsa_dense_attn_tune(qs, opt_.max_cells, cs_);
        } catch (const std::exception& e) {
            err = std::string("plain model: timing the decode attention: ") + e.what();
            return false;
        }
    }
    {
        const size_t cells = (size_t) (n_pages_ * qs.n_head_kv * qs.page_size);
        k_pool_.assign((size_t) n_attn, nullptr);
        v_pool_.assign((size_t) n_attn, nullptr);
        k_q_.assign((size_t) n_attn, nullptr);
        v_q_.assign((size_t) n_attn, nullptr);
        k_scale_.assign((size_t) n_attn, nullptr);
        v_scale_.assign((size_t) n_attn, nullptr);
        auto take = [&](auto*& p, size_t bytes) {
            if (!strata::gpu::alloc_device(&p, bytes)) return false;
            allocs_.push_back(p);
            return true;
        };
        for (int64_t i = 0; i < n_attn; ++i) {   // this stage's attention blocks, the MTP layer on the last
            bool mine = has_mtp_ && i == mtp_.attn;
            for (int64_t l = lb_; l < le_ && !mine; ++l) mine = blocks_[(size_t) l].attn == i;
            if (!mine) continue;
            const size_t a = (size_t) i;
            const bool ok = opt_.kv_int8
                                ? take(k_q_[a], cells * qs.head_dim) && take(v_q_[a], cells * qs.head_dim) &&
                                      take(k_scale_[a], cells * (qs.head_dim / k::KV_Q8_GROUP) * 2) &&
                                      take(v_scale_[a], cells * (qs.head_dim / k::KV_Q8_GROUP) * 2)
                                : take(k_pool_[a], cells * qs.head_dim * 2) && take(v_pool_[a], cells * qs.head_dim * 2);
            if (!ok) {
                err = "plain model: no VRAM for the K/V cache (" + std::to_string(opt_.max_cells) + " cells)";
                return false;
            }
        }
        // XeMaya, MiniMax-M3: the indexer's keys of this stage's blocks that route
        mm_idx_.assign((size_t) n_attn, nullptr);
        mm_blocks_ = mm_ ? (opt_.max_cells + s.idx_block_size - 1) / s.idx_block_size : 0;
        for (int64_t l = lb_; l < le_ && mm_; ++l) {
            const Block& b = blocks_[(size_t) l];
            if (b.dense_ffn) continue;
            if (!take(mm_idx_[(size_t) b.attn], (size_t) (opt_.max_cells * s.idx_key_length) * 2)) {
                err = "plain model: no VRAM for the indexer's keys (" + std::to_string(opt_.max_cells) + " cells)";
                return false;
            }
        }
        std::vector<int32_t> table((size_t) n_pages_);
        for (int64_t i = 0; i < n_pages_; ++i) table[(size_t) i] = (int32_t) i;
        if (!strata::gpu::alloc_device(&page_table_, table.size() * 4) ||
            !strata::gpu::copy(page_table_, table.data(), table.size() * 4)) {
            err = "plain model: the page table";
            return false;
        }
        allocs_.push_back(page_table_);
    }
    // --vision: every cell's rotary position from the table (kernels/mrope.hpp), the identity until a request with
    // pictures writes it; set before any graph is recorded, which reads the pointer
    if (opt_.vision) {
        std::vector<int32_t> pos3((size_t) opt_.max_cells * 3);
        for (int64_t c = 0; c < opt_.max_cells; ++c)
            for (int i = 0; i < 3; ++i) pos3[(size_t) (c * 3 + i)] = (int32_t) c;
        if (!strata::gpu::alloc_device(&mrope_, pos3.size() * 4) ||
            !strata::gpu::copy(mrope_, pos3.data(), pos3.size() * 4)) {
            err = "plain model: the rotary positions' table";
            return false;
        }
        allocs_.push_back(mrope_);
        k::mrope_table_set(mrope_);
    }

    // the window's buffers
    const uint64_t T = (uint64_t) opt_.max_t, NH = (uint64_t) s.n_head, HD = (uint64_t) s.key_length;
    const uint64_t NKV = (uint64_t) qs.n_head_kv, HV = (uint64_t) s.ssm_dt_rank, ZV = (uint64_t) s.ssm_d_inner;
    const uint64_t K = (uint64_t) s.n_expert_used, FS = (uint64_t) ffn_width();
    hand_w_ = q4_ ? s.hc * s.n_embd : s.n_embd;   // XeMaya: Qwen 4 hands its streams on
    if (!mapped(T * N * 4, (void**) &h_emb_, (void**) &m_emb_) ||
        !mapped(T * k::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) ||
        !mapped(T * (NH + NKV + 1 + (uint64_t) q4_pos_extra_) * 4, (void**) &h_pos_, (void**) &m_pos_) ||   // (+ a position a token: MiniMax-M3)
        !mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) || !mapped(16, (void**) &h_prob_, (void**) &m_prob_) ||
        (!first() && !mapped(T * (uint64_t) hand_w_ * 4, (void**) &h_in_, (void**) &m_in_)) ||
        (!last() && !mapped(T * (uint64_t) hand_w_ * 4, (void**) &h_hand_, (void**) &m_hand_))) {
        err = "plain model: mapped staging allocation failed";
        return false;
    }
    attn_scratch_floats_ = (int64_t) k::qsa_decode_attn_scratch_floats(opt_.max_cells, qs);
    const uint64_t max_in = std::max<uint64_t>({N, ZV, NH * HD, FS, has_mtp_ ? 2 * N : 0,
                                                q4_ ? (uint64_t) (s.hc * s.n_embd) : 0});
    auto dev = [&](auto** p, uint64_t bytes) {
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, (size_t) std::max<uint64_t>(bytes, 256))) return false;
        allocs_.push_back(d);
        *p = (std::remove_reference_t<decltype(*p)>) d;
        return true;
    };
    if (mm_) {
        const uint64_t ID = (uint64_t) s.idx_key_length, TK = (uint64_t) s.idx_top_k;
        if (!dev(&mm_iqr_, T * NKV * ID * 4) || !dev(&mm_iq_, T * NKV * ID * 4) || !dev(&mm_ikr_, T * ID * 4) ||
            !dev(&mm_ik_, T * ID * 4) || !dev(&mm_scores_, T * NKV * (uint64_t) mm_blocks_ * 4) ||
            !dev(&mm_sel_, T * NKV * TK * 4) || !dev(&mm_cnt_, T * NKV * 4) ||
            !dev(&mm_scratch_, T * k::mm_msa_attn_scratch_floats(kMmSplits, qs) * 4)) {
            err = "plain model: no VRAM for the sparse attention's buffers";
            return false;
        }
    }
    if (!dev(&step_, T * k::kStepCount * 4) || !dev(&pos_, T * (NH + NKV + 1 + (uint64_t) q4_pos_extra_) * 4) || !dev(&x_, T * N * 4) ||
        !dev(&hn_, T * N * 4) || !dev(&mix_, T * N * 4) || !dev(&xq_, k::native_q8_1_bytes((int) max_in, (int) T)) ||
        !dev(&qkv_, T * (uint64_t) C * 4) || !dev(&craw_, (uint64_t) C * 4) || !dev(&hc_, T * (uint64_t) C * 4) ||
        !dev(&z_, T * ZV * 4) || !dev(&alpha_, T * HV * 4) || !dev(&beta_, T * HV * 4) || !dev(&gate_, T * HV * 4) ||
        !dev(&o_, T * ZV * 4) || !dev(&y_, T * ZV * 4) || !dev(&qfull_, T * std::max(NH * 2 * HD, 2 * N) * 4) ||
        !dev(&qcur_, T * NH * HD * 4) || !dev(&kraw_, T * NKV * HD * 4) || !dev(&kcur_, T * NKV * HD * 4) ||
        !dev(&vcur_, T * NKV * HD * 4) || !dev(&attn_, T * NH * HD * 4) || !dev(&attn32_, T * NH * HD * 4) ||
        !dev(&attn_scratch_, T * (uint64_t) attn_scratch_floats_ * 4) || !dev(&rlog_, T * E * 4) ||
        !dev(&ids_, T * K * 4) || !dev(&w_, T * K * 4) || !dev(&shared_, T * N * 4) || !dev(&sh_g_, (T + 4) * 4) ||
        !dev(&sh_gate_, T * FS * 4) || !dev(&sh_up_, T * FS * 4) || !dev(&moe_out_, T * N * 4) ||
        !dev(&logits_, T * (uint64_t) n_vocab_ * 4) || (has_mtp_ && !dev(&mtp_h_, T * (uint64_t) hand_w_ * 4))) {   // (hand_w_ is n_embd but for Qwen 4)
        err = "plain model: no VRAM for the window's buffers";
        return false;
    }
    if (q4_ && !load_q4(err)) return false;   // XeMaya: Qwen 4's output mixer, streams and PLE
    if (!strata::gpu::stream_sync(cs_)) { err = "plain model: the uploads failed"; return false; }
    setup_int2();   // before the expert tier takes what VRAM is left
    if (!(dense_ ? open_dense(err) : open_experts(err))) return false;
    exec_.assign((size_t) opt_.max_t + 1, nullptr);
    segs_.assign((size_t) opt_.max_t + 1, {});
    mexec_.assign((size_t) opt_.max_t + 1, nullptr);
    msegs_.assign((size_t) opt_.max_t + 1, {});
    return true;
}

bool PlainModel::prompt_int8() const {
    const char* v = std::getenv("STRATA_PLAIN_MMQ");
    if (v != nullptr && std::strtol(v, nullptr, 10) == 0) return false;
    if (!prefill::mmq::chosen()) return false;
    // the products' outputs in 128s (2 n_ff and n_embd), their K in blocks of 32; gate's rows right before up's
    const int64_t N = spec_.n_embd, FF = spec_.n_ff_exp;
    if (N % 128 != 0 || (2 * FF) % 128 != 0 || FF % 32 != 0) return false;
    for (const auto& f : k::cpu::expert_layout().fmt) {
        if (!k::iq_mmq_type_ok(f.gu_type) || !k::iq_mmq_type_ok(f.d_type)) return false;
        if (k::cpu::native_mixed_gu(f) ? !k::iq_mmq_type_ok(f.up_type)   // gate and up: a product each
                                       : f.up_off != (size_t) FF * k::iq_mmq_row_bytes(f.gu_type, N))
            return false;
    }
    return true;
}

void PlainModel::prompt_carve(int64_t T, PromptBufs& b, uint8_t* dev, uint8_t* host, uint64_t& dev_bytes,
                              uint64_t& host_bytes, PromptPieces* pieces) const {
    const ModelSpec& s = spec_;
    const auto& lay = k::cpu::expert_layout();
    const uint64_t N = (uint64_t) s.n_embd, NH = (uint64_t) s.n_head, HD = (uint64_t) s.key_length, NKV = (uint64_t) nkv_;
    const uint64_t HV = (uint64_t) s.ssm_dt_rank, ZV = (uint64_t) s.ssm_d_inner;
    const uint64_t C = (uint64_t) (2 * s.ssm_n_group * s.ssm_d_state) + ZV, E = (uint64_t) s.n_expert;
    // FS: the shared expert's width, or qwen35's dense FFN's (its products go through the same buffers)
    const uint64_t K = (uint64_t) s.n_expert_used, FS = (uint64_t) ffn_width();
    const uint64_t FF = (uint64_t) s.n_ff_exp;
    // the MTP layer's input rows ([embedding | trunk row], 2 N wide) go through qfull and x16
    const uint64_t U = (uint64_t) T, TK = U * K, QW = std::max<uint64_t>((has_gate_ ? 2u : 1u) * NH * HD, has_mtp_ ? 2 * N : 0);
    // GLM-5.3-Flash's widest inputs: the four streams (the mHC's mixes), the MLA's output, the dense FFN's down, KDA's
    const uint64_t gw = glm_ ? std::max<uint64_t>({4 * N, NH * (uint64_t) s.value_length_mla, (uint64_t) s.n_ff,
                                                   NH * (uint64_t) s.kda_head_dim})
                             : ds_ ? std::max<uint64_t>({4 * N, (uint64_t) (s.o_group_count * s.o_lora_rank),
                                                         (uint64_t) (s.engram_n_heads * s.engram_head_dim)})   // XeMaya
                             : q4_ ? (uint64_t) (q4_hc_ * s.n_embd) * (has_mtp_ ? 2 : 1)   // XeMaya: Qwen 4's
                             : 0;   // (the streams into a mixer; the MTP layer's eh_proj input, hc rows of 2 N a token)
    const uint64_t max_in = std::max<uint64_t>({N, ZV, NH * HD, FS, FF, has_mtp_ ? 2 * N : 0, gw,
                                                q4_ ? (uint64_t) (s.engram_n_heads * s.engram_head_dim) : 0});
    b.T = T;
    b.gu_elems = (int64_t) (2 * FF * N);
    b.d_elems = (int64_t) (N * FF);
    b.int8 = prompt_int8();
    // the largest dense weight, dequantized at once (Gemm::native slices past 2^25 values)
    b.gemm_elems = (int64_t) mtp_eh_.n_in * mtp_eh_.n_out;   // 0 without the MTP layer
    std::vector<const Block*> all;
    for (const Block& bl : blocks_) all.push_back(&bl);
    if (has_mtp_) all.push_back(&mtp_);
    for (const Block* bl : all)
        for (const W* w : {&bl->qkv, &bl->z, &bl->alpha, &bl->beta, &bl->ssm_out, &bl->q, &bl->k, &bl->v, &bl->o,
                           &bl->sh_gate, &bl->sh_up, &bl->sh_down})
            b.gemm_elems = std::max<int64_t>(b.gemm_elems, (int64_t) w->n_in * w->n_out);
    for (const Block* bl : all)   // XeMaya: Qwen 4's fused products, mixers, PLE and indexer
        for (const W* w : {&bl->qkvz, &bl->ba, &bl->hc_attn.down_inject, &bl->hc_attn.up, &bl->hc_ffn.down_inject,
                           &bl->hc_ffn.up, &bl->ple_key, &bl->ple_value, &bl->idx_q, &bl->idx_k})
            b.gemm_elems = std::max<int64_t>(b.gemm_elems, (int64_t) w->n_in * w->n_out);
    for (const GBlock& g : gblocks_)
        for (const W* w : {&g.hc_attn_fn, &g.hc_ffn_fn, &g.q, &g.k, &g.v, &g.f_a, &g.f_b, &g.beta, &g.g_a, &g.g_b, &g.q_a,
                           &g.q_b, &g.kv_a, &g.idx_q_b, &g.idx_k, &g.idx_gate, &g.o, &g.ffn_gate, &g.ffn_up, &g.ffn_down})
            b.gemm_elems = std::max<int64_t>(b.gemm_elems, (int64_t) w->n_in * w->n_out);
    for (const DBlock& d : dblocks_)   // XeMaya: DeepSeek-V4.1-Flash's
        for (const W* w : {&d.q_a, &d.q_b, &d.kv, &d.o_b, &d.eng_kv, &d.ffn_gate, &d.ffn_up, &d.ffn_down})
            b.gemm_elems = std::max<int64_t>(b.gemm_elems, (int64_t) w->n_in * w->n_out);
    b.gemm_elems = std::min<int64_t>(b.gemm_elems, (int64_t) 1 << 25);
    uint64_t at = 0, in = 0;   // in: the bytes taken in piece pi
    size_t pi = 0;
    const bool sizing = pieces != nullptr && pieces->at.empty();
    const uint64_t cap = sizing ? max_alloc_bytes() : 0;
    if (sizing) pieces->bytes.clear();
    auto take = [&](auto*& ptr, uint64_t bytes) {
        using P = std::remove_reference_t<decltype(ptr)>;
        const uint64_t n = (std::max<uint64_t>(bytes, 1) + 255) & ~255ull;
        if (pieces == nullptr) {
            ptr = dev ? (P) (dev + at) : nullptr;
        } else {   // the next piece where this one is full (sizing: at the cap; laying out: at the piece's bytes)
            const uint64_t room = sizing ? cap : pi < pieces->bytes.size() ? pieces->bytes[pi] : 0;
            if (in > 0 && in + n > room) {
                ++pi;
                in = 0;
            }
            if (sizing) {
                if (pieces->bytes.size() <= pi) pieces->bytes.push_back(0);
                pieces->bytes[pi] = in + n;
            }
            ptr = !sizing && pi < pieces->at.size() ? (P) (pieces->at[pi] + in) : nullptr;
            in += n;
        }
        at += n;
    };
    take(b.x, U * N * 4); take(b.hn, U * N * 4); take(b.mix, U * N * 4); take(b.x16, U * max_in * 2);
    take(b.qkv, U * C * 4); take(b.z, U * ZV * 4); take(b.ab, U * 2 * HV * 4); take(b.gate, U * HV * 4);
    take(b.beta, U * HV * 4); take(b.h, U * C * 4); take(b.y, U * ZV * 4); take(b.y16, U * ZV * 2);
    take(b.qfull, U * QW * 4); take(b.qcur, U * NH * HD * 4); take(b.kraw, U * NKV * HD * 4);
    take(b.kcur, U * NKV * HD * 4); take(b.vcur, U * NKV * HD * 4); take(b.attn, U * NH * HD * 4);
    take(b.attn32, U * NH * HD * 4);
    take(b.steps, U * k::kStepCount * 4); take(b.pos_q, U * NH * 4); take(b.pos_k, U * NKV * 4);
    if (mm_) {   // XeMaya: MiniMax-M3's sparse attention
        const uint64_t ID = (uint64_t) s.idx_key_length;
        take(b.mm_pos, U * 4); take(b.mm_iqr, U * NKV * ID * 4); take(b.mm_iq, U * NKV * ID * 4);
        take(b.mm_ikr, U * ID * 4); take(b.mm_ik, U * ID * 4); take(b.mm_scores, U * NKV * (uint64_t) mm_blocks_ * 4);
        take(b.mm_sel, U * NKV * (uint64_t) s.idx_top_k * 4); take(b.mm_cnt, U * NKV * 4);
    }
    take(b.rlog, U * E * 4); take(b.ids, TK * 4); take(b.w, TK * 4); take(b.shared, U * N * 4);
    take(b.sh_g, (U + 4) * 4); take(b.sh_gate, U * FS * 4); take(b.sh_up, U * FS * 4);
    // the FP16 path's: the routed rows and the SwiGLU in FP16, kGroup experts' FP16 weights, the down product's rows
    // in grouped order (the int8 one writes them in routing order, straight into parts)
    const uint64_t f16 = b.int8 ? 0 : 1;
    take(b.xs16, f16 * TK * N * 2); take(b.gu, TK * 2 * FF * 4); take(b.hh, TK * FF * 4); take(b.h16, f16 * TK * FF * 2);
    take(b.dm, f16 * TK * N * 4); take(b.parts, TK * N * 4); take(b.moe_out, U * N * 4);
    take(b.src, TK * 4); take(b.slot, TK * 4); take(b.bounds, (E + 1) * 4); take(b.entry, TK * 4);
    take(b.dq_gu, f16 * (uint64_t) PromptBufs::kGroup * (uint64_t) b.gu_elems * 2);
    take(b.dq_d, f16 * (uint64_t) PromptBufs::kGroup * (uint64_t) b.d_elems * 2);
    take(b.stage, 2 * (uint64_t) PromptBufs::kGroup * lay.max_blob);   // two halves: one copied while one is read
    // the int8 activations: values, then a scale and a sum per 32 (iq_mmq_act_bytes); twice as many where a product
    // reads them with every block repeated (Q2_K, iq_mmq_type_dup), and a second copy of the routed rows for a layer
    // whose gate and up differ in that
    bool dup = false, dup_mixed = false;
    for (const auto& f : lay.fmt) {
        const int up = f.up_type >= 0 ? f.up_type : f.gu_type;
        dup = dup || k::iq_mmq_type_dup(f.gu_type) || k::iq_mmq_type_dup(up) || k::iq_mmq_type_dup(f.d_type);
        dup_mixed = dup_mixed || k::iq_mmq_type_dup(f.gu_type) != k::iq_mmq_type_dup(up);
    }
    for (const Block* bl : all)
        for (const W* w : {&bl->qkv, &bl->z, &bl->ssm_out, &bl->q, &bl->k, &bl->v, &bl->o, &bl->qkvz, &bl->ba,
                           &bl->hc_attn.up, &bl->hc_ffn.up, &bl->sh_gate, &bl->sh_up, &bl->sh_down})
            dup = dup || k::iq_mmq_type_dup(w->type);
    for (const GBlock& g : gblocks_)
        for (const W* w : {&g.q, &g.k, &g.v, &g.o, &g.q_a, &g.q_b, &g.ffn_gate, &g.ffn_down})
            dup = dup || k::iq_mmq_type_dup(w->type);
    dup = dup || (has_mtp_ && k::iq_mmq_type_dup(mtp_eh_.type));
    const uint64_t rep = dup ? 2 : 1;
    const uint64_t xq_cols = rep * std::max<uint64_t>(TK * N, U * max_in);   // the routed rows', or a dense input's
    take(b.xq, xq_cols + 2 * (xq_cols / 32) * 4); take(b.hq, rep * (TK * FF + 2 * TK * (FF / 32) * 4));
    take(b.xq2, dup_mixed && b.int8 ? rep * (TK * N + 2 * TK * (N / 32) * 4) : 0);
    if (!(dup_mixed && b.int8) && (dev != nullptr || (pieces != nullptr && !sizing))) b.xq2 = nullptr;
    take(b.identity, std::max(TK, U) * 4);   // a dense product's T rows too (a dense model routes none)
    take(b.wtab, E * sizeof(void*)); take(b.rbounds, (2 * E + 2) * 4); take(b.dense_bounds, 2 * sizeof(int32_t));
    // the CPU's share of the missed experts (plain_prompt.cpp): at most a window's tokens an expert, so 8 E rows
    b.cpu_cap = std::min<int64_t>((int64_t) TK, (int64_t) k::cpu::MAXT * (int64_t) E);
    take(b.cpu, (uint64_t) b.cpu_cap * N * 4); take(b.cpu_row, (uint64_t) b.cpu_cap * 4);
    take(b.gemm_scratch, (uint64_t) b.gemm_elems * 2);
    if (glm_) {   // plain_prompt_glm5.cpp
        const uint64_t HC = 4, MIX = (2 + HC) * HC, S = (uint64_t) s.kda_head_dim, GC = NH * S;
        const uint64_t QLR = (uint64_t) s.q_lora_rank, KVR = (uint64_t) s.kv_lora_rank;
        const uint64_t QK = (uint64_t) s.key_length_mla, VD = (uint64_t) s.value_length_mla;
        const uint64_t IH = (uint64_t) s.idx_n_head, ID = (uint64_t) s.idx_key_length;
        const uint64_t FW = (uint64_t) std::max<int64_t>(s.n_ff, s.n_ff_shexp);
        const uint64_t blocks = (uint64_t) (opt_.max_cells / s.idx_kpool + 1);
        k::QsaShapes qs;
        qs.idx_block = s.idx_kpool;
        qs.idx_top_k = s.idx_top_k;
        const uint64_t cap = (uint64_t) k::qsa_selection_width(k::kTopkMaxCells, qs);
        take(b.g_hs, U * HC * N * 4); take(b.g_mixes, U * MIX * 4); take(b.g_post, U * HC * 4);
        take(b.g_comb, U * HC * HC * 4); take(b.g_y, U * N * 4); take(b.g_steps, U * k::kStepCount * 4);
        for (float** p : {&b.g_q, &b.g_k, &b.g_v, &b.g_qc, &b.g_kc, &b.g_vc, &b.g_f, &b.g_gate, &b.g_g2, &b.g_o, &b.g_oy})
            take(*p, U * GC * 4);
        take(b.g_fa, U * S * 4); take(b.g_ga, U * S * 4); take(b.g_beta, U * NH * 4);
        take(b.g_qa, U * QLR * 4); take(b.g_qr, U * QLR * 4); take(b.g_qb, U * NH * QK * 4); take(b.g_qbT, U * NH * QK * 4);
        for (float** p : {&b.g_absT, &b.g_abs, &b.g_lat, &b.g_latT}) take(*p, U * NH * KVR * 4);
        take(b.g_kv, U * KVR * 4); take(b.g_voT, U * NH * VD * 4); take(b.g_vo, U * NH * VD * 4);
        take(b.g_iq, U * IH * ID * 4); take(b.g_ik, U * ID * 4); take(b.g_ig, U * ID * 4); take(b.g_iw, U * IH * 4);
        take(b.g_scores, U * blocks * 4); take(b.g_ids, U * cap * 4);
        take(b.g_ffg, U * FW * 4); take(b.g_ffu, U * FW * 4);
    }
    if (ds_) {   // XeMaya: plain_prompt_ds41.cpp
        const uint64_t HC = 4, MIX = (2 + HC) * HC, D = HD, QLR = (uint64_t) s.q_lora_rank;
        const uint64_t IH = (uint64_t) s.idx_n_head, ID = (uint64_t) s.idx_key_length;
        const uint64_t GO = (uint64_t) (s.o_group_count * s.o_lora_rank);
        const uint64_t RW = (uint64_t) std::max<int64_t>(1, s.engram_n_heads * s.engram_head_dim);
        take(b.g_hs, U * HC * N * 4); take(b.g_mixes, U * MIX * 4); take(b.g_post, U * HC * 4);
        take(b.g_comb, U * HC * HC * 4); take(b.g_y, U * N * 4);
        for (float*& p : b.d_pre) take(p, U * HC * 4);
        take(b.g_qa, U * QLR * 4); take(b.g_qr, U * QLR * 4);
        for (float** p : {&b.d_kvr, &b.d_kv, &b.d_cv, &b.d_cg, &b.d_lat}) take(*p, U * D * 4);
        take(b.g_iq, U * IH * ID * 4); take(b.g_ik, U * ID * 4); take(b.g_ig, U * ID * 4); take(b.g_iw, U * IH * 4);
        take(b.d_scores, U * (uint64_t) d_score_stride_ * 4); take(b.d_bmax, U * (uint64_t) d_blk_stride_ * 4);
        take(b.d_ids, U * (uint64_t) std::max<int64_t>(1, s.idx_top_k) * 4); take(b.d_cnt, U * 4);
        take(b.d_cand, U * (uint64_t) std::max<int64_t>(1, s.cand_topk_blocks) * 4); take(b.d_ncand, U * 4);
        take(b.d_oaT, U * GO * 4); take(b.d_oa, U * GO * 4);
        take(b.d_engr, U * RW * 4); take(b.d_engkv, U * N * (HC + 1) * 4);
        take(b.d_meta, U * (uint64_t) kDsMeta * 4);
        take(b.g_ffg, U * FS * 4); take(b.g_ffu, U * FS * 4);
    }
    if (q4_) {   // XeMaya: plain_prompt_qwen4.cpp
        const uint64_t HC = (uint64_t) q4_hc_, D = HC * N, LR = (uint64_t) q4_lr_;
        const uint64_t QZ = std::max<uint64_t>(C + ZV, 2 * HV);
        const uint64_t PW = (uint64_t) std::max<int64_t>(1, s.engram_n_heads * s.engram_head_dim);
        const uint64_t IH = (uint64_t) std::max<int64_t>(1, s.idx_n_head), ID = (uint64_t) std::max<int64_t>(1, s.idx_key_length);
        const bool ple = !s.engram_layers.empty();
        take(b.q4_xs, U * D * 4); take(b.q4_xn, U * D * 4); take(b.q4_li, U * (LR + HC) * 4); take(b.q4_lo, U * LR * 4);
        take(b.q4_g, U * D * 4); take(b.q4_inja, U * HC * 4); take(b.q4_injf, U * HC * 4); take(b.q4_qz, U * QZ * 4);
        take(b.q4_ple_e, ple ? U * PW * 4 : 0); take(b.q4_val, ple ? U * N * 4 : 0); take(b.q4_gate, ple ? U * HC * 4 : 0);
        take(b.q4_gated, ple ? U * D * 4 : 0);
        take(b.q4_ik, q4_sel_ ? U * ID * 4 : 0); take(b.q4_iqr, q4_sel_ ? U * IH * ID * 4 : 0);
        take(b.q4_iq, q4_sel_ ? U * IH * ID * 4 : 0);
        take(b.q4_mtpin, has_mtp_ ? U * HC * 2 * N * 4 : 0); take(b.q4_pos, U * (IH + 2) * 4);
        const uint64_t SR = std::min<uint64_t>(U, (uint64_t) PromptBufs::kQ4SelRows);
        take(b.q4_scores, q4_sel_ ? SR * (uint64_t) q4_max_blocks_ * 4 : 0);
        take(b.q4_ids, q4_sel_ ? SR * (uint64_t) q4_cap_ * 4 : 0);
    }
    dev_bytes = at;
    at = 0;
    auto hold = [&](auto*& ptr, uint64_t bytes) {
        ptr = host ? (std::remove_reference_t<decltype(ptr)>) (host + at) : nullptr;
        at += (std::max<uint64_t>(bytes, 1) + 255) & ~255ull;
    };
    hold(b.emb, U * N * 4); hold(b.h_steps, U * k::kStepCount * 4); hold(b.h_pos, U * (NH + NKV + 1) * 4);
    hold(b.h_ids, TK * 4); hold(b.h_src, TK * 4); hold(b.h_slot, TK * 4); hold(b.h_bounds, (E + 1) * 4);
    hold(b.h_entry, TK * 4);
    hold(b.h_wtab, E * sizeof(void*)); hold(b.h_rbounds, (2 * E + 2) * 4);
    hold(b.h_hn, U * N * 4); hold(b.h_cpu, (uint64_t) b.cpu_cap * N * 4); hold(b.h_cpu_row, (uint64_t) b.cpu_cap * 4);
    hold(b.h_nact, U * k::cpu::kNativeActBytes); hold(b.h_dense_bounds, 2 * sizeof(int32_t));
    hold(b.h_stage, 2 * (uint64_t) PromptBufs::kGroup * lay.max_blob);
    if (q4_) {   // XeMaya: Qwen 4's
        hold(b.h_q4ple, U * (uint64_t) std::max<int64_t>(1, s.engram_n_heads * s.engram_head_dim) * 4);
        hold(b.h_q4pos, U * (uint64_t) (std::max<int64_t>(1, s.idx_n_head) + 2) * 4);
    }
    if (ds_) {   // XeMaya
        hold(b.h_meta, U * (uint64_t) kDsMeta * 4);
        hold(b.h_eng, (uint64_t) std::max<size_t>(1, d_eng_local_.size()) * U *
                          (uint64_t) std::max<int64_t>(1, s.engram_n_heads * s.engram_head_dim) * 4);
        hold(b.h_one, U * 4 * 4);
    }
    host_bytes = at;
}

bool PlainModel::alloc_prompt_dev(int64_t T, uint64_t room) {
    PromptPieces p;
    uint64_t db = 0, hb = 0;
    PromptBufs sized = pb_;
    prompt_carve(T, sized, nullptr, nullptr, db, hb, &p);
    if (db > room) return false;
    for (const uint64_t n : p.bytes) {
        void* d = nullptr;
        if (n > max_alloc_bytes() || !strata::gpu::alloc_device(&d, (size_t) n)) {
            for (uint8_t* q : p.at) strata::gpu::free(q);
            return false;
        }
        p.at.push_back(static_cast<uint8_t*>(d));
    }
    prompt_dev_ = std::move(p);
    prompt_dev_T_ = T;
    return true;
}

bool PlainModel::open_experts(std::string& err) {
    const ModelSpec& s = spec_;
    n_moe_ = s.n_moe_layers() + (model_mtp_ ? 1 : 0);
    const int64_t L = n_moe_, E = s.n_expert;
    // this stage's MoE layers: its blocks', then the MTP layer's (the tiers' last MoE layer)
    moe_local_.clear();
    for (int64_t l = lb_; l < le_; ++l)
        if (s.layer_routes(l)) moe_local_.push_back(s.moe_index(l));
    moe_trunk_ = (int64_t) moe_local_.size();
    if (has_mtp_) moe_local_.push_back(L - 1);
    const int64_t LS = (int64_t) moe_local_.size();
    level_zero_ = Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero;
    if (root_ == this) {
        std::vector<int64_t> blocks;
        for (int64_t l = 0; l < s.n_layer; ++l)
            if (s.layer_routes(l)) blocks.push_back(l);
        if (model_mtp_) blocks.push_back(s.n_layer);   // the MTP layer's experts: the tiers' last MoE layer
        if (!expert_layout_from_gguf(opt_.gguf, blocks, E, s.n_embd, s.n_ff_exp, err)) return false;
    }
    const auto& lay = k::cpu::expert_layout();
    for (int64_t l : moe_local_) {
        const auto& f = lay.fmt[(size_t) l];
        if (!k::native_expert_supported(f.gu_type, f.d_type, s.n_embd, s.n_ff_exp, f.up_type)) {
            // the types by name (#3: "MoE layer 0's types" sent the reader to gguf-py to find out which)
            const int up = f.up_type >= 0 ? f.up_type : f.gu_type;
            err = "plain model: the GPU has no expert kernel for MoE layer " + std::to_string(l) + "'s types (gate " +
                  ggml_type_name((uint32_t) f.gu_type) + ", up " + ggml_type_name((uint32_t) up) + ", down " +
                  ggml_type_name((uint32_t) f.d_type) + ", " + std::to_string(s.n_embd) + " x " +
                  std::to_string(s.n_ff_exp) + ")";
            return false;
        }
    }
    // the RAM tier: every expert loaded into pinned RAM when the host has the room (the GPU reads them over PCIe and
    // the pool from RAM), else the GGUF read in place through the page cache.  The room is the resident copy's (#11,
    // resident_pin_fits): the pinned experts and 8 GiB beside them
    // On Level Zero the device's own allocations also need RAM beside the pinned experts: on the B70 (xe, 32 GiB) with
    // 100 GiB of host memory registered and 14 GiB left, 2 GiB device allocations were refused or the device was lost;
    // with 85 GiB and 29 GiB left, 24 GiB of them ran (2026-10-19).  So the room there counts the VRAM as well (every
    // Level Zero GPU's, with a layer split).  The root opens the tier; the later stages read from it.
    if (root_ == this) {
        in_ram_ = !opt_.mmap_experts;
        if (in_ram_) {
            detail::HostMemory hm;
            const uint64_t need = lay.total + lay.max_blob;
            uint64_t beside = 8ull << 30;
            const int n_dev = opt_.split_at.empty() ? 1 : (int) opt_.split_at.size() + 1;
            for (int d = 0; d < n_dev; ++d) {
                const OnDevice on(opt_.split_at.empty() ? -1 : split_devs_[(size_t) d]);
                size_t f = 0, t = 0;
                if (Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero &&
                    strata::gpu::mem_info(&f, &t))
                    beside += (uint64_t) t;
            }
            std::string why;
            const uint64_t cma = strata::platform::cma_free_bytes();   // not for pinned pages (upstream #3698)
            if (detail::host_available_memory(hm) &&
                !detail::resident_pin_fits(need, 0, beside, std::min(hm.available - std::min(hm.available, cma),
                                                                     hm.cgroup_limit), why)) {
                std::fprintf(stderr, "strata plain: the experts need %.1f GiB of RAM and %.1f GiB beside them, %.1f GiB "
                                     "is available: read in place\n",
                             (double) need / 1073741824.0, (double) beside / 1073741824.0,
                             (double) std::min(hm.available, hm.cgroup_limit) / 1073741824.0);
                in_ram_ = false;
            }
        }
        if (in_ram_) {
            auto arena = std::make_unique<ArenaExpertSource>();
            arena->set_gguf(opt_.gguf);
            strata::gpu::pin_reserve_take();   // the pinned buffers after the arena keep their room (gpu.hpp)
            const bool arena_ok = arena->open(std::string(), L, E, /*threads=*/6, err);
            strata::gpu::pin_reserve_release_soft();
            if (!arena_ok) return false;
            if (!arena->ram_warning().empty())
                std::fprintf(stderr, "strata plain: WARNING: %s\n", arena->ram_warning().c_str());
            std::fprintf(stderr, "strata plain: experts in RAM, %.2f GiB at %.2f GiB/s\n",
                         (double) lay.total / 1073741824.0, arena->load_gib_per_second());
            src_own_ = std::move(arena);
        } else {
            auto file = std::make_unique<FileExpertSource>();
            file->set_gguf(opt_.gguf);
            if (const char* v = std::getenv("STRATA_FETCH_THREADS"))   // the prompt's read-ahead threads, as generate.cpp
                if (const long n = std::strtol(v, nullptr, 10); n > 0) file->set_fetch_threads((int) std::min<long>(n, 256));
            if (!file->open(std::string(), L, E, err)) return false;
            src_own_ = std::move(file);
        }
        src_ = src_own_.get();
        pool_own_ = std::make_unique<k::cpu::ExpertPool>(opt_.pool_workers);
        pool_ = pool_own_.get();
    } else {
        in_ram_ = root_->in_ram_;
        src_ = root_->src_;
        pool_ = root_->pool_;
    }

    // the VRAM tier: what the device has left, less the window's arena and a reserve, in slots of each layer's blob,
    // the same number for every layer of this stage
    uint64_t free_b = 0;
    {
        size_t f = 0, t = 0;
        if (!strata::gpu::mem_info(&f, &t)) { err = "plain model: the device's memory is unknown"; return false; }
        free_b = f;
        total_b_ = t;
        apply_vram_limit(free_b, total_b_);
        if (opt_.vram_free_mib >= 0) free_b = std::min<uint64_t>(free_b, (uint64_t) opt_.vram_free_mib << 20);
    }
    // the prompt path's host buffers, for its longest chunk; the device ones are borrowed from the tier a prompt at a
    // time (prompt_borrow), so the tier is sized from all the free memory
    // pinned memory can be short (WSL 2 caps it): the chunk is halved until its buffers fit, and with none the prompt
    // is read through the decode windows (--prompt-chunk 0), said
    if (opt_.prompt_chunk > 0) {
        const int64_t asked = opt_.prompt_chunk;
        uint64_t db = 0, hb = 0;
        for (; opt_.prompt_chunk >= 16; opt_.prompt_chunk /= 2) {
            prompt_carve(opt_.prompt_chunk, pb_, nullptr, nullptr, db, hb);
            if (strata::gpu::alloc_host(&prompt_host_, hb)) break;
            prompt_host_ = nullptr;
        }
        // a layer split's: the rows between the stages, for the longest chunk (the stages' chunks may be shorter)
        if (prompt_host_ != nullptr && !(first() && last()) &&
            !strata::gpu::alloc_host(&hand_host_, (size_t) (asked * hand_w_) * 4)) {
            strata::gpu::free(prompt_host_);
            prompt_host_ = nullptr;
        }
        hand_cap_ = asked;
        if (prompt_host_ == nullptr) {
            std::fprintf(stderr, "strata plain: no pinned memory for the prompt path's chunks (%lld tokens asked): "
                                 "prompts are read through the decode windows\n", (long long) asked);
            opt_.prompt_chunk = 0;
        } else {
            if (opt_.prompt_chunk != asked)
                std::fprintf(stderr, "strata plain: the prompt path's chunks are %lld tokens (the pinned memory for %lld "
                                     "was not there)\n", (long long) opt_.prompt_chunk, (long long) asked);
            prompt_carve(opt_.prompt_chunk, pb_, nullptr, (uint8_t*) prompt_host_, db, hb);
        }
    }
    const uint64_t window_b = (uint64_t) opt_.max_t * (uint64_t) s.n_expert_used * (uint64_t) s.n_embd * 4 * 3 +
                              16 * lay.max_blob + (64ull << 20);
    // what is allocated after the tier (the products' libraries, the graphs) and the driver's margin: a 32nd of the
    // memory, 192 to 768 MiB.  Under STRATA_VRAM_LIMIT_MIB=4096 on the RX 9060 XT the peak stayed below 4 GiB with
    // 128 MiB (llm-jp Q4_K_M, Ornith Q4_K_M and GSQ-RCO 3bit, 2026-10-12), where the 768 MiB of before left 700 MiB
    // of the card unused; 768 stays above 24 GiB.
    const uint64_t reserve = opt_.reserve_mib >= 0 ? (uint64_t) opt_.reserve_mib << 20
                                                   : std::clamp<uint64_t>(total_b_ / 32, 192ull << 20, 768ull << 20);
    const uint64_t room = free_b > window_b + reserve ? free_b - window_b - reserve : 0;
    uint64_t per_layer_b = 0;
    for (int64_t l : moe_local_) per_layer_b += lay.bytes[(size_t) l];
    int64_t q = per_layer_b > 0 ? (int64_t) (room / per_layer_b) : 0;
    q = std::min<int64_t>(q, E);
    if (opt_.expert_slots >= 0) q = std::min<int64_t>(q, opt_.expert_slots / std::max<int64_t>(L, 1));
    if (q < 1 && LS > 0) {
        err = "plain model: no VRAM is left for the expert tier (" + std::to_string(free_b >> 20) + " MiB free)";
        return false;
    }
    // the xe driver gives VRAM only with as much RAM free beside it, and the file cache does not count as free there
    // (78 GiB of pinned experts, a model file in the cache: the tier's 24 GiB refused with 17 GiB free, B70,
    // 2026-10-19): the OS is made to give the cache back first
    if (level_zero_) strata::platform::make_free_ram(per_layer_b * (uint64_t) q + (2ull << 30));
    // the slots each layer gets: with a profile, as Qwen3.8-Flash-Next's tier fills from one (generate.cpp), the
    // profile's pairs in its order over all the layers while the tier's bytes last; without one, the layers alike
    // (a profile of the trunk's layers serves a load with the MTP layer as well, and one with the MTP layer a load
    // without it: its pairs dropped)
    std::vector<int64_t> quota((size_t) L, 0);
    if (!opt_.profile.empty()) {
        int64_t ranked_slots = 0;
        std::string err2;
        if (!read_expert_profile(opt_.profile, L, E, prior_, ranked_slots, err)) {
            const int64_t other = model_mtp_ ? L - 1 : L + 1;
            if (!read_expert_profile(opt_.profile, other, E, prior_, ranked_slots, err2)) return false;
            prior_.erase(std::remove_if(prior_.begin(), prior_.end(), [&](const auto& p) { return p.first >= L; }),
                         prior_.end());
            err.clear();
        }
        std::vector<char> local((size_t) L, 0);
        for (int64_t l : moe_local_) local[(size_t) l] = 1;
        // Ornith-1.5 (qwen35moe) the layers alike: the order over all the layers lost hits there (RTX 4070, Q6_K,
        // 256 tokens: 72.8-73.1% -> 70.8%, 91.1 / 90.8 -> 87.5 / 87.6 tok/s, 2026-10-26)
        const bool alike = s.arch == ModelArch::Qwen35Moe;
        quota = plan_profile_fill(prior_, L, E, per_layer_b * (uint64_t) q, [&](int64_t l) { return lay.bytes[(size_t) l]; },
                                  [&](int64_t l) { return local[(size_t) l] != 0; }, alike)
                    .quota;
    } else {
        for (int64_t l : moe_local_) quota[(size_t) l] = q;
    }
    std::vector<int64_t> slot_bytes;
    free_.assign((size_t) L, {});
    slot_layer_.clear();
    const int64_t most = *std::max_element(quota.begin(), quota.end());
    for (int64_t i = 0; i < most; ++i)   // the layers in turn while each has slots (prompt_borrow takes the last)
        for (int64_t l : moe_local_)
            if (i < quota[(size_t) l]) {
                free_[(size_t) l].push_back((int32_t) slot_bytes.size());
                slot_layer_.push_back(l);
                slot_bytes.push_back((int64_t) lay.bytes[(size_t) l]);
            }
    for (auto& f : free_) std::reverse(f.begin(), f.end());   // taken from the back: the lowest slot first
    // XeMaya experiment (guess-slots): STRATA_GUESS_SLOTS=N keeps each MoE layer's lowest N slots out of the tier
    // (the lowest, so prompt_borrow's last slots stay as they are)
    if (const char* guess_setting = std::getenv("STRATA_GUESS_SLOTS");
        guess_setting != nullptr && std::atoi(guess_setting) > 0 && !direct_ && !opt_.vram_elastic) {
        guess_.per_layer = std::atoi(guess_setting);
        guess_.slots.assign((size_t) L, {});
        guess_.copies.assign((size_t) L, {});
        for (int64_t l : moe_local_) {
            auto& f = free_[(size_t) l];
            for (int index = 0; index < guess_.per_layer && !f.empty(); ++index) {
                guess_.slots[(size_t) l].push_back(f.back());
                GuessSlots::Copy copy;
                copy.slot = f.back();
                if (!strata::gpu::event_create(&copy.landed)) {
                    err = "plain model: a guess slot's event";
                    return false;
                }
                guess_.copies[(size_t) l].push_back(copy);
                f.pop_back();
            }
        }
        std::fprintf(stderr, "strata plain: STRATA_GUESS_SLOTS: %d slots of each MoE layer kept for guesses\n",
                     guess_.per_layer);
    }
    cache_.set_max_piece(max_alloc_bytes());   // in pieces where the tier passes the device's largest allocation
    if (opt_.vram_elastic) {   // #533: in segments, as generate.cpp's cache; one GPU only (a split has a tier per GPU)
        const char* why = !(first() && last()) ? "a layer split has a tier per GPU"
                        : opt_.vram_segment_mib < 64 ? "--vram-segment-mib is below 64"
                        : !strata::gpu::vmem_supported() ? "this GPU's runtime has no virtual memory" : nullptr;
        if (why != nullptr) {
            std::fprintf(stderr, "strata plain: --vram-elastic is off: %s\n", why);
            opt_.vram_elastic = false;
        } else {
            cache_.set_segment_bytes(opt_.vram_segment_mib << 20);
        }
    }
    if (!slot_bytes.empty() && !cache_.open_sized(slot_bytes, L, E, err)) return false;
    n_slots_ = (int64_t) slot_bytes.size();
    if (!opt_.prompt_chunk_given && opt_.prompt_chunk > 0 && prompt_host_ != nullptr && first() && last())
        auto_prompt_chunk(q == E ? room - per_layer_b * (uint64_t) q : 0);
    // every expert has its slot and VRAM is left beside the tier: the prompt's buffers there, for the longest chunk
    // they fit (prompt_borrow then lends no slot, so the prompt reads no expert from RAM)
    if (q == E && opt_.prompt_chunk > 0 && prompt_host_ != nullptr) {
        const uint64_t left = room - per_layer_b * (uint64_t) q;
        for (int64_t T = opt_.prompt_chunk; T >= 16; T /= 2)
            if (alloc_prompt_dev(T, left)) {
                for (uint8_t* p : prompt_dev_.at) allocs_.push_back(p);
                break;
            }
    }
    res_.assign((size_t) (L * E), -1);
    heat_.assign((size_t) (L * E), 0.0);
    if (!strata::gpu::alloc_host(&fill_tmp_, (size_t) lay.max_blob)) {
        err = "plain model: pinned staging for the slot fills";
        return false;
    }

    MoeWindowShape ws;
    ws.n_embd = s.n_embd;
    ws.n_expert = E;
    ws.k = s.n_expert_used;
    ws.max_t = opt_.max_t;
    MoeWindowTier tier;
    tier.cache_base = n_slots_ > 0 ? cache_.device_slot(0) : nullptr;
    tier.blob = (int64_t) lay.max_blob;
    if (!win_.init(ws, tier, err)) return false;
    win_.sink()->pcie_mode = 2;   // the PCIe share staged by the copy kernel inside the window (the split's timing)

    disp_.pool = pool_;
    disp_.src = src_;
    disp_.n_expert = E;
    disp_.cache = &cache_;
    disp_.cache_base = tier.cache_base;
    disp_.cache_blob = (int64_t) lay.max_blob;
    disp_.cache_slot_off = n_slots_ > 0 ? cache_.slot_offsets() : nullptr;
    disp_.host_res = res_.data();
    disp_.plan = win_.sink();
    disp_.pcie_num = 0;
    if (opt_.adapt_every > 0 && opt_.adapt_swaps > 0) {
        disp_.usage.assign((size_t) (L * E), 0.0f);
        // the counts from the rows a window keeps (after_rows), as Qwen3.8-Flash-Next's: the trunk's routing kept
        // here; the MTP layer's, run once a draft, counted as it runs
        disp_.usage_by_window = true;
        disp_.route_rec_layers = s.n_moe_layers();
        disp_.route_rec_t = opt_.max_t;
        disp_.route_rec.assign((size_t) (s.n_moe_layers() * opt_.max_t * s.n_expert_used), -1);
        prompt_routed_.assign((size_t) (L * E), 0);
    }
    trunk_layers_.assign(moe_local_.begin(), moe_local_.begin() + moe_trunk_);
    // (also after the RAM copy of what no VRAM tier holds is pinned, and on a later stage once the root's RAM is
    // registered on its GPU: finish_experts)
    if (in_ram_ && root_ == this) pinned_split();
    // the adaptive tier's copy stream: its rounds bring experts in beside the windows (adapt)
    swap_cs_ = strata::gpu::stream_create();
    if (guess_.per_layer > 0 && (guess_.stream = strata::gpu::stream_create()) == nullptr) {
        err = "plain model: the guess slots' copy stream";
        return false;
    }
    if (swap_cs_ == nullptr || !strata::gpu::event_create(&swap_ev_)) {
        err = "plain model: the adaptive tier's copy stream";
        return false;
    }
    // the tier from a profile, after the split's timing (which needs experts in RAM outside the VRAM): its ranking,
    // each of this stage's layers up to its slots
    // experts into their slots, read on several threads, each through pinned memory of its own: one at a time,
    // GLM-5.3-Flash's 2,646 (22.9 GB) took 19.5 s from the drive, 1.2 GB/s (B70, 990 Pro, 2026-10-19)
    struct Fill { int64_t l; int32_t e, slot; };
    auto fill_many = [&](const std::vector<Fill>& todo) {
        std::atomic<size_t> next{0};
        std::atomic<bool> bad{false};
        auto work = [&]() {
            const OnDevice on(dev_);   // a thread's GPU is the first until it says otherwise
            uint8_t* buf = nullptr;
            if (!strata::gpu::alloc_host(&buf, (size_t) lay.max_blob)) { bad = true; return; }
            for (size_t i; !bad && (i = next.fetch_add(1)) < todo.size();) {
                const Fill& f = todo[i];
                if (!src_->copy_blob(f.l, f.e, buf) ||
                    !strata::gpu::copy(cache_.device_slot(f.slot), buf, (size_t) lay.blob_bytes(f.l)))
                    bad = true;
            }
            strata::gpu::free(buf);
        };
        {
            const int threads = (int) std::clamp<size_t>(todo.size() / 64, 1, 8);
            std::vector<std::thread> pool;
            for (int i = 1; i < threads; ++i) pool.emplace_back(work);
            work();
            for (auto& t : pool) t.join();
        }
        if (bad) {
            err = "plain model: an expert could not be read for the VRAM tier";
            return false;
        }
        for (const Fill& f : todo) res_[(size_t) (f.l * E + f.e)] = f.slot;
        return true;
    };
    if (!opt_.profile.empty()) {   // prior_ read above, where it sized the layers' slots: each layer up to its slots
        std::vector<Fill> todo;
        for (const auto& [l, e] : prior_)
            if (!free_[(size_t) l].empty()) {
                todo.push_back({l, e, free_[(size_t) l].back()});
                free_[(size_t) l].pop_back();
            }
        if (!fill_many(todo)) return false;
        std::fprintf(stderr, "strata plain: the VRAM tier filled from %s: %lld experts\n", opt_.profile.c_str(),
                     (long long) todo.size());
    }
    // XeMaya: a stage whose tier has a slot for every expert of its layers, and whose prompt buffers stand beside the
    // tier (no slot is lent to a prompt), holds every expert from the load on, wherever the experts are read from.
    // Its decode windows then plan the experts on the GPU from the router's ids and a table of the slots
    // (MoeWindow::direct): the host is not asked once a layer, and the window is one graph.  XEMAYA_DIRECT_EXPERTS=0:
    // through the host as before
    direct_ = false;
    {
        const char* v = std::getenv("XEMAYA_DIRECT_EXPERTS");
        bool whole = (v == nullptr || std::strtol(v, nullptr, 10) != 0) && LS > 0 && lay.native && !opt_.vram_elastic &&
                     (opt_.prompt_chunk == 0 || !prompt_dev_.at.empty());
        for (int64_t l : moe_local_) whole = whole && quota[(size_t) l] == E;
        if (whole) {
            std::vector<Fill> todo;
            for (int64_t l : moe_local_)
                for (int32_t e = 0; e < (int32_t) E; ++e)
                    if (res_[(size_t) (l * E + e)] < 0 && !free_[(size_t) l].empty()) {
                        todo.push_back({l, e, free_[(size_t) l].back()});
                        free_[(size_t) l].pop_back();
                    }
            const auto t0 = std::chrono::steady_clock::now();
            if (!fill_many(todo)) return false;
            std::vector<unsigned long long> tab((size_t) (LS * E), 0);
            for (int64_t i = 0; i < LS && whole; ++i)
                for (int64_t e = 0; e < E && whole; ++e) {
                    const int32_t r = res_[(size_t) (moe_local_[(size_t) i] * E + e)];
                    whole = r >= 0;
                    if (whole) tab[(size_t) (i * E + e)] = (unsigned long long) (uintptr_t) cache_.device_slot(r);
                }
            void *d = nullptr, *hd = nullptr, *md = nullptr;
            const size_t ids_b = (size_t) (LS * opt_.max_t * s.n_expert_used) * 4 + 64;
            if (whole && strata::gpu::alloc_host(&hd, ids_b) && strata::gpu::device_pointer(&md, hd) &&
                strata::gpu::alloc_device(&d, tab.size() * 8) && strata::gpu::copy(d, tab.data(), tab.size() * 8)) {
                std::memset(hd, 0, ids_b);
                h_dids_ = (int32_t*) hd;
                m_dids_ = (int32_t*) md;
                allocs_.push_back(d);
                d_slot_tab_ = (const unsigned long long*) d;
                direct_ = true;
                std::fprintf(stderr, "strata plain: every expert of blocks %lld..%lld is in VRAM (%lld read in %.1f s): "
                                     "the decode windows plan them on the GPU\n", (long long) lb_, (long long) le_ - 1,
                             (long long) todo.size(),
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            } else {
                if (d != nullptr) strata::gpu::free(d);
                if (hd != nullptr) strata::gpu::free(hd);
            }
        }
    }
    // without a profile each layer's tier takes its first experts (the adaptive tier moves them), so that the RAM copy
    // below leaves out what VRAM holds
    if (!in_ram_ && !opt_.mmap_experts && opt_.profile.empty())
        for (int64_t l : moe_local_)
            for (int32_t e = 0; e < (int32_t) E && !free_[(size_t) l].empty(); ++e)
                if (res_[(size_t) (l * E + e)] < 0 && !fill_slot(l, e, err)) return false;
    // the slots the prompt path lends for its longest chunk (prompt_borrow): their experts are kept in RAM too
    lend_from_ = -1;
    if (opt_.prompt_chunk > 0 && prompt_dev_.at.empty() && n_slots_ > 1) {
        uint64_t db = 0, hb = 0;
        prompt_carve(opt_.prompt_chunk, pb_, nullptr, nullptr, db, hb);
        const uint64_t* off = cache_.slot_offsets();
        const int64_t lowest = lend_lowest(n_slots_);
        lend_from_ = n_slots_;
        while (off != nullptr && lend_from_ > lowest && off[n_slots_] - off[lend_from_] < db) --lend_from_;
    }
    if (!prompt_dev_.at.empty())
        std::fprintf(stderr, "strata plain: the prompt's buffers beside the tier, chunks of up to %lld tokens\n",
                     (long long) prompt_dev_T_);
    free_b_ = free_b;
    return true;
}

// qwen35's part of the load in place of open_experts: every weight is in VRAM already (load_qwen uploaded them), and
// the prompt path's buffers of their own (prompt_dev_) take the longest chunk up to --prompt-chunk that fits beside
// them.  No longer chunk is chosen by itself, as the MoE models' auto_prompt_chunk does: a chunk streams no experts
// here, so a longer one saves only launches, and the VRAM stays for the picture reader and the image engine.
bool PlainModel::open_dense(std::string& err) {
    n_moe_ = 0;
    moe_local_.clear();
    moe_trunk_ = 0;
    level_zero_ = Runtime::get().device().get_backend() == sycl::backend::ext_oneapi_level_zero;
    uint64_t free_b = 0;
    {
        size_t f = 0, t = 0;
        if (!strata::gpu::mem_info(&f, &t)) { err = "plain model: the device's memory is unknown"; return false; }
        free_b = f;
        total_b_ = t;
        apply_vram_limit(free_b, total_b_);
        if (opt_.vram_free_mib >= 0) free_b = std::min<uint64_t>(free_b, (uint64_t) opt_.vram_free_mib << 20);
    }
    // what is allocated after (the products' libraries, the graphs) and the driver's margin, as open_experts leaves
    const uint64_t reserve = opt_.reserve_mib >= 0 ? (uint64_t) opt_.reserve_mib << 20
                                                   : std::clamp<uint64_t>(total_b_ / 32, 192ull << 20, 768ull << 20);
    const uint64_t room = free_b > reserve ? free_b - reserve : 0;
    if (opt_.prompt_chunk > 0) {
        const int64_t asked = opt_.prompt_chunk;
        for (int64_t T = asked; T >= 16; T /= 2) {
            if (!alloc_prompt_dev(T, room)) continue;
            uint64_t db = 0, hb = 0;
            prompt_carve(T, pb_, nullptr, nullptr, db, hb);
            if (strata::gpu::alloc_host(&prompt_host_, hb)) {
                for (uint8_t* p : prompt_dev_.at) allocs_.push_back(p);
                opt_.prompt_chunk = T;
                prompt_carve(T, pb_, nullptr, (uint8_t*) prompt_host_, db, hb);
                break;
            }
            for (uint8_t* p : prompt_dev_.at) strata::gpu::free(p);
            prompt_dev_ = PromptPieces();
            prompt_host_ = nullptr;
        }
        // a layer split's: the rows between the stages
        if (!prompt_dev_.at.empty() && !(first() && last()) &&
            !strata::gpu::alloc_host(&hand_host_, (size_t) (asked * hand_w_) * 4)) {
            strata::gpu::free(prompt_host_);
            prompt_host_ = nullptr;
        }
        if (prompt_host_ == nullptr) {
            std::fprintf(stderr, "strata plain: no memory for the prompt path's chunks (%lld tokens asked): prompts are "
                                 "read through the decode windows\n", (long long) asked);
            opt_.prompt_chunk = 0;
        } else if (opt_.prompt_chunk != asked) {
            std::fprintf(stderr, "strata plain: the prompt path's chunks are %lld tokens (the memory for %lld was not "
                                 "there)\n", (long long) opt_.prompt_chunk, (long long) asked);
        }
    }
    free_b_ = free_b;
    return true;
}

// The prompt path's lending, as Qwen3.8-Flash-Next's --prefill auto (generate.cpp's plan_lend): a chunk's buffers
// borrow at most prefill::lend_pct of the tier's slots and leave 128 (half of a smaller tier), and only from its last
// piece.  85%: Qwen3.6 UD-Q4_K_XL's 32K prompt on the B70 (2026-10-26) read at 711 tok/s with the half the tier lent
// until then (2048-token chunks in 8 GB), 802 at 70-90% (4096); in 16 GB 855 in 4096-token chunks, 897 in 8192 and
// 917 in 16384 (85%: half the tier held 8192).
constexpr int64_t kPlainLendPct = 85;

int64_t PlainModel::lend_lowest(int64_t n) const {
    const int64_t pct = std::clamp<int64_t>(strata::prefill::lend_pct(kPlainLendPct), 1, 99);
    return std::max({n - n * pct / 100, std::min<int64_t>(128, n / 2), cache_.last_piece_first()});
}

// --prompt-chunk not given: the largest of prefill.hpp's kAutoChunks (as Qwen3.8's --prefill auto) whose buffers the
// tier lends (lend_lowest), or that fit in the `beside` bytes left beside a tier that holds every expert; the pinned
// host buffers made again for it.  One GPU: a layer split's stages share the rows' buffers of the chunk asked.
void PlainModel::auto_prompt_chunk(uint64_t beside) {
    const uint64_t* off = cache_.slot_offsets();
    const int64_t n = n_slots_;
    const int64_t lowest = lend_lowest(n);
    const int64_t c = strata::prefill::auto_chunk(opt_.max_cells, [&](int64_t t) {
        uint64_t db = 0, hb = 0;
        prompt_carve(t, pb_, nullptr, nullptr, db, hb);
        if (beside > 0) return db <= beside && db <= max_alloc_bytes();
        return off != nullptr && n >= 2 && off[n] - off[lowest] >= db;
    });
    // only upward: a chunk below the one asked kept the old way (prompt_borrow halves it until it fits) read faster.
    // The RX 9060 XT, llm-jp-4.1 16K at 8 GiB of VRAM and 20 GiB of RAM (2026-10-26): the chunk chosen here 2048, 310
    // tok/s; 4096 asked (borrowed at prompt time) 352, at either lending share
    if (c <= opt_.prompt_chunk) return;
    uint64_t db = 0, hb = 0;
    prompt_carve(c, pb_, nullptr, nullptr, db, hb);
    void* h = nullptr;
    if (!strata::gpu::alloc_host(&h, hb)) {
        std::fprintf(stderr, "strata plain: prompt chunks of %lld tokens would fit the tier, but not their %llu MiB of "
                             "pinned memory: %lld\n", (long long) c, (unsigned long long) (hb >> 20),
                     (long long) opt_.prompt_chunk);
        return;
    }
    strata::gpu::free(prompt_host_);
    prompt_host_ = h;
    opt_.prompt_chunk = c;
    prompt_carve(c, pb_, nullptr, (uint8_t*) prompt_host_, db, hb);
    std::fprintf(stderr, "strata plain: prompt chunks of %lld tokens (the largest the tier lends, --prompt-chunk sets "
                         "it)\n", (long long) c);
}

// The PCIe split of the missed experts between the CPU and PCIe (after Project Maya's CPU lane): the times measured
// now, while no expert is in VRAM; only from pinned RAM.
void PlainModel::pinned_split() {
    // WSL 2: an RTX 2050 there failed at this point with CUDA error 700 (an illegal address) while the experts' RAM
    // was read by the GPU's kernels; --no-pcie-split started and answered.  The cause is not known, so under WSL 2 the
    // split is off unless STRATA_WSL_PCIE_SPLIT=1 asks for it.
    static const bool wsl_split = [] {
        const char* v = std::getenv("STRATA_WSL_PCIE_SPLIT");
        return v != nullptr && std::strtol(v, nullptr, 10) != 0;
    }();
    if (moe_local_.empty()) return;
    const char* keep = !opt_.pcie_split ? "--no-pcie-split"
                       : strata::platform::under_wsl() && !wsl_split
                           ? "under WSL 2: the GPU reading the experts' RAM failed there; STRATA_WSL_PCIE_SPLIT=1 tries it"
                           : nullptr;
    if (!setup_pcie_split(disp_, n_moe_, split_, false, keep, 0.0, "strata plain")) return;   // overlap: after the hits
    // the decode's PCIe share (its size from the times: pcie_split_m): chosen by the first windows (pcie_probe), which
    // Qwen3.8-Flash-Next's engine does not do; STRATA_PLAIN_DECODE_PCIE=1 / 0: on / off
    if (const char* v = std::getenv("STRATA_PLAIN_DECODE_PCIE")) {
        disp_.pcie_num = std::strtol(v, nullptr, 10) != 0 ? 256 : 0;
    } else {
        disp_.pcie_num = 256;
        pcie_probe_ = 0;
    }
    // The arena moves where the GPU can read it (Level Zero's registration is for copies) here, when the split's
    // table reads any expert over PCIe - not after the first prompt by its routing, as generate.cpp's
    // (pcie_move_if_pays): there the move's seconds went into the first answer's wait, the B70's prompt of llm-jp-4.1
    // 0.5-0.8 -> 8.5 s and of Qwen3.6 0.6 -> 5.8 s (both moved: 7.5 and 5.2 s), the load as much shorter (2026-10-26).
    bool any = false;
    for (int f = 1; f <= 16 && !any; ++f) any = pcie_split_m(split_, false, f, f) > 0;
    // XeMaya experiment (guess-slots): the guess slots copy from the arena as the GPU addresses it, so it moves
    // there whether or not the PCIe share takes any expert (the start's times decide that, and they vary run to run)
    // (STRATA_KERNEL_READABLE=1: the same move without the guess slots, to tell the two effects apart)
    static const bool readable_asked = std::getenv("STRATA_KERNEL_READABLE") != nullptr;
    if ((guess_.per_layer > 0 || readable_asked) && !src_->pcie_layer(split_.layer)) {
        std::string guess_why;
        if (!src_->make_kernel_readable(guess_why))
            std::fprintf(stderr, "strata plain: the guess slots cannot read the experts' RAM (%s)\n", guess_why.c_str());
    }
    std::string why;
    if (any && !src_->pcie_layer(split_.layer) && !src_->make_kernel_readable(why)) {
        std::fprintf(stderr, "strata plain: the experts stay registered for copies (%s): the CPU takes every "
                             "missed expert\n", why.c_str());
        disp_.pcie_split = nullptr;
        disp_.pcie_num = 0;
        pcie_probe_ = -1;
    }
}

// After every stage's tier: the experts that do not all fit in RAM, the ones no VRAM tier holds pinned there, as far
// as the RAM allows, the rest read in place (generate.cpp's resident RAM mode), so that a model which fits the RAM and
// the VRAM together reads none from the drive.  On Level Zero the RAM beside them counts half the VRAM: the devices'
// allocations are made by then, and on the B70 GLM-5.3-Flash ran with 88.5 GiB pinned here and 26 GiB left
// (2026-10-19).
void PlainModel::finish_experts() {
    if (dense_) {   // no experts: every stage's weights in its VRAM
        for (PlainModel* st : chain())
            std::fprintf(stderr, "strata plain: a dense model, every weight in VRAM, %lld MiB free after it, prompt "
                                 "chunks of %lld tokens\n", (long long) (st->free_b_ >> 20), (long long) st->opt_.prompt_chunk);
        return;
    }
    const int64_t E = spec_.n_expert;
    if (!in_ram_ && !opt_.mmap_experts) {
        auto* file = static_cast<FileExpertSource*>(src_);
        std::vector<std::pair<int32_t, int32_t>> held, others;
        std::vector<int32_t> slots;
        uint64_t headroom = 8ull << 30;
        for (PlainModel* st : chain()) {
            for (int64_t l : st->moe_local_)
                for (int64_t e = 0; e < E; ++e)
                    if (const int32_t r = st->res_[(size_t) (l * E + e)]; r >= 0) {
                        if (st == this) {
                            held.emplace_back((int32_t) l, (int32_t) e);
                            slots.push_back(r);
                        } else {
                            others.emplace_back((int32_t) l, (int32_t) e);
                        }
                    }
            if (st->level_zero_) headroom += st->total_b_ / 2;
        }
        // and a fifth of the RAM (up to 16 GiB) on a PC whose GPUs are not Level Zero ones: GLM-5.3-Flash UD-IQ1_S's
        // 53 GiB copy beside 8 GiB on a 62.7 GiB PC went into swap and the GPU's next wait never returned (RX 9060 XT,
        // ROCm 7.14, five starts, 2026-10-20); with 12 GiB more it ran (41 GiB copied, decode 2.6 tok/s).  Why the swap
        // with 8 GiB left is not known: dropping the files' cache before and during the copy changed nothing.
        if (!level_zero_)
            headroom += std::min<uint64_t>(strata::platform::total_physical_memory() / 5, 16ull << 30);
        // the order the RAM takes them in: the profile's, else each layer's experts in turn
        std::vector<std::pair<int32_t, int32_t>> order = prior_;
        if (order.empty())
            for (int32_t e = 0; e < (int32_t) E; ++e)
                for (int32_t l = 0; l < (int32_t) n_moe_; ++l) order.emplace_back(l, e);
        // STRATA_RESIDENT_PIN=0: never page-locked, 1: always; else as the RAM allows (#11), as generate.cpp
        using Pin = FileExpertSource::Pin;
        const char* pin_env = std::getenv("STRATA_RESIDENT_PIN");
        const Pin pin = pin_env != nullptr && std::strcmp(pin_env, "0") == 0   ? Pin::off
                        : pin_env != nullptr && std::strcmp(pin_env, "1") == 0 ? Pin::on
                                                                               : Pin::automatic;
        std::string why;
        if (!file->pin_complement(n_slots_, held, slots, why, pin, others, lend_from_, headroom,
                                  FileExpertSource::kResidentWhatFits, &order)) {
            std::fprintf(stderr, "strata plain: the experts outside the VRAM tier do not fit in RAM (%s): read in "
                                 "place\n", why.c_str());
        } else {
            if (opt_.adapt_every > 0 && opt_.adapt_swaps > 0 && !file->reserve_exchanges(opt_.adapt_swaps, why))
                std::fprintf(stderr, "strata plain: no exchange buffers (%s): an expert the adaptive tier evicts is "
                                     "read in place after\n", why.c_str());
            std::fprintf(stderr, "strata plain: the experts outside the VRAM tier in RAM: %.2f GiB (%lld experts%s)\n",
                         (double) file->resident_bytes() / 1073741824.0, (long long) file->resident_count(),
                         file->complement_pinned() ? ", pinned" : "");
            for (PlainModel* st : chain()) st->complement_ = file;
        }
    }
    // a later stage's GPU copies from the root's RAM copy as from its own pinned memory once it is registered there.
    // Where it cannot be (one maker's pinned host memory on another's GPU: the B70's on the RTX 4070), each copy is a
    // pageable one that the host waits for, and that stage's tier keeps what the profile filled: its adaptive rounds
    // took GLM-5.3-Flash's decode from 14.8 to 12.6 tok/s (B70 + 4070, 2026-10-20)
    for (auto& st : next_) {
        std::string why;
        if (!src_->register_on(st->dev_, why)) {
            std::fprintf(stderr, "strata plain: %s: %s's copies from RAM are pageable, its VRAM tier stays as the "
                                 "profile filled it\n", why.c_str(), strata::gpu::device_name(st->dev_).c_str());
            st->disp_.usage.clear();
        }
    }
    for (PlainModel* st : chain()) {   // the GPU reads its share of the misses from the pinned RAM
        const OnDevice on(st->dev_);
        if ((st->complement_ != nullptr && st->complement_->complement_pinned()) || (in_ram_ && st != this))
            st->pinned_split();
    }
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        std::fprintf(stderr, "strata plain: %lld MoE layers x %lld experts, %lld VRAM slots (%lld a layer, %.2f GiB), "
                             "%d CPU workers, %lld MiB free before the tier\n",
                     (long long) st->moe_local_.size(), (long long) E, (long long) st->n_slots_,
                     (long long) (st->moe_local_.empty() ? 0 : st->n_slots_ / (int64_t) st->moe_local_.size()),
                     (double) st->cache_.bytes() / 1073741824.0, st->pool_->workers(), (long long) (st->free_b_ >> 20));
    }
}

int64_t PlainModel::resident() const {
    int64_t n = 0;
    for (int32_t r : res_) n += r >= 0;
    for (const auto& st : next_) n += st->resident();
    return n;
}

int64_t PlainModel::slots() const {
    int64_t n = cache_.slots();   // the live ones: --vram-elastic's shrinks give the tail back
    for (const auto& st : next_) n += st->slots();
    return n;
}

int64_t PlainModel::hits() const {
    int64_t n = disp_.cache_hits;
    for (const auto& st : next_) n += st->hits();
    return n;
}

int64_t PlainModel::misses() const {
    int64_t n = disp_.cache_refused;
    for (const auto& st : next_) n += st->misses();
    return n;
}

int64_t PlainModel::swaps() const {
    int64_t n = swaps_total_;
    for (const auto& st : next_) n += st->swaps();
    return n;
}

k::QsaAttnPools PlainModel::kv_pools(size_t a) const {
    k::QsaAttnPools pools;
    pools.k_pool = k_pool_[a];
    pools.v_pool = v_pool_[a];
    pools.k_q = k_q_[a];
    pools.v_q = v_q_[a];
    pools.k_scale = k_scale_[a];
    pools.v_scale = v_scale_[a];
    pools.page_table = page_table_;
    return pools;
}

// #533, as generate.cpp's VRAM command: a shrink gives back the cache's last segments, the experts in their slots
// become misses (the CPU's or PCIe's, as any expert outside the tier) and the slots leave the layers' free lists; the
// prompt's loan takes the end of what is left (prompt_borrow).  A grow maps them again and puts each slot's expert
// back, or, when the adaptive tier already brought that one back, the layer's most-routed missing expert.
bool PlainModel::vram(int64_t reserve_mib, std::string& answer, std::string& err) {
    if (!cache_.segmented()) {
        err = "VRAM needs an engine started with --vram-elastic (--serve, one GPU with virtual memory)";
        return false;
    }
    if (reserve_mib < 0) reserve_mib = opt_.reserve_mib >= 0 ? opt_.reserve_mib : (int64_t) (total_b_ >> 20) / 32;
    if (!settle_swaps(true, err)) return false;   // the adaptive tier's copies land first
    if (!strata::gpu::device_sync()) { err = std::string("VRAM: ") + strata::gpu::last_error(); return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t E = spec_.n_expert, LS = (int64_t) moe_local_.size();
    size_t free_b = 0, total_b = 0;
    strata::gpu::mem_info(&free_b, &total_b);
    const int64_t want_free = reserve_mib << 20, mapped = cache_.mapped_bytes(), before = cache_.slots();
    // what stays at least: two slots a layer, so the prompt's loan has room (it halves its chunk down to 16 tokens)
    const int64_t floor_slots = std::min<int64_t>(cache_.full_slots(), 2 * LS);
    std::string note;
    if ((int64_t) free_b < want_free) {
        int64_t keep = mapped - (want_free - (int64_t) free_b);
        if (keep < cache_.bytes_of(floor_slots)) {
            keep = cache_.bytes_of(floor_slots);
            note = " (the tier keeps its smallest size)";
        }
        if (!cache_.shrink(keep, err)) return false;
        const int64_t live = cache_.slots();
        for (size_t i = 0; i < res_.size(); ++i)
            if (res_[i] >= live) {
                vram_evicted_.emplace_back((int32_t) i, res_[i]);
                res_[i] = -1;
            }
        for (auto& f : free_) f.erase(std::remove_if(f.begin(), f.end(), [&](int32_t s) { return s >= live; }), f.end());
    } else if (mapped < cache_.full_bytes()) {
        const int64_t had = cache_.slots();
        std::string gerr;
        if (!cache_.grow(mapped + ((int64_t) free_b - want_free), gerr)) note = " (" + gerr + ")";
        const int64_t live = cache_.slots();
        std::vector<char> taken((size_t) cache_.full_slots(), 0);
        std::vector<std::pair<int32_t, int32_t>> keep_out;
        for (const auto& [i, slot] : vram_evicted_) {
            if (slot >= live) { keep_out.emplace_back(i, slot); continue; }
            const int64_t layer = i / E;
            int64_t pick = i;
            if (res_[(size_t) i] >= 0) {   // back already (the adaptive tier): the layer's most-routed miss
                pick = -1;
                float best = -1.0f;
                for (int64_t e = 0; e < E; ++e) {
                    const size_t j = (size_t) (layer * E + e);
                    if (res_[j] >= 0) continue;
                    const float u = disp_.usage.empty() ? 0.0f : disp_.usage[j];
                    if (u > best) { best = u; pick = (int64_t) j; }
                }
            }
            if (pick < 0) continue;
            if (!src_->copy_blob(layer, pick % E, fill_tmp_) ||
                !cache_.fill_slot_queued(slot, fill_tmp_, err, (int64_t) k::cpu::expert_layout().blob_bytes(layer)) ||
                !cache_.sync_queued(err)) {   // one staging buffer: each fill lands before the next is read
                err.insert(0, err.empty() ? "VRAM: refilling the tier failed: an expert could not be read"
                                          : "VRAM: refilling the tier failed: ");
                return false;
            }
            res_[(size_t) pick] = slot;
            taken[(size_t) slot] = 1;
        }
        vram_evicted_.swap(keep_out);
        // the slots mapped again that held no expert: back to their layers' free lists
        for (int64_t s = had; s < live; ++s)
            if (!taken[(size_t) s]) free_[(size_t) slot_layer_[(size_t) s]].push_back((int32_t) s);
    }
    strata::gpu::mem_info(&free_b, &total_b);
    std::fprintf(stderr, "strata plain: VRAM %lld MiB kept free: the expert tier %lld -> %lld of %lld slots (%.2f of "
                         "%.2f GiB), %lld MiB free now, in %.0f ms%s\n", (long long) reserve_mib, (long long) before,
                 (long long) cache_.slots(), (long long) cache_.full_slots(),
                 (double) cache_.mapped_bytes() / 1073741824.0, (double) cache_.full_bytes() / 1073741824.0,
                 (long long) (free_b >> 20),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), note.c_str());
    char line[256];
    std::snprintf(line, sizeof line, "VRAM reserve_mib=%lld expert_slots=%lld expert_slots_full=%lld "
                  "expert_cache_mib=%lld expert_cache_full_mib=%lld vram_free_mib=%lld prompt_chunk=%lld",
                  (long long) reserve_mib, (long long) cache_.slots(), (long long) cache_.full_slots(),
                  (long long) (cache_.mapped_bytes() >> 20), (long long) (cache_.full_bytes() >> 20),
                  (long long) (free_b >> 20), (long long) opt_.prompt_chunk);
    answer = line;
    return true;
}

int64_t PlainModel::offloaded() const {
    int64_t n = disp_.offload_entries;
    for (const auto& st : next_) n += st->offloaded();
    return n;
}

// the arena holds every expert in RAM; read in place, the RAM copy and the files count apart (FileExpertSource)
int64_t PlainModel::ram_reads() const {
    if (src_ == nullptr) return 0;   // a dense model
    return in_ram_ ? src_->reads() : static_cast<const FileExpertSource*>(src_)->ram_reads();
}

int64_t PlainModel::file_reads() const {
    return in_ram_ || src_ == nullptr ? 0 : static_cast<const FileExpertSource*>(src_)->file_reads();
}

uint64_t PlainModel::file_read_bytes() const {
    return in_ram_ || src_ == nullptr ? 0 : static_cast<const FileExpertSource*>(src_)->file_read_bytes();
}

std::vector<PlainModel::StageInfo> PlainModel::stages() {
    std::vector<StageInfo> out;
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        StageInfo s;
        s.device = st->dev_;
        s.name = strata::gpu::device_name(st->dev_ < 0 ? current_device() : st->dev_);
        s.first = st->lb_;
        s.last = st->le_ - 1;
        size_t free_b = 0, total_b = 0;
        if (strata::gpu::mem_info(&free_b, &total_b)) {
            s.free_b = free_b;
            s.total_b = total_b;
        }
        out.push_back(std::move(s));
    }
    return out;
}

std::vector<int64_t> PlainModel::split_points() const {
    std::vector<int64_t> at(next_.size());
    for (size_t i = 0; i < next_.size(); ++i) at[i] = next_[i]->lb_;
    return at;
}

bool PlainModel::set_positions(const int32_t* pos3, int64_t n, std::string& err) {
    if (n < 0 || n > opt_.max_cells) { err = "plain model: positions past the context"; return false; }
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (st->mrope_ == nullptr) { err = "plain model: the engine was started without --vision"; return false; }
        if (n > 0 && !strata::gpu::copy(st->mrope_, pos3, (size_t) n * 3 * 4)) {
            err = std::string("plain model: the rotary positions: ") + strata::gpu::last_error();
            return false;
        }
    }
    return true;
}

void PlainModel::set_embeddings(const std::vector<const float*>* rows) {
    for (PlainModel* st : chain()) st->emb_rows_ = rows;
}

bool PlainModel::embed(int32_t tok, int64_t pos, float* dst) const {
    if (tok < 0 || tok >= n_vocab_) return false;
    if (emb_rows_ != nullptr && pos >= 0 && pos < (int64_t) emb_rows_->size() && (*emb_rows_)[(size_t) pos] != nullptr) {
        std::memcpy(dst, (*emb_rows_)[(size_t) pos], (size_t) spec_.n_embd * 4);
        return true;
    }
    return k::cpu::native_row_to_float(emb_type_, emb_ + (size_t) tok * emb_row_, dst, spec_.n_embd);
}

void PlainModel::set_sampler(const strata::kernels::SamplerParams& sp) {
    sampler_ = sp;
    for (auto& st : next_) st->sampler_ = sp;
    if (remote_ == nullptr) return;
    // the picks are the remote segment's: the settings travel, a device array of this engine's cannot
    remote_err_.clear();
    if (sp.logit_bias != nullptr || sp.allowed != nullptr) {
        remote_err_ = "plain model: a logit bias or a grammar's mask does not reach the remote segment";
        return;
    }
    strata::hybrid::SamplerWire w;
    w.top_k = sp.top_k; w.min_keep = sp.min_keep; w.penalty_last_n = sp.penalty_last_n;
    w.top_p = sp.top_p; w.min_p = sp.min_p; w.temperature = sp.temperature;
    w.penalty_repeat = sp.penalty_repeat; w.penalty_freq = sp.penalty_freq; w.penalty_present = sp.penalty_present;
    w.seed = sp.seed; w.greedy = sp.greedy ? 1 : 0; w.gumbel = sp.gumbel ? 1 : 0;
    if (remote_->connected() && !remote_->sampler(w, remote_err_) && remote_err_.empty())
        remote_err_ = "plain model: the remote segment did not take the sampler";
    remote_sampler_ = w;
}

void PlainModel::dump_routes(int64_t layer, const int32_t* ids, int64_t n, int64_t k) {
    if (route_dump_ == nullptr || k <= 0) return;
    const int32_t head[2] = {(int32_t) layer, (int32_t) k};
    const std::vector<float> w((size_t) k, 0.0f);
    for (int64_t t = 0; t < n; ++t) {
        std::fwrite(head, sizeof head, 1, route_dump_);
        std::fwrite(ids + t * k, sizeof(int32_t), (size_t) k, route_dump_);
        std::fwrite(w.data(), sizeof(float), (size_t) k, route_dump_);
    }
}

std::vector<PlainModel::StatePart> PlainModel::state_parts(int64_t tokens) const {
    std::vector<StatePart> parts;
    const ModelSpec& s = spec_;
    tokens = std::clamp<int64_t>(tokens, 0, opt_.max_cells);
    for (size_t g = 0; g < gdn_state_.size(); ++g) {   // the recurrent layers: whole (this stage's)
        if (gdn_state_[g] == nullptr) continue;
        parts.push_back({gdn_state_[g], state_bytes_});
        parts.push_back({gdn_conv_[g], conv_bytes_});
    }
    if (ds_) {   // XeMaya: the rings and open blocks, a KV-source layer's compressed rows of the tokens, the tokens
        for (const StatePart& p : ds41_recurrent_parts()) parts.push_back(p);
        const int64_t D = s.key_length, ID = s.idx_key_length;
        for (int64_t l = 0; l < le_; ++l)   // the stage's own caches and its copy of a carried one
            if (d_comp_[(size_t) l] != nullptr)
                parts.push_back({d_comp_[(size_t) l], (size_t) (std::min(d_rows_[(size_t) l], tokens / dblocks_[(size_t) l].ratio) * (D + ID)) * 4});
        parts.push_back({m_dtok_, (size_t) tokens * 4});
        return parts;
    }
    if (glm_) {   // per DSA block: its latent and indexer rows a cell, the pools that the cells close
        const int64_t KVR = s.kv_lora_rank, ID = s.idx_key_length;
        const int64_t pools = std::min<int64_t>(g_max_blocks_, tokens / s.idx_kpool + 1);
        for (size_t d = 0; d < g_latent_.size(); ++d) {
            if (g_latent_[d] == nullptr) continue;
            parts.push_back({g_latent_[d], (size_t) (tokens * KVR) * 2});
            parts.push_back({g_idx_cache_[d], (size_t) (tokens * 2 * ID) * 4});
            parts.push_back({g_pooled_[d], (size_t) (pools * ID) * 4});
        }
        return parts;
    }
    if (q4_) {   // XeMaya, Qwen 4: the PLE conv's history (by position) and the tokens (the n-grams)
        if (q4_ring_ != nullptr) parts.push_back({q4_ring_, (size_t) (q4_ring_rows_ * q4_hc_ * s.n_embd) * 4});
        parts.push_back({m_q4tok_, (size_t) tokens * 4});
        const size_t ID = (size_t) s.idx_key_length;
        for (size_t i = 0; i < q4_iraw_.size(); ++i) {   // the indexer: the raw keys' ring, the blocks the tokens close
            if (q4_iraw_[i] == nullptr) continue;
            parts.push_back({q4_iraw_[i], (size_t) q4_iring_rows_ * ID * 4});
            parts.push_back({q4_ipool_[i], (size_t) (tokens / std::max<int64_t>(1, s.idx_kpool)) * ID * 4});
        }
    }
    // the attention layers (the MTP layer's too): the pages that hold the tokens, page by page in order (the page
    // table is the identity)
    const k::QsaShapes qs = attn_shapes(s, nkv_);
    const int64_t pages = std::min<int64_t>(n_pages_, (tokens + qs.page_size - 1) / qs.page_size);
    const size_t cells = (size_t) (pages * qs.n_head_kv * qs.page_size);
    for (size_t a = 0; a < k_pool_.size(); ++a) {
        if (a < mm_idx_.size() && mm_idx_[a] != nullptr)   // XeMaya: MiniMax-M3's indexer keys of the tokens
            parts.push_back({mm_idx_[a], (size_t) (tokens * s.idx_key_length) * 2});
        if (k_pool_[a] != nullptr) {
            parts.push_back({k_pool_[a], cells * qs.head_dim * 2});
            parts.push_back({v_pool_[a], cells * qs.head_dim * 2});
        } else if (k_q_[a] != nullptr) {
            parts.push_back({k_q_[a], cells * qs.head_dim});
            parts.push_back({v_q_[a], cells * qs.head_dim});
            parts.push_back({k_scale_[a], cells * (qs.head_dim / k::KV_Q8_GROUP) * 2});
            parts.push_back({v_scale_[a], cells * (qs.head_dim / k::KV_Q8_GROUP) * 2});
        }
    }
    return parts;
}

size_t PlainModel::Snapshot::bytes() const {
    size_t n = 0;
    for (const auto& p : parts) n += p.size();
    return n;
}

size_t PlainModel::state_bytes(int64_t tokens) const {
    size_t n = remote_ != nullptr ? 24 : 0;   // the remote segment's part stays there: a ticket here
    for (const StatePart& p : state_parts(tokens)) n += p.bytes;
    for (const auto& st : next_) n += st->state_bytes(tokens);
    return n;
}

// Every stage's parts in order, each copied on its own GPU
namespace {
// XeMaya: the last part of a state saved with a remote segment: which worker process holds the rest, under which id
struct RemoteTicket {
    uint64_t magic = 0x54584d5953454758ull, epoch = 0, id = 0;
};
bool ticket_of(const std::vector<uint8_t>& part, RemoteTicket& t) {
    if (part.size() != sizeof t) return false;
    std::memcpy(&t, part.data(), sizeof t);
    return t.magic == RemoteTicket().magic;
}
}  // namespace

bool PlainModel::remote_save(bool recurrent, int64_t tokens, Snapshot& snap, size_t at, std::string& err) {
    RemoteTicket t;
    // a checkpoint saved again into the same snapshot keeps its id: the worker overwrites it
    if (!(at < snap.parts.size() && ticket_of(snap.parts[at], t) && t.epoch == remote_->shape().epoch)) {
        t = RemoteTicket();
        t.id = ++remote_state_id_;
    }
    t.epoch = remote_->shape().epoch;
    if (!remote_->save(t.id, tokens, recurrent, err)) return false;
    snap.parts.resize(at + 1);
    snap.parts[at].resize(sizeof t);
    std::memcpy(snap.parts[at].data(), &t, sizeof t);
    return true;
}

bool PlainModel::remote_restore(bool recurrent, const Snapshot& snap, std::string& err) {
    RemoteTicket t;
    if (snap.parts.empty() || !ticket_of(snap.parts.back(), t)) {
        err = "plain model: a state saved without the remote segment";
        return false;
    }
    if (t.epoch != remote_->shape().epoch) {
        err = "plain model: the remote segment was started again since this state was saved: it no longer holds it";
        return false;
    }
    return remote_->restore(t.id, recurrent, err);
}

bool PlainModel::save_state(int64_t tokens, Snapshot& snap, std::string& err) {
    if (remote_ != nullptr) {
        Snapshot local;   // this engine's parts, as without a link
        remote_.swap(remote_held_);
        const bool ok = save_state(tokens, local, err);
        remote_.swap(remote_held_);
        if (!ok) return false;
        const size_t at = local.parts.size();
        if (!snap.parts.empty()) local.parts.push_back(std::move(snap.parts.back()));   // its ticket, saved again
        snap.tokens = tokens;
        snap.parts = std::move(local.parts);
        return remote_save(false, tokens, snap, at, err);
    }
    snap.tokens = tokens;
    snap.parts.clear();
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->settle_swaps(true, err)) return false;
        if (!strata::gpu::stream_sync(st->cs_)) {
            err = std::string("plain model: ") + strata::gpu::last_error();
            return false;
        }
        for (const StatePart& p : st->state_parts(tokens)) {
            snap.parts.emplace_back(p.bytes);
            if (p.bytes > 0 && !strata::gpu::copy(snap.parts.back().data(), p.dev, p.bytes)) {
                err = std::string("plain model: saving the state: ") + strata::gpu::last_error();
                return false;
            }
        }
    }
    return true;
}

bool PlainModel::restore_state(const Snapshot& snap, std::string& err) {
    if (remote_ != nullptr) {
        if (!remote_->connected() && !remote_->reconnect(err)) return false;
        if (!remote_restore(false, snap, err)) return false;
        Snapshot local;   // this engine's parts: the snapshot's without the ticket (copied: restore reads, a state is kept)
        local.tokens = snap.tokens;
        local.parts.assign(snap.parts.begin(), snap.parts.end() - 1);
        remote_.swap(remote_held_);
        const bool ok = restore_state(local, err);
        remote_.swap(remote_held_);
        return ok;
    }
    size_t i = 0, n = 0;
    for (PlainModel* st : chain()) n += st->state_parts(snap.tokens).size();
    if (n != snap.parts.size()) { err = "plain model: a state of another model"; return false; }
    for (PlainModel* st : chain())
        for (const StatePart& p : st->state_parts(snap.tokens))
            if (p.bytes != snap.parts[i++].size()) { err = "plain model: a state of another shape"; return false; }
    i = 0;
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->settle_swaps(true, err)) return false;
        if (!strata::gpu::stream_sync(st->cs_)) {
            err = std::string("plain model: ") + strata::gpu::last_error();
            return false;
        }
        for (const StatePart& p : st->state_parts(snap.tokens)) {
            if (p.bytes > 0 && !strata::gpu::copy(p.dev, snap.parts[i].data(), p.bytes)) {
                err = std::string("plain model: restoring the state: ") + strata::gpu::last_error();
                return false;
            }
            ++i;
        }
        st->cur_ = -1;
        st->drafts_.clear();
        st->mtp_h_set_ = false;
    }
    return true;
}

bool PlainModel::save_recurrent(int64_t tokens, Snapshot& snap, std::string& err) {
    if (remote_ != nullptr) {
        std::vector<uint8_t> ticket = !snap.parts.empty() ? std::move(snap.parts.back()) : std::vector<uint8_t>();
        if (!snap.parts.empty()) snap.parts.pop_back();
        remote_.swap(remote_held_);
        const bool ok = save_recurrent(tokens, snap, err);
        remote_.swap(remote_held_);
        if (!ok) return false;
        const size_t at = snap.parts.size();
        snap.parts.push_back(std::move(ticket));
        return remote_save(true, tokens, snap, at, err);
    }
    snap.tokens = tokens;
    size_t i = 0;
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->settle_swaps(true, err)) return false;
        if (!strata::gpu::stream_sync(st->cs_)) {
            err = std::string("plain model: ") + strata::gpu::last_error();
            return false;
        }
        std::vector<StatePart> rec = st->ds41_recurrent_parts();   // XeMaya: DeepSeek-V4.1's rings and open blocks
        for (size_t g = 0; g < st->gdn_state_.size(); ++g) {
            if (st->gdn_state_[g] == nullptr) continue;
            rec.push_back({st->gdn_state_[g], st->state_bytes_});
            rec.push_back({st->gdn_conv_[g], st->conv_bytes_});
        }
        {
            for (const StatePart& p : rec) {
                if (i >= snap.parts.size()) snap.parts.emplace_back(p.bytes);
                else if (snap.parts[i].size() != p.bytes) snap.parts[i].resize(p.bytes);
                if (p.bytes > 0 && !strata::gpu::copy(snap.parts[i].data(), p.dev, p.bytes)) {
                    err = std::string("plain model: saving the recurrent state: ") + strata::gpu::last_error();
                    return false;
                }
                ++i;
            }
        }
    }
    snap.parts.resize(i);
    return true;
}

bool PlainModel::restore_recurrent(const Snapshot& snap, std::string& err) {
    if (remote_ != nullptr) {
        if (!remote_->connected() && !remote_->reconnect(err)) return false;
        if (!remote_restore(true, snap, err)) return false;
        Snapshot local;
        local.tokens = snap.tokens;
        local.parts.assign(snap.parts.begin(), snap.parts.end() - 1);
        remote_.swap(remote_held_);
        const bool ok = restore_recurrent(local, err);
        remote_.swap(remote_held_);
        return ok;
    }
    size_t i = 0;
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->settle_swaps(true, err)) return false;
        if (!strata::gpu::stream_sync(st->cs_)) {
            err = std::string("plain model: ") + strata::gpu::last_error();
            return false;
        }
        std::vector<StatePart> rec = st->ds41_recurrent_parts();   // XeMaya: DeepSeek-V4.1's rings and open blocks
        for (size_t g = 0; g < st->gdn_state_.size(); ++g) {
            if (st->gdn_state_[g] == nullptr) continue;
            rec.push_back({st->gdn_state_[g], st->state_bytes_});
            rec.push_back({st->gdn_conv_[g], st->conv_bytes_});
        }
        {
            for (const StatePart& p : rec) {
                if (i >= snap.parts.size() || snap.parts[i].size() != p.bytes) {
                    err = "plain model: a recurrent state of another shape";
                    return false;
                }
                if (p.bytes > 0 && !strata::gpu::copy(p.dev, snap.parts[i].data(), p.bytes)) {
                    err = std::string("plain model: restoring the recurrent state: ") + strata::gpu::last_error();
                    return false;
                }
                ++i;
            }
        }
        st->cur_ = -1;
        st->drafts_.clear();
        st->mtp_h_set_ = false;
    }
    if (i != snap.parts.size()) {
        err = "plain model: a recurrent state of another model";
        return false;
    }
    return true;
}

bool PlainModel::reset(std::string& err) {
    if (remote_ != nullptr && remote_->connected() && !remote_->reset(err)) return false;
    for (auto& st : next_) {
        const OnDevice on(st->dev_);
        if (!st->reset(err)) return false;
    }
    if (ds_) return reset_ds41(err);
    if (glm_) return reset_glm5(err);
    const ModelSpec& s = spec_;
    bool ok = true;
    for (float* p : gdn_state_) ok = ok && (p == nullptr || strata::gpu::memset(p, 0, state_bytes_));
    for (float* p : gdn_conv_) ok = ok && (p == nullptr || strata::gpu::memset(p, 0, conv_bytes_));
    const k::QsaShapes qs = attn_shapes(s, nkv_);
    const size_t cells = (size_t) (n_pages_ * qs.n_head_kv * qs.page_size);
    const size_t pool = cells * qs.head_dim * 2, codes = cells * qs.head_dim,
                 scales = cells * (qs.head_dim / k::KV_Q8_GROUP) * 2;
    for (size_t i = 0; i < k_pool_.size(); ++i) {
        ok = ok && (k_pool_[i] == nullptr ||
                    (strata::gpu::memset(k_pool_[i], 0, pool) && strata::gpu::memset(v_pool_[i], 0, pool)));
        ok = ok && (k_q_[i] == nullptr ||
                    (strata::gpu::memset(k_q_[i], 0, codes) && strata::gpu::memset(v_q_[i], 0, codes) &&
                     strata::gpu::memset(k_scale_[i], 0, scales) && strata::gpu::memset(v_scale_[i], 0, scales)));
    }
    if (q4_ring_ != nullptr)   // XeMaya, Qwen 4: the PLE conv reads zeros before the first token
        ok = ok && strata::gpu::memset(q4_ring_, 0, (size_t) (q4_ring_rows_ * q4_hc_ * s.n_embd) * 4);
    for (size_t i = 0; i < q4_iraw_.size(); ++i)
        if (q4_iraw_[i] != nullptr)
            ok = ok && strata::gpu::memset(q4_iraw_[i], 0, (size_t) (q4_iring_rows_ * s.idx_key_length) * 4) &&
                 strata::gpu::memset(q4_ipool_[i], 0, (size_t) (q4_max_blocks_ * s.idx_key_length) * 4);
    cur_ = -1;
    drafts_.clear();
    if (!ok) err = "plain model: resetting the state failed";
    return ok;
}

void PlainModel::moe_publish(uint32_t& ring, int T, strata::gpu::Stream cs) {
    if (direct_) return;
    ++ring;
    win_.publish(ring, 0, 0, T, hn_, ids_, w_, cs);
}

bool PlainModel::moe_experts(int64_t ml, uint32_t ring, int T, std::vector<strata::gpu::Graph*>& segs,
                             strata::gpu::Stream cs, std::string& err) {
    if (direct_) {
        const int64_t i = std::find(moe_local_.begin(), moe_local_.end(), ml) - moe_local_.begin();
        const int64_t K = spec_.n_expert_used;
        if (i >= (int64_t) moe_local_.size()) { err = "plain model: a MoE layer of another stage"; return false; }
        k::copy_i32_from_mapped(m_dids_ + (size_t) (i * opt_.max_t * K), ids_, (int64_t) T * K, cs);
        return win_.direct(ml, 0, T, hn_, ids_, d_slot_tab_ + (size_t) (i * spec_.n_expert), cs, err);
    }
    if (win_.segmented()) {   // a graph ends where the host must answer the ring
        strata::gpu::Graph* g = nullptr;
        if (!strata::gpu::end_capture(cs, &g)) {
            err = std::string("plain model: segment capture: ") + strata::gpu::last_error();
            return false;
        }
        segs.push_back(g);
        if (!strata::gpu::begin_capture(cs)) { err = "plain model: begin capture failed"; return false; }
    }
    return win_.experts(ml, ring, 0, 0, T, cs, err);
}

void PlainModel::direct_account(const int64_t* layers, int64_t n_layers, int T) {
    const int64_t E = spec_.n_expert, K = spec_.n_expert_used;
    for (int64_t r = 0; r < n_layers; ++r) {
        const int64_t layer = layers[r];
        const int64_t i = std::find(moe_local_.begin(), moe_local_.end(), layer) - moe_local_.begin();
        const int32_t* ids = h_dids_ + (size_t) (i * opt_.max_t * K);
        for (int64_t j = 0; j < (int64_t) T * K; ++j)
            if (ids[j] >= 0 && ids[j] < E) heat_[(size_t) (layer * E + ids[j])] += 1.0;
        dump_routes(layer, ids, T, K);
        disp_.cache_hits += (int64_t) T * K;
        if (!disp_.usage.empty() && disp_.usage_by_window && !disp_.route_rec.empty() && layer < disp_.route_rec_layers &&
            T <= disp_.route_rec_t)
            std::copy(ids, ids + (int64_t) T * K, disp_.route_rec.data() + (size_t) layer * (size_t) (disp_.route_rec_t * K));
    }
}

void PlainModel::pool_fn(void* user, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k, float* out,
                         int64_t layer) {
    PlainModel* m = (PlainModel*) user;
    const int64_t E = m->spec_.n_expert;
    for (int64_t i = 0; i < n_tok * k; ++i)
        if (ids[i] >= 0 && ids[i] < E) m->heat_[(size_t) (layer * E + ids[i])] += 1.0;
    m->dump_routes(layer, ids, n_tok, k);
    m->disp_.layers = layer;
    // XeMaya experiment (guess-slots): the next layer's copies start now, beside this layer's work; this layer's
    // landed copies count as resident for its plan only
    std::vector<int32_t> overlaid;
    if (m->guess_.per_layer > 0) {
        std::string guess_error;
        if (!m->guess_start(layer, (int) n_tok, guess_error)) {
            std::fprintf(stderr, "strata plain: %s; the guess slots are off\n", guess_error.c_str());
            m->guess_.per_layer = 0;
        }
        m->guess_overlay(layer, ids, n_tok * k, overlaid);
    }
    expert_pool_dispatch_multi(m->disp_, x_f, ids, n_tok, k, out);
    for (int32_t expert : overlaid) m->res_[(size_t) (layer * E + expert)] = -1;
}

// XeMaya: a window's attention for MiniMax-M3 (llama.cpp's minimax-m3.cpp): in a block that routes, the indexer's
// keys into its cache and each K/V head's blocks selected; the leading dense blocks attend every cell
void PlainModel::mm_attention(const Block& b, int64_t a, int64_t T, const float* q, float* attn,
                              strata::gpu::Stream cs) {
    const ModelSpec& s = spec_;
    const k::QsaShapes qs = attn_shapes(s, nkv_);
    const int64_t NH = s.n_head, NKV = qs.n_head_kv, ID = s.idx_key_length;
    const float eps = (float) s.rms_eps;
    const k::RopeScaling& rs = k::rope_scaling();
    const int32_t* pos_k = pos_ + (size_t) opt_.max_t * NH;
    const int32_t* pos_1 = pos_ + (size_t) opt_.max_t * (NH + NKV);
    const int32_t *sel = nullptr, *cnt = nullptr;
    if (!b.dense_ffn && !k::mm_msa_dense()) {
        auto proj = [&](const W& w, float* y) {   // from hn_'s q8_1 in xq_ (the block's norm wrote both)
            if (w.type == kBF16)
                k::bf16_gemv_fp32_mmvf_multi(hn_, w.n_in, static_cast<const uint16_t*>(w.data), y, w.n_out, w.n_in,
                                             w.n_out, (int) T, cs);
            else if (w.type == kF32)
                k::f32_gemv_fp32_mmvf_multi(hn_, w.n_in, static_cast<const float*>(w.data), y, w.n_out, w.n_in, w.n_out,
                                            (int) T, cs);
            else
                k::native_mmvq(w.type, w.data, xq_, y, w.n_in, w.n_out, (int) T, cs);
        };
        proj(b.idx_q, mm_iqr_);
        proj(b.idx_k, mm_ikr_);
        k::native_qsa_rms_norm_rope(mm_iqr_, (int) ID, b.idx_q_norm, mm_iq_, (int) (T * NKV), (int) ID,
                                    (int) s.rope_dims, eps, rs, pos_k, cs);
        k::native_qsa_rms_norm_rope(mm_ikr_, (int) ID, b.idx_k_norm, mm_ik_, (int) T, (int) ID, (int) s.rope_dims, eps,
                                    rs, pos_1, cs);
        k::mm_idx_append(mm_idx_[(size_t) a], step_, k::kStepCount, mm_ik_, (int) ID, (int) T, cs);
        k::mm_msa_select(mm_iq_, mm_idx_[(size_t) a], step_, k::kStepCount, (int) T, (int) NKV, (int) ID,
                         (int) s.idx_block_size, (int) s.idx_top_k, (int) s.idx_local_blocks, mm_blocks_, mm_scores_,
                         mm_sel_, mm_cnt_, cs);
        sel = mm_sel_;
        cnt = mm_cnt_;
    }
    // on the matrix engines where the device has them (XEMAYA_MM_ATTN=ref: the FP32 kernel)
    if (k::mm_msa_attn_xmx_on() &&
        k::mm_msa_attn_xmx(q, k_pool_[(size_t) a], v_pool_[(size_t) a], page_table_, step_, k::kStepCount, sel, cnt,
                           (int) s.idx_top_k, (int) s.idx_block_size, qs, attn, T, cs))
        return;
    k::mm_msa_attn(q, k_pool_[(size_t) a], v_pool_[(size_t) a], page_table_, step_, k::kStepCount, sel, cnt,
                   (int) s.idx_top_k, (int) s.idx_block_size, qs, kMmSplits, mm_scratch_, attn, T, cs);
}

bool PlainModel::record_block(const Block& b, int64_t ml, int T, uint32_t& ring, std::vector<strata::gpu::Graph*>& segs,
                              strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head, HD = s.key_length, HV = s.ssm_dt_rank, HK = s.ssm_n_group;
    const int64_t ZV = s.ssm_d_inner, S = s.ssm_d_state, C = 2 * HK * S + ZV, E = s.n_expert, K = s.n_expert_used;
    const int64_t FS = ffn_width();
    const float eps = (float) s.rms_eps;
    const k::QsaShapes qs = attn_shapes(s, nkv_);
    const int64_t NKV = qs.n_head_kv;
    const k::GdnShapes gs{S, HK, HV};
    const k::RopeScaling& rs = k::rope_scaling();
    const int32_t* pos_q = pos_;
    const int32_t* pos_k = pos_ + (size_t) opt_.max_t * NH;
    auto proj = [&](const W& w, const float* x, float* y, int ncols, bool quantize) {
        if (w.type == kBF16) {   // from the FP32 rows x (row stride n_in), as llama.cpp's float products
            k::bf16_gemv_fp32_mmvf_multi(x, w.n_in, static_cast<const uint16_t*>(w.data), y, w.n_out, w.n_in, w.n_out,
                                         ncols, cs);
            return;
        }
        if (w.type == kF32) {
            k::f32_gemv_fp32_mmvf_multi(x, w.n_in, static_cast<const float*>(w.data), y, w.n_out, w.n_in, w.n_out,
                                        ncols, cs);
            return;
        }
        if (quantize) k::native_quantize_q8_1(x, xq_, w.n_in, ncols, cs);
        k::native_mmvq(w.type, w.data, xq_, y, w.n_in, w.n_out, ncols, cs);
    };
    // the norm writes the q8_1 rows the projections read as well (one launch; after nextsycl's Qwen3.5 norm)
    if (q4_) {   // XeMaya, Qwen 4: the PLE module, then the mixer's row from the streams (hn_ and its q8_1)
        if (b.ple) q4_ple(b, T, cs);
        q4_mix(b.hc_attn, q4_inj_a_, T, cs);
        q4_trace(ml, 0, hn_, N, T, cs);
        dprof(0, cs);
    } else {
        k::native_qsa_rms_norm_weighted_q8_1(x_, b.attn_norm, hn_, xq_, (int) N, T, eps, cs);
    }
    if (b.recurrent) {
        float* state = gdn_state_[(size_t) b.gdn];
        float* hist = gdn_conv_[(size_t) b.gdn];
        if (q4_) {   // XeMaya, Qwen 4: the fused products, then their parts (qkv | z, beta | alpha)
            proj(b.qkvz, hn_, q4_qz_, T, false);
            k::q4_split_rows(q4_qz_, qkv_, C, z_, ZV, T, cs);
            proj(b.ba, hn_, q4_qz_, T, false);
            k::q4_split_rows(q4_qz_, beta_, HV, alpha_, HV, T, cs);
            q4_fine(12, cs);
        } else {
            proj(b.qkv, hn_, qkv_, T, false);
            proj(b.z, hn_, z_, T, false);
        }
        // alpha and beta, one shape and type: one launch where the pair kernel takes the type (nextsycl's
        // Qwen3.5 decode fuses the two products)
        if (!q4_ && (b.alpha.type == kBF16 || b.alpha.type == kF32 || b.alpha.type != b.beta.type ||
            b.alpha.n_in != b.beta.n_in || b.alpha.n_out != b.beta.n_out ||
            !k::native_mmvq_pair(b.alpha.type, b.alpha.data, b.beta.data, xq_, alpha_, beta_, b.alpha.n_in,
                                 b.alpha.n_out, T, cs))) {
            proj(b.alpha, hn_, alpha_, T, false);
            proj(b.beta, hn_, beta_, T, false);
        }
        const int n_snaps = std::min(T - 1, n_snap_);   // the states after rows 0 .. n_snaps - 1, for spec_step
        for (int t = 0; t < T; ++t) {   // each row's inputs; the convolution's history goes on row by row
            float* h = hc_ + (size_t) t * C;
            k::native_gdn_conv_silu(hist, qkv_ + (size_t) t * C, b.conv, craw_, h, C, s.ssm_d_conv, cs);
            k::native_gdn_l2_norm(h, HK, S, eps, cs);
            k::native_gdn_l2_norm(h + HK * S, HK, S, eps, cs);
            k::native_gdn_gate(alpha_ + (size_t) t * HV, b.dt, b.a, gate_ + (size_t) t * HV, HV, cs);
            if (t < n_snaps)
                k::copy_from_mapped(conv_snap_[(size_t) b.gdn][(size_t) t], hist, C * (s.ssm_d_conv - 1), cs);
        }
        k::native_gdn_beta_gate(beta_, HV * T, cs);
        if (q4_) q4_fine(13, cs);
        // the recurrence over the window's rows in one launch (the state read and written once, the rows' states
        // to go back to written beside): one launch a row read and wrote the 2 MiB state of Qwen3.6's 32 heads each
        // time, 45 us a row on the RX 9060 XT (2026-10-15)
        float* snaps[k::kNativeGdnMaxSnaps] = {};
        for (int t = 0; t < n_snaps; ++t) snaps[t] = gdn_snap_[(size_t) b.gdn][(size_t) t];
        k::native_gdn_step_rows(state, hc_, C, gate_, beta_, o_, ZV, T, snaps, n_snaps, gs, cs);
        if (q4_) q4_fine(14, cs);
        k::native_gdn_out_norm(o_, z_, b.ssm_norm, y_, HV * T, S, eps, cs);
        proj(b.ssm_out, y_, mix_, T, true);
        if (q4_) dprof(2, cs);
    } else {
        const int64_t a = b.attn;
        proj(b.q, hn_, qfull_, T, false);
        proj(b.k, hn_, kraw_, T, false);
        proj(b.v, hn_, vcur_, T, false);
        k::native_qsa_rms_norm_rope(qfull_, (int) ((has_gate_ ? 2 : 1) * HD), b.q_norm, qcur_, (int) (T * NH), (int) HD,
                                    (int) s.rope_dims, eps, rs, pos_q, cs);
        k::native_qsa_rms_norm_rope(kraw_, (int) HD, b.k_norm, kcur_, (int) (T * NKV), (int) HD,
                                    (int) s.rope_dims, eps, rs, pos_k, cs);
        for (int t = 0; t < T; ++t) {
            const int32_t* st = step_ + (size_t) t * k::kStepCount;
            const float *kc = kcur_ + (size_t) t * NKV * HD, *vc = vcur_ + (size_t) t * NKV * HD;
            if (opt_.kv_int8)
                k::kv_append_q8_step(k_q_[(size_t) a], v_q_[(size_t) a], k_scale_[(size_t) a], v_scale_[(size_t) a],
                                     page_table_, st, kc, vc, qs, cs);
            else
                k::kv_append_step(k_pool_[(size_t) a], v_pool_[(size_t) a], page_table_, st, kc, vc, qs, cs);
        }
        if (q4_) dprof(1, cs);
        if (mm_) mm_attention(b, a, T, qcur_, attn_, cs);   // XeMaya: MiniMax-M3's sparse attention
        else if (q4_sel_) q4_attention(b, a, T, cs);         // XeMaya: Qwen 4's QSA past top_k cells
        else k::qsa_dense_attn_batch(qcur_, kv_pools((size_t) a), step_, opt_.max_cells, qs, attn_scratch_, attn_, T, cs);
        if (q4_) dprof(3, cs);
        if (has_gate_) {
            k::native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (T * NH), (int) HD, cs);
            proj(b.o, attn32_, mix_, T, true);
        } else {
            proj(b.o, attn_, mix_, T, true);
        }
        if (q4_) dprof(4, cs);
    }
    if (q4_) {   // XeMaya, Qwen 4: into every stream
        q4_trace(ml, 1, mix_, N, T, cs);
        k::q4_hc_combine(xw_, mix_, q4_inj_a_, N, q4_hc_, T, cs);
        q4_trace(ml, 2, xw_, q4_hc_ * N, T, cs);
    } else {
        k::add_inplace(x_, mix_, (int64_t) T * N, cs);
    }

    if (mm_) {   // XeMaya, MiniMax-M3: swiglu-oai in the dense FFN and the shared expert, the sigmoid router
        k::native_qsa_rms_norm_weighted_q8_1(x_, b.post_norm, hn_, xq_, (int) N, T, eps, cs);
        auto ffn = [&](float* out) {   // gate / up from hn_'s q8_1, the activation, down
            const int FW = b.sh_gate.n_out;
            proj(b.sh_gate, hn_, sh_gate_, T, false);
            proj(b.sh_up, hn_, sh_up_, T, false);
            k::glm5_swiglu_clamp(sh_gate_, sh_up_, sh_gate_, (int64_t) T * FW, -k::kSwigluOaiLimit, cs);
            proj(b.sh_down, sh_gate_, out, T, true);
        };
        if (b.dense_ffn) {
            ffn(moe_out_);
        } else {
            k::f32_gemv_fp32_mmvf_multi(hn_, N, b.router, rlog_, E, N, E, T, cs);
            const float scale = s.expert_weights_scale > 0 ? (float) s.expert_weights_scale : 1.0f;
            k::glm5_router_sigmoid(rlog_, b.router_b, T, (int) E, (int) K, s.expert_weights_norm, scale, ids_, w_, cs);
            moe_publish(ring, T, cs);
            ffn(shared_);   // the shared expert while the host serves
            if (!moe_experts(ml, ring, T, segs, cs, err)) return false;
            k::native_moe_combine_multi(win_.parts(), w_, shared_, moe_out_, N, K, T, cs);
        }
        k::add_inplace(x_, moe_out_, (int64_t) T * N, cs);
        return true;
    }
    if (dense_) {   // qwen35's FFN: the shared expert's products, from the norm's q8_1 rows where the weights take them
        const bool q8 = b.sh_gate.type != kBF16 && b.sh_up.type != kBF16 && b.sh_down.type != kBF16;
        if (!q8) {
            k::native_qsa_rms_norm_weighted(x_, b.post_norm, hn_, (int) N, T, eps, cs);
            proj(b.sh_gate, hn_, sh_gate_, T, true);   // (each quantizes hn_ again: a file may mix the types)
            proj(b.sh_up, hn_, sh_up_, T, true);
            k::native_swiglu_f32(sh_gate_, sh_up_, sh_gate_, (int) FS, T, cs);
            proj(b.sh_down, sh_gate_, moe_out_, T, true);
        } else {
            k::native_qsa_rms_norm_weighted_q8_1(x_, b.post_norm, hn_, xq_, (int) N, T, eps, cs);
            if (b.sh_gate.type != b.sh_up.type ||
                !k::native_mmvq_pair(b.sh_gate.type, b.sh_gate.data, b.sh_up.data, xq_, sh_gate_, sh_up_, (int) N,
                                     (int) FS, T, cs)) {
                k::native_mmvq(b.sh_gate.type, b.sh_gate.data, xq_, sh_gate_, (int) N, (int) FS, T, cs);
                k::native_mmvq(b.sh_up.type, b.sh_up.data, xq_, sh_up_, (int) N, (int) FS, T, cs);
            }
            k::native_swiglu_q8_1(sh_gate_, sh_up_, xq_, (int) FS, T, cs);
            k::native_mmvq(b.sh_down.type, b.sh_down.data, xq_, moe_out_, (int) FS, (int) N, T, cs);
        }
        k::add_inplace(x_, moe_out_, (int64_t) T * N, cs);
        return true;
    }

    // the MoE: route, publish, the shared expert while the host serves, then the experts and the combine
    const bool sh_q8 = has_shared_ && b.sh_gate.type != kBF16 && b.sh_down.type != kBF16;
    if (q4_) {   // XeMaya, Qwen 4: the FFN's mixer
        q4_mix(b.hc_ffn, q4_inj_f_, T, cs);
        q4_trace(ml, 3, hn_, N, T, cs);
        dprof(0, cs);
    }
    else if (sh_q8) k::native_qsa_rms_norm_weighted_q8_1(x_, b.post_norm, hn_, xq_, (int) N, T, eps, cs);
    else k::native_qsa_rms_norm_weighted(x_, b.post_norm, hn_, (int) N, T, eps, cs);
    k::f32_gemv_fp32_mmvf_multi(hn_, N, b.router, rlog_, E, N, E, T, cs);
    k::router_top10(rlog_, T, (int) E, (int) K, ids_, w_, cs);
    moe_publish(ring, T, cs);
    if (has_shared_ && !sh_q8) {   // in FP32 between the products
        proj(b.sh_gate, hn_, sh_gate_, T, true);
        proj(b.sh_up, hn_, sh_up_, T, false);
        k::native_swiglu_f32(sh_gate_, sh_up_, sh_gate_, (int) FS, T, cs);
        proj(b.sh_down, sh_gate_, shared_, T, true);
        k::f32_gemv_fp32_mmvf_multi(hn_, N, b.sh_gate_inp, sh_g_, 1, N, 1, T, cs);
    } else if (has_shared_) {
        if (!k::native_mmvq_pair(b.sh_gate.type, b.sh_gate.data, b.sh_up.data, xq_, sh_gate_, sh_up_, (int) N,
                                 (int) FS, T, cs)) {
            k::native_mmvq(b.sh_gate.type, b.sh_gate.data, xq_, sh_gate_, (int) N, (int) FS, T, cs);
            k::native_mmvq(b.sh_up.type, b.sh_up.data, xq_, sh_up_, (int) N, (int) FS, T, cs);
        }
        k::native_swiglu_q8_1(sh_gate_, sh_up_, xq_, (int) FS, T, cs);
        k::native_mmvq(b.sh_down.type, b.sh_down.data, xq_, shared_, (int) FS, (int) N, T, cs);
        k::f32_gemv_fp32_mmvf_multi(hn_, N, b.sh_gate_inp, sh_g_, 1, N, 1, T, cs);
    }
    if (q4_) dprof(5, cs);
    if (!moe_experts(ml, ring, T, segs, cs, err)) return false;
    if (q4_) dprof(6, cs);
    k::native_moe_combine_multi(win_.parts(), w_, has_shared_ ? shared_ : nullptr, moe_out_, N, K, T, cs,
                                has_shared_ ? sh_g_ : nullptr);
    if (q4_) {   // XeMaya, Qwen 4
        q4_trace(ml, 4, moe_out_, N, T, cs);
        k::q4_hc_combine(xw_, moe_out_, q4_inj_f_, N, q4_hc_, T, cs);
        q4_trace(ml, 5, xw_, q4_hc_ * N, T, cs);
        dprof(7, cs);
    } else {
        k::add_inplace(x_, moe_out_, (int64_t) T * N, cs);
    }
    return true;
}

bool PlainModel::record_window(int T, strata::gpu::Stream cs, std::string& err) {
    if (ds_) return record_window_ds41(T, cs, err);
    if (glm_) return record_window_glm5(T, cs, err);
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head;
    const float eps = (float) s.rms_eps;
    const int64_t NKV = attn_shapes(s, nkv_).n_head_kv;
    if (q4_ && first()) {   // XeMaya, Qwen 4: the streams start as copies of the embedding
        k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
        k::q4_hc_init(x_, xw_, N, q4_hc_, T, cs);
    } else if (q4_) {
        k::copy_from_mapped(xw_, m_in_, (int64_t) T * hand_w_, cs);
    } else {
        k::copy_from_mapped(x_, first() ? m_emb_ : m_in_, (int64_t) T * N, cs);   // the embeddings, or the rows handed on
    }
    k::copy_i32_from_mapped(step_, m_step_, (int64_t) T * k::kStepCount, cs);
    k::copy_i32_from_mapped(pos_, m_pos_, (int64_t) opt_.max_t * (NH + NKV + 1 + q4_pos_extra_), cs);
    if (dprof_on_) {   // XEMAYA_DECODE_PROFILE (Qwen 4): the parts of each block timed, as record_window_ds41's
        strata::gpu::stream_sync(cs);
        dprof_t_ = std::chrono::steady_clock::now();
    }
    uint32_t ring = 0;
    for (int64_t l = lb_; l < le_; ++l)
        if (!record_block(blocks_[(size_t) l], s.moe_index(l), T, ring, segs_[(size_t) T], cs, err)) return false;
    if (!last()) {   // the rows to the next stage
        k::copy_from_mapped(m_hand_, q4_ ? xw_ : x_, (int64_t) T * hand_w_, cs);
        return true;
    }
    if (q4_) q4_head(T, cs);   // XeMaya, Qwen 4: the output mixer is its final norm
    else k::native_qsa_rms_norm_weighted(x_, out_norm_, hn_, (int) N, T, eps, cs);
    head_logits(hn_, T, cs);   // the tokens are picked after the graph (forward), with the run's sampler
    if (dprof_on_ && q4_) {
        dprof(7, cs);
        if (++dprof_n_ % 64 == 0) {
            std::fprintf(stderr, "strata plain: decode profile, ms a window of %d (64 windows): mixers, PLE and "
                                 "combines %.2f, attention projections and cache %.2f, GDN %.2f, attention (indexer, "
                                 "selection) %.2f, its output %.2f, router and shared expert %.2f, routed experts "
                                 "%.2f, combine and head %.2f\n",
                         T, dprof_ms_[0] / 64, dprof_ms_[1] / 64, dprof_ms_[2] / 64, dprof_ms_[3] / 64,
                         dprof_ms_[4] / 64, dprof_ms_[5] / 64, dprof_ms_[6] / 64, dprof_ms_[7] / 64);
            if (dprof_ms_[8] + dprof_ms_[12] > 0)
                std::fprintf(stderr, "strata plain: decode profile, finer: mixers' norm %.2f, down_inject %.2f, "
                                     "split and up %.2f, mix %.2f; GDN products %.2f, conv and gates %.2f, "
                                     "recurrence %.2f\n", dprof_ms_[8] / 64, dprof_ms_[9] / 64, dprof_ms_[10] / 64,
                             dprof_ms_[11] / 64, dprof_ms_[12] / 64, dprof_ms_[13] / 64, dprof_ms_[14] / 64);
            for (double& v : dprof_ms_) v = 0;
        }
    }
    return true;
}

void PlainModel::head_logits(const float* x, int T, strata::gpu::Stream cs) {
    if (head_.type == kBF16) {
        k::bf16_gemv_fp32_mmvf_multi(x, head_.n_in, static_cast<const uint16_t*>(head_.data), logits_, head_.n_out,
                                     head_.n_in, head_.n_out, T, cs);
        return;
    }
    k::native_quantize_q8_1(x, xq_, head_.n_in, T, cs);
    k::native_mmvq(head_.type, head_.data, xq_, logits_, head_.n_in, head_.n_out, T, cs);
}

bool PlainModel::record_mtp(int T, strata::gpu::Stream cs, std::string& err) {
    if (q4_) return q4_record_mtp(T, cs, err);   // XeMaya: Qwen 4 (plain_qwen4.cpp)
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head;
    const float eps = (float) s.rms_eps;
    const int64_t NKV = attn_shapes(s, nkv_).n_head_kv;
    k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
    k::copy_i32_from_mapped(step_, m_step_, (int64_t) T * k::kStepCount, cs);
    k::copy_i32_from_mapped(pos_, m_pos_, (int64_t) opt_.max_t * (NH + NKV), cs);
    // llama.cpp's graph_mtp: the block's input is eh_proj([rms_norm(e) enorm | rms_norm(h) hnorm])
    k::native_qsa_rms_norm_weighted(x_, mtp_enorm_, hn_, (int) N, T, eps, cs);
    k::native_qsa_rms_norm_weighted(mtp_h_, mtp_hnorm_, mix_, (int) N, T, eps, cs);
    k::concat_rows(qfull_, hn_, mix_, N, T, cs);
    if (mtp_eh_.type == kBF16) {
        k::bf16_gemv_fp32_mmvf_multi(qfull_, 2 * N, static_cast<const uint16_t*>(mtp_eh_.data), x_, N, 2 * N, N, T, cs);
    } else {
        k::native_quantize_q8_1(qfull_, xq_, (int) (2 * N), T, cs);
        k::native_mmvq(mtp_eh_.type, mtp_eh_.data, xq_, x_, (int) (2 * N), (int) N, T, cs);
    }
    uint32_t ring = 0;
    if (!record_block(mtp_, n_moe_ - 1, T, ring, msegs_[(size_t) T], cs, err)) return false;
    // the last row only: its norm is the next step's trunk row, and its logits pick the draft
    k::native_qsa_rms_norm_weighted(x_ + (size_t) (T - 1) * N, mtp_head_norm_, hn_, (int) N, 1, eps, cs);
    k::copy_from_mapped(mtp_h_, hn_, N, cs);
    draft_logits(pos_ + (size_t) (T - 1) * NH, cs);
    return true;
}

void PlainModel::draft_logits(const int32_t* pos, strata::gpu::Stream cs) {
    const int n_in = head_.n_in;
    // the head's own product of n rows in its form (the subset's, the whole head's, or int2_'s candidates)
    auto exact = [this, n_in](const void* rows, int n, float* y, void* s) {
        if (head_.type == kBF16) {
            k::bf16_gemv_fp32_mmvf_multi(hn_, n_in, static_cast<const uint16_t*>(rows), y, n, n_in, n, 1, s);
        } else {
            k::native_mmvq(head_.type, rows, xq_, y, n_in, n, 1, s);
        }
    };
    const void* rows = dhead_ != nullptr ? dhead_ : head_.data;   // the subset's rows: logits_[i] is token dvocab_[i]'s
    const int n = (int) (dhead_ != nullptr ? n_dvocab_ : head_.n_out);
    if (head_.type != kBF16) k::native_quantize_q8_1(hn_, xq_, n_in, 1, cs);
    if (int2_ != nullptr)
        int2_->logits(hn_, static_cast<const uint8_t*>(rows),
                      [&](const uint8_t* r, int m, float* y, void* s) { exact(r, m, y, s); }, logits_, cs, pos);
    else
        exact(rows, n, logits_, cs);
}

void PlainModel::setup_int2() {
    const char* v = std::getenv("STRATA_DRAFT_INT2");
    if (!has_mtp_ || n_snap_ < 1 || head_.n_in % k::kInt2Group != 0 ||
        (v != nullptr && v[0] != 0 && std::strtol(v, nullptr, 10) == 0))
        return;
    size_t at = 0;
    const TensorInfo* t = model_->find("output.weight", &at);
    if (t == nullptr) return;
    const auto* src = static_cast<const uint8_t*>(model_->shard(at).tensor_data(*t));
    const int type = (int) t->type;
    const size_t file_row = type == kBF16 ? (size_t) head_.n_in * 2 : k::cpu::native_row_bytes(type, head_.n_in);
    // the head's rows on the GPU keep their GGUF size in the engine's layouts (upload)
    const size_t row = head_.type == kBF16 ? (size_t) head_.n_in * 2 : file_row;
    const int64_t n = dhead_ != nullptr ? n_dvocab_ : head_.n_out;
    auto h = std::make_unique<DraftHeadInt2>();
    std::string e;
    if (file_row == 0 || !h->build(type, n, head_.n_in, [&](int64_t i) {
            return src + (size_t) (dhead_ != nullptr ? dvocab_[(size_t) i] : i) * file_row;
        }, row, e)) {
        std::fprintf(stderr, "strata plain: the drafts' head stays as it is (%s)\n", e.c_str());
        return;
    }
    const void* rows = dhead_ != nullptr ? dhead_ : head_.data;
    const int n_in = head_.n_in;
    auto exact = [this, n_in](const uint8_t* r, int m, float* y, void* s) {
        if (head_.type == kBF16) k::bf16_gemv_fp32_mmvf_multi(hn_, n_in, reinterpret_cast<const uint16_t*>(r), y, m, n_in, m, 1, s);
        else k::native_mmvq(head_.type, r, xq_, y, n_in, m, 1, s);
    };
    strata::gpu::Stream s = strata::gpu::stream_create();
    const bool on = s != nullptr &&
                    h->choose(hn_, static_cast<const uint8_t*>(rows), exact,
                              [&](float* out, void* st) { exact(static_cast<const uint8_t*>(rows), (int) n, out, st); },
                              logits_, s, "strata plain");
    if (s != nullptr) strata::gpu::stream_destroy(s);
    if (on) int2_ = std::move(h);
}

// The graph of a window of T rows, the trunk's or (`mtp`) the MTP layer's, recorded once.
bool PlainModel::record(int T, bool mtp, std::string& err) {
    if (eager_ == 1) return true;   // run by run_window each time
    strata::gpu::Graph*& exec = (mtp ? mexec_ : exec_)[(size_t) T];
    std::vector<strata::gpu::Graph*>& segs = (mtp ? msegs_ : segs_)[(size_t) T];
    if (exec != nullptr || !segs.empty()) return true;
    if (!strata::gpu::begin_capture(cs_)) {
        err = std::string("plain model: begin capture: ") + strata::gpu::last_error();
        return false;
    }
    bool ok = false;
    try {
        ok = mtp ? (glm_ ? record_mtp_glm5(T, cs_, err) : record_mtp(T, cs_, err)) : record_window(T, cs_, err);
    } catch (const std::exception& e) {
        err = std::string("plain model: recording the window: ") + e.what();
    }
    if (!ok) {
        strata::gpu::abandon_capture(cs_);
        for (auto* g : segs) strata::gpu::graph_destroy(g);
        segs.clear();
        return false;
    }
    strata::gpu::Graph* g = nullptr;
    if (!strata::gpu::end_capture(cs_, &g)) {
        err = std::string("plain model: end capture: ") + strata::gpu::last_error();
        return false;
    }
    if (!direct_ && win_.segmented()) segs.push_back(g);
    else exec = g;
    return true;
}

// STRATA_PLAIN_EAGER's window: what record() would have put in the graph, onto the stream as it is
bool PlainModel::run_window(int T, bool mtp, std::string& err) {
    try {
        return mtp ? (glm_ ? record_mtp_glm5(T, cs_, err) : record_mtp(T, cs_, err)) : record_window(T, cs_, err);
    } catch (const std::exception& e) {
        err = std::string("plain model: the window: ") + e.what();
        return false;
    }
}

// The window's inputs in the mapped staging: the tokens' embedding rows, their step records and rotary positions.
bool PlainModel::stage(const int32_t* tokens, int T, int64_t pos, std::string& err, bool emb) {
    if (ds_) return stage_ds41(tokens, T, pos, err, emb);
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head;
    const k::QsaShapes qs = attn_shapes(s, nkv_);
    for (int t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= n_vocab_) { err = "plain model: a token is out of the vocabulary"; return false; }
        if (emb && !embed(tokens[t], pos + t, h_emb_ + (size_t) t * N)) {
            err = "plain model: the embedding row could not be dequantized";
            return false;
        }
        k::qsa_step_fill(h_step_ + (size_t) t * k::kStepCount, pos + t, qs);
        for (int64_t h = 0; h < NH; ++h) h_pos_[(size_t) (t * NH + h)] = (int32_t) (pos + t);
        h_pos_[(size_t) (opt_.max_t * (NH + qs.n_head_kv) + t)] = (int32_t) (pos + t);   // a token's own (MiniMax-M3)
        int32_t* pk = h_pos_ + (size_t) opt_.max_t * NH;
        for (int64_t h = 0; h < qs.n_head_kv; ++h) pk[(size_t) (t * qs.n_head_kv + h)] = (int32_t) (pos + t);
    }
    if (q4_ && !q4_rows(tokens, T, pos, err)) return false;   // XeMaya, Qwen 4: the tokens, the PLE's rows
    return true;
}

bool PlainModel::launch_serve(strata::gpu::Graph* g, std::vector<strata::gpu::Graph*>& segs, int64_t rings,
                              const int64_t* layers, int T, std::string& err) {
    if (dense_) {   // no rings to answer: the window's graph alone
        if (strata::gpu::graph_launch(g, cs_)) return true;
        err = std::string("plain model: launch: ") + strata::gpu::last_error();
        return false;
    }
    if (direct_) {   // XeMaya: the experts planned on the GPU: the graph alone, then the host's counts of its routing
        if (!strata::gpu::graph_launch(g, cs_) || !strata::gpu::stream_sync(cs_)) {
            err = std::string("plain model: launch: ") + strata::gpu::last_error();
            return false;
        }
        direct_account(layers, rings, T);
        return true;
    }
    win_.reset();
    const bool seg = win_.segmented();
    if (!strata::gpu::graph_launch(seg ? segs[0] : g, cs_)) {
        err = std::string("plain model: launch: ") + strata::gpu::last_error();
        return false;
    }
    (void) strata::gpu::stream_idle(cs_);
    std::vector<int> grps((size_t) rings, 0), tbs((size_t) rings, 0), ns((size_t) rings, T);
    if (seg) win_.set_segments(&segs);
    return win_.serve(rings, layers, grps.data(), tbs.data(), ns.data(), &PlainModel::pool_fn, this, cs_, err);
}

bool PlainModel::forward(const int32_t* tokens, int T, int64_t pos, int32_t* out, float* logits, std::string& err,
                         bool defer) {
    if (T < 1 || T > opt_.max_t || pos < 0 || pos + T > opt_.max_cells) {
        err = "plain model: the window is out of range";
        return false;
    }
    if (lb_ != 0) {
        err = "plain model: this engine holds a segment of the model: its windows come over the link";
        return false;
    }
    const bool ok = forward_from(tokens, T, pos, nullptr, out, logits, err, defer);
    if (ok && h_q4tr_ != nullptr) q4_trace_dump(T, pos);   // XeMaya: XEMAYA_Q4_TRACE
    return ok;
}

bool PlainModel::segment_forward(const int32_t* tokens, int T, int64_t pos, const float* rows, int32_t* out,
                                 float* logits, std::string& err, bool defer) {
    if (T < 1 || T > opt_.max_t || pos < 0 || pos + T > opt_.max_cells || lb_ == 0 || rows == nullptr) {
        err = "plain model: the segment's window is out of range";
        return false;
    }
    return forward_from(tokens, T, pos, rows, out, logits, err, defer);
}

// XeMaya: the link is down at the start of a sequence: the worker ended the old one when the link broke, so a new
// link starts clean.  Inside a sequence a broken link is the request's error (the caller starts over).
bool PlainModel::remote_ready(int64_t pos, std::string& err) {
    if (!remote_err_.empty()) { err = remote_err_; return false; }
    if (remote_->connected()) return true;
    if (pos != 0) {
        err = "plain model: the link to the remote segment at " + remote_->address() + " is down";
        return false;
    }
    if (!remote_->reconnect(err) || !remote_->reset(err) || !remote_->sampler(remote_sampler_, err)) return false;
    std::fprintf(stderr, "strata plain: the remote segment at %s is back\n", remote_->address().c_str());
    return true;
}

bool PlainModel::forward_from(const int32_t* tokens, int T, int64_t pos, const float* hand_in, int32_t* out,
                              float* logits, std::string& err, bool defer) {
    if (remote_ != nullptr && !remote_ready(pos, err)) return false;
    const float* hand = hand_in;   // each stage's rows to the next
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->stage_forward(tokens, T, pos, hand, err, defer)) return false;
        hand = st->h_hand_;
    }
    PlainModel& t = tail();
    if (remote_ != nullptr)   // the blocks after this engine's, the head and the picks: over the link
        return remote_->forward(tokens, T, pos, hand, defer, out, logits, err);
    if (!t.last()) {
        err = "plain model: this engine's blocks end before the model's and no remote segment takes the rest";
        return false;
    }
    const OnDevice on(t.dev_);
    for (int i = 0; i < T; ++i) out[i] = ((volatile int32_t*) t.h_out_)[i];
    if (logits != nullptr && !strata::gpu::copy(logits, t.logits_, (size_t) T * (size_t) n_vocab_ * 4)) {
        err = "plain model: reading the logits failed";
        return false;
    }
    t.last_T_ = T;
    t.mtp_h_set_ = false;
    return true;
}

bool PlainModel::stage_forward(const int32_t* tokens, int T, int64_t pos, const float* hand_in, std::string& err,
                               bool defer) {
    // XEMAYA_DECODE_PROFILE=1: a direct stage's windows without a graph, their parts timed (dprof)
    static const bool decode_profile = std::getenv("XEMAYA_DECODE_PROFILE") != nullptr;
    dprof_on_ = decode_profile && direct_ && (ds_ || q4_);
    if (!(dprof_on_ || record(T, false, err)) || !settle_window(err) || !stage(tokens, T, pos, err, first())) return false;
    if (hand_in != nullptr) std::memcpy(h_in_, hand_in, (size_t) T * (size_t) hand_w_ * 4);
    if (route_bonus_host_ != nullptr)   // XeMaya experiment (cache-route): the experts in VRAM as the window starts
        for (int64_t i = 0; i < route_bonus_entries_ && i < (int64_t) res_.size(); ++i)
            route_bonus_host_[i] = res_[(size_t) i] >= 0 ? route_bonus_value_ : 0.0f;
    pcie_probe_before();
    const double pool0 = disp_.ms_plan + disp_.ms_actq + disp_.ms_jobs + disp_.ms_run;
    const double dt0[4] = {disp_.ms_plan, disp_.ms_actq, disp_.ms_jobs, disp_.ms_run};   // STRATA_GLM_DECODE_TIMING
    const int64_t dt_j0 = disp_.multi_misses, dt_e0 = disp_.experts;
    // while the form is timed, the one-row windows take the two in turns (the same tokens either way)
    const bool timing = eager_ == -1 && T == 1;
    const bool eager = eager_ == 1 || (timing && (eager_trial_ & 1) != 0);
    const auto t0 = std::chrono::steady_clock::now();
    if (dprof_on_) {
        if (!run_window(T, false, err) || !strata::gpu::stream_sync(cs_)) return false;
        direct_account(moe_local_.data(), moe_trunk_, T);
    } else if (!(eager ? run_window(T, false, err)
                       : launch_serve(exec_[(size_t) T], segs_[(size_t) T], moe_trunk_, moe_local_.data(), T, err)))
        return false;
    if (last()) {
        k::SamplerParams sp = sampler_;
        sp.counter = (uint64_t) pos;   // row t's draw: position pos + t
        k::sample_tokens(logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs_);
    }
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("plain model: the window: ") + strata::gpu::last_error();
        return false;
    }
    const double win_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (pregate_.enabled && pregate_.counting) pregate_count(T);
    // one window of each to warm up, then 4 of each counted: the two differ by a tenth (above), and every window
    // timed in the slower form costs the decode (RX 9060 XT: 3 ms each, 20 windows were 1% of 128 tokens)
    if (timing) {
        if (eager_trial_ >= 2) eager_ms_[eager_trial_ & 1] += win_ms;
        if (++eager_trial_ == 10) {
            eager_ = eager_ms_[1] < eager_ms_[0] ? 1 : 0;
            std::fprintf(stderr, "strata plain: the decode windows %s (timed: %.2f ms with a graph, %.2f ms without)\n",
                         eager_ == 1 ? "without a graph" : "with a graph", eager_ms_[0] / 4, eager_ms_[1] / 4);
        }
    }
    pcie_probe_after(win_ms, T);
    if (disp_.failed) {
        err = std::string("plain model: the CPU experts: ") + (disp_.fail ? disp_.fail : "failed");
        return false;
    }
    pool_ms_ += disp_.ms_plan + disp_.ms_actq + disp_.ms_jobs + disp_.ms_run - pool0;
    win_ms_ += win_ms;
    ++windows_;
    // XeMaya experiment (b60-decode-timing): STRATA_GLM_DECODE_TIMING=1 prints, every 32 windows of more than one row
    // (the drafts' checks), where a window's host time went: the CPU experts' dispatch sections (plan, act queue,
    // jobs, run), the rest (the GPU's work the host waits for), the CPU's jobs and layers a window.
    if (static const bool dt = std::getenv("STRATA_GLM_DECODE_TIMING") != nullptr; dt && T > 1) {
        struct Acc { double win = 0, plan = 0, actq = 0, jobs = 0, run = 0; int64_t n = 0, nj = 0, nl = 0, ex = 0; };
        static Acc a;
        a.win += win_ms;
        a.plan += disp_.ms_plan - dt0[0]; a.actq += disp_.ms_actq - dt0[1];
        a.jobs += disp_.ms_jobs - dt0[2]; a.run += disp_.ms_run - dt0[3];
        a.nj += disp_.multi_misses - dt_j0; a.nl += disp_.layers; a.ex += disp_.experts - dt_e0;
        if (++a.n == 32) {
            const double n = (double) a.n, cpu = a.plan + a.actq + a.jobs + a.run;
            std::fprintf(stderr, "decode-timing T %d win %.2f ms | cpu plan %.2f actq %.2f jobs %.2f run %.2f "
                                 "(all %.2f) | rest %.2f | CPU jobs %.1f layers %.1f routed %.1f a window\n",
                         T, a.win / n, a.plan / n, a.actq / n, a.jobs / n, a.run / n, cpu / n, (a.win - cpu) / n,
                         (double) a.nj / n, (double) a.nl / n, (double) a.ex / n);
            a = Acc{};
        }
    }

    return defer || after_rows(T, pos, err);
}

bool PlainModel::after_rows(int rows, int64_t pos0, std::string& err) {
    tokens_since_adapt_ += rows;
    if (disp_.usage.empty()) return true;
    add_route_rows(disp_.usage, disp_.route_rec, trunk_layers_, spec_.n_expert, opt_.max_t, spec_.n_expert_used, rows);
    if (this == root_ && adapt_auto_) adapt_rows_ += rows;
    if (this == root_ && adapt_auto_ && adapt_rows_ >= kAdaptDecideAt) {   // the whole chain's windows
        adapt_auto_ = false;
        double pool = 0, win = 0;
        for (PlainModel* st : chain()) {
            pool += st->pool_ms_;
            win += st->win_ms_;
        }
        // the experts the GPU does not hold are read from the files, some or all (no RAM copy, or one that does not
        // hold them all): a swap's blob is a file read too, and the period stays.  llm-jp-4.1 Q4_K_M at 20 GB of RAM
        // and 8 GB of VRAM on the B70 (2026-10-26, the pool's share 0.81): every 16 tokens 23.8 tok/s, every 4 20.1.
        int64_t pairs = 0, on_gpu = 0;
        for (PlainModel* st : chain()) {
            pairs += (int64_t) st->res_.size();
            on_gpu += (int64_t) std::count_if(st->res_.begin(), st->res_.end(), [](int32_t r) { return r >= 0; });
        }
        const bool from_files = !in_ram_ && (complement_ == nullptr || !complement_->complement_ready() ||
                                             complement_->resident_count() < pairs - on_gpu);
        // llm-jp-4.1 (qwen3moe) keeps every 16 tokens: after its 16K prompt on the B70 (8 GiB, the profile, 3 runs
        // each, 2026-10-26) every 4 tokens decoded 31.7 / 31.9 / 40.7 tok/s against 42.5 / 42.7 / 42.5 at 16 (the
        // engine before these rounds: 43.3 / 43.2 / 42.9); the counts the prompt seeded decay away 4 times as fast
        // a token, and scaling the decay to the period gave 36.3-37.9
        const double share = win > 0.0 ? pool / win : 0.0;
        if (spec_.arch == ModelArch::Qwen3Moe)
            std::fprintf(stderr, "strata plain: adaptive tier every %lld tokens: the CPU pool took %.0f%% of the verify "
                                 "windows, and this model keeps the period (--adapt-every sets it)\n",
                         (long long) adapt_period_, 100.0 * share);
        else
            set_adapt_period(auto_adapt_period(share, adapt_period_, from_files, "strata plain"));
    }
    // a round at fixed positions of the text (window-invariant swaps, #152), a layer split's stages in turn
    // (adapt_phase_), so that one's copies land before the next's
    const int64_t period = root_->adapt_period_;
    if (period > 0 && (pos0 + rows + adapt_phase_) / period != (pos0 + adapt_phase_) / period && !adapt(err)) return false;
    ram_adapt();
    return true;
}

void PlainModel::set_adapt_period(int64_t period) {
    adapt_period_ = period;
    for (size_t i = 0; i < next_.size(); ++i)
        next_[i]->adapt_phase_ = (int64_t) (i + 1) * std::max<int64_t>(period, 1) / (int64_t) (next_.size() + 1);
}

// STRATA_RAM_ADAPT, as generate.cpp: the RAM copy is chosen once, at load, so an expert it does not hold is read from
// the file every time the conversation routes to it.  With this, between windows and while no adaptive round's copies
// are in flight (they read the RAM copy), experts the windows keep routing to (decayed count 2 or more) take the places
// of experts of their layer that are not routed to (below 0.5), up to 4 pairs per layer, the largest difference first;
// out of a stage buffer when the incoming one is still there, else up to n of them with one blob read each, on this
// thread (ram_adapt_round).  One GPU only: a layer split's stages share the copy.
void PlainModel::ram_adapt() {
    static const int n = [] {
        const char* e = std::getenv("STRATA_RAM_ADAPT");
        return e != nullptr ? std::max(0, (int) std::strtol(e, nullptr, 10)) : 0;
    }();
    if (n <= 0 || complement_ == nullptr || !complement_->complement_ready() || disp_.usage.empty() ||
        !next_.empty() || root_ != this || !pending_.empty() || windows_ < 2)
        return;
    ram_adapt_round(disp_.usage.data(), res_.data(), n_moe_, spec_.n_expert, *complement_, n);
}

// The decode's PCIe share, measured: whether the GPU reading a share of the missed experts over PCIe beats the CPU
// computing them all depends on more than the start's times (pcie_split_m): with llm-jp-4.1 Q4_K_M's 4.6 MB experts at
// 6 GB on the B70 decode went 35.8 -> 32.9 tok/s with it, with GLM-5.3-Flash UD-IQ3_XXS's 8.5 MB ones 9.16 -> 9.46
// (2026-10-19).  So the first windows take it on and off in blocks of kBlock, kRounds times each, and the faster time a
// token stays.
namespace {
constexpr int kPcieBlock = 8, kPcieRounds = 3;
}

void PlainModel::pcie_probe_before() {
    if (pcie_probe_ < 0) return;
    disp_.pcie_num = (pcie_probe_ / kPcieBlock) % 2 == 0 ? 256 : 0;
}

void PlainModel::pcie_probe_after(double ms, int T) {
    if (pcie_probe_ < 0) return;
    const int on = (pcie_probe_ / kPcieBlock) % 2 == 0 ? 1 : 0;
    pcie_probe_ms_[on] += ms;
    pcie_probe_tok_[on] += T;
    if (++pcie_probe_ < 2 * kPcieBlock * kPcieRounds) return;
    const double a = pcie_probe_ms_[1] / (double) std::max<int64_t>(pcie_probe_tok_[1], 1);
    const double b = pcie_probe_ms_[0] / (double) std::max<int64_t>(pcie_probe_tok_[0], 1);
    disp_.pcie_num = a <= b ? 256 : 0;
    pcie_probe_ = -1;
    std::fprintf(stderr, "strata plain: the decode's PCIe share: %.2f ms a token with it, %.2f without: %s\n", a, b,
                 a <= b ? "on" : "off");
}

bool PlainModel::mtp_run(int T, const int32_t* tokens, int64_t pos, int32_t* draft, std::string& err) {
    q4_in_mtp_ = q4_;   // XeMaya, Qwen 4: the MTP layer's rows keep the trunk's tokens by position
    const bool staged = record(T, true, err) && stage(tokens, T, pos, err);   // the swaps: settle_window
    q4_in_mtp_ = false;
    if (!staged) return false;
    const int64_t ml = n_moe_ - 1;
    if (!(eager_ == 1 ? run_window(T, true, err)
                      : launch_serve(mexec_[(size_t) T], msegs_[(size_t) T], 1, &ml, T, err)))
        return false;
    k::SamplerParams sp;   // the drafts are greedy
    sp.greedy = true;
    sp.temperature = 0.0f;
    const int nv = (int) (dhead_ != nullptr ? n_dvocab_ : n_vocab_);
    k::sample_tokens(logits_, 1, nv, nullptr, 0, sp, m_out_, cs_);
    if (opt_.spec_window != "all") k::row_top_prob(logits_, 1, nv, m_out_, m_prob_, cs_);   // for the window rule
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("plain model: the MTP layer: ") + strata::gpu::last_error();
        return false;
    }
    if (disp_.failed) {
        err = std::string("plain model: the CPU experts: ") + (disp_.fail ? disp_.fail : "failed");
        return false;
    }
    *draft = ((volatile int32_t*) h_out_)[0];
    if (dhead_ != nullptr) *draft = *draft >= 0 && *draft < n_dvocab_ ? dvocab_[(size_t) *draft] : -1;
    if (h_prob_ != nullptr) dprob_.push_back(opt_.spec_window != "all" ? ((volatile float*) h_prob_)[0] : 1.0f);
    return true;
}

bool PlainModel::draft_more(int n) const {
    if (n < 1 || n > (int) dprob_.size()) return true;
    if (opt_.spec_window == "auto") return policy_.mtp_extend(dprob_.data(), n, n_snap_ + 1);
    if (opt_.spec_window == "min-p") return dprob_[(size_t) n - 1] >= (float) opt_.spec_min_p;
    return true;
}

bool PlainModel::mtp_chain(int want, int64_t pos, std::string& err) {
    // each step reads the draft before it at the next position, and the previous step's normed row (mtp_h_)
    while ((int) drafts_.size() < want && draft_more((int) drafts_.size())) {
        int32_t d = -1;
        const int64_t p = pos + (int64_t) drafts_.size() - 1;
        if (p >= opt_.max_cells) return true;
        if (!mtp_run(1, &drafts_.back(), p, &d, err)) return false;
        drafts_.push_back(d);
    }
    return true;
}

bool PlainModel::spec_start(int32_t first, int64_t pos, std::string& err) {
    if (!next_.empty()) {   // the MTP layer is the last stage's
        const OnDevice on(tail().dev_);
        return tail().spec_start(first, pos, err);
    }
    drafts_.clear();
    dprob_.clear();
    cur_ = first;
    cur_pos_ = pos;
    if (!has_mtp_ || n_snap_ < 1) return true;
    // the trunk's row before `first`: prompt() leaves it in mtp_h_, a window in hn_
    // (XeMaya, Qwen 4: the trunk's streams before the output mixer, xw_, hand_w_ floats a row)
    const float* trunk = q4_ ? xw_ : hn_;
    const size_t hw = q4_ ? (size_t) hand_w_ : (size_t) spec_.n_embd;   // (GLM hands on 4 streams, its MTP reads hn_)
    if (!mtp_h_set_ && !strata::gpu::copy(mtp_h_, trunk + (size_t) (last_T_ - 1) * hw, hw * 4)) {
        err = "plain model: the MTP layer's input";
        return false;
    }
    if (pos >= opt_.max_cells) return true;
    int32_t d = -1;
    if (!mtp_run(1, &first, pos, &d, err)) return false;
    drafts_.push_back(d);
    return mtp_chain(n_snap_, pos + 1, err);
}

bool PlainModel::spec_step(const std::vector<int32_t>& stop, int64_t limit, int32_t* emitted, int& n_emit, float* logits,
                           std::string& err, const int32_t* follow) {
    if (!next_.empty()) {   // the drafts are the last stage's; its window goes through every stage (root_->forward)
        const OnDevice on(tail().dev_);
        return tail().spec_step(stop, limit, emitted, n_emit, logits, err, follow);
    }
    n_emit = 0;
    if (cur_ < 0) { err = "plain model: spec_step before spec_start"; return false; }
    // the window: the pending token and the drafts that fit the context and the limit
    int nd = (int) std::min<int64_t>({(int64_t) drafts_.size(), limit - 1, opt_.max_cells - cur_pos_ - 1});
    nd = std::max(nd, 0);
    // the window rule (--spec-window) over the drafts' probabilities
    float probs[strata::spec::DraftPolicy::kMaxT + 1] = {};
    for (int j = 0; j < nd && j < (int) dprob_.size() && j < strata::spec::DraftPolicy::kMaxT; ++j) probs[j] = dprob_[(size_t) j];
    policy_.set_context(cur_pos_);   // STRATA_SPEC_COST: the round costs of this context length
    if (opt_.spec_window == "auto") nd = std::min(nd, policy_.mtp_window(probs, n_snap_ + 1) - 1);
    else if (opt_.spec_window == "min-p") {
        int keep = 0;
        while (keep < nd && probs[keep] >= (float) opt_.spec_min_p) ++keep;
        nd = keep;
    }
    int32_t win[k::cpu::MAXT];
    int32_t out[k::cpu::MAXT];
    win[0] = cur_;
    for (int i = 0; i < nd; ++i) win[i + 1] = drafts_[(size_t) i];
    const int T = nd + 1;
    const auto t0 = std::chrono::steady_clock::now();
    if (!root_->forward(win, T, cur_pos_, out, logits, err, true)) return false;
    const auto t1 = std::chrono::steady_clock::now();
    spec_ms_check_ += std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (follow != nullptr)   // --spec-follow: the continuation in place of the window's picks
        for (int j = 0; j < T; ++j) out[j] = follow[j];
    // accepted: the drafts the window's own picks agree with, up to the first stop token among the emitted
    int n = 0;
    while (n < nd && out[n] == win[n + 1]) ++n;
    for (int j = 0; j < n; ++j)
        if (std::find(stop.begin(), stop.end(), out[j]) != stop.end()) { n = j; break; }
    ++spec_windows_;
    spec_drafted_ += nd;
    spec_accepted_ += n;
    for (PlainModel* st : root_->chain()) {   // the rows the window keeps: the accepted drafts and the token after them
        const OnDevice on(st->dev_);
        if (!st->after_rows(n + 1, cur_pos_, err)) return false;
    }
    if (opt_.spec_window == "auto") policy_.observe_mtp_drafts(probs, T, n);
    for (int j = 0; j <= n; ++j) emitted[j] = out[j];
    n_emit = n + 1;
    // the recurrent states back to the last accepted row's (the attention's later cells are rewritten in turn)
    if (n < T - 1 && !root_->rollback(n, err)) return false;
    // the MTP layer catches up over the accepted rows (row t: the window's trunk row t and the token after it), whose
    // last row drafts the token after the new pending one; then the chain
    const int64_t pos = cur_pos_;
    cur_ = out[n];
    cur_pos_ = pos + n + 1;
    drafts_.clear();
    dprob_.clear();
    // the round's time (the window, the rollback, the drafts) for the window rule's costs, once the drafts are made
    auto observe = [&] {
        if (opt_.spec_window == "auto")
            policy_.observe(false, T, n, 0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    };
    if (cur_pos_ >= opt_.max_cells) { observe(); return true; }
    if (!strata::gpu::copy_async(mtp_h_, q4_ ? xw_ : hn_,
                                 (size_t) (n + 1) * (q4_ ? (size_t) hand_w_ : (size_t) spec_.n_embd) * 4, cs_)) {
        err = std::string("plain model: the MTP layer's input: ") + strata::gpu::last_error();
        return false;
    }
    int32_t d = -1;
    if (!mtp_run(n + 1, out, pos + 1, &d, err)) return false;
    drafts_.push_back(d);
    const bool ok = mtp_chain(n_snap_, cur_pos_ + 1, err);
    spec_ms_draft_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    observe();
    return ok;
}

bool PlainModel::rollback(int n, std::string& err) {
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        for (size_t g = 0; g < st->gdn_state_.size(); ++g)
            if (st->gdn_state_[g] != nullptr &&
                (!strata::gpu::copy_async(st->gdn_state_[g], st->gdn_snap_[g][(size_t) n], st->state_bytes_, st->cs_) ||
                 !strata::gpu::copy_async(st->gdn_conv_[g], st->conv_snap_[g][(size_t) n], st->conv_bytes_, st->cs_))) {
                err = std::string("plain model: restoring the recurrent states: ") + strata::gpu::last_error();
                return false;
            }
    }
    return true;
}

// One of `layer`'s free slots takes `expert`, read from the expert source (blocking: between windows, or at load).
bool PlainModel::fill_slot(int64_t layer, int32_t expert, std::string& err) {
    auto& f = free_[(size_t) layer];
    if (f.empty()) { err = "plain model: no free slot in the layer"; return false; }
    const int32_t slot = f.back();
    if (!src_->copy_blob(layer, expert, fill_tmp_) ||
        !cache_.fill_slot_blocking(slot, fill_tmp_, err, (int64_t) k::cpu::expert_layout().blob_bytes(layer))) {
        if (err.empty()) err = "plain model: an expert could not be read for the VRAM tier";
        return false;
    }
    f.pop_back();
    res_[(size_t) (layer * spec_.n_expert + expert)] = slot;
    return true;
}

bool PlainModel::fill_slots(const std::vector<BatchFill>& batch, std::string& err) {
    if (batch.empty()) return true;
    const auto& lay = k::cpu::expert_layout();
    const size_t n = batch.size();
    std::vector<int64_t> layers(n), experts(n);
    std::vector<uint8_t*> dst(n);
    std::vector<uint8_t> ok(n, 0);
    for (size_t i = 0; i < n; ++i) {
        layers[i] = batch[i].layer;
        experts[i] = batch[i].expert;
        dst[i] = fill_batch_ + i * lay.max_blob;
    }
    src_->read_blobs(layers.data(), experts.data(), (int64_t) n, dst.data(), ok.data());
    bool queued = false;
    for (size_t i = 0; i < n; ++i) {
        const int64_t bytes = (int64_t) lay.blob_bytes(batch[i].layer);
        // one the source did not read this way: as fill_slot, through fill_tmp_
        const bool done = ok[i] ? cache_.fill_slot_queued(batch[i].slot, dst[i], err, bytes)
                                : src_->copy_blob(batch[i].layer, batch[i].expert, fill_tmp_) &&
                                      cache_.fill_slot_blocking(batch[i].slot, fill_tmp_, err, bytes);
        if (!done) {
            if (err.empty()) err = "plain model: an expert could not be read for the VRAM tier";
            return false;
        }
        queued = queued || ok[i];
    }
    if (queued && !cache_.sync_queued(err)) return false;   // the buffers are read again by the next batch
    for (const BatchFill& b : batch) res_[(size_t) (b.layer * spec_.n_expert + b.expert)] = b.slot;
    return true;
}

bool PlainModel::save_profile(const std::string& path, std::string& err) const {
    if (dense_) { err = "plain model: a dense model has no experts to profile"; return false; }
    const int64_t L = n_moe_, E = spec_.n_expert;
    std::vector<uint8_t> resident((size_t) (L * E), 0);
    std::vector<double> heat = heat_;
    for (size_t i = 0; i < res_.size(); ++i) resident[i] = res_[i] >= 0;
    for (const auto& st : next_)   // every stage's tier and counts (each counts its own layers)
        for (size_t i = 0; i < resident.size(); ++i) {
            resident[i] = resident[i] || st->res_[i] >= 0;
            heat[i] += st->heat_[i];
        }
    return write_expert_profile(path, L, E, rank_learned_profile(L, E, resident, heat, prior_), err);
}

// XeStrata's adaptive tier (generate.cpp's `adapt`): per MoE layer, a missing expert routed at least twice (decayed
// counts) replaces the least-routed resident one when it leads by 1.5, or takes a free slot; at most adapt_swaps a
// round, the largest gains first; then the counts decay.  Runs between windows, so no window reads a slot it changes.
bool PlainModel::adapt(std::string& err, int64_t max_swaps, int64_t max_evict) {
    const OnDevice here(dev_);   // XeMaya #4: this stage's GPU is the current one (the swaps' host USM test reads it)
    const int64_t L = n_moe_, E = spec_.n_expert;
    // with a layer split the stages share the RAM copy's exchange buffers, and a commit takes every staged exchange:
    // the other stages' copies land first (their rounds come a few windows apart, so they have as a rule)
    for (PlainModel* st : root_->chain())
        if (st != this && !st->pending_.empty()) {
            const OnDevice on(st->dev_);
            if (!st->settle_swaps(true, err)) return false;
        }
    if (!settle_swaps(max_swaps > 0, err)) return false;
    if (!pending_.empty()) return true;   // the last round's copies are still landing: no new round yet
    using Swap = TierSwap;   // out < 0: a free slot
    std::vector<Swap> swaps = choose_swaps(
        disp_.usage.data(), res_.data(), L, E, opt_.adapt_min_gain,
        [&](int64_t l) { return (int64_t) free_[(size_t) l].size(); }, [](int64_t, int32_t) { return false; });
    // with the RAM copy of what VRAM does not hold (complement_), an expert evicted for one the RAM has goes back into
    // the RAM in its place through an exchange buffer; past the buffers it would be read from the files from then on
    // while the one that came in is held twice, so such a swap waits for a round with room.  The round after a prompt
    // (up to 2,048 swaps against 96 buffers) sent most of GLM-5.3-Flash's profiled tier to the drive: decode 9.5 tok/s
    // against 13.4 without that round (B70, UD-IQ3_XXS, 2026-10-20); all the experts in RAM, nothing is lost.
    if (complement_ != nullptr) {
        int64_t room = complement_->exchange_capacity();
        swaps.erase(std::remove_if(swaps.begin(), swaps.end(), [&](const Swap& w) {
                        if (w.out < 0 || !complement_->has_resident(w.layer, w.in) ||
                            complement_->has_resident(w.layer, w.out))
                            return false;
                        return room-- <= 0;
                    }),
                    swaps.end());
    }
    // and at most adapt_mib_per_token of copies for each token the windows read since the last round: the copies share
    // the RAM's bandwidth with the missed experts the CPU and PCIe read
    const uint64_t blob = k::cpu::expert_layout().max_blob;
    const int64_t budget = blob > 0 && opt_.adapt_mib_per_token > 0
                               ? (int64_t) (((uint64_t) opt_.adapt_mib_per_token << 20) * (uint64_t) tokens_since_adapt_ / blob)
                               : opt_.adapt_swaps;
    tokens_since_adapt_ = 0;
    const int64_t cap = max_swaps > 0 ? max_swaps : std::min<int64_t>(opt_.adapt_swaps, std::max<int64_t>(budget, 1));
    if (max_evict >= 0) {
        int64_t evict = max_evict;
        swaps.erase(std::remove_if(swaps.begin(), swaps.end(), [&](const Swap& w) { return w.out >= 0 && evict-- <= 0; }),
                    swaps.end());
    }
    if ((int64_t) swaps.size() > cap) swaps.resize((size_t) cap);
    // the RAM tier of what VRAM does not hold: an evicted expert goes back into the RAM copy, in the place of the one
    // that comes in (FileExpertSource's exchanges), read back from its slot before the slot is written; the copy
    // keeps it from the exchange buffer until the new one has landed (settle_swaps commits them)
    if (complement_ != nullptr &&
        !resident_stage_swaps(*complement_, res_, E, swaps, [&](int32_t) { return SwapHome{&cache_, swap_cs_, dev_}; })) {
        err = std::string("plain model: the adaptive tier's copy back: ") + strata::gpu::last_error();
        return false;
    }
    // XeMaya: the round after a prompt: its fills from the files in batches (fill_slots)
    std::vector<BatchFill> batch;
    if (fill_batched_ && fill_batch_ == nullptr &&
        !strata::gpu::alloc_host(&fill_batch_, (size_t) kFillBatch * (size_t) k::cpu::expert_layout().max_blob))
        fill_batch_ = nullptr;   // no pinned room: one at a time
    const bool batched = fill_batched_ && fill_batch_ != nullptr;
    for (const Swap& w : swaps) {
        if (w.out < 0) {
            if (free_[(size_t) w.layer].empty()) continue;
        } else {   // the evicted expert's slot becomes the layer's free one, which the fill takes
            const int32_t slot = res_[(size_t) (w.layer * E + w.out)];
            res_[(size_t) (w.layer * E + w.out)] = -1;
            free_[(size_t) w.layer].push_back(slot);
        }
        // from the pinned RAM copy on the copy stream, beside the next windows: the evicted expert is out of the plan
        // already, and the new one goes in once the copy is done (settle_swaps); else read into a slot and wait
        // XeMaya (#4 hardening): asynchronously only from memory the copy engine may read - this GPU's host USM, or a
        // range registered on this GPU.  registered_on (some registration exists) let through a blob outside every
        // registration: an unstaged source's file mapping (experts.bin), pageable memory the kernel may reclaim during
        // the copy.  Such a blob takes the pinned staging path (fill_slot(s)): the CPU reads the mapping, the copy
        // engine pinned memory only.  (A GGUF source is staged: its other blobs are transient and staged already.)
        // Host USM counts only where this GPU's runtime owns it (gpu::kernels_read_host): another GPU's host USM is
        // an unknown pointer to this GPU's context unless registered on it.  XEMAYA_SWAP_ASYNC=0 sends every swap
        // through the staging path (a diagnostic for #4: whether the copy engine's reads from RAM are involved).
        static const bool async_ok = [] {
            const char* v = std::getenv("XEMAYA_SWAP_ASYNC");
            return v == nullptr || std::strcmp(v, "0") != 0;
        }();
        const uint8_t* hb = src_->transient(w.layer, w.in) ? nullptr : src_->blob(w.layer, w.in);
        const size_t hb_bytes = (size_t) k::cpu::expert_layout().blob_bytes(w.layer);
        if (async_ok && hb != nullptr &&
            (strata::gpu::kernels_read_host(hb) || (dev_ >= 0 && src_->copy_registered(dev_, hb, hb_bytes)))) {
            auto& f = free_[(size_t) w.layer];
            const int32_t slot = f.back();
            if (!strata::gpu::copy_async(cache_.device_slot(slot), hb, hb_bytes,
                                         swap_cs_)) {
                err = std::string("plain model: the adaptive tier's copy: ") + strata::gpu::last_error();
                return false;
            }
            f.pop_back();
            pending_.push_back({w.layer, w.in, slot});
        } else if (batched) {   // the slot fill_slot would take, filled with its batch
            auto& f = free_[(size_t) w.layer];
            if (f.empty()) { err = "plain model: no free slot in the layer"; return false; }
            batch.push_back({w.layer, w.in, f.back()});
            f.pop_back();
            if ((int) batch.size() == kFillBatch) {
                if (!fill_slots(batch, err)) return false;
                batch.clear();
            }
        } else if (!fill_slot(w.layer, w.in, err)) {
            return false;
        }
        ++swaps_total_;
    }
    if (!fill_slots(batch, err)) return false;
    pending_age_ = 0;
    if (!pending_.empty() && !strata::gpu::event_record(swap_ev_, swap_cs_)) {
        err = std::string("plain model: the adaptive tier's copies: ") + strata::gpu::last_error();
        return false;
    }
    for (float& v : disp_.usage) v *= opt_.adapt_decay;
    return true;
}

// 3 windows, not Qwen3.8-Flash-Next's 2: a draft's MTP run and the drafts' head between two verify windows are short
// here, and at 2 the window waited for the copies.  RTX 4070, Ornith-1.5 Q6_K (256 tokens, 2026-10-26): 2 windows
// 84.9-86.8 tok/s, 3 90.2-91.3, the copies taken as soon as they landed (before C7, not reproducible) 90.3; Qwen3.6
// UD-Q4_K_XL in 8 GB of the B70 and llm-jp-4.1 equal at 3 with the prompt's round below (92.9 and 37.5 tok/s).
constexpr int kPlainAdaptLag = 3;

bool PlainModel::settle_window(std::string& err) {
    if (pending_.empty()) return settle_swaps(false, err);   // a round of blocking fills: its exchanges commit
    return ++pending_age_ < adapt_lag(kPlainAdaptLag) || settle_swaps(true, err);
}

bool PlainModel::settle_swaps(bool wait, std::string& err) {
    if (pending_.empty()) {   // a round of blocking fills: their copies have landed
        if (complement_ != nullptr) complement_->commit_exchanges();
        return true;
    }
    if (wait ? !strata::gpu::event_sync(swap_ev_) : !strata::gpu::event_query(swap_ev_)) {
        if (!wait) return true;
        err = std::string("plain model: the adaptive tier's copies: ") + strata::gpu::last_error();
        return false;
    }
    for (const PendingSwap& p : pending_) res_[(size_t) (p.layer * spec_.n_expert + p.expert)] = p.slot;
    pending_.clear();
    if (complement_ != nullptr) complement_->commit_exchanges();
    return true;
}

}  // namespace strata::core
