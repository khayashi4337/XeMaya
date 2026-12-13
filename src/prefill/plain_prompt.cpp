// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// src/prefill/plain_prompt.cpp - PlainModel::prompt: a plain model's prompt in chunks of batched products.
//
// The block of plain_model.cpp, T tokens at a time: every projection a matrix product of the chunk's rows by the weight
// dequantized to FP16 (Gemm::native), the GDN conv and recurrence walking the chunk inside their kernels (the prompt
// path's, kernels.hpp), and the routed experts grouped by expert - each expert's weights read once for all the tokens
// routed to it, from its VRAM slot or copied from RAM, dequantized to FP16 and multiplied in one grouped product per
// group of experts.  The norms with the rotation, the gate, the K/V append, the attention over every cell, the router
// and the combine are the decode's kernels, called over the chunk's rows.
//
// The state is left as the windows leave it: the GDN recurrent state and conv history (the same layouts), the K/V
// cells of the chunk's positions.  The decode then continues at the next position.
#include "strata/core/plain_model.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "strata/hybrid/segment.hpp"
#include "strata/core/expert_tier.hpp"

#include "strata/core/gpu.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/per_device.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/glm5.hpp"
#include "strata/kernels/iq_mmq.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/prompt_attn.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/minimax.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/swiglu_clamp.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/xmx_gemm.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/prefill/kernels.hpp"
#include "plain_prompt.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <tuple>
#include <vector>

namespace strata::core {

namespace k = strata::kernels;

namespace {

bool dense_int8_env() {   // STRATA_PLAIN_DENSE_MMQ=0: every dense product through Gemm::native
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PLAIN_DENSE_MMQ");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    return on;
}

}  // namespace


void PlainModel::prompt_gemm_free(PromptGemm* g) { delete g; }

PlainModel::PromptGemm& PlainModel::prompt_gemm() {
    if (!prompt_gemm_) {
        prompt_gemm_ = std::unique_ptr<PromptGemm, void (*)(PromptGemm*)>(new PromptGemm, &PlainModel::prompt_gemm_free);
        prompt_gemm_->gemm.init_external(cs_, pb_.gemm_scratch, pb_.gemm_elems);
        PromptGemm& g = *prompt_gemm_;
        // the copies on a stream of their own, but not through the first Level Zero adapter (the processor's own
        // graphics, plain_generate.cpp): there a product's wait on the copy stream's event hung now and then, about one
        // prompt in ten on the UHD 770, and none in 15 without it (llm-jp-4.1 Q4_K_M, 2026-10-19)
        const char* v2 = std::getenv("SYCL_UR_USE_LEVEL_ZERO_V2");
        if (v2 == nullptr || std::strcmp(v2, "0") != 0 ||
            strata::core::Runtime::get().device().get_backend() != sycl::backend::ext_oneapi_level_zero)
            g.xs = strata::gpu::stream_create();
        for (int h = 0; h < 2; ++h) {
            if (!strata::gpu::event_create(&g.ready[h])) g.ready[h] = nullptr;
            if (!strata::gpu::event_create(&g.used[h])) g.used[h] = nullptr;
        }
        // without them the copies stay on the compute stream, in order with the products
    }
    return *prompt_gemm_;
}

bool PlainModel::prompt_borrow(int64_t T, std::string& err) {
    if (!settle_swaps(true, err)) return false;   // the tier's copies may still be writing the slots lent below
    if (dense_) {   // no tier: the buffers of its own (open_dense), in even chunks of up to their length
        if (borrow_first_ >= 0 || prompt_dev_.at.empty() || prompt_dev_T_ < 1) {
            err = "plain prompt: no buffers for the prompt's chunks";
            return false;
        }
        const int64_t pieces = (T + prompt_dev_T_ - 1) / prompt_dev_T_;
        uint64_t db = 0, hb = 0;
        borrow_short_ = false;
        borrowed_res_.clear();
        borrow_first_ = 0;
        prompt_carve((T + pieces - 1) / pieces, pb_, nullptr, (uint8_t*) prompt_host_, db, hb, &prompt_dev_);
        PromptGemm& g = prompt_gemm();
        g.gemm.rebind(pb_.gemm_scratch, pb_.gemm_elems);
        g.identity = false;
        return true;
    }
    const int64_t L = n_moe_, E = spec_.n_expert, n = cache_.slots();   // the live slots (--vram-elastic's shrinks)
    const uint64_t* off = cache_.slot_offsets();
    if (borrow_first_ >= 0 || off == nullptr || L <= 0 || n < 2) { err = "plain prompt: no tier to borrow from"; return false; }
    // the chunk's device bytes from the tier's last slots: halved until they take at most the share lend_lowest
    // allows, within its last piece (the slots lie back to back only inside one)
    borrow_short_ = false;
    uint64_t db = 0, hb = 0;
    const int64_t want = T;
    int64_t first = n;
    const int64_t lowest = lend_lowest(n);
    const int64_t least = std::clamp<int64_t>(want, 1, 16);   // a prompt under 16 tokens: one chunk of its length
    for (;; T /= 2) {
        if (T < least) break;
        prompt_carve(T, pb_, nullptr, nullptr, db, hb);
        first = n;
        while (first > lowest && off[n] - off[first] < db) --first;
        if (off[n] - off[first] >= db) break;
    }
    // the buffers of their own when their chunk is no shorter than the borrowed one: no slot lent, prompt_return
    // gives back none
    if (!prompt_dev_.at.empty() && (T < least || std::min(want, prompt_dev_T_) >= T)) {
        const int64_t pieces = (want + prompt_dev_T_ - 1) / prompt_dev_T_;   // even chunks: no short last one
        T = (want + pieces - 1) / pieces;
        borrowed_res_.clear();
        borrow_first_ = n;
        prompt_carve(T, pb_, nullptr, (uint8_t*) prompt_host_, db, hb, &prompt_dev_);
        PromptGemm& g = prompt_gemm();
        g.gemm.rebind(pb_.gemm_scratch, pb_.gemm_elems);
        g.identity = false;
        return true;
    }
    if (T < least) {
        err = "plain prompt: the VRAM tier is too small for the prompt's buffers (" + std::to_string(least) +
              " tokens need " + std::to_string(db >> 20) + " MiB, the tier lends at most " +
              std::to_string((off[n] - off[lowest]) >> 20) + " MiB of its " + std::to_string(off[n] >> 20) + ")";
        borrow_short_ = true;
        return false;
    }
    borrowed_res_.clear();
    for (int64_t l = 0; l < L; ++l)
        for (int64_t e = 0; e < E; ++e) {
            int32_t& r = res_[(size_t) (l * E + e)];
            if (r >= first) {
                borrowed_res_.emplace_back((int32_t) l, (int32_t) e);
                r = -1;
            }
        }
    for (auto& f : free_) f.erase(std::remove_if(f.begin(), f.end(), [&](int32_t x) { return x >= first; }), f.end());
    borrow_first_ = first;
    prompt_carve(T, pb_, cache_.device_slot((int32_t) first), (uint8_t*) prompt_host_, db, hb);
    PromptGemm& g = prompt_gemm();
    g.gemm.rebind(pb_.gemm_scratch, pb_.gemm_elems);
    g.identity = false;   // the identity map is rewritten where the buffers now lie
    return true;
}

bool PlainModel::prompt_return(std::string& err) {
    const int64_t LS = (int64_t) moe_local_.size(), n = cache_.slots();
    if (dense_) borrow_first_ = -1;   // its own buffers: nothing to give back
    if (borrow_first_ < 0 || LS <= 0) return true;   // a borrow needs slots, and slots need MoE layers
    const auto& lay = k::cpu::expert_layout();
    if (!strata::gpu::stream_sync(cs_)) { err = std::string("plain prompt: ") + strata::gpu::last_error(); return false; }
    for (int64_t s = borrow_first_; s < n; ++s) free_[(size_t) slot_layer_[(size_t) s]].push_back((int32_t) s);
    borrow_first_ = -1;
    // the experts the prompt displaced, back into the slots: straight from pinned RAM, else through fill_slot
    for (const auto& [l, e] : borrowed_res_) {
        auto& f = free_[(size_t) l];
        if (f.empty()) break;
        const uint8_t* hb = src_->transient(l, e) ? nullptr : src_->blob(l, e);
        if (hb != nullptr && (strata::gpu::is_host_usm(hb) || (dev_ >= 0 && src_->registered_on(dev_)))) {
            const int32_t slot = f.back();
            if (!strata::gpu::copy_async(cache_.device_slot(slot), hb, lay.blob_bytes(l), cs_)) {
                err = std::string("plain prompt: ") + strata::gpu::last_error();
                return false;
            }
            f.pop_back();
            res_[(size_t) (l * spec_.n_expert + e)] = slot;
        } else if (!fill_slot(l, e, err)) {
            return false;
        }
    }
    borrowed_res_.clear();
    if (!strata::gpu::stream_sync(cs_)) { err = std::string("plain prompt: ") + strata::gpu::last_error(); return false; }
    return true;
}

// After a prompt, as Qwen3.8-Flash-Next's tier (generate.cpp): the counts seeded from its routing at the steady state
// (seed_usage), and the free slots - which Qwen3.8's cache admits misses into as they come - take what the prompt
// routed most (an empty tier, no profile, took a hundred windows to fill a round at a time).  Unlike Qwen3.8's, a
// round's worth of the experts in VRAM (--adapt-swaps) is evicted for them here as well: without it a profiled tier
// kept the profile's experts through the first rounds, Qwen3.6 UD-Q4_K_XL in 8 GB of the B70 (256 tokens, 2026-10-26)
// 90.9 -> 92.9 tok/s with it (Ornith-1.5, llm-jp-4.1 and GLM-5.3-Flash equal).  No more than a round's: up to 2,048,
// after upstream's q36 engine, took the RAM's and the link's bandwidth from GLM-5.3-Flash's decode after a 1K prompt,
// B70 9.5 -> 13.5 tok/s with one round's (2026-10-20).
bool PlainModel::prompt_settle(std::string& err) {
    if (disp_.usage.empty()) return true;
    seed_usage(disp_.usage, prompt_routed_, spec_.n_expert_used, prompt_seen_, spec_.n_expert, 4 * (int64_t) opt_.adapt_every,
               opt_.adapt_decay);
    int64_t n_free = 0;
    for (const auto& f : free_) n_free += (int64_t) f.size();
    if (n_free == 0 && opt_.adapt_swaps <= 0) return true;
    // XeMaya: this round's fills from the files a batch at a time (adapt): the prompt's threads are idle now
    static const bool batch_env = [] {
        const char* v = std::getenv("XEMAYA_TIER_FILL_BATCH");
        return v == nullptr || v[0] != '0';
    }();
    fill_batched_ = batch_env;
    const FileExpertSource::PromptScope prompt_reads;   // past the file cache where the source reads so
    const bool ok = adapt(err, std::max<int64_t>(n_free, opt_.adapt_swaps), opt_.adapt_swaps);
    fill_batched_ = false;
    return ok;
}

// XeMaya experiment (b60-split-rows): the row-aware CPU share's costs (see prompt_routed).
struct SplitRows {
    bool on = false;
    double ac = 1.75, bc = 0.182, ag = 11.68, bg = 0.185, cg = 0.00176;
};
static const SplitRows& split_rows() {
    static const SplitRows r = [] {
        SplitRows v;
        const char* e = std::getenv("STRATA_SPLIT_ROWS");   // on by default; STRATA_SPLIT_ROWS=0: the old share
        if (e != nullptr && (e[0] == '0' || e[0] == 0)) return v;
        v.on = true;
        double x[5];
        if (e != nullptr && std::sscanf(e, "%lf,%lf,%lf,%lf,%lf", &x[0], &x[1], &x[2], &x[3], &x[4]) == 5) {
            v.ac = x[0]; v.bc = x[1]; v.ag = x[2]; v.bg = x[3]; v.cg = x[4];
        }
        std::fprintf(stderr, "strata plain: row-aware CPU share: CPU %.3f + %.4f x rows ms, GPU %.3f + %.4f x missed + %.5f x rows ms\n",
                     v.ac, v.bc, v.ag, v.bg, v.cg);
        return v;
    }();
    return r;
}

// XeMaya experiment (b60-split-log): STRATA_SPLIT_LOG=1 writes one line a layer of the prompt path to stderr: the
// missed experts on the GPU and on the CPU (their count, their rows, a histogram of rows an expert), the CPU's time
// and the layer's time to a stream sync (the sync is added only with the log on).  For fitting the CPU/GPU split's
// cost by rows.
static bool split_log_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SPLIT_LOG");
        return v != nullptr && v[0] != '0';
    }();
    return on;
}
static double g_split_cpu_ms = 0.0;

bool PlainModel::prompt_cpu_experts(int64_t ml, const std::vector<int32_t>& experts, const std::vector<int32_t>& count,
                                    const std::vector<int32_t>& start, std::string& err) {
    // On the host while the GPU computes its share: each routed row's token quantized once to the layer's native
    // activation, one multi-token job an expert, the outputs back to the GPU into their routing entries' rows of parts.
    namespace kc = k::cpu;
    PromptBufs& P = pb_;
    const int64_t N = spec_.n_embd;
    const kc::NativeFmt& f = kc::expert_layout().fmt[(size_t) ml];
    std::vector<char> quantized((size_t) P.T, 0);
    std::vector<kc::ExpertJobMulti> jobs;
    jobs.reserve(experts.size());
    int64_t q = 0;
    for (int32_t e : experts) {
        kc::ExpertJobMulti j;
        j.blob = src_->blob(ml, e);
        if (j.blob == nullptr) { err = "plain prompt: an expert could not be read for the CPU"; return false; }
        for (int32_t r = start[(size_t) e]; r < start[(size_t) e] + count[(size_t) e]; ++r) {
            const int32_t tok = P.h_src[r];
            uint8_t* act = P.h_nact + (size_t) tok * kc::kNativeActBytes;
            if (!quantized[(size_t) tok]) {
                kc::native_quant_act(f, P.h_hn + (size_t) tok * N, act);
                quantized[(size_t) tok] = 1;
            }
            j.nact[j.nt] = act;
            j.out[j.nt] = P.h_cpu + q * N;
            P.h_cpu_row[q] = P.h_entry[r];
            ++j.nt;
            ++q;
        }
        jobs.push_back(j);
    }
    const auto t_cpu0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < jobs.size(); i += kc::ExpertPool::kMaxSplitMulti)
        pool_->run_split_multi_native(f, jobs.data() + i,
                                      (int) std::min<size_t>(kc::ExpertPool::kMaxSplitMulti, jobs.size() - i));
    if (split_log_on())
        g_split_cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
    if (!strata::gpu::copy_async(P.cpu, P.h_cpu, (size_t) (q * N) * 4, cs_) ||
        !strata::gpu::copy_async(P.cpu_row, P.h_cpu_row, (size_t) q * 4, cs_)) {
        err = std::string("plain prompt: the CPU's rows: ") + strata::gpu::last_error();
        return false;
    }
    prefill::scatter_rows(P.cpu, P.cpu_row, P.parts, q, N, cs_);
    return true;
}

bool PlainModel::prompt_warm(std::string& err) {
    for (auto& st : next_) {   // every GPU's products
        const OnDevice on(st->dev_);
        if (!st->prompt_warm(err)) return false;
    }
    if (opt_.prompt_chunk <= 0 || prompt_host_ == nullptr) return true;
    if (!prompt_borrow(std::min<int64_t>(opt_.prompt_chunk, 512), err)) {
        // XeMaya: a tier that lends too little for a chunk is not a failed load: there is nothing to warm, and the
        // prompts go through the windows (prompt_one and prompt_open say so); a small segment's tier, for one
        if (!borrow_short_) return false;
        err.clear();
        return true;
    }
    const bool ok = prompt_warm_products(err);
    if (ok && dense_) prompt_dense_calibrate();
    std::string err2;
    if (!prompt_return(err2) && ok) { err = err2; return false; }
    return ok;
}

bool PlainModel::prompt_warm_products(std::string& err) {
    // A library's first product of a kind loads its kernels for it, inside whichever prompt comes first (rocBLAS on
    // the RX 9060 XT: 0.5 s for the first product, 0.9 s more for the first of 32 rows): each dense shape the prompt
    // takes, once, on a chunk of zeros into the buffers the prompt overwrites.
    if (glm_ || ds_) return true;   // GLM-5.3-Flash's first prompt loads its products' kernels itself
    PromptBufs& P = pb_;
    prefill::Gemm& gm = prompt_gemm().gemm;
    const int64_t T = P.T, HV = spec_.ssm_dt_rank;
    std::set<std::tuple<int, int, int, int64_t>> seen;
    auto warm = [&](const W& w, float* y, int64_t ldy = 0) {
        if (w.data != nullptr && w.type != 0 && seen.insert({w.type, w.n_out, w.n_in, ldy}).second)
            gm.native(P.x16, w.type, w.data, y, T, w.n_out, w.n_in, ldy);
    };
    try {
        if (!strata::gpu::memset_async(P.x16, 0, (size_t) (T * spec_.n_embd) * 2, cs_)) {
            err = std::string("plain prompt: warming: ") + strata::gpu::last_error();
            return false;
        }
        std::vector<const Block*> all;
        for (const Block& b : blocks_) all.push_back(&b);
        if (has_mtp_) {
            all.push_back(&mtp_);
            warm(mtp_eh_, P.x);
        }
        for (const Block* bp : all) {
            const int64_t l = bp == &mtp_ ? -1 : bp - blocks_.data();   // the MTP layer: nothing to bind
            bind_block(l);
            const Block& b = *bp;
            if (b.recurrent) {
                warm(b.qkv, P.qkv);
                warm(b.z, P.z);
                warm(b.alpha, P.ab, 2 * HV);
                warm(b.beta, P.ab + HV, 2 * HV);
                warm(b.ssm_out, P.mix);
            } else {
                warm(b.q, P.qfull);
                warm(b.k, P.kraw);
                warm(b.v, P.vcur);
                warm(b.o, P.mix);
            }
            if (has_shared_ || dense_) {   // the shared expert, or the dense FFN in its fields
                warm(b.sh_gate, P.sh_gate);
                warm(b.sh_up, P.sh_up);
                warm(b.sh_down, P.shared);
            }
            unbind_block(l);
        }
    } catch (const std::exception& e) {
        err = std::string("plain prompt: warming: ") + e.what();
        return false;
    }
    if (!strata::gpu::stream_sync(cs_)) {
        err = std::string("plain prompt: warming: ") + strata::gpu::last_error();
        return false;
    }
    return true;
}

bool PlainModel::dense_int8_ok(const W& w) const {
    return dense_int8_env() && prefill::mmq::chosen() && w.data != nullptr && prefill::mmq::supported(w.type) &&
           w.n_out % 128 == 0 && w.n_in % 32 == 0;
}

bool PlainModel::prompt_dense_int8(const W& w, const float* x, int64_t ldx, float* y, int64_t T, int64_t ldy) {
    if (!dense_int8_ok(w)) return false;
    PromptBufs& P = pb_;
    prefill::mmq::quantize(x, nullptr, P.xq, w.type, w.n_in, ldx, T, cs_);
    prefill::mmq::Product p;
    p.w = w.data; p.type = w.type; p.w_rows = w.n_out; p.w_cols = w.n_in; p.n = 1; p.xq = P.xq;
    p.bounds = P.dense_bounds; p.ids = P.identity; p.total_rows = T; p.max_rows = T;
    p.dst = y; p.ld_dst = ldy > 0 ? ldy : w.n_out;
    prompt_gemm().mmq.run(p, cs_);
    return true;
}

// The int8 products read the weight in its blocks a row tile at a time; Gemm::native dequantizes it to FP16 once a
// product (a time of its own, whatever the rows) and multiplies it in the products' library.  Each is timed as
// a + b rows from 16 rows and the chunk's (the best of three, after one), and dense_native_rows_ is where they cross.
// The RX 9060 XT, Qwen3.5-9B Q4_K_M (2026-10-27): int8 faster at 16 and 23 tokens, FP16 at 128 and above (2289 tok/s
// at 1K against 843).  Gemm::native is timed with its sums in FP32 and in FP16 too: the RTX 4070 takes FP16's (1K
// 2842 -> 3572 tok/s warm, 32K 1524 -> 1681); on the B70 the two are close in the timing and FP32's ahead in the
// prompt (1K 3476 against 3304; 2026-10-29: 1K 3125 against 2945, 32K 1276 against 1248), where FP32's are kept
// (below).
void PlainModel::prompt_dense_calibrate() {
    PromptBufs& P = pb_;
    if (blocks_.empty() || P.T < 32) return;
    bind_block(0);
    struct Unbind {
        PlainModel* m;
        ~Unbind() { m->unbind_block(0); }
    } unbind{this};
    const W& w = blocks_.front().sh_gate;   // the dense FFN's gate: the largest of the products a chunk takes
    if (!dense_int8_ok(w)) return;
    // timed once a GPU and a shape: a model opened again in the same process (MOSS-Image's text encoder, after each
    // image) takes what the first open chose, its timings beside the image engine's other work having moved the choice
    // and the same prompt's states with it (the B70, 2026-10-29: FP16 from 320 rows at the first open, 2816 at the next)
    struct Chosen {
        int64_t rows;
        bool half;
    };
    struct Chosens {
        std::mutex mu;
        std::map<std::tuple<int, int64_t, int64_t, int64_t>, Chosen> of;
    };
    static PerDevice<std::shared_ptr<Chosens>> chosen_of;
    Chosens& chosen = *chosen_of.get(Runtime::get().stream(cs_).get_device(), [] { return std::make_shared<Chosens>(); });
    const auto key = std::make_tuple((int) w.type, w.n_in, w.n_out, P.T);
    {
        std::lock_guard<std::mutex> lock(chosen.mu);
        const auto it = chosen.of.find(key);
        if (it != chosen.of.end()) {
            dense_native_rows_ = it->second.rows;
            dense_half_sums_ = it->second.half;
            return;
        }
    }
    prefill::Gemm& gm = prompt_gemm().gemm;
    PromptGemm& pg = prompt_gemm();
    const int64_t lo = 16, hi = P.T;
    using Clock = std::chrono::steady_clock;
    auto best1 = [&](const std::function<void()>& run) {   // one run's time
        const auto t0 = Clock::now();
        run();
        if (!strata::gpu::stream_sync(cs_)) return -1.0;
        return std::chrono::duration<double>(Clock::now() - t0).count();
    };
    auto best = [&](const std::function<void()>& run) {
        double t = 1e30;
        for (int i = 0; i < 4; ++i) {
            const double r = best1(run);
            if (r < 0) return -1.0;
            if (i > 0) t = std::min(t, r);
        }
        return t;
    };
    try {
        if (!strata::gpu::memset_async(P.hn, 0, (size_t) (hi * w.n_in) * 4, cs_) ||
            !strata::gpu::memset_async(P.x16, 0, (size_t) (hi * w.n_in) * 2, cs_))
            return;
        if (!pg.identity) {
            prefill::mmq::iota(P.identity, P.T, cs_);
            pg.identity = true;
        }
        // Gemm::native with its sums in FP32 and in FP16 (h), the faster at the chunk's rows taken for the products
        // from the normed rows
        double n[2], h[2], q[2];
        for (int i = 0; i < 2; ++i) {
            const int64_t T = i == 0 ? lo : hi;
            P.h_dense_bounds[0] = 0;
            P.h_dense_bounds[1] = (int32_t) T;
            if (!strata::gpu::copy_async(P.dense_bounds, P.h_dense_bounds, 2 * sizeof(int32_t), cs_)) return;
            // the two sums timed in turn, so that the GPU's clocks rising over the timings favour neither (the B70,
            // MOSS-Image's text encoder just opened, 2026-10-29: the products 2.4 times slower in one start of five,
            // FP16's timed after FP32's and taken)
            n[i] = h[i] = 1e30;
            for (int k = 0; k < 4; ++k) {
                const auto sums = [&](bool half) {
                    return best1([&] { gm.native(P.x16, w.type, w.data, P.sh_gate, T, w.n_out, w.n_in, 0, half); });
                };
                const double a = sums(false), b = sums(true);
                if (a < 0 || b < 0) return;
                if (k > 0) {
                    n[i] = std::min(n[i], a);
                    h[i] = std::min(h[i], b);
                }
            }
            q[i] = best([&] { prompt_dense_int8(w, P.hn, w.n_in, P.sh_gate, T, 0); });
            if (n[i] < 0 || h[i] < 0 || q[i] < 0) return;
        }
        // FP32's sums unless FP16's are clearly the faster (the GeForce's twice): the two form different values (the
        // GDN blocks' ssm_out takes them at every length), and a near tie (the B70, 2026-10-29: FP16's 0.80 ms at 512
        // rows, FP32's 0.83 in one start of five, 0.89 in the others) picked one or the other from start to start, the
        // same prompt's states, and an image made from them, changing with it
        dense_half_sums_ = h[1] * 1.2 < n[1];
        if (dense_half_sums_) { n[0] = h[0]; n[1] = h[1]; }
        // native - int8 = d0 + d1 (T - lo): FP16 from where it turns negative, at a multiple of 64 rows, so that the
        // timings' noise (the B70: 304 to 322 rows from start to start) leaves a prompt of a given length on one side
        const double d0 = n[0] - q[0], d1 = ((n[1] - q[1]) - d0) / (double) (hi - lo);
        if (d0 <= 0) dense_native_rows_ = 0;
        else if (d1 < 0) dense_native_rows_ = std::max<int64_t>(64, (lo + (int64_t) std::ceil(d0 / -d1) + 32) / 64 * 64);
        std::fprintf(stderr, "strata plain: dense products in FP16 (the products' library, %s sums) from %s rows, in "
                             "int8 below (%.2f / %.2f ms at %lld rows, %.2f / %.2f at %lld)\n",
                     dense_half_sums_ ? "FP16" : "FP32",
                     dense_native_rows_ == INT64_MAX ? "no" : std::to_string(dense_native_rows_).c_str(), 1e3 * n[0],
                     1e3 * q[0], (long long) lo, 1e3 * n[1], 1e3 * q[1], (long long) hi);
        std::lock_guard<std::mutex> lock(chosen.mu);
        chosen.of[key] = {dense_native_rows_, dense_half_sums_};
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata plain: timing the dense products: %s (int8 kept)\n", e.what());
        dense_native_rows_ = INT64_MAX;
        dense_half_sums_ = false;
    }
}

bool PlainModel::prompt_routed(int64_t ml, int64_t T, bool cpu_share, int32_t* routes,
                                const std::function<void(int)>& mark, PromptRouted& st, std::string& err) {
    PromptBufs& P = pb_;
    const auto& lay = k::cpu::expert_layout();
    const int64_t N = spec_.n_embd, E = spec_.n_expert, K = spec_.n_expert_used, FF = spec_.n_ff_exp;
    strata::gpu::Stream cs = cs_;
    PromptGemm& pg = prompt_gemm();
    const bool use_mmq = P.int8;
    // the routed experts grouped by expert, on the host from this layer's ids (and the normed rows, for the
    // CPU's share)
    if ((cpu_share && !strata::gpu::copy_async(P.h_hn, P.hn, (size_t) (T * N) * 4, cs)) ||
        !strata::gpu::copy_async(P.h_ids, P.ids, (size_t) (T * K) * 4, cs) || !strata::gpu::stream_sync(cs)) {
        err = std::string("plain prompt: the routes: ") + strata::gpu::last_error();
        return false;
    }
    std::vector<int32_t> count((size_t) E, 0);
    for (int64_t i = 0; i < T * K; ++i) {
        const int32_t e = P.h_ids[i];
        if (e < 0 || e >= E) { err = "plain prompt: a routed expert is out of range"; return false; }
        ++count[(size_t) e];
        heat_[(size_t) (ml * E + e)] += 1.0;
    }
    dump_routes(ml, P.h_ids, T, K);
    if (routes != nullptr) std::copy(P.h_ids, P.h_ids + T * K, routes);
    const auto& f = lay.fmt[(size_t) ml];
    // the CPU's share of the missed experts (after Project Maya's CPU lane, as the windows split them): of
    // the f experts not in VRAM, pcie_split_m's count over PCIe from the times measured at load, the rest
    // on the CPU pool beside the GPU, those with the fewest rows first (a window's tokens at most: one
    // multi-token job, its weights read once)
    std::vector<char> on_cpu((size_t) E, 0);
    std::vector<int32_t> cpu_experts;
    if (cpu_share && f.gu_type != 42) {
        int hits = 0;
        for (int64_t e = 0; e < E; ++e) hits += count[(size_t) e] > 0 && res_[(size_t) (ml * E + e)] >= 0;
        // the candidates (core/expert_tier, as Qwen3.8-Flash-Next's prompt path takes them)
        const CpuShareCandidates cc = cpu_share_candidates(
            count.data(), E, ml, *src_, [&](int32_t e) { return res_[(size_t) (ml * E + e)] >= 0; },
            [](int32_t) { return false; });
        const std::vector<std::pair<int32_t, int32_t>>& missed = cc.cand;
        const int n_missed = (int) cc.missed;
        // a fixed share (--prefill-cpu-share S) gives the CPU S of the missed experts, else the times decide
        const double fixed = strata::prefill::cpu_share_setting();
        int want = fixed > 0.0 ? (int) std::lround(fixed * (double) n_missed)
                               : n_missed - pcie_split_m(split_, true, n_missed, hits);
        // XeMaya experiment (b60-split-rows), on by default (STRATA_SPLIT_ROWS=0: off; "ac,bc,ag,bg,cg": the costs) picks the CPU's count from
        // the rows, as Fiddler / HeteroMoE: the CPU takes the k candidates with the fewest rows, costing
        // ac + bc x their rows (ms); the GPU the rest of the layer, ag + bg x its missed experts + cg x all its rows;
        // k minimizes the larger.  Defaults fitted on the B60 + Ryzen 7 9700X, GLM-5.3-Flash Maya-XS (2026-12-13,
        // STRATA_SPLIT_LOG): CPU 1.75 + 0.182 x rows (R2 0.98), GPU 11.68 + 0.185 x missed + 0.00176 x rows (R2 0.99).
        if (const SplitRows& sr = split_rows(); sr.on && !(fixed > 0.0)) {
            int64_t all_rows = 0, pre = 0;
            for (int64_t e = 0; e < E; ++e) all_rows += count[(size_t) e];
            double best = 1e300;
            int pick = 0;
            for (int j = 0; j <= (int) missed.size(); ++j) {
                if (j > 0) {
                    const int32_t c = missed[(size_t) j - 1].first;
                    if (c > k::cpu::MAXT || pre + c > P.cpu_cap) break;
                    pre += c;
                }
                const double tc = j > 0 ? sr.ac + sr.bc * (double) pre : 0.0;
                const double tg = sr.ag + sr.bg * (double) (n_missed - j) + sr.cg * (double) (all_rows - pre);
                if (const double t = std::max(tc, tg); t < best) { best = t; pick = j; }
            }
            want = pick;
        }
        int64_t rows = 0;
        for (const auto& [c, e] : missed) {
            if (want <= 0 || c > k::cpu::MAXT || rows + c > P.cpu_cap) break;
            on_cpu[(size_t) e] = 1;
            cpu_experts.push_back(e);
            rows += c;
            --want;
        }
    }
    // rows in expert order, the GPU's experts first (their bounds one run), the CPU's after them
    std::vector<int32_t> experts, start((size_t) E, 0);
    int64_t gpu_rows = 0;
    {
        int32_t at = 0;
        for (int pass = 0; pass < 2; ++pass)
            for (int64_t e = 0; e < E; ++e)
                if (count[(size_t) e] > 0 && on_cpu[(size_t) e] == pass) {
                    start[(size_t) e] = at;
                    at += count[(size_t) e];
                    if (pass == 0) experts.push_back((int32_t) e);
                }
        for (int32_t e : experts) gpu_rows += count[(size_t) e];
    }
    {
        std::vector<int32_t> fill(start);
        for (int64_t i = 0; i < T * K; ++i) {
            const int32_t e = P.h_ids[i], row = fill[(size_t) e]++;
            P.h_src[row] = (int32_t) (i / K);   // the token whose row it reads
            P.h_slot[i] = row;                  // where routing entry i finds its expert's output
            P.h_entry[row] = (int32_t) i;       // the int8 down product's: the row it writes
        }
    }
    // the group bounds: the routed rows of the experts in `experts` order, absolute
    int64_t nb = 0;
    for (int32_t e : experts) P.h_bounds[nb++] = start[(size_t) e];
    P.h_bounds[nb] = (int32_t) gpu_rows;
    if (!strata::gpu::copy_async(P.src, P.h_src, (size_t) (T * K) * 4, cs) ||
        !(use_mmq ? strata::gpu::copy_async(P.entry, P.h_entry, (size_t) (T * K) * 4, cs)
                  : strata::gpu::copy_async(P.slot, P.h_slot, (size_t) (T * K) * 4, cs)) ||
        !strata::gpu::copy_async(P.bounds, P.h_bounds, (size_t) (nb + 1) * 4, cs)) {
        err = std::string("plain prompt: the groups: ") + strata::gpu::last_error();
        return false;
    }
    // a layer whose gate and up differ in type: up's rows too, into xq2 where the two repeat the
    // blocks differently (Q2_K against another type)
    const int up_type = k::cpu::native_mixed_gu(f) ? f.up_type : f.gu_type;
    const bool up_xq2 = k::iq_mmq_type_dup(up_type) != k::iq_mmq_type_dup(f.gu_type);
    if (use_mmq) prefill::mmq::quantize(P.hn, P.src, P.xq, f.gu_type, N, N, T * K, cs);
    if (use_mmq && up_xq2) prefill::mmq::quantize(P.hn, P.src, P.xq2, up_type, N, N, T * K, cs);
    else prefill::gather_rows16(P.x16, P.src, P.xs16, T * K, N, cs);
    mark(1);
    const auto t_split0 = std::chrono::steady_clock::now();
    g_split_cpu_ms = 0.0;
    // whether a missed expert's blob is assembled into a short-lived buffer, asked of each: with a RAM copy of part
    // of the layer the first expert says nothing of the others (as the read-ahead below)
    bool transient = false;
    for (int32_t e : experts)
        if (res_[(size_t) (ml * E + e)] < 0 && src_->transient(ml, e)) {
            transient = true;
            break;
        }
    int64_t max_rows = 0;
    for (int32_t e : experts) max_rows = std::max<int64_t>(max_rows, count[(size_t) e]);
    // a source that assembles its experts from the files (transient: GGUF read in place): each group's missed experts
    // read ahead on the source's threads (prefetch, its page faults side by side), the next group's while this one is
    // copied and multiplied.  Group gi of the loop below takes the gi-th kGroup of the missed experts in order.
    // (GLM-5.3-Flash UD-IQ3_XXS on the B70, a 1K-token prompt: its 11,735 missed experts took 22 s read one by one.)
    // (each expert asked: with a RAM copy of part of the layer the first expert says nothing of the others - the
    // layer's file reads went one by one whenever its lowest routed expert was in RAM)
    std::vector<std::vector<int64_t>> ahead;
    // XeMaya: where the blobs go through the pinned halves (bounce, below), the read-ahead threads read each from the
    // files straight into its place there (ExpertSource::read_blobs) instead of into a buffer of the source's that
    // this thread then copies: that copy, one thread's beside the readers, was most of a prompt's time when no
    // expert was in VRAM yet (DeepSeek-V4.1-Flash IQ2_XXS, 576 tokens on the B70 + B65, 2026-11-11: 20.0 s of 28.1).
    // ahead_at: each read-ahead expert's place among its group's missed ones; ahead_ok: 1 once its blob is in the half.
    // XEMAYA_PROMPT_PINNED_READS=0 keeps the copy.
    static const bool pinned_env = [] {
        const char* v = std::getenv("XEMAYA_PROMPT_PINNED_READS");
        return v == nullptr || v[0] != '0';
    }();
    const bool bounce = transient && P.h_stage != nullptr && pg.overlap();
    const bool pinned_reads = bounce && use_mmq && pinned_env;
    std::vector<std::vector<int32_t>> ahead_at;
    std::vector<std::vector<uint8_t>> ahead_ok;
    if (use_mmq) {
        int64_t missed = 0;   // the loop's groups count every missed expert: a group's read-ahead takes its file ones
        for (int32_t e : experts)
            if (res_[(size_t) (ml * E + e)] < 0) {
                if (missed % PromptBufs::kGroup == 0) { ahead.emplace_back(); ahead_at.emplace_back(); }
                if (src_->transient(ml, e)) {
                    ahead.back().push_back(e);
                    ahead_at.back().push_back((int32_t) (missed % PromptBufs::kGroup));
                }
                ++missed;
            }
        ahead_ok.resize(ahead.size());
        for (size_t i = 0; i < ahead.size(); ++i) ahead_ok[i].assign(ahead[i].size(), 0);
    }
    // XeMaya: a prompt whose experts come from the files reads a layer's missed ones again for every chunk.  While the
    // layer's tier has free slots, the missed experts this chunk routes to most are copied into those slots instead of
    // the staging and stay: the next chunks (and the decode) read them where they lie.  The most-routed first, as the
    // round after the prompt fills free slots (choose_swaps), which then has those slots' experts already and corrects
    // the rest from the whole prompt's counts.  Only with the adaptive tier (a tier without it keeps its free slots),
    // not with a RAM copy of what VRAM does not hold (its exchanges track the tier).  XEMAYA_PROMPT_KEEP=0: none kept.
    // (DeepSeek-V4.1-Flash IQ2_XXS on the B70 + B65, 2026-11-12: an 8,192-token prompt read 804 GB from the drive.)
    static const bool keep_env = [] {
        const char* v = std::getenv("XEMAYA_PROMPT_KEEP");
        return v == nullptr || v[0] != '0';
    }();
    std::vector<char> keep;
    int64_t kept = 0;
    if (keep_env && use_mmq && transient && complement_ == nullptr && !disp_.usage.empty() && !free_[(size_t) ml].empty()) {
        std::vector<int32_t> miss;
        for (int32_t e : experts)
            if (res_[(size_t) (ml * E + e)] < 0 && src_->transient(ml, e)) miss.push_back(e);
        std::stable_sort(miss.begin(), miss.end(), [&](int32_t a, int32_t b) { return count[(size_t) a] > count[(size_t) b]; });
        miss.resize(std::min(miss.size(), free_[(size_t) ml].size()));
        keep.assign((size_t) E, 0);
        for (int32_t e : miss) keep[(size_t) e] = 1;
    }
    std::future<void> fetch;
    bool fetch_bad = false;
    auto fetch_group = [&](size_t i) {
        if (i >= ahead.size() || ahead[i].empty()) return;
        const int h = (int) (i % 2);
        // the half's last copies (two groups back, or a layer before) are done before it is written again
        if (pinned_reads && pg.ready_live[h] && !strata::gpu::event_sync(pg.ready[h])) { fetch_bad = true; return; }
        fetch = std::async(std::launch::async, [this, ml, &ahead, &ahead_at, &ahead_ok, &P, &lay, i, h, pinned_reads] {
            const FileExpertSource::PromptScope prompt_reads;   // XeMaya: past the file cache where the source does
            if (!pinned_reads) {
                src_->prefetch(ml, ahead[i].data(), (int64_t) ahead[i].size());
                return;
            }
            std::vector<uint8_t*> dst(ahead[i].size());
            for (size_t q = 0; q < dst.size(); ++q)
                dst[q] = P.h_stage + (size_t) (h * PromptBufs::kGroup + ahead_at[i][q]) * lay.max_blob;
            const std::vector<int64_t> layers(dst.size(), ml);
            src_->read_blobs(layers.data(), ahead[i].data(), (int64_t) dst.size(), dst.data(), ahead_ok[i].data());
        });
    };
    fetch_group(0);
    // int8: as many experts a launch as the staging lets (those in VRAM read where they lie, kGroup from
    // RAM at most), gate/up, the SwiGLU, its rows to int8, down
    // a transient source's blobs through pinned host memory (h_stage's halves, as the device staging's) with the copies
    // beside the products, instead of each copied from pageable memory before the next is read
    for (size_t g0 = 0, gi = 0; use_mmq && g0 < experts.size(); ++gi) {
        if (transient && !bounce && !strata::gpu::stream_sync(cs)) {   // the staging's last readers are done
            err = std::string("plain prompt: ") + strata::gpu::last_error();
            return false;
        }
        static const bool prof = std::getenv("STRATA_PROMPT_PROFILE") != nullptr;
        using pclock = std::chrono::steady_clock;
        auto since = [](pclock::time_point t) { return std::chrono::duration<double, std::milli>(pclock::now() - t).count(); };
        pclock::time_point tp = prof ? pclock::now() : pclock::time_point();
        if (fetch.valid()) fetch.wait();   // this group's missed experts are assembled
        if (prof) st.fetch_ms += since(tp);
        fetch_group(gi + 1);
        if (fetch_bad) { err = std::string("plain prompt: ") + strata::gpu::last_error(); return false; }
        size_t g1 = g0;
        int staged = 0;
        int64_t mr = 0;
        // the half of the staging this group takes; its copies wait for the products two groups back
        const bool ovl = (!transient || bounce) && pg.overlap();
        const int h = (int) (gi % 2);
        if (prof) tp = pclock::now();
        if (bounce && pg.ready_live[h] && !strata::gpu::event_sync(pg.ready[h])) {   // the half's last copies are done
            err = std::string("plain prompt: ") + strata::gpu::last_error();
            return false;
        }
        if (prof) st.half_ms += since(tp);
        strata::gpu::Stream ccs = ovl ? pg.xs : cs;
        if (ovl && pg.used_live[h] && !strata::gpu::stream_wait_event(ccs, pg.used[h])) {
            err = std::string("plain prompt: ") + strata::gpu::last_error();
            return false;
        }
        for (; g1 < experts.size(); ++g1) {
            const int32_t e = experts[g1];
            const int32_t sl = res_[(size_t) (ml * E + e)];
            const uint8_t* blob = nullptr;
            if (sl >= 0) {
                blob = cache_.device_slot(sl);
            } else {
                if (staged == PromptBufs::kGroup) break;
                const size_t at = (size_t) ((ovl ? h * PromptBufs::kGroup : 0) + staged++) * lay.max_blob;
                uint8_t* dst = P.stage + at;
                int32_t keep_slot = -1;
                if (!keep.empty() && keep[(size_t) e] && !free_[(size_t) ml].empty()) {   // into a slot, to stay
                    keep_slot = free_[(size_t) ml].back();
                    dst = cache_.device_slot(keep_slot);
                }
                // read into its place in the half by the read-ahead (ahead_at), else the source's blob copied there
                bool in_half = false;
                if (pinned_reads && gi < ahead.size())
                    for (size_t q = 0; q < ahead[gi].size() && !in_half; ++q)
                        in_half = ahead_at[gi][q] == staged - 1 && ahead[gi][q] == e && ahead_ok[gi][q] != 0;
                const uint8_t* hb = in_half ? P.h_stage + at : src_->blob(ml, e);
                if (bounce && hb != nullptr && !in_half) {
                    if (prof) tp = pclock::now();
                    std::memcpy(P.h_stage + at, hb, f.bytes);
                    hb = P.h_stage + at;
                    if (prof) st.bounce_ms += since(tp);
                }
                const bool copied = hb != nullptr && (transient && !bounce ? strata::gpu::copy(dst, hb, f.bytes)
                                                                           : strata::gpu::copy_async(dst, hb, f.bytes, ccs));
                if (!copied) { err = "plain prompt: an expert could not be read"; return false; }
                if (keep_slot >= 0) {   // the copy is queued before the products that read it; the plan from the next chunk
                    free_[(size_t) ml].pop_back();
                    res_[(size_t) (ml * E + e)] = keep_slot;
                    ++swaps_total_;
                    ++kept;
                }
                blob = dst;
            }
            P.h_wtab[g1] = blob;
            mr = std::max<int64_t>(mr, count[(size_t) e]);
        }
        if (ovl && (!strata::gpu::event_record(pg.ready[h], ccs) || !strata::gpu::stream_wait_event(cs, pg.ready[h]))) {
            err = std::string("plain prompt: ") + strata::gpu::last_error();
            return false;
        }
        if (ovl) pg.ready_live[h] = true;
        const int G = (int) (g1 - g0);
        const int32_t r0 = P.h_bounds[g0], nr = P.h_bounds[g1] - r0;
        int32_t* hrb = P.h_rbounds + g0 + gi;
        for (int q = 0; q <= G; ++q) hrb[q] = P.h_bounds[g0 + (size_t) q] - r0;
        if (!strata::gpu::copy_async(static_cast<void*>(P.wtab + g0), static_cast<const void*>(P.h_wtab + g0),
                                     (size_t) G * sizeof(void*), cs) ||
            !strata::gpu::copy_async(P.rbounds + g0 + gi, hrb, (size_t) (G + 1) * 4, cs)) {
            err = std::string("plain prompt: the groups: ") + strata::gpu::last_error();
            return false;
        }
        prefill::mmq::Product gu;
        gu.type = f.gu_type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.n = G; gu.xq = P.xq;
        gu.bounds = P.bounds + g0; gu.ids = P.identity; gu.total_rows = T * K; gu.max_rows = mr; gu.rows = nr;
        gu.dst = P.gu; gu.ld_dst = 2 * FF; gu.wtab = P.wtab + g0; gu.woff = 0;
        if (k::cpu::native_mixed_gu(f)) {   // the gate rows, then the up rows in their own type
            gu.w_rows = FF;
            pg.mmq.run(gu, cs);
            gu.type = up_type; gu.xq = up_xq2 ? P.xq2 : P.xq; gu.dst = P.gu + FF; gu.woff = f.up_off;
        }
        pg.mmq.run(gu, cs);
        // STRATA_SWIGLU_QUANT=1: swiglu and the down product's int8 rows in one kernel, the same bytes (upstream
        // dd97421d3); opt-in, as in prefill.cpp
        static const bool sq = [] { const char* e = std::getenv("STRATA_SWIGLU_QUANT"); return e != nullptr && e[0] == '1'; }();
        if (sq && FF % 32 == 0) {
            prefill::mmq::swiglu_quantize(P.gu + (int64_t) r0 * 2 * FF, P.hq, f.d_type, nr, FF, /*interleaved=*/false, cs);
        } else {
            prefill::mmq::swiglu(P.gu + (int64_t) r0 * 2 * FF, P.hh + (int64_t) r0 * FF, nr, FF,
                                 /*interleaved=*/false, cs);
            prefill::mmq::quantize(P.hh + (int64_t) r0 * FF, nullptr, P.hq, f.d_type, FF, FF, nr, cs);
        }
        prefill::mmq::Product dn;
        dn.type = f.d_type; dn.w_rows = N; dn.w_cols = FF; dn.n = G; dn.xq = P.hq;
        dn.bounds = P.rbounds + g0 + gi; dn.ids = P.entry + r0; dn.total_rows = nr; dn.max_rows = mr;
        dn.dst = P.parts; dn.ld_dst = N; dn.wtab = P.wtab + g0; dn.woff = f.down_off;   // routing order
        pg.mmq.run(dn, cs);
        if (ovl) {
            if (!strata::gpu::event_record(pg.used[h], cs)) {
                err = std::string("plain prompt: ") + strata::gpu::last_error();
                return false;
            }
            pg.used_live[h] = true;
        }
        g0 = g1;
    }
    // the CPU's rows go into parts after the GPU's products are queued (it computes beside them): here on
    // the int8 path, which writes parts itself; after the FP16 path's gather, which writes every routing
    // entry's row of parts (the CPU's from rows of dm no product wrote)
    if (use_mmq && !cpu_experts.empty() && !prompt_cpu_experts(ml, cpu_experts, count, start, err))
        return false;
    st.cpu_n += (int64_t) cpu_experts.size();
    for (int32_t e : cpu_experts) st.cpu_rows += count[(size_t) e];
    st.miss_n += kept;   // read from the files for this chunk as the others
    for (int64_t e = 0; e < E; ++e) st.miss_n += count[(size_t) e] > 0 && res_[(size_t) (ml * E + e)] < 0;
    for (size_t g0 = 0; !use_mmq && g0 < experts.size(); g0 += PromptBufs::kGroup) {
        const int G = (int) std::min<size_t>(PromptBufs::kGroup, experts.size() - g0);
        if (transient && !strata::gpu::stream_sync(cs)) {   // the staging's last readers are done
            err = std::string("plain prompt: ") + strata::gpu::last_error();
            return false;
        }
        for (int q = 0; q < G; ++q) {   // each expert's weights, then FP16
            const int32_t e = experts[g0 + (size_t) q];
            const int32_t sl = res_[(size_t) (ml * E + e)];
            const uint8_t* blob = nullptr;
            if (sl >= 0) {
                blob = cache_.device_slot(sl);
            } else {
                uint8_t* dst = P.stage + (size_t) q * lay.max_blob;
                const uint8_t* hb = src_->blob(ml, e);
                const bool copied = hb != nullptr &&
                    (transient ? strata::gpu::copy(dst, hb, f.bytes) : strata::gpu::copy_async(dst, hb, f.bytes, cs));
                if (!copied) { err = "plain prompt: an expert could not be read"; return false; }
                blob = dst;
            }
            uint16_t* dq = P.dq_gu + (size_t) q * P.gu_elems;
            if (k::cpu::native_mixed_gu(f)) {   // gate and up of different types: each by its own
                k::dequant_f16(f.gu_type, blob, 0, FF, N, dq, cs);
                k::dequant_f16(f.up_type, blob + f.up_off, 0, FF, N, dq + FF * N, cs);
            } else {
                k::dequant_f16(f.gu_type, blob, 0, 2 * FF, N, dq, cs);
            }
            k::dequant_f16(f.d_type, blob + f.down_off, 0, N, FF, P.dq_d + (size_t) q * P.d_elems, cs);
        }
        const int32_t* hbnd = P.h_bounds + g0;
        const int32_t* dbnd = P.bounds + g0;
        const int64_t r0 = hbnd[0], r1 = hbnd[G];
        if (!prefill::Gemm::f16_groups(P.xs16, P.dq_gu, P.gu_elems, P.gu, hbnd, G, 2 * FF, N, cs))
            k::xmx_gemm_grouped(P.xs16, P.dq_gu, P.gu_elems, P.gu, dbnd, G, max_rows, 2 * FF, N, cs);
        // gate rows then up rows (the GGUF order): h = silu(gate) * up, then FP16 for the down product
        prefill::mmq::swiglu(P.gu + r0 * 2 * FF, P.hh + r0 * FF, r1 - r0, FF, /*interleaved=*/false, cs);
        prefill::to_f16(P.hh + r0 * FF, P.h16 + r0 * FF, (r1 - r0) * FF, cs);
        if (!prefill::Gemm::f16_groups(P.h16, P.dq_d, P.d_elems, P.dm, hbnd, G, N, FF, cs))
            k::xmx_gemm_grouped(P.h16, P.dq_d, P.d_elems, P.dm, dbnd, G, max_rows, N, FF, cs);
    }
    mark(2);
    // routing entry i's output into row i, then the weighted sum (and the gated shared expert)
    if (!use_mmq)
        k::gather_rows(reinterpret_cast<const uint8_t*>(P.dm), N * 4, P.slot, T * K,
                       reinterpret_cast<uint8_t*>(P.parts), cs);
    if (!use_mmq && !cpu_experts.empty() && !prompt_cpu_experts(ml, cpu_experts, count, start, err))
        return false;
    if (split_log_on()) {
        const double t_host = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_split0).count();
        if (!strata::gpu::stream_sync(cs)) {
            err = std::string("plain prompt: ") + strata::gpu::last_error();
            return false;
        }
        const double t_all = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_split0).count();
        // rows an expert: 1, 2, 3, 4, 5-8, 9-32, 33+
        auto bin = [](int32_t c) { return c <= 4 ? c - 1 : c <= 8 ? 4 : c <= 32 ? 5 : 6; };
        int hc[7] = {0}, hg[7] = {0}, hh[7] = {0};
        int64_t rc = 0, rg = 0, rh = 0;
        int nc = 0, ng = 0, nh = 0;
        for (int64_t e = 0; e < E; ++e) {
            const int32_t c = count[(size_t) e];
            if (c <= 0) continue;
            if (on_cpu[(size_t) e]) { ++hc[bin(c)]; rc += c; ++nc; }
            else if (res_[(size_t) (ml * E + e)] < 0) { ++hg[bin(c)]; rg += c; ++ng; }
            else { ++hh[bin(c)]; rh += c; ++nh; }
        }
        std::fprintf(stderr,
                     "split-log layer %lld T %lld hit %d/%lld rows | gpu-miss %d/%lld rows [%d %d %d %d %d %d %d] | "
                     "cpu %d/%lld rows [%d %d %d %d %d %d %d] %.3f ms | host %.3f ms all %.3f ms\n",
                     (long long) ml, (long long) T, nh, (long long) rh, ng, (long long) rg, hg[0], hg[1], hg[2], hg[3],
                     hg[4], hg[5], hg[6], nc, (long long) rc, hc[0], hc[1], hc[2], hc[3], hc[4], hc[5], hc[6],
                     g_split_cpu_ms, t_host, t_all);
    }
    return true;
}

bool PlainModel::prompt(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits, std::string& err) {
    if (lb_ != 0) {   // XeMaya
        err = "plain prompt: this engine holds a segment of the model: its prompts come over the link";
        return false;
    }
    return next_.empty() && remote_ == nullptr ? prompt_one(tokens, n, pos, out, logits, err)
                                               : prompt_split(tokens, n, pos, out, logits, err);
}

bool PlainModel::encode(const int32_t* tokens, int64_t n, float* hidden, std::string& err) {
    if (!dense_ || !next_.empty() || hidden == nullptr || n <= 0 || n > opt_.max_cells) {
        err = "plain model: encode takes 1 .. max_cells tokens of a dense model on one GPU";
        return false;
    }
    if (!reset(err)) return false;
    enc_out_ = hidden;
    int32_t next = 0;
    const bool ok = prompt_one(tokens, n, 0, &next, nullptr, err);
    enc_out_ = nullptr;
    if (!ok && err.empty()) err = "plain model: the device cannot lend the prompt's buffers";
    return ok;
}

// A layer split's prompt: every stage's buffers for chunks as long as its GPU's tier lends them, then each chunk of the
// longest through the stages in turn, the rows handed on through pinned memory, a stage of shorter chunks reading them
// in its own.  Chunks of the shortest everywhere made the RTX 4070's 1K the B70's too, which then read every missed
// expert four times as often: GLM-5.3-Flash's 4K prompt 78 tok/s (B70 + 4070, 2026-10-20)
// XeMaya: in three steps (prompt_open, prompt_step, prompt_close), which a segment worker's link drives as well; with
// a remote segment each chunk's last rows go over the link after this engine's stages, and its pick comes back.
bool PlainModel::prompt_open(int64_t n, int64_t pos, int64_t T, int64_t& longest, int64_t& cap, std::string& err) {
    const std::vector<PlainModel*> c = chain();
    cap = INT64_MAX;
    for (PlainModel* st : c) {
        if (st->opt_.prompt_chunk <= 0 || n <= 0 || st->prompt_host_ == nullptr ||
            (st->hand_host_ == nullptr && !(st->first() && st->last()))) {
            err.clear();
            return false;
        }
        T = std::min(T, st->opt_.prompt_chunk);
        if (st->hand_host_ != nullptr) cap = std::min(cap, st->hand_cap_);
    }
    if (pos < 0 || pos + n > opt_.max_cells) { err = "plain prompt: past the context"; return false; }
    longest = 0;
    for (size_t i = 0; i < c.size(); ++i) {
        const OnDevice on(c[i]->dev_);
        if (!c[i]->prompt_borrow(T, err)) {
            std::string e2;
            for (size_t k = 0; k < i; ++k) {
                const OnDevice back(c[k]->dev_);
                (void) c[k]->prompt_return(e2);
            }
            if (c[i]->borrow_short_) {   // as prompt_one: the windows read the prompt
                static bool said = false;
                if (!said) std::fprintf(stderr, "strata plain: %s: prompts are read through the decode windows\n", err.c_str());
                said = true;
                err.clear();
            }
            return false;
        }
        longest = std::max(longest, c[i]->pb_.T);
    }
    longest = std::min(longest, cap);   // a step's rows fit every stage's pinned rows
    return true;
}

bool PlainModel::prompt_step(const int32_t* tokens, int64_t n, int64_t pos, int64_t c0, int64_t c1, const float* rows,
                             int32_t* out, float* logits, std::string& err) {
    const float* hand = rows;
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->prompt_chunks(tokens, n, pos, out, logits, err, c0, c1, hand)) return false;
        hand = st->hand_host_;
    }
    return true;
}

bool PlainModel::prompt_close(bool settle, std::string& err) {
    bool ok = true;
    std::string err2;
    for (PlainModel* st : chain()) {
        const OnDevice on(st->dev_);
        if (!st->prompt_return(err2) && ok) { err = err2; ok = false; }
    }
    if (!ok || !settle) return ok;
    const auto t0 = std::chrono::steady_clock::now();
    int64_t before = 0, after = 0;
    for (PlainModel* st : chain()) {   // each tier's counts from the prompt, its free slots filled (prompt_one)
        const OnDevice on(st->dev_);
        before += st->swaps_total_;
        if (!st->prompt_settle(err)) return false;
        after += st->swaps_total_;
    }
    if (std::getenv("STRATA_PROMPT_PROFILE") != nullptr)
        std::fprintf(stderr, "strata plain: the VRAM tiers after the prompt: %lld experts in %.1f ms\n",
                     (long long) (after - before),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

bool PlainModel::prompt_split(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                              std::string& err) {
    if (remote_ != nullptr && !remote_ready(pos, err)) return false;
    int64_t longest = 0, cap = 0;
    if (!prompt_open(n, pos, n, longest, cap, err)) return false;
    std::string err2;
    if (remote_ != nullptr) {
        int64_t far_longest = 0, far_cap = 0;
        bool too_short = false;
        if (!remote_->prompt_begin(tokens, n, pos, n, far_longest, far_cap, too_short, err)) {
            (void) prompt_close(false, err2);
            if (too_short) err.clear();   // the worker's tier lends too little: the windows read the prompt
            return false;
        }
        // one step for both engines: the longer chunk (a stage of shorter ones reads it in its own), within what
        // either end's pinned rows hold
        longest = std::max<int64_t>(1, std::min(std::max(longest, far_longest), std::min(cap, far_cap)));
    }
    bool ok = true;
    for (int64_t c0 = 0; ok && c0 < n; c0 += longest) {
        ok = prompt_step(tokens, n, pos, c0, c0 + longest, nullptr, out, logits, err);
        if (ok && remote_ != nullptr)
            ok = remote_->prompt_chunk(c0, c0 + longest, n, tail().hand_host_, out, logits, err);
    }
    if (remote_ != nullptr && remote_->connected() && !remote_->prompt_end(err2) && ok) { err = err2; ok = false; }
    if (!prompt_close(ok, err2) && ok) { err = err2; ok = false; }
    return ok;
}

bool PlainModel::prompt_one(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                            std::string& err) {
    if (opt_.prompt_chunk <= 0 || n <= 0 || prompt_host_ == nullptr) { err.clear(); return false; }
    if (pos < 0 || pos + n > opt_.max_cells) { err = "plain prompt: past the context"; return false; }
    const auto tb = std::chrono::steady_clock::now();
    // one chunk the prompt's length, up to prompt_chunk (prompt_borrow may take fewer)
    if (!prompt_borrow(std::min<int64_t>(n, opt_.prompt_chunk), err)) {
        // a report on WSL 2 (an RTX 2050, 4 GB): the tier lent too little for even a short chunk and every request
        // failed; the windows read the prompt instead (slower, but it answers), said once
        if (borrow_short_) {
            static bool said = false;
            if (!said) std::fprintf(stderr, "strata plain: %s: prompts are read through the decode windows\n", err.c_str());
            said = true;
            err.clear();
        }
        return false;
    }
    static const bool profile = std::getenv("STRATA_PROMPT_PROFILE") != nullptr;
    if (profile)
        std::fprintf(stderr, "strata plain: borrowing the tier's slots %.1f ms\n",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count());
    auto since = [](std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    };
    auto tc = std::chrono::steady_clock::now();
    const bool ok = prompt_chunks(tokens, n, pos, out, logits, err, 0, n, nullptr);
    const double chunks_ms = since(tc);
    tc = std::chrono::steady_clock::now();
    std::string err2;
    if (!prompt_return(err2) && ok) { err = err2; return false; }
    if (profile)
        std::fprintf(stderr, "strata plain: the chunks %.1f ms, giving the tier its slots back %.1f ms\n", chunks_ms, since(tc));
    const auto t0 = std::chrono::steady_clock::now();
    if (ok && !prompt_settle(err)) return false;
    if (profile)
        std::fprintf(stderr, "strata plain: the tier after the prompt: %.1f ms\n",
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return ok;
}

bool PlainModel::prompt_chunks(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                               std::string& err, int64_t c_begin, int64_t c_end, const float* hand_in) {
    if (ds_) return prompt_chunks_ds41(tokens, n, pos, out, logits, err, c_begin, c_end, hand_in);   // XeMaya
    if (glm_) return prompt_chunks_glm5(tokens, n, pos, out, logits, err, c_begin, c_end, hand_in);
    if (q4_) return prompt_chunks_qwen4(tokens, n, pos, out, logits, err, c_begin, c_end, hand_in);   // XeMaya
    PromptBufs& P = pb_;
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head, HD = s.key_length, NKV = nkv_, HV = s.ssm_dt_rank, HK = s.ssm_n_group;
    const int64_t E = s.n_expert, K = s.n_expert_used;
    const int64_t FS = ffn_width(), qw = (has_gate_ ? 2 : 1) * NH * HD;
    const float eps = (float) s.rms_eps;
    const k::QsaShapes qs = [&] {
        k::QsaShapes q = k::qsa_real_shapes();
        q.n_head = NH; q.n_head_kv = NKV; q.head_dim = HD; q.n_rot = s.rope_dims;
        return q;
    }();
    const k::RopeScaling& rs = k::rope_scaling();
    strata::gpu::Stream cs = cs_;
    prefill::Gemm& gm = prompt_gemm().gemm;
    auto f16 = [&](const float* x, int64_t rows, int64_t cols) { prefill::to_f16(x, P.x16, rows * cols, cs); };
    // a dense product from float rows x (ldx a row) in int8 below dense_native_rows_ rows where the weight is the int8
    // products'; false: the caller takes Gemm::native from the FP16 copy
    const bool dense_on = dense_int8_env() && prefill::mmq::chosen();   // as for the experts: PlainModel::prompt_int8
    auto dense = [&](const W& w, const float* x, int64_t ldx, float* y, int64_t T, int64_t ldy = 0) {
        return T < dense_native_rows_ && prompt_dense_int8(w, x, ldx, y, T, ldy);
    };
    auto proj = [&](const W& w, float* y, int64_t T, int64_t ldy = 0, bool half_sums = false) {
        gm.native(P.x16, w.type, w.data, y, T, w.n_out, w.n_in, ldy, half_sums);
    };
    // the routed experts in their quantized blocks (int8 products, iq_mmq: on the matrix engines, else by dp4a where the
    // FP16 products have none either) where every layer's types are theirs (prompt_int8, decided with the buffers),
    // else dequantized to FP16
    const bool use_mmq = P.int8;
    // the CPU's share of the missed experts needs the split's times (measured at load from pinned RAM, on the decode
    // window's kernels: the int8 and the FP16 path take them alike); STRATA_PLAIN_CPU_SHARE=0, or
    // --prefill-cpu-share 0 (STRATA_PREFILL_CPU_SHARE, as Qwen3.8-Flash-Next's): every expert on the GPU
    static const bool cpu_env = [] {
        const char* v = std::getenv("STRATA_PLAIN_CPU_SHARE");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const bool cpu_share = cpu_env && strata::prefill::cpu_share_setting() != 0.0 && split_.c > 0.0 && split_.p > 0.0 &&
                           P.cpu_cap > 0;
    static const bool prompt_attn_on = [] {   // STRATA_PLAIN_PROMPT_ATTN=0: the decode's attention kernel
        const char* v = std::getenv("STRATA_PLAIN_PROMPT_ATTN");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    PromptGemm& pg = prompt_gemm();
    const int64_t rows_id = P.T * std::max<int64_t>(K, 1);   // the identity's rows: the routed ones, or a dense chunk's
    if (use_mmq && !pg.identity) {
        prefill::mmq::iota(P.identity, rows_id, cs);
        pg.identity = true;
    }
    // STRATA_PROMPT_PROFILE=1: the time of each stage, the stream synchronized after each (slower; for finding where it
    // goes): 0 the GDN layers, 4 the attention layers, 1 the router and the host's grouping, 2 the experts, 3 the shared
    // expert and the combine
    static const bool profile = std::getenv("STRATA_PROMPT_PROFILE") != nullptr;
    double stage_ms[10] = {};   // 5-9: the GDN layers' parts (stage 0 is their sum)
    int64_t cpu_n = 0, cpu_rows = 0, miss_n = 0;   // for the profile: the CPU's experts and rows, the missed experts
    auto mark = [&](int stage, std::chrono::steady_clock::time_point& t) {
        if (!profile) return;
        strata::gpu::stream_sync(cs);
        const auto now = std::chrono::steady_clock::now();
        stage_ms[stage] += std::chrono::duration<double, std::milli>(now - t).count();
        t = now;
    };
    auto t_mark = std::chrono::steady_clock::now();
    // XEMAYA_DUMP_LAYERS=1 (debugging against llama-eval-callback): a chunk's rows after each part of a block, their
    // sum and first values, the stream synchronized for each
    static const bool dump_layers = std::getenv("XEMAYA_DUMP_LAYERS") != nullptr;
    auto dump = [&](const char* what, int64_t l, const float* dev, int64_t rows, int64_t width) {
        if (!dump_layers) return;
        std::vector<float> h((size_t) (rows * width));
        if (!strata::gpu::stream_sync(cs) || !strata::gpu::copy(h.data(), dev, h.size() * 4)) return;
        double sum = 0;
        for (float v : h) sum += v;
        // llama-eval-callback's excerpt: the first and last 3 rows, the first and last 3 values of each
        std::fprintf(stderr, "dump %s-%lld = {%lld, %lld} sum = %.6f vals", what, (long long) l, (long long) width,
                     (long long) rows, sum);
        for (int64_t r = 0; r < rows; ++r) {
            if (rows > 6 && r >= 3 && r < rows - 3) continue;
            for (int64_t c = 0; c < width; ++c)
                if (width <= 6 || c < 3 || c >= width - 3) std::fprintf(stderr, " %.4f", h[(size_t) (r * width + c)]);
        }
        std::fprintf(stderr, "\n");
    };
    try {
        // the chunk's routes, every MoE layer's, for the adaptive tier's counts (below, after the chunk)
        const int64_t L = n_moe_;
        std::vector<int32_t> routes(disp_.usage.empty() ? 0 : (size_t) (L * P.T * K));
        const int64_t c_last = std::min(n, c_end);
        if (!first())   // the rows handed on, into this stage's own pinned memory (and its rows out from there)
            std::memcpy(hand_host_, hand_in, (size_t) ((c_last - c_begin) * N) * 4);
        for (int64_t c0 = c_begin; c0 < c_last; c0 += P.T) {
            const int64_t T = std::min<int64_t>(P.T, c_last - c0), p0 = pos + c0;
            float* hand = hand_host_ != nullptr ? hand_host_ + (c0 - c_begin) * N : nullptr;
            // the chunk's inputs: embedding rows (a later stage: the rows handed on), per-token step counts and rotary
            // positions
            for (int64_t t = 0; t < T; ++t) {
                const int32_t tok = tokens[c0 + t];
                if (tok < 0 || tok >= n_vocab_ || (first() && !embed(tok, p0 + t, P.emb + t * N))) {
                    err = "plain prompt: a token is out of the vocabulary";
                    return false;
                }
                k::qsa_step_fill(P.h_steps + t * k::kStepCount, p0 + t, qs);
                for (int64_t hd = 0; hd < NH; ++hd) P.h_pos[t * NH + hd] = (int32_t) (p0 + t);
                for (int64_t hd = 0; hd < NKV; ++hd) P.h_pos[T * NH + t * NKV + hd] = (int32_t) (p0 + t);
                P.h_pos[T * (NH + NKV) + t] = (int32_t) (p0 + t);
            }
            if (mm_ && !strata::gpu::copy_async(P.mm_pos, P.h_pos + T * (NH + NKV), (size_t) T * 4, cs)) {
                err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                return false;
            }
            if (!strata::gpu::copy_async(P.x, first() ? P.emb : hand, (size_t) (T * N) * 4, cs) ||
                !strata::gpu::copy_async(P.steps, P.h_steps, (size_t) (T * k::kStepCount) * 4, cs) ||
                !strata::gpu::copy_async(P.pos_q, P.h_pos, (size_t) (T * NH) * 4, cs) ||
                !strata::gpu::copy_async(P.pos_k, P.h_pos + T * NH, (size_t) (T * NKV) * 4, cs)) {
                err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                return false;
            }
            P.h_dense_bounds[0] = 0;
            P.h_dense_bounds[1] = (int32_t) T;
            if (!strata::gpu::copy_async(P.dense_bounds, P.h_dense_bounds, 2 * sizeof(int32_t), cs)) {
                err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                return false;
            }
            if (dense_on && !pg.identity) {   // the dense products' row map (the experts' sets it too)
                prefill::mmq::iota(P.identity, rows_id, cs);
                pg.identity = true;
            }
            // from the normed rows: int8 where it can, else FP16 (x16, written once a layer if any product needs it),
            // its sums in FP16 where that was measured faster (a norm's rows keep them in FP16's range)
            auto proj_hn = [&](const W& w, float* y, int64_t ldy = 0) {
                if (!dense(w, P.hn, N, y, T, ldy)) proj(w, y, T, ldy, dense_half_sums_);
            };
            // the last token's logits, by the decode's head (an encoder's chunks write their rows instead, below)
            auto last_logits = [&] {
                if (c0 + T < n || enc_out_ != nullptr) return;
                k::native_qsa_rms_norm_weighted(P.x + (T - 1) * N, out_norm_, P.hn, (int) N, 1, eps, cs);
                if (head_.type == 30) {   // a BF16 head, as the decode reads it
                    k::bf16_gemv_fp32_mmvf_multi(P.hn, head_.n_in, static_cast<const uint16_t*>(head_.data), logits_,
                                                 head_.n_out, head_.n_in, head_.n_out, 1, cs);
                } else {
                    k::native_quantize_q8_1(P.hn, xq_, head_.n_in, 1, cs);
                    k::native_mmvq(head_.type, head_.data, xq_, logits_, head_.n_in, head_.n_out, 1, cs);
                }
                k::SamplerParams sp = sampler_;
                sp.counter = (uint64_t) (p0 + T - 1);   // the last token's position, as forward counts
                k::sample_tokens(logits_, 1, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
            };
            // the MTP layer after the trunk, its K/V a cell ahead: row t pairs the trunk's normed row t with the token
            // after it (the prompt's last row with a stand-in, rewritten by spec_start once the token is picked)
            const bool mtp_chunk = has_mtp_ && p0 + T < opt_.max_cells;
            for (int64_t l = lb_; l < le_ + (mtp_chunk ? 1 : 0); ++l) {
                const bool is_mtp = l == s.n_layer;
                if (is_mtp) {
                    last_logits();
                    k::native_qsa_rms_norm_weighted(P.x, out_norm_, P.hn, (int) N, (int) T, eps, cs);
                    if (c0 + T >= n &&
                        !strata::gpu::copy_async(mtp_h_, P.hn + (T - 1) * N, (size_t) N * 4, cs)) {
                        err = std::string("plain prompt: the MTP layer's input: ") + strata::gpu::last_error();
                        return false;
                    }
                    k::native_qsa_rms_norm_weighted(P.hn, mtp_hnorm_, P.mix, (int) N, (int) T, eps, cs);
                    for (int64_t t = 0; t < T; ++t) {   // the stream has synchronized since the chunk's uploads
                        const int32_t tok = c0 + t + 1 < n ? tokens[c0 + t + 1] : tokens[n - 1];
                        if (!embed(tok, p0 + 1 + t, P.emb + t * N)) {
                            err = "plain prompt: a token is out of the vocabulary";
                            return false;
                        }
                        k::qsa_step_fill(P.h_steps + t * k::kStepCount, p0 + 1 + t, qs);
                        for (int64_t hd = 0; hd < NH; ++hd) P.h_pos[t * NH + hd] = (int32_t) (p0 + 1 + t);
                        for (int64_t hd = 0; hd < NKV; ++hd) P.h_pos[T * NH + t * NKV + hd] = (int32_t) (p0 + 1 + t);
                    }
                    if (!strata::gpu::copy_async(P.x, P.emb, (size_t) (T * N) * 4, cs) ||
                        !strata::gpu::copy_async(P.steps, P.h_steps, (size_t) (T * k::kStepCount) * 4, cs) ||
                        !strata::gpu::copy_async(P.pos_q, P.h_pos, (size_t) (T * NH) * 4, cs) ||
                        !strata::gpu::copy_async(P.pos_k, P.h_pos + T * NH, (size_t) (T * NKV) * 4, cs)) {
                        err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                        return false;
                    }
                    k::native_qsa_rms_norm_weighted(P.x, mtp_enorm_, P.hn, (int) N, (int) T, eps, cs);
                    k::concat_rows(P.qfull, P.hn, P.mix, N, T, cs);
                    if (!dense(mtp_eh_, P.qfull, 2 * N, P.x, T)) {
                        f16(P.qfull, T, 2 * N);
                        proj(mtp_eh_, P.x, T);
                    }
                }
                if (!is_mtp) bind_block(l);   // a streamed block's matrices
                const Block& b = is_mtp ? mtp_ : blocks_[(size_t) l];
                const int64_t pa = is_mtp ? p0 + 1 : p0;   // the rows' first position
                k::native_qsa_rms_norm_weighted(P.x, b.attn_norm, P.hn, (int) N, (int) T, eps, cs);
                f16(P.hn, T, N);
                if (b.recurrent) {
                    auto part = [&](int stage) {   // the profile's GDN parts, summed into stage 0 as well
                        if (!profile) return;
                        const auto t0 = t_mark;
                        mark(stage, t_mark);
                        if (stage != 0) stage_ms[0] += std::chrono::duration<double, std::milli>(t_mark - t0).count();
                    };
                    part(0);   // the norm and its FP16 copy
                    proj_hn(b.qkv, P.qkv);
                    proj_hn(b.z, P.z);
                    part(5);
                    for (const auto& [w, y] : {std::pair<const W*, float*>{&b.alpha, P.ab}, {&b.beta, P.ab + HV}}) {
                        if (w->type == 0)   // F32 (Qwen3.6), from the FP32 rows as the router
                            k::f32_gemm_rows(P.hn, N, static_cast<const float*>(w->data), y, 2 * HV, w->n_in,
                                             w->n_out, T, cs);
                        else
                            proj(*w, y, T, 2 * HV);
                    }
                    part(6);
                    prefill::gdn_gates(P.ab, b.dt, b.a, P.gate, P.beta, T, cs, HK, HV);
                    prefill::gdn_conv(gdn_conv_[(size_t) b.gdn], P.qkv, b.conv, P.h, T, eps, cs, HK, HV);
                    part(7);
                    prefill::gdn_recurrence(gdn_state_[(size_t) b.gdn], P.h, P.gate, P.beta, P.z, b.ssm_norm, eps, P.y,
                                            P.y16, T, cs, HK, HV, /*silu=*/true);
                    part(8);
                    // (y16, the normed and gated output, exists only in FP16: no float rows to round to int8; normed,
                    // its sums in FP16 as proj_hn's)
                    gm.native(P.y16, b.ssm_out.type, b.ssm_out.data, P.mix, T, b.ssm_out.n_out, b.ssm_out.n_in, 0,
                              dense_half_sums_);
                    part(9);
                } else {
                    const int64_t a = b.attn;
                    proj_hn(b.q, P.qfull);
                    proj_hn(b.k, P.kraw);
                    proj_hn(b.v, P.vcur);
                    // the norm and RoPE take at most 65535 rows a launch: the chunk's heads in token slices
                    auto norm_rope = [&](const float* in, int64_t in_row, const float* gamma, float* out, int64_t heads,
                                         const int32_t* pos, int64_t dim = 0) {
                        if (dim == 0) dim = HD;
                        const int64_t per = 65535 / heads;
                        for (int64_t t0 = 0; t0 < T; t0 += per)
                            k::native_qsa_rms_norm_rope(in + t0 * heads * in_row, (int) in_row, gamma, out + t0 * heads * dim,
                                                        (int) (std::min(per, T - t0) * heads), (int) dim,
                                                        (int) s.rope_dims, eps, rs, pos + t0 * heads, cs);
                    };
                    norm_rope(P.qfull, qw / NH, b.q_norm, P.qcur, NH, P.pos_q);
                    norm_rope(P.kraw, HD, b.k_norm, P.kcur, NKV, P.pos_k);
                    if (opt_.kv_int8)
                        k::kv_append_q8_steps(k_q_[(size_t) a], v_q_[(size_t) a], k_scale_[(size_t) a],
                                              v_scale_[(size_t) a], page_table_, P.steps, k::kStepCount, P.kcur, P.vcur,
                                              (int) (NKV * HD), (int) T, qs, cs);
                    else
                        k::kv_append_steps(k_pool_[(size_t) a], v_pool_[(size_t) a], page_table_, P.steps,
                                           k::kStepCount, P.kcur, P.vcur, (int) (NKV * HD), (int) T, qs, cs);
                    const k::QsaAttnPools pools = kv_pools((size_t) a);
                    // the prompt attention (prompt_attn: K and V read once a block of queries), else the decode's
                    // kernel: every query reads the cells up to its own; the grid as wide as the chunk's last context (not
                    // the cache's capacity: no graph holds it), as many queries a launch as the scratch takes
                    const int64_t cap = std::min<int64_t>(opt_.max_cells, pa + T);
                    const int64_t per_q = (int64_t) k::qsa_decode_attn_scratch_floats(cap, qs);
                    const int64_t nq_max = std::max<int64_t>(1, std::min<int64_t>((int64_t) opt_.max_t * attn_scratch_floats_ / per_q, 4096));
                    bool batched = false;
                    if (mm_) {   // XeMaya, MiniMax-M3: the sparse attention (kernels/minimax.hpp), a query a work-item
                        const int64_t ID = s.idx_key_length;
                        const int32_t *sel = nullptr, *cnt = nullptr;
                        if (!b.dense_ffn && !k::mm_msa_dense()) {
                            proj_hn(b.idx_q, P.mm_iqr);
                            proj_hn(b.idx_k, P.mm_ikr);
                            norm_rope(P.mm_iqr, ID, b.idx_q_norm, P.mm_iq, NKV, P.pos_k, ID);
                            norm_rope(P.mm_ikr, ID, b.idx_k_norm, P.mm_ik, 1, P.mm_pos, ID);
                            k::mm_idx_append(mm_idx_[(size_t) a], P.steps, k::kStepCount, P.mm_ik, (int) ID, (int) T, cs);
                            k::mm_msa_select(P.mm_iq, mm_idx_[(size_t) a], P.steps, k::kStepCount, (int) T, (int) NKV,
                                             (int) ID, (int) s.idx_block_size, (int) s.idx_top_k,
                                             (int) s.idx_local_blocks,
                                             std::min<int64_t>(mm_blocks_, (pa + T - 1) / s.idx_block_size + 1),
                                             P.mm_scores, P.mm_sel, P.mm_cnt, cs);
                            sel = P.mm_sel;
                            cnt = P.mm_cnt;
                        }
                        if (!k::mm_msa_attn_xmx_on() ||
                            !k::mm_msa_attn_xmx(P.qcur, k_pool_[(size_t) a], v_pool_[(size_t) a], page_table_, P.steps,
                                                k::kStepCount, sel, cnt, (int) s.idx_top_k, (int) s.idx_block_size,
                                                qs, P.attn, T, cs))
                            k::mm_msa_attn(P.qcur, k_pool_[(size_t) a], v_pool_[(size_t) a], page_table_, P.steps,
                                           k::kStepCount, sel, cnt, (int) s.idx_top_k, (int) s.idx_block_size, qs, 1,
                                           nullptr, P.attn, T, cs);
                        batched = true;
                    }
                    batched = batched ||
                              (prompt_attn_on && !opt_.kv_int8 &&   // prompt_attn reads FP16 pools
                               k::prompt_attn(P.qcur, k_pool_[(size_t) a], v_pool_[(size_t) a], page_table_, pa, T, qs,
                                              P.attn, cs));
                    for (int64_t t = 0; !batched && t < T; t += nq_max) {
                        const int nq = (int) std::min<int64_t>(nq_max, T - t);
                        k::qsa_dense_attn_batch(P.qcur + t * NH * HD, pools, P.steps + t * k::kStepCount, cap, qs,
                                                attn_scratch_, P.attn + t * NH * HD, nq, cs);
                    }
                    const float* ao = P.attn;
                    if (has_gate_) {
                        k::native_qsa_gate_apply(P.attn, P.qfull, P.attn32, (int) (T * NH), (int) HD, cs);
                        ao = P.attn32;
                    }
                    if (!dense(b.o, ao, NH * HD, P.mix, T)) {
                        f16(ao, T, NH * HD);
                        proj(b.o, P.mix, T, 0, dense_half_sums_);   // averages of V's rows: in FP16's range as well
                    }
                }
                if (dump_layers && !b.recurrent) {
                    dump("Qcur", l, P.qcur, T, NH * HD);
                    dump("Kcur", l, P.kcur, T, NKV * HD);
                    dump("Vcur", l, P.vcur, T, NKV * HD);
                    dump("kqv_out", l, P.attn, T, NH * HD);
                }
                dump("attn_out", l, P.mix, T, N);
                k::add_inplace(P.x, P.mix, T * N, cs);
                dump("ffn_inp", l, P.x, T, N);
                mark(b.recurrent ? 0 : 4, t_mark);

                if (mm_) {   // XeMaya, MiniMax-M3: swiglu-oai in the dense FFN and the shared expert, the sigmoid router
                    k::native_qsa_rms_norm_weighted(P.x, b.post_norm, P.hn, (int) N, (int) T, eps, cs);
                    if (!b.dense_ffn) {
                        k::f32_gemm_rows(P.hn, N, b.router, P.rlog, E, N, E, T, cs);
                        const float scale = s.expert_weights_scale > 0 ? (float) s.expert_weights_scale : 1.0f;
                        k::glm5_router_sigmoid(P.rlog, b.router_b, (int) T, (int) E, (int) K, s.expert_weights_norm,
                                               scale, P.ids, P.w, cs);
                    }
                    f16(P.hn, T, N);
                    const int64_t FW = b.sh_gate.n_out;
                    proj_hn(b.sh_gate, P.sh_gate);
                    proj_hn(b.sh_up, P.sh_up);
                    auto down = [&](float* y) {   // the activation in FP32, then down (x16 is free by then)
                        k::glm5_swiglu_clamp(P.sh_gate, P.sh_up, P.sh_gate, T * FW, -k::kSwigluOaiLimit, cs);
                        if (!dense(b.sh_down, P.sh_gate, FW, y, T)) {
                            f16(P.sh_gate, T, FW);
                            proj(b.sh_down, y, T);
                        }
                    };
                    if (b.dense_ffn) {
                        down(P.moe_out);
                    } else {
                        const int64_t ml = s.moe_index(l);
                        PromptRouted rst;
                        if (!prompt_routed(ml, T, cpu_share, routes.empty() ? nullptr : routes.data() + ml * P.T * K,
                                           [&](int stage) { mark(stage, t_mark); }, rst, err))
                            return false;
                        cpu_n += rst.cpu_n;
                        cpu_rows += rst.cpu_rows;
                        miss_n += rst.miss_n;
                        down(P.shared);
                        dump("ffn_shexp", l, P.shared, T, N);
                        dump("ffn_moe_weights", l, P.w, T, K);
                        k::native_moe_combine_multi(P.parts, P.w, P.shared, P.moe_out, N, K, (int) T, cs);
                    }
                    dump("ffn_out", l, P.moe_out, T, N);
                    k::add_inplace(P.x, P.moe_out, T * N, cs);
                    dump("l_out", l, P.x, T, N);
                    mark(3, t_mark);
                    continue;
                }
                if (dense_) {   // qwen35's FFN: gate and up from the normed rows, the SwiGLU, down; int8 where it can
                    k::native_qsa_rms_norm_weighted(P.x, b.post_norm, P.hn, (int) N, (int) T, eps, cs);
                    f16(P.hn, T, N);
                    proj_hn(b.sh_gate, P.sh_gate);
                    proj_hn(b.sh_up, P.sh_up);
                    if (T < dense_native_rows_ && dense_int8_ok(b.sh_down)) {
                        // the SwiGLU in FP32 rows for the int8 product: the chunk as one row (the kernel is
                        // element-wise, and takes at most 8 rows)
                        k::native_swiglu_f32(P.sh_gate, P.sh_up, P.sh_gate, (int) (FS * T), 1, cs);
                        dense(b.sh_down, P.sh_gate, FS, P.moe_out, T);
                    } else {   // into FP16 (x16 is free again) for Gemm::native
                        prefill::swiglu_pair(P.sh_gate, P.sh_up, P.x16, T, cs, FS);
                        // its sums in FP16 too where they were measured faster, as llama.cpp's cuBLAS products of FP16
                        // weights take every product's (its default precision): the SwiGLU's rows are in FP16 already
                        proj(b.sh_down, P.moe_out, T, 0, dense_half_sums_);
                    }
                    k::add_inplace(P.x, P.moe_out, T * N, cs);
                    mark(3, t_mark);
                    if (!is_mtp) unbind_block(l);
                    continue;
                }

                // the MoE
                k::native_qsa_rms_norm_weighted(P.x, b.post_norm, P.hn, (int) N, (int) T, eps, cs);
                k::f32_gemm_rows(P.hn, N, b.router, P.rlog, E, N, E, T, cs);
                k::router_top10(P.rlog, (int) T, (int) E, (int) K, P.ids, P.w, cs);
                f16(P.hn, T, N);
                if (has_shared_) {
                    proj_hn(b.sh_gate, P.sh_gate);
                    proj_hn(b.sh_up, P.sh_up);
                    k::f32_gemm_rows(P.hn, N, b.sh_gate_inp, P.sh_g, 1, N, 1, T, cs);
                }
                // the routed experts grouped by expert (prompt_routed), into parts in routing order
                const int64_t ml = is_mtp ? n_moe_ - 1 : s.moe_index(l);
                PromptRouted rst;
                if (!prompt_routed(ml, T, cpu_share, routes.empty() ? nullptr : routes.data() + ml * P.T * K,
                                   [&](int stage) { mark(stage, t_mark); }, rst, err))
                    return false;
                cpu_n += rst.cpu_n;
                cpu_rows += rst.cpu_rows;
                miss_n += rst.miss_n;
                if (has_shared_) {   // shared = down(silu(gate) * up): the SwiGLU into FP16 (x16 is free again)
                    prefill::swiglu_pair(P.sh_gate, P.sh_up, P.x16, T, cs, FS);
                    proj(b.sh_down, P.shared, T);
                }
                k::native_moe_combine_multi(P.parts, P.w, has_shared_ ? P.shared : nullptr, P.moe_out, N, K, (int) T,
                                            cs, has_shared_ ? P.sh_g : nullptr);
                k::add_inplace(P.x, P.moe_out, T * N, cs);
                mark(3, t_mark);
            }
            if (enc_out_ != nullptr) {   // encode: every row through the final norm, to the host
                k::native_qsa_rms_norm_weighted(P.x, out_norm_, P.hn, (int) N, (int) T, eps, cs);
                if (!strata::gpu::stream_sync(cs) ||
                    !strata::gpu::copy(enc_out_ + (c0 - c_begin) * N, P.hn, (size_t) (T * N) * 4)) {
                    err = std::string("plain prompt: the encoder's rows: ") + strata::gpu::last_error();
                    return false;
                }
            } else if (!last()) {   // the rows to the next stage
                if (!strata::gpu::copy_async(hand, P.x, (size_t) (T * N) * 4, cs)) {
                    err = std::string("plain prompt: the rows to the next GPU: ") + strata::gpu::last_error();
                    return false;
                }
            } else if (!mtp_chunk) {
                last_logits();
            }
            if (!routes.empty()) {
                // the counts start from the prompt's routing at the tier's steady state (seed_usage), as Qwen3.8-
                // Flash-Next's; the rounds themselves are left to the decode
                for (int64_t ml : moe_local_)   // this stage's layers' routes (seed_usage at the prompt's end)
                    for (int64_t i = 0; i < T * K; ++i) ++prompt_routed_[(size_t) (ml * E + routes[(size_t) (ml * P.T * K + i)])];
            }
        }
    } catch (const std::exception& e) {
        err = std::string("plain prompt: ") + e.what();
        return false;
    }
    if (!strata::gpu::stream_sync(cs)) {
        err = std::string("plain prompt: ") + strata::gpu::last_error();
        return false;
    }
    if (c_end < n) return true;   // a layer split's chunk: the stage's part of the prompt goes on with the next
    windows_ += (n + opt_.max_t - 1) / opt_.max_t;
    mtp_h_set_ = has_mtp_ && pos + n < opt_.max_cells;   // the trunk's last row is in mtp_h_ for spec_start
    if (profile)
        std::fprintf(stderr, "strata plain: prompt of %lld tokens: GDN %.1f ms, attention %.1f, router and grouping %.1f, "
                             "experts %.1f, shared and combine %.1f\n", (long long) n, stage_ms[0], stage_ms[4], stage_ms[1],
                     stage_ms[2], stage_ms[3]);
    if (profile && stage_ms[0] > 0.0)
        std::fprintf(stderr, "strata plain: the GDN layers: in-projections %.1f ms, alpha and beta %.1f, gates and conv %.1f, "
                             "recurrence %.1f, out-projection %.1f\n", stage_ms[5], stage_ms[6], stage_ms[7], stage_ms[8],
                     stage_ms[9]);
    if (profile)
        std::fprintf(stderr, "strata plain: prompt experts not in VRAM %lld, of them on the CPU %lld (%lld rows)\n",
                     (long long) miss_n, (long long) cpu_n, (long long) cpu_rows);
    if (!last()) return true;
    *out = ((volatile int32_t*) h_out_)[0];
    if (logits != nullptr && !strata::gpu::copy(logits, logits_, (size_t) n_vocab_ * 4)) {
        err = "plain prompt: reading the logits failed";
        return false;
    }
    return true;
}

}  // namespace strata::core
