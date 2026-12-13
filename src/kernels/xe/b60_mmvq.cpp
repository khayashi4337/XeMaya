// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/b60_mmvq.cpp - see include/strata/kernels/b60_mmvq.hpp.
//
// Q4_K weights times Q8_1 activations (the decode's matrix-vector products), laid out for GPUs whose native
// sub-group is 16 lanes wide (Intel Xe2, the Arc B-series).
//
// Why another kernel: the native kernels (native_mmvq.cpp) follow CUDA's mmvq.  A 32-lane warp splits each
// 144-byte weight block over 16 lanes, every lane reading 8 scattered bytes; on an Arc Pro B60 that reads the
// weights at 90-200 GB/s of the 454 GB/s its memory delivers (mmvq_bench, 2026-12-14).
//
// The layout here:
//  1. One lane owns whole weight blocks and reads each as 16-byte vectors, so the lanes of a sub-group read
//     consecutive blocks of a row: one contiguous stretch of memory.  A row with fewer blocks than the sub-group
//     has lanes shares the sub-group with other rows (lanes_per_row).
//  2. The activations are copied once a work-group into local memory, in an order where the lanes (which hold
//     consecutive blocks) read consecutive 16-byte vectors, so no two lanes wait on the same local-memory bank.
//     Beside the codes go d8 and d8 * sum(codes): the second is the min term's factor, which does not depend on
//     the weights, so it is computed once here instead of once a row.
//  3. A lane may hold several rows' blocks in registers (rows_per_lane) and apply each activation vector it reads
//     to all of them.
//
// The arithmetic of a block is ggml's vec_dot_q4_K_q8_1 (8 sub-blocks of 32 values: d * sum(scale * d8 * dot) -
// dmin * sum(min * d8 * sum(q8))).  The float sums run in another order than the native kernels', so results
// differ from them by a few ulp.
#include "strata/kernels/b60_mmvq.hpp"
#include "strata/core/runtime.hpp"
#include "cuda_intrinsics.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace strata::kernels {
namespace {
namespace syclex = sycl::ext::oneapi::experimental;
using xe::dp4a;

// ---- ggml's block formats (the same layouts as native_mmvq.cpp's Q4KBlock and Q81Block) ----
constexpr int VALUES_PER_Q4K_BLOCK = 256;   // ggml's QK_K
constexpr int VALUES_PER_Q8_1_BLOCK = 32;   // ggml's QK8_1
// Q4_K's 256 values are 8 sub-blocks of 32, each with its own 6-bit scale and min; one Q8_1 block covers one
constexpr int SUB_BLOCKS_PER_Q4K_BLOCK = VALUES_PER_Q4K_BLOCK / VALUES_PER_Q8_1_BLOCK;
constexpr int Q4K_PACKED_SCALE_BYTES = 12;  // the 8 scales and 8 mins, 6 bits each
struct Q4KBlock {
    sycl::half2 d_and_dmin;                          // super-block scale for the scales, and for the mins
    uint8_t packed_scales[Q4K_PACKED_SCALE_BYTES];
    uint8_t codes[VALUES_PER_Q4K_BLOCK / 2];         // 4-bit codes: a byte holds sub-block 2p's and 2p+1's value
};
struct Q81Block {
    // the codes' scale d8, and the sum of the original float values.  This kernel uses only d8: the min term needs
    // d8 * sum(codes), which ggml's CUDA mmvq (and native_mmvq.cpp) compute from the codes, not this stored sum
    // of the floats; taking the stored one would change the results by more than rounding.
    sycl::half2 d_and_sum;
    int8_t codes[VALUES_PER_Q8_1_BLOCK];
};
static_assert(sizeof(Q4KBlock) == 144 && sizeof(Q81Block) == 36, "ggml's block_q4_K and block_q8_1");

// ---- how a block is read and unpacked ----
using Vector16Bytes = sycl::uint4;   // the width each weight load reads
constexpr int BYTES_PER_WORD = sizeof(uint32_t);
constexpr int WORDS_PER_VECTOR = sizeof(Vector16Bytes) / BYTES_PER_WORD;
constexpr int WORDS_PER_Q4K_BLOCK = sizeof(Q4KBlock) / BYTES_PER_WORD;
constexpr int VECTORS_PER_Q4K_BLOCK = sizeof(Q4KBlock) / sizeof(Vector16Bytes);
static_assert(sizeof(Q4KBlock) % sizeof(Vector16Bytes) == 0, "a weight block must be whole 16-byte vectors");
constexpr int FIRST_SCALE_WORD = offsetof(Q4KBlock, packed_scales) / BYTES_PER_WORD;
constexpr int FIRST_CODE_WORD = offsetof(Q4KBlock, codes) / BYTES_PER_WORD;
// a sub-block's 32 values in 4-value words: its 4-bit codes (shared with its pair) and its 8-bit activations
constexpr int WORDS_PER_SUB_BLOCK = VALUES_PER_Q8_1_BLOCK / BYTES_PER_WORD;
constexpr int ACTIVATION_HALVES = WORDS_PER_SUB_BLOCK / WORDS_PER_VECTOR;   // a sub-block's codes as 16-byte halves
constexpr int BITS_PER_CODE = 4;
constexpr uint32_t LOW_NIBBLE_OF_EACH_BYTE = 0x0f0f0f0fu;
constexpr int ONE_IN_EACH_BYTE = 0x01010101;   // dp4a with it: the sum of the other word's 4 signed bytes
// ggml's get_scale_min_k4: the low 6 bits of a byte, or 4 low bits from one byte and 2 high bits from another
constexpr int SIX_BIT_MASK = 0x3F, FOUR_BIT_MASK = 0xF, HIGH_TWO_BITS_SHIFT = 6;

// ---- the launch shape ----
// Sub-groups of a work-group: they share one copy of the activations in local memory, so more of them copy it
// less often, but a larger work-group with its local memory leaves fewer work-groups running at once.  8 (a
// 128-lane work-group) is the size the read-only probes (experiments/mmvq-own/pattern*.cpp) reached 443-450 GB/s
// with on the B60; other sizes were not measured for this kernel.
constexpr int SUB_GROUPS_PER_WORK_GROUP = 8;
constexpr int MAX_ACTIVATION_COLUMNS = 4;      // the decode's verify window is at most 3 tokens
// The default register file is 128 registers of 64 bytes for 16 lanes: 512 bytes a lane.  A kernel whose
// weight blocks and activations in flight need more than this share of it asks for the large register file
// (256 registers), which halves the threads an execution unit runs at once, so it is asked for only when needed.
// REGISTER_BYTES_LEFT_FOR_THE_REST is an estimate of the rest a lane keeps live (indices, the sums, a
// sub-block's unpacked codes): with it, 2 rows and 1 column (328 bytes) stay in the default file, and IGC's dump
// of that kernel shows numGRF=128 and no spills (2026-12-14, IGC 2.28.4); 2 rows and 3 columns (408) do not.
constexpr int DEFAULT_REGISTER_BYTES_PER_LANE = 512;
constexpr int REGISTER_BYTES_LEFT_FOR_THE_REST = 112;

template<int SUB_GROUP_SIZE, int COLUMNS, int LANES_PER_ROW, int ROWS_PER_LANE>
struct Q4KTimesQ81Kernel {
    // n_out rows of n_in / 256 Q4KBlocks, as 16-byte vectors: typed so the compiler knows each load is a whole
    // aligned vector (b60_q4_k_mmvq checks the alignment)
    const Vector16Bytes* weight_vectors;
    const uint8_t* activations;      // COLUMNS columns of n_in / 32 Q81Blocks
    float* output;                   // COLUMNS columns of n_out floats
    int n_in, n_out;
    // the staged activations: their codes as [column][half][sub_block][block_in_row] 16-byte vectors, and
    // [column][sub_block][block_in_row] (d8, d8 * sum of the codes).
    // Why block_in_row is the fastest index: at one step the 16 lanes of a sub-group hold 16 consecutive blocks
    // and all read the same sub_block, so with this order they read 16 consecutive vectors.  In the natural order
    // ([block][sub_block], as in global memory) they would be 8 sub-blocks x 32 bytes = 256 bytes apart, all on
    // the same local-memory bank, and would be served one after another (this cost 30% on the B60: 3 columns of
    // attn_q took 121 us before the reorder, 92 after).
    sycl::local_accessor<sycl::int4, 1> staged_codes;
    sycl::local_accessor<sycl::float2, 1> staged_scale_and_sum;

    static constexpr int ROWS_SHARING_A_SUB_GROUP = SUB_GROUP_SIZE / LANES_PER_ROW;
    static constexpr int ROWS_PER_WORK_GROUP = ROWS_SHARING_A_SUB_GROUP * SUB_GROUPS_PER_WORK_GROUP * ROWS_PER_LANE;
    static constexpr int REGISTER_BYTES_IN_FLIGHT =
        ROWS_PER_LANE * (int) sizeof(Q4KBlock)                                       // the rows' weight blocks
        + COLUMNS * (WORDS_PER_SUB_BLOCK * BYTES_PER_WORD + (int) sizeof(sycl::float2));   // one sub-block's activations
    static constexpr bool NEEDS_LARGE_REGISTER_FILE =
        REGISTER_BYTES_IN_FLIGHT > DEFAULT_REGISTER_BYTES_PER_LANE - REGISTER_BYTES_LEFT_FOR_THE_REST;

    // ggml's get_scale_min_k4: sub-block `sub_block`'s 6-bit scale and min, from the 12 packed bytes
    static void unpack_scale_and_min(const uint32_t* block_words, int sub_block, int& scale, int& min) {
        auto packed_byte = [&](int index) {
            const uint32_t word = block_words[FIRST_SCALE_WORD + index / BYTES_PER_WORD];
            return (int) ((word >> (8 * (index % BYTES_PER_WORD))) & 0xFF);
        };
        constexpr int HALF = SUB_BLOCKS_PER_Q4K_BLOCK / 2;
        if (sub_block < HALF) {
            scale = packed_byte(sub_block) & SIX_BIT_MASK;
            min = packed_byte(sub_block + HALF) & SIX_BIT_MASK;
        } else {
            scale = (packed_byte(sub_block + HALF) & FOUR_BIT_MASK)
                    | ((packed_byte(sub_block - HALF) >> HIGH_TWO_BITS_SHIFT) << BITS_PER_CODE);
            min = (packed_byte(sub_block + HALF) >> BITS_PER_CODE)
                  | ((packed_byte(sub_block) >> HIGH_TWO_BITS_SHIFT) << BITS_PER_CODE);
        }
    }

    static std::size_t staged_codes_index(int column, int half, int sub_block, int block_in_row, int blocks_per_row) {
        return ((std::size_t) (column * ACTIVATION_HALVES + half) * SUB_BLOCKS_PER_Q4K_BLOCK + sub_block) * blocks_per_row
               + block_in_row;
    }
    static std::size_t staged_scale_index(int column, int sub_block, int block_in_row, int blocks_per_row) {
        return ((std::size_t) column * SUB_BLOCKS_PER_Q4K_BLOCK + sub_block) * blocks_per_row + block_in_row;
    }

    // Every lane of the work-group copies some of the activation blocks into local memory, and computes the min
    // term's factor d8 * sum(codes) once here: it depends only on the activations, so doing it per weight row (as
    // the native kernels do) repeats it for every row.
    void stage_activations(const sycl::nd_item<1>& item, int blocks_per_row) const {
        const int q81_blocks_per_column = n_in / VALUES_PER_Q8_1_BLOCK;
        const int lanes_in_work_group = (int) item.get_local_range(0);
        for (int index = (int) item.get_local_id(0); index < COLUMNS * q81_blocks_per_column; index += lanes_in_work_group) {
            const int column = index / q81_blocks_per_column, q81_block = index % q81_blocks_per_column;
            const int block_in_row = q81_block / SUB_BLOCKS_PER_Q4K_BLOCK, sub_block = q81_block % SUB_BLOCKS_PER_Q4K_BLOCK;
            const auto* source = reinterpret_cast<const Q81Block*>(activations) + index;
            const auto* code_words = reinterpret_cast<const uint32_t*>(source->codes);
            const float d8 = (float) source->d_and_sum[0];
            int sum_of_codes = 0;
            sycl::int4 halves[ACTIVATION_HALVES];
            for (int word = 0; word < WORDS_PER_SUB_BLOCK; ++word) {
                halves[word / WORDS_PER_VECTOR][word % WORDS_PER_VECTOR] = (int) code_words[word];
                sum_of_codes = dp4a(ONE_IN_EACH_BYTE, (int) code_words[word], sum_of_codes);
            }
            for (int half = 0; half < ACTIVATION_HALVES; ++half)
                staged_codes[staged_codes_index(column, half, sub_block, block_in_row, blocks_per_row)] = halves[half];
            staged_scale_and_sum[staged_scale_index(column, sub_block, block_in_row, blocks_per_row)] =
                sycl::float2(d8, d8 * (float) sum_of_codes);
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        const int blocks_per_row = n_in / VALUES_PER_Q4K_BLOCK;
        const sycl::sub_group sub_group = item.get_sub_group();
        const int lane = (int) sub_group.get_local_linear_id();
        const int lane_in_row = lane % LANES_PER_ROW;
        // this lane's rows: first_row + row_slot * ROWS_SHARING_A_SUB_GROUP for row_slot < ROWS_PER_LANE
        const int sub_group_index = (int) (item.get_group(0) * SUB_GROUPS_PER_WORK_GROUP + sub_group.get_group_linear_id());
        const int first_row = sub_group_index * ROWS_SHARING_A_SUB_GROUP * ROWS_PER_LANE + lane / LANES_PER_ROW;

        // the rows' weight blocks at one block_in_row, 16 bytes at a time
        uint32_t block_words[ROWS_PER_LANE][WORDS_PER_Q4K_BLOCK];
        auto load_weight_blocks = [&](int block_in_row) {
            #pragma unroll
            for (int row_slot = 0; row_slot < ROWS_PER_LANE; ++row_slot) {
                // a row past the end reads the last row (a valid address) and its sums are not written
                const int row = sycl::min(first_row + row_slot * ROWS_SHARING_A_SUB_GROUP, n_out - 1);
                const Vector16Bytes* block_vectors =
                    weight_vectors + ((std::size_t) row * blocks_per_row + block_in_row) * VECTORS_PER_Q4K_BLOCK;
                #pragma unroll
                for (int vector_index = 0; vector_index < VECTORS_PER_Q4K_BLOCK; ++vector_index) {
                    const Vector16Bytes vector = block_vectors[vector_index];
                    #pragma unroll
                    for (int word_in_vector = 0; word_in_vector < WORDS_PER_VECTOR; ++word_in_vector)
                        block_words[row_slot][WORDS_PER_VECTOR * vector_index + word_in_vector] = vector[word_in_vector];
                }
            }
        };
        // The first blocks' loads go out before the activations are staged, so the memory works on them while the
        // work-group copies and waits at the barrier.  (On the B60 the gain was within the run-to-run noise of
        // mmvq_bench, about 5%; it is kept because it cannot be slower.)
        if (lane_in_row < blocks_per_row) load_weight_blocks(lane_in_row);
        stage_activations(item, blocks_per_row);
        sycl::group_barrier(item.get_group());

        float sums[ROWS_PER_LANE][COLUMNS] = {};
        for (int block_in_row = lane_in_row; block_in_row < blocks_per_row; block_in_row += LANES_PER_ROW) {
            if (block_in_row != lane_in_row) load_weight_blocks(block_in_row);   // the first was loaded above
            #pragma unroll
            for (int sub_block = 0; sub_block < SUB_BLOCKS_PER_Q4K_BLOCK; ++sub_block) {
                // this sub-block's activations, read once for all the lane's rows
                sycl::int4 activation_codes[COLUMNS][ACTIVATION_HALVES];
                sycl::float2 activation_scale_and_sum[COLUMNS];
                #pragma unroll
                for (int column = 0; column < COLUMNS; ++column) {
                    #pragma unroll
                    for (int half = 0; half < ACTIVATION_HALVES; ++half)
                        activation_codes[column][half] =
                            staged_codes[staged_codes_index(column, half, sub_block, block_in_row, blocks_per_row)];
                    activation_scale_and_sum[column] =
                        staged_scale_and_sum[staged_scale_index(column, sub_block, block_in_row, blocks_per_row)];
                }
                #pragma unroll
                for (int row_slot = 0; row_slot < ROWS_PER_LANE; ++row_slot) {
                    int scale, min;
                    unpack_scale_and_min(block_words[row_slot], sub_block, scale, min);
                    const sycl::half2 d_and_dmin = sycl::bit_cast<sycl::half2>(block_words[row_slot][0]);
                    // A Q4_K value is d * scale * code - dmin * min (code 0..15), so a sub-block's dot product
                    // with the activations (d8 * q8) is
                    //   d * scale * d8 * sum(code * q8)  -  dmin * min * d8 * sum(q8)
                    // where the second sum is the staged d8 * sum(codes) (activation_scale_and_sum.y).
                    const float scale_factor = (float) d_and_dmin[0] * (float) scale;
                    const float min_factor = (float) d_and_dmin[1] * (float) min;
                    // sub-blocks 2p and 2p+1 share 32 bytes of codes: the low nibbles are 2p's, the high 2p+1's
                    const int nibble_shift = BITS_PER_CODE * (sub_block % 2);
                    const uint32_t* pair_codes = block_words[row_slot] + FIRST_CODE_WORD + WORDS_PER_SUB_BLOCK * (sub_block / 2);
                    int weight_codes[WORDS_PER_SUB_BLOCK];
                    #pragma unroll
                    for (int word = 0; word < WORDS_PER_SUB_BLOCK; ++word)
                        weight_codes[word] = (int) ((pair_codes[word] >> nibble_shift) & LOW_NIBBLE_OF_EACH_BYTE);
                    #pragma unroll
                    for (int column = 0; column < COLUMNS; ++column) {
                        int dot = 0;
                        #pragma unroll
                        for (int word = 0; word < WORDS_PER_SUB_BLOCK; ++word)
                            dot = dp4a(weight_codes[word],
                                       activation_codes[column][word / WORDS_PER_VECTOR][word % WORDS_PER_VECTOR], dot);
                        sums[row_slot][column] += scale_factor * (activation_scale_and_sum[column].x() * (float) dot)
                                           - min_factor * activation_scale_and_sum[column].y();
                    }
                }
            }
        }
        // Add up the lanes of each row and write it: the LANES_PER_ROW lanes of a row are neighbours (lane /
        // LANES_PER_ROW is the row), so exchanging with the lane `offset` away (offset = LANES_PER_ROW / 2, ..., 1)
        // stays inside the row; after the last step every lane of the row holds the row's total.
        #pragma unroll
        for (int row_slot = 0; row_slot < ROWS_PER_LANE; ++row_slot) {
            const int row = first_row + row_slot * ROWS_SHARING_A_SUB_GROUP;
            #pragma unroll
            for (int column = 0; column < COLUMNS; ++column) {
                float value = sums[row_slot][column];
                #pragma unroll
                for (int offset = LANES_PER_ROW / 2; offset > 0; offset /= 2)
                    value += sycl::permute_group_by_xor(sub_group, value, offset);
                if (lane_in_row == 0 && row < n_out) output[(std::size_t) column * n_out + row] = value;
            }
        }
    }

    auto get(syclex::properties_tag) const {
        if constexpr (NEEDS_LARGE_REGISTER_FILE)
            return syclex::properties{syclex::sub_group_size<SUB_GROUP_SIZE>,
                                      sycl::ext::intel::experimental::grf_size<256>};
        else return syclex::properties{syclex::sub_group_size<SUB_GROUP_SIZE>};
    }
};

// What the kernel needs of a device, asked of it once a device (the decode runs on one GPU, but the engine can
// hold several: keyed by the device).
constexpr int SUB_GROUP_SIZE = 16;
struct DeviceFit {
    bool has_sub_group_size;          // the device runs SUB_GROUP_SIZE-lane sub-groups
    std::size_t local_memory_bytes;   // for the staged activations
    bool has_large_register_file;     // the device builds kernels with grf_size<256>
};

const DeviceFit& device_fit(sycl::queue& queue) {
    static std::mutex mutex;
    static std::unordered_map<std::size_t, DeviceFit> by_device;
    const sycl::device device = queue.get_device();
    const std::size_t key = std::hash<sycl::device>{}(device);
    std::lock_guard<std::mutex> lock(mutex);
    auto found = by_device.find(key);
    if (found != by_device.end()) return found->second;
    DeviceFit fit{};
    const auto sizes = device.get_info<sycl::info::device::sub_group_sizes>();
    fit.has_sub_group_size = std::find(sizes.begin(), sizes.end(), (std::size_t) SUB_GROUP_SIZE) != sizes.end();
    fit.local_memory_bytes = device.get_info<sycl::info::device::local_mem_size>();
    // The large register file: building a kernel that asks for it throws where the device or its compiler does
    // not offer it (as xmx_gemm.cpp's large_grf_ok checks).  The probe is the largest kernel this file launches,
    // so a device that builds it builds every one that needs the large file.
    try {
        using Probe = Q4KTimesQ81Kernel<SUB_GROUP_SIZE, MAX_ACTIVATION_COLUMNS, SUB_GROUP_SIZE, 4>;
        static_assert(Probe::NEEDS_LARGE_REGISTER_FILE);
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(queue.get_context(), {device},
                                                                         {sycl::get_kernel_id<Probe>()});
        fit.has_large_register_file = true;
    } catch (const sycl::exception&) {
        fit.has_large_register_file = false;
    }
    return by_device.emplace(key, fit).first->second;
}

template<int COLUMNS, int LANES_PER_ROW, int ROWS_PER_LANE>
void launch(sycl::queue& queue, const uint8_t* weights, const uint8_t* activations, float* output, int n_in, int n_out) {
    using Kernel = Q4KTimesQ81Kernel<SUB_GROUP_SIZE, COLUMNS, LANES_PER_ROW, ROWS_PER_LANE>;
    const std::size_t q81_blocks_per_column = (std::size_t) n_in / VALUES_PER_Q8_1_BLOCK;
    const std::size_t work_groups = ((std::size_t) n_out + Kernel::ROWS_PER_WORK_GROUP - 1) / Kernel::ROWS_PER_WORK_GROUP;
    const std::size_t lanes_per_work_group = (std::size_t) SUB_GROUPS_PER_WORK_GROUP * SUB_GROUP_SIZE;
    queue.submit([&](sycl::handler& handler) {
        sycl::local_accessor<sycl::int4, 1> staged_codes(
            sycl::range<1>(COLUMNS * q81_blocks_per_column * ACTIVATION_HALVES), handler);
        sycl::local_accessor<sycl::float2, 1> staged_scale_and_sum(sycl::range<1>(COLUMNS * q81_blocks_per_column), handler);
        handler.parallel_for(sycl::nd_range<1>(work_groups * lanes_per_work_group, lanes_per_work_group),
                             Kernel{reinterpret_cast<const Vector16Bytes*>(weights), activations, output, n_in, n_out, staged_codes,
                                    staged_scale_and_sum});
    });
}

// How many lanes share a row: the sub-group's lanes split a row's blocks, and a row with fewer blocks than that
// shares the sub-group with other rows (a power-of-two share each).  A lane that reads only one block then adds up
// and writes, before the memory has delivered much: attn_q (4096 x 8192, 16 blocks a row) read at 318 GB/s with
// 16 lanes a row against attn_output's 412 (8192 x 4096, 2 blocks a lane) with the arithmetic left out
// (mmvq_bench, 2026-12-14, the B60).  STRATA_B60_MMVQ_MIN_BLOCKS (an experiment's setting, default 1): the
// fewest blocks a lane should read, by giving a row fewer lanes.
int min_blocks_per_lane_setting() {
    static const int blocks = [] {
        const char* value = std::getenv("STRATA_B60_MMVQ_MIN_BLOCKS");
        return value ? std::max(1, std::atoi(value)) : 1;
    }();
    return blocks;
}

template<int COLUMNS, int ROWS_PER_LANE>
void launch_for_row_width(sycl::queue& queue, const uint8_t* weights, const uint8_t* activations, float* output,
                          int n_in, int n_out) {
    const int blocks_per_row = n_in / VALUES_PER_Q4K_BLOCK;
    const int min_blocks = min_blocks_per_lane_setting();
    auto lanes_fit = [&](int lanes_per_row) { return blocks_per_row >= lanes_per_row * min_blocks; };
    if (lanes_fit(SUB_GROUP_SIZE))
        launch<COLUMNS, SUB_GROUP_SIZE, ROWS_PER_LANE>(queue, weights, activations, output, n_in, n_out);
    else if (lanes_fit(SUB_GROUP_SIZE / 2))
        launch<COLUMNS, SUB_GROUP_SIZE / 2, ROWS_PER_LANE>(queue, weights, activations, output, n_in, n_out);
    else if (lanes_fit(SUB_GROUP_SIZE / 4))
        launch<COLUMNS, SUB_GROUP_SIZE / 4, ROWS_PER_LANE>(queue, weights, activations, output, n_in, n_out);
    else launch<COLUMNS, SUB_GROUP_SIZE / 8, ROWS_PER_LANE>(queue, weights, activations, output, n_in, n_out);
}

// How many rows a lane holds: the most (of 4, 2, 1) whose weight blocks and activations fit the register file the
// device offers - the large one where it builds kernels with it (DeviceFit), else the default.  More rows read
// each staged activation vector for more rows: on the B60, 3 columns of attn_q (4096 x 8192) took 87 us with 1
// row, 47 with 2 and 45 with 4 (mmvq_bench, 2026-12-14; measured on the B60 only).
// STRATA_B60_MMVQ_ROWS=1|2|4 caps it (an experiment's setting).
template<int COLUMNS, int ROWS_PER_LANE>
bool fits_register_file(bool has_large_register_file) {
    return has_large_register_file
           || !Q4KTimesQ81Kernel<SUB_GROUP_SIZE, COLUMNS, SUB_GROUP_SIZE, ROWS_PER_LANE>::NEEDS_LARGE_REGISTER_FILE;
}

int rows_per_lane_cap() {
    static const int cap = [] {
        const char* value = std::getenv("STRATA_B60_MMVQ_ROWS");
        return value ? std::atoi(value) : 0;   // 0: no cap
    }();
    return cap;
}

template<int COLUMNS>
void launch_for_columns(sycl::queue& queue, const DeviceFit& fit, const uint8_t* weights, const uint8_t* activations,
                        float* output, int n_in, int n_out) {
    const int cap = rows_per_lane_cap();
    const bool large = fit.has_large_register_file;
    if ((cap == 0 || cap >= 4) && fits_register_file<COLUMNS, 4>(large))
        launch_for_row_width<COLUMNS, 4>(queue, weights, activations, output, n_in, n_out);
    else if ((cap == 0 || cap >= 2) && fits_register_file<COLUMNS, 2>(large))
        launch_for_row_width<COLUMNS, 2>(queue, weights, activations, output, n_in, n_out);
    else launch_for_row_width<COLUMNS, 1>(queue, weights, activations, output, n_in, n_out);
}
}  // namespace

namespace {
// -1: not set by b60_mmvq_set_enabled, so STRATA_B60_MMVQ decides; 0 or 1: set
std::atomic<int> enabled_override{-1};
}

bool b60_mmvq_enabled() {
    const int forced = enabled_override.load(std::memory_order_relaxed);
    if (forced >= 0) return forced == 1;
    static const bool enabled_by_environment = [] {
        const char* value = std::getenv("STRATA_B60_MMVQ");
        return !(value && value[0] == '0');
    }();
    return enabled_by_environment;
}

void b60_mmvq_set_enabled(bool enabled) { enabled_override.store(enabled ? 1 : 0, std::memory_order_relaxed); }

bool b60_q4_k_mmvq(const void* weights, const void* x_q8_1, float* output, int n_in, int n_out, int ncols, void* stream) {
    if (!b60_mmvq_enabled() || n_in % VALUES_PER_Q4K_BLOCK != 0 || n_out <= 0 || ncols < 1
        || ncols > MAX_ACTIVATION_COLUMNS)
        return false;
    // the weight blocks are read as 16-byte vectors, the activations as 4-byte words
    if (reinterpret_cast<uintptr_t>(weights) % sizeof(Vector16Bytes) != 0
        || reinterpret_cast<uintptr_t>(x_q8_1) % BYTES_PER_WORD != 0)
        return false;
    auto& queue = core::Runtime::get().stream(stream);
    const DeviceFit& fit = device_fit(queue);
    const std::size_t staged_bytes = (std::size_t) ncols * (n_in / VALUES_PER_Q8_1_BLOCK)
                                     * (WORDS_PER_SUB_BLOCK * BYTES_PER_WORD + sizeof(sycl::float2));
    if (!fit.has_sub_group_size || staged_bytes > fit.local_memory_bytes) return false;
    const auto* weight_bytes = static_cast<const uint8_t*>(weights);
    const auto* activation_bytes = static_cast<const uint8_t*>(x_q8_1);
    switch (ncols) {
        case 1: launch_for_columns<1>(queue, fit, weight_bytes, activation_bytes, output, n_in, n_out); break;
        case 2: launch_for_columns<2>(queue, fit, weight_bytes, activation_bytes, output, n_in, n_out); break;
        case 3: launch_for_columns<3>(queue, fit, weight_bytes, activation_bytes, output, n_in, n_out); break;
        case 4: launch_for_columns<4>(queue, fit, weight_bytes, activation_bytes, output, n_in, n_out); break;
    }
    return true;
}
}  // namespace strata::kernels
