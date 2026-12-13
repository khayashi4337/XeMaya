// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/b60_mmvq.cpp - see include/strata/kernels/b60_mmvq.hpp.
//
// Matrix-vector products of K-quant weights (Q4_K; Q6_K in the engine's split row order) and Q8_1 activations,
// the decode's products, laid out for GPUs whose native sub-group is 16 lanes wide (Intel Xe2, the Arc B-series).
//
// Why another kernel: the native kernels (native_mmvq.cpp) follow CUDA's mmvq.  A 32-lane warp splits each weight
// block over 16 or 32 lanes, every lane reading a few scattered bytes; on an Arc Pro B60 that reads the weights at
// 70-200 GB/s of the 454 GB/s its memory delivers (mmvq_bench, 2026-12-14).
//
// The layout here, the same for every format:
//  1. One lane owns whole weight blocks and reads each as 16-byte vectors, so the lanes of a sub-group read
//     consecutive blocks of a row: contiguous stretches of memory.  A row with fewer blocks than the sub-group has
//     lanes shares the sub-group with other rows (LANES_PER_ROW).
//  2. The activations are copied once a work-group into local memory, in an order where the lanes (which hold
//     consecutive blocks) read consecutive 16-byte vectors, so no two lanes wait on the same local-memory bank.
//     Beside the codes go the factors that depend only on the activations (d8, d8 * sum of the codes, the sums of
//     each half's codes), computed once here instead of once a weight row.
//  3. A lane may hold several rows' blocks in registers (ROWS_PER_LANE) and apply each activation vector it reads
//     to all of them.
// A format (Q4KFormat, Q6KRowsFormat below) says how a lane loads its block into registers and how one 32-value
// sub-block of it meets one sub-block of activations.
//
// The arithmetic of a block is ggml's (vec_dot_q4_K_q8_1, vec_dot_q6_K_q8_1); the float sums run in another
// order than the native kernels', so the results differ from theirs by a few ulp.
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

// ---- what every format shares ----
constexpr int VALUES_PER_SUPER_BLOCK = 256;   // ggml's QK_K: a Q4_K or Q6_K block
constexpr int VALUES_PER_Q8_1_BLOCK = 32;     // ggml's QK8_1
// a weight block's 256 values are 8 sub-blocks of 32; one Q8_1 block of activations covers one
constexpr int SUB_BLOCKS_PER_BLOCK = VALUES_PER_SUPER_BLOCK / VALUES_PER_Q8_1_BLOCK;
struct Q81Block {
    // the codes' scale d8, and the sum of the original float values.  These kernels use only d8: the formats'
    // corrections need sums of the codes, which ggml's CUDA mmvq (and native_mmvq.cpp) compute from the codes,
    // not this stored sum of the floats; taking the stored one would change the results by more than rounding.
    sycl::half2 d_and_sum;
    int8_t codes[VALUES_PER_Q8_1_BLOCK];
};
static_assert(sizeof(Q81Block) == 36, "ggml's block_q8_1");

using Vector16Bytes = sycl::uint4;   // the width each weight load reads
constexpr int BYTES_PER_WORD = sizeof(uint32_t);
constexpr int WORDS_PER_VECTOR = sizeof(Vector16Bytes) / BYTES_PER_WORD;
// a sub-block's 32 values in 4-value words (8), and its activations as 16-byte halves (2)
constexpr int WORDS_PER_SUB_BLOCK = VALUES_PER_Q8_1_BLOCK / BYTES_PER_WORD;
constexpr int ACTIVATION_HALVES = WORDS_PER_SUB_BLOCK / WORDS_PER_VECTOR;
constexpr int WORDS_PER_ACTIVATION_HALF = WORDS_PER_SUB_BLOCK / ACTIVATION_HALVES;
constexpr int ONE_IN_EACH_BYTE = 0x01010101;   // dp4a with it: the sum of the other word's 4 signed bytes
constexpr int BITS_PER_BYTE = 8;
constexpr uint32_t BYTE_MASK = 0xFF;

// One staged sub-block of activations: its codes (two 16-byte halves) and its factors.
struct ActivationFactors {
    float d8;                    // the codes' scale
    float d8_times_code_sum;     // d8 * sum of the 32 codes (Q4_K's min term)
    int first_half_code_sum;     // sum of codes 0..15 and of 16..31 (Q6_K's offset of 32, a scale every 16)
    int second_half_code_sum;
};
static_assert(sizeof(ActivationFactors) == sizeof(Vector16Bytes), "the factors are staged as one 16-byte vector");

// Purpose: one byte of a little-endian word array (the packed scales).
// words: the array; byte_index: the byte's index from the array's start.  Returns the byte, 0..255.
inline int byte_of(const uint32_t* words, int byte_index) {
    return (int) ((words[byte_index / BYTES_PER_WORD] >> (BITS_PER_BYTE * (byte_index % BYTES_PER_WORD))) & BYTE_MASK);
}

// ---- Q4_K: blocks of 144 bytes, row after row (ggml's block_q4_K) ----
struct Q4KFormat {
    static constexpr int PACKED_SCALE_BYTES = 12;   // the 8 scales and 8 mins, 6 bits each
    struct Block {
        sycl::half2 d_and_dmin;                          // super-block scale for the scales, and for the mins
        uint8_t packed_scales[PACKED_SCALE_BYTES];
        uint8_t codes[VALUES_PER_SUPER_BLOCK / 2];       // 4-bit codes: a byte holds sub-block 2p's and 2p+1's value
    };
    static_assert(sizeof(Block) == 144, "ggml's block_q4_K");
    static_assert(sizeof(Block) % sizeof(Vector16Bytes) == 0, "a block must be whole 16-byte vectors");
    static constexpr int WORDS_IN_REGISTERS = sizeof(Block) / BYTES_PER_WORD;
    static constexpr int VECTORS_PER_BLOCK = sizeof(Block) / sizeof(Vector16Bytes);
    static constexpr int FIRST_SCALE_WORD = offsetof(Block, packed_scales) / BYTES_PER_WORD;
    static constexpr int FIRST_CODE_WORD = offsetof(Block, codes) / BYTES_PER_WORD;
    static constexpr int BITS_PER_CODE = 4;
    static constexpr uint32_t LOW_NIBBLE_OF_EACH_BYTE = 0x0f0f0f0fu;
    // ggml's get_scale_min_k4: the low 6 bits of a byte, or 4 low bits from one byte and 2 high bits from another
    static constexpr int SIX_BIT_MASK = 0x3F, FOUR_BIT_MASK = 0xF, HIGH_TWO_BITS_SHIFT = 6;

    // Purpose: whether this format's blocks can be read as whole 16-byte vectors.
    // weights: the matrix; blocks_per_row: n_in / 256.  Returns true where they can: the rows start where whole
    // vectors do when the matrix does (a row is a whole number of 144-byte blocks).
    static bool fits(const void* weights, int /*blocks_per_row*/) {
        return reinterpret_cast<uintptr_t>(weights) % sizeof(Vector16Bytes) == 0;
    }

    // Purpose: read one block into a lane's registers.
    // weights: the matrix; row, block_in_row: which block; blocks_per_row: n_in / 256;
    // words: WORDS_IN_REGISTERS words that receive the block as it is in memory.
    static void load_block(const uint8_t* weights, int row, int block_in_row, int blocks_per_row, uint32_t* words) {
        const auto* vectors = reinterpret_cast<const Vector16Bytes*>(
            weights + ((std::size_t) row * blocks_per_row + block_in_row) * sizeof(Block));
        #pragma unroll
        for (int vector_index = 0; vector_index < VECTORS_PER_BLOCK; ++vector_index) {
            const Vector16Bytes vector = vectors[vector_index];
            #pragma unroll
            for (int word_in_vector = 0; word_in_vector < WORDS_PER_VECTOR; ++word_in_vector)
                words[WORDS_PER_VECTOR * vector_index + word_in_vector] = vector[word_in_vector];
        }
    }

    // Purpose: ggml's get_scale_min_k4.  words: a block as load_block left it; sub_block: 0..7.
    // scale, min (out): the sub-block's 6-bit scale and min, from the 12 packed bytes.
    static void unpack_scale_and_min(const uint32_t* words, int sub_block, int& scale, int& min) {
        const uint32_t* packed = words + FIRST_SCALE_WORD;
        constexpr int HALF = SUB_BLOCKS_PER_BLOCK / 2;
        if (sub_block < HALF) {
            scale = byte_of(packed, sub_block) & SIX_BIT_MASK;
            min = byte_of(packed, sub_block + HALF) & SIX_BIT_MASK;
        } else {
            scale = (byte_of(packed, sub_block + HALF) & FOUR_BIT_MASK)
                    | ((byte_of(packed, sub_block - HALF) >> HIGH_TWO_BITS_SHIFT) << BITS_PER_CODE);
            min = (byte_of(packed, sub_block + HALF) >> BITS_PER_CODE)
                  | ((byte_of(packed, sub_block) >> HIGH_TWO_BITS_SHIFT) << BITS_PER_CODE);
        }
    }

    // Purpose: add one sub-block's products with each column's activations to `sums`.
    // words: the block as load_block left it; sub_block: 0..7; codes, factors: that sub-block's staged
    // activations for each column; sums (in, out): the row's running sum for each column.
    // A Q4_K value is d * scale * code - dmin * min (code 0..15), so with activations d8 * q8 a sub-block gives
    //   d * scale * d8 * sum(code * q8)  -  dmin * min * d8 * sum(q8)
    // where the second sum is the staged d8_times_code_sum.
    template<int COLUMNS>
    static void accumulate(const uint32_t* words, int sub_block, const sycl::int4 (&codes)[COLUMNS][ACTIVATION_HALVES],
                           const ActivationFactors (&factors)[COLUMNS], float (&sums)[COLUMNS]) {
        int scale, min;
        unpack_scale_and_min(words, sub_block, scale, min);
        const sycl::half2 d_and_dmin = sycl::bit_cast<sycl::half2>(words[0]);
        const float scale_factor = (float) d_and_dmin[0] * (float) scale;
        const float min_factor = (float) d_and_dmin[1] * (float) min;
        // sub-blocks 2p and 2p+1 share 32 bytes of codes: the low nibbles are 2p's, the high 2p+1's
        const int nibble_shift = BITS_PER_CODE * (sub_block % 2);
        const uint32_t* pair_codes = words + FIRST_CODE_WORD + WORDS_PER_SUB_BLOCK * (sub_block / 2);
        int weight_codes[WORDS_PER_SUB_BLOCK];
        #pragma unroll
        for (int word = 0; word < WORDS_PER_SUB_BLOCK; ++word)
            weight_codes[word] = (int) ((pair_codes[word] >> nibble_shift) & LOW_NIBBLE_OF_EACH_BYTE);
        #pragma unroll
        for (int column = 0; column < COLUMNS; ++column) {
            int dot = 0;
            #pragma unroll
            for (int word = 0; word < WORDS_PER_SUB_BLOCK; ++word)
                dot = dp4a(weight_codes[word], codes[column][word / WORDS_PER_ACTIVATION_HALF][word % WORDS_PER_ACTIVATION_HALF], dot);
            sums[column] += scale_factor * (factors[column].d8 * (float) dot) - min_factor * factors[column].d8_times_code_sum;
        }
    }
};

// ---- Q6_K in the engine's split row order (kNativeQ6KRows, native_mmvq.hpp) ----
// A row of B blocks is four arrays one after another: the low 4 bits of every value (128 bytes a block), the high
// 2 bits (64), the 16 signed 8-bit scales (16) and the block's half-precision scale d (2).  So each block's
// pieces start on 16-byte boundaries (when the row does), unlike ggml's 210-byte blocks.
struct Q6KRowsFormat {
    static constexpr int LOW_BYTES = 128, HIGH_BYTES = 64, SCALE_BYTES = 16, D_BYTES = 2;
    static constexpr int BLOCK_BYTES = LOW_BYTES + HIGH_BYTES + SCALE_BYTES + D_BYTES;   // 210, as ggml's block_q6_K
    static constexpr int LOW_WORDS = LOW_BYTES / BYTES_PER_WORD, HIGH_WORDS = HIGH_BYTES / BYTES_PER_WORD;
    static constexpr int SCALE_WORDS = SCALE_BYTES / BYTES_PER_WORD;
    // in registers: the low bits, the high bits, the scales, then d in one word
    static constexpr int FIRST_HIGH_WORD = LOW_WORDS, FIRST_SCALE_WORD = LOW_WORDS + HIGH_WORDS;
    static constexpr int D_WORD = FIRST_SCALE_WORD + SCALE_WORDS;
    static constexpr int WORDS_IN_REGISTERS = D_WORD + 1;
    // ggml's dequantize_row_q6_K: the 256 values are two halves of 128; in a half, sub-block t (0..3) takes its
    // low 4 bits from the half's 64 low bytes at offset 32 * (t % 2), in the low nibble for t < 2 and the high
    // for t >= 2, its high 2 bits from the half's 32 high bytes at bit 2 * t, and a scale every 16 values
    static constexpr int SUB_BLOCKS_PER_HALF = 4;
    static constexpr int LOW_WORDS_PER_HALF = LOW_WORDS / 2, HIGH_WORDS_PER_HALF = HIGH_WORDS / 2;
    static constexpr int SCALES_PER_HALF = SCALE_BYTES / 2;
    static constexpr int BITS_PER_LOW_PART = 4, BITS_PER_HIGH_PART = 2;
    static constexpr uint32_t LOW_NIBBLE_OF_EACH_BYTE = 0x0f0f0f0fu, LOW_TWO_BITS_OF_EACH_BYTE = 0x03030303u;
    static constexpr int VALUE_OFFSET = 32;   // a value is d * scale * (6-bit code - 32)

    // A block's pieces are 16-byte aligned when the row is: a row of B blocks is 210 B bytes, a multiple of 16 when
    // B is a multiple of 8, and each array inside it is a multiple of 16 (B * 128, B * 64, B * 16) from the row.
    static constexpr int BLOCKS_FOR_ALIGNED_ROWS = 8;
    // Purpose and arguments: Q4KFormat::fits'.  Returns true where the matrix is 16-byte aligned and a row has a
    // multiple of 8 blocks.
    static bool fits(const void* weights, int blocks_per_row) {
        return reinterpret_cast<uintptr_t>(weights) % sizeof(Vector16Bytes) == 0
               && blocks_per_row % BLOCKS_FOR_ALIGNED_ROWS == 0;
    }

    // Purpose and arguments: Q4KFormat::load_block's; words receive the low bits, the high bits, the scales and d
    // (FIRST_HIGH_WORD, FIRST_SCALE_WORD and D_WORD say where).
    static void load_block(const uint8_t* weights, int row, int block_in_row, int blocks_per_row, uint32_t* words) {
        const uint8_t* row_start = weights + (std::size_t) row * blocks_per_row * BLOCK_BYTES;
        auto load_vectors = [&](const uint8_t* source, int vectors, uint32_t* destination) {
            const auto* source_vectors = reinterpret_cast<const Vector16Bytes*>(source);
            #pragma unroll
            for (int vector_index = 0; vector_index < vectors; ++vector_index) {
                const Vector16Bytes vector = source_vectors[vector_index];
                #pragma unroll
                for (int word_in_vector = 0; word_in_vector < WORDS_PER_VECTOR; ++word_in_vector)
                    destination[WORDS_PER_VECTOR * vector_index + word_in_vector] = vector[word_in_vector];
            }
        };
        constexpr int LOW_VECTORS = LOW_BYTES / sizeof(Vector16Bytes), HIGH_VECTORS = HIGH_BYTES / sizeof(Vector16Bytes);
        constexpr int SCALE_VECTORS = SCALE_BYTES / sizeof(Vector16Bytes);
        load_vectors(row_start + (std::size_t) block_in_row * LOW_BYTES, LOW_VECTORS, words);
        load_vectors(row_start + (std::size_t) blocks_per_row * LOW_BYTES + (std::size_t) block_in_row * HIGH_BYTES,
                     HIGH_VECTORS, words + FIRST_HIGH_WORD);
        load_vectors(row_start + (std::size_t) blocks_per_row * (LOW_BYTES + HIGH_BYTES)
                         + (std::size_t) block_in_row * SCALE_BYTES,
                     SCALE_VECTORS, words + FIRST_SCALE_WORD);
        const auto* d_values = reinterpret_cast<const uint16_t*>(
            row_start + (std::size_t) blocks_per_row * (LOW_BYTES + HIGH_BYTES + SCALE_BYTES));
        words[D_WORD] = d_values[block_in_row];   // the half's bits, in the word's low 16
    }

    // Purpose and arguments: Q4KFormat::accumulate's.  The codes are 0..63 (positive as
    // signed bytes), so dp4a takes them as they are and the offset of 32 comes off as 32 * sum(q8) of each
    // 16-value half (the staged half sums); the integers are those of ggml's vec_dot_q6_K_q8_1.
    template<int COLUMNS>
    static void accumulate(const uint32_t* words, int sub_block, const sycl::int4 (&codes)[COLUMNS][ACTIVATION_HALVES],
                           const ActivationFactors (&factors)[COLUMNS], float (&sums)[COLUMNS]) {
        const int half = sub_block / SUB_BLOCKS_PER_HALF, part = sub_block % SUB_BLOCKS_PER_HALF;
        const uint32_t* low_words = words + LOW_WORDS_PER_HALF * half + WORDS_PER_SUB_BLOCK * (part % 2);
        const uint32_t* high_words = words + FIRST_HIGH_WORD + HIGH_WORDS_PER_HALF * half;
        const int low_shift = BITS_PER_LOW_PART * (part / 2), high_shift = BITS_PER_HIGH_PART * part;
        int weight_codes[WORDS_PER_SUB_BLOCK];
        #pragma unroll
        for (int word = 0; word < WORDS_PER_SUB_BLOCK; ++word)
            weight_codes[word] = (int) (((low_words[word] >> low_shift) & LOW_NIBBLE_OF_EACH_BYTE)
                                        | (((high_words[word] >> high_shift) & LOW_TWO_BITS_OF_EACH_BYTE)
                                           << BITS_PER_LOW_PART));
        // the scales of the sub-block's two 16-value halves (signed bytes)
        const int first_scale_index = SCALES_PER_HALF * half + 2 * part;
        const int first_scale = (int) (int8_t) byte_of(words + FIRST_SCALE_WORD, first_scale_index);
        const int second_scale = (int) (int8_t) byte_of(words + FIRST_SCALE_WORD, first_scale_index + 1);
        const float d = (float) sycl::bit_cast<sycl::half>((uint16_t) words[D_WORD]);
        #pragma unroll
        for (int column = 0; column < COLUMNS; ++column) {
            int first_dot = 0, second_dot = 0;
            #pragma unroll
            for (int word = 0; word < WORDS_PER_ACTIVATION_HALF; ++word) {
                first_dot = dp4a(weight_codes[word], codes[column][0][word], first_dot);
                second_dot = dp4a(weight_codes[WORDS_PER_ACTIVATION_HALF + word], codes[column][1][word], second_dot);
            }
            const int scaled = first_scale * (first_dot - VALUE_OFFSET * factors[column].first_half_code_sum)
                               + second_scale * (second_dot - VALUE_OFFSET * factors[column].second_half_code_sum);
            sums[column] += d * (factors[column].d8 * (float) scaled);
        }
    }
};

// ---- the launch shape ----
// Sub-groups of a work-group: they share one copy of the activations in local memory, so more of them copy it
// less often, but a larger work-group with its local memory leaves fewer work-groups running at once.  8 (a
// 128-lane work-group) is the size the read-only probes (experiments/mmvq-own/pattern*.cpp) reached 443-450 GB/s
// with on the B60; other sizes were not measured for these kernels.
constexpr int SUB_GROUPS_PER_WORK_GROUP = 8;
constexpr int MAX_ACTIVATION_COLUMNS = 4;      // the decode's verify window is at most 3 tokens
// The default register file is 128 registers of 64 bytes for 16 lanes: 512 bytes a lane.  A kernel whose
// weight blocks and activations in flight need more than this share of it asks for the large register file
// (256 registers), which halves the threads an execution unit runs at once, so it is asked for only when needed.
// REGISTER_BYTES_LEFT_FOR_THE_REST is an estimate of the rest a lane keeps live (indices, the sums, a
// sub-block's unpacked codes): with it, Q4_K's 2 rows and 1 column (336 bytes) stay in the default file, and
// IGC's dump of that kernel shows numGRF=128 and no spills (2026-12-14, IGC 2.28.4); 2 rows and 3 columns do not.
constexpr int DEFAULT_REGISTER_BYTES_PER_LANE = 512;
constexpr int REGISTER_BYTES_LEFT_FOR_THE_REST = 112;

template<typename Format, int SUB_GROUP_SIZE, int COLUMNS, int LANES_PER_ROW, int ROWS_PER_LANE>
struct MatVecKernel {
    const uint8_t* weights;
    const Q81Block* activations;     // COLUMNS columns of n_in / 32 Q81Blocks
    float* output;                   // COLUMNS columns of n_out floats
    int n_in, n_out;
    // The staged activations: their codes as [column][half][sub_block][block_in_row] 16-byte vectors, and their
    // factors as [column][sub_block][block_in_row].
    // Why block_in_row is the fastest index: at one step the 16 lanes of a sub-group hold 16 consecutive blocks
    // and all read the same sub_block, so with this order they read 16 consecutive vectors.  In the natural order
    // ([block][sub_block], as in global memory) they would be 8 sub-blocks x 32 bytes = 256 bytes apart, all on
    // the same local-memory bank, and would be served one after another (this cost 30% on the B60: 3 columns of
    // attn_q took 121 us before the reorder, 92 after).
    sycl::local_accessor<sycl::int4, 1> staged_codes;
    sycl::local_accessor<ActivationFactors, 1> staged_factors;

    static constexpr int ROWS_SHARING_A_SUB_GROUP = SUB_GROUP_SIZE / LANES_PER_ROW;
    static constexpr int ROWS_PER_WORK_GROUP = ROWS_SHARING_A_SUB_GROUP * SUB_GROUPS_PER_WORK_GROUP * ROWS_PER_LANE;
    static constexpr int REGISTER_BYTES_IN_FLIGHT =
        ROWS_PER_LANE * Format::WORDS_IN_REGISTERS * BYTES_PER_WORD                                // the blocks
        + COLUMNS * (WORDS_PER_SUB_BLOCK * BYTES_PER_WORD + (int) sizeof(ActivationFactors));     // a sub-block
    static constexpr bool NEEDS_LARGE_REGISTER_FILE =
        REGISTER_BYTES_IN_FLIGHT > DEFAULT_REGISTER_BYTES_PER_LANE - REGISTER_BYTES_LEFT_FOR_THE_REST;

    static std::size_t staged_codes_index(int column, int half, int sub_block, int block_in_row, int blocks_per_row) {
        return ((std::size_t) (column * ACTIVATION_HALVES + half) * SUB_BLOCKS_PER_BLOCK + sub_block) * blocks_per_row
               + block_in_row;
    }
    static std::size_t staged_factors_index(int column, int sub_block, int block_in_row, int blocks_per_row) {
        return ((std::size_t) column * SUB_BLOCKS_PER_BLOCK + sub_block) * blocks_per_row + block_in_row;
    }

    // Purpose: every lane of the work-group copies some of the activation blocks into local memory, with their
    // factors.  item: this lane; blocks_per_row: n_in / 256 (the staged arrays' fastest dimension).
    void stage_activations(const sycl::nd_item<1>& item, int blocks_per_row) const {
        const int q81_blocks_per_column = n_in / VALUES_PER_Q8_1_BLOCK;
        const int lanes_in_work_group = (int) item.get_local_range(0);
        for (int index = (int) item.get_local_id(0); index < COLUMNS * q81_blocks_per_column; index += lanes_in_work_group) {
            const int column = index / q81_blocks_per_column, q81_block = index % q81_blocks_per_column;
            const int block_in_row = q81_block / SUB_BLOCKS_PER_BLOCK, sub_block = q81_block % SUB_BLOCKS_PER_BLOCK;
            const Q81Block& source = activations[index];
            const auto* code_words = reinterpret_cast<const uint32_t*>(source.codes);
            int half_sums[ACTIVATION_HALVES] = {};
            sycl::int4 halves[ACTIVATION_HALVES];
            for (int word = 0; word < WORDS_PER_SUB_BLOCK; ++word) {
                const int half = word / WORDS_PER_ACTIVATION_HALF;
                halves[half][word % WORDS_PER_ACTIVATION_HALF] = (int) code_words[word];
                half_sums[half] = dp4a(ONE_IN_EACH_BYTE, (int) code_words[word], half_sums[half]);
            }
            for (int half = 0; half < ACTIVATION_HALVES; ++half)
                staged_codes[staged_codes_index(column, half, sub_block, block_in_row, blocks_per_row)] = halves[half];
            const float d8 = (float) source.d_and_sum[0];
            staged_factors[staged_factors_index(column, sub_block, block_in_row, blocks_per_row)] =
                ActivationFactors{d8, d8 * (float) (half_sums[0] + half_sums[1]), half_sums[0], half_sums[1]};
        }
    }

    void operator()(sycl::nd_item<1> item) const {
        const int blocks_per_row = n_in / VALUES_PER_SUPER_BLOCK;
        const sycl::sub_group sub_group = item.get_sub_group();
        const int lane = (int) sub_group.get_local_linear_id();
        const int lane_in_row = lane % LANES_PER_ROW;
        // this lane's rows: first_row + row_slot * ROWS_SHARING_A_SUB_GROUP for row_slot < ROWS_PER_LANE
        const int sub_group_index = (int) (item.get_group(0) * SUB_GROUPS_PER_WORK_GROUP + sub_group.get_group_linear_id());
        const int first_row = sub_group_index * ROWS_SHARING_A_SUB_GROUP * ROWS_PER_LANE + lane / LANES_PER_ROW;

        uint32_t block_words[ROWS_PER_LANE][Format::WORDS_IN_REGISTERS];
        auto load_weight_blocks = [&](int block_in_row) {
            #pragma unroll
            for (int row_slot = 0; row_slot < ROWS_PER_LANE; ++row_slot) {
                // a row past the end reads the last row (a valid address) and its sums are not written
                const int row = sycl::min(first_row + row_slot * ROWS_SHARING_A_SUB_GROUP, n_out - 1);
                Format::load_block(weights, row, block_in_row, blocks_per_row, block_words[row_slot]);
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
            for (int sub_block = 0; sub_block < SUB_BLOCKS_PER_BLOCK; ++sub_block) {
                // this sub-block's activations, read once for all the lane's rows
                sycl::int4 activation_codes[COLUMNS][ACTIVATION_HALVES];
                ActivationFactors activation_factors[COLUMNS];
                #pragma unroll
                for (int column = 0; column < COLUMNS; ++column) {
                    #pragma unroll
                    for (int half = 0; half < ACTIVATION_HALVES; ++half)
                        activation_codes[column][half] =
                            staged_codes[staged_codes_index(column, half, sub_block, block_in_row, blocks_per_row)];
                    activation_factors[column] =
                        staged_factors[staged_factors_index(column, sub_block, block_in_row, blocks_per_row)];
                }
                #pragma unroll
                for (int row_slot = 0; row_slot < ROWS_PER_LANE; ++row_slot)
                    Format::template accumulate<COLUMNS>(block_words[row_slot], sub_block, activation_codes,
                                                         activation_factors, sums[row_slot]);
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

// What the kernels need of a device, asked of it once a device (the decode runs on one GPU, but the engine can
// hold several: keyed by the device).
constexpr int SUB_GROUP_SIZE = 16;
struct DeviceFit {
    bool has_sub_group_size;          // the device runs SUB_GROUP_SIZE-lane sub-groups
    std::size_t local_memory_bytes;   // for the staged activations
    bool has_large_register_file;     // the device builds kernels with grf_size<256>
};

// Purpose: what the kernels need of the queue's device, asked once a device.  Returns it (kept for the process).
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
        using Probe = MatVecKernel<Q6KRowsFormat, SUB_GROUP_SIZE, MAX_ACTIVATION_COLUMNS, SUB_GROUP_SIZE, 4>;
        static_assert(Probe::NEEDS_LARGE_REGISTER_FILE);
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(queue.get_context(), {device},
                                                                         {sycl::get_kernel_id<Probe>()});
        fit.has_large_register_file = true;
    } catch (const sycl::exception&) {
        fit.has_large_register_file = false;
    }
    return by_device.emplace(key, fit).first->second;
}

template<typename Format, int COLUMNS, int LANES_PER_ROW, int ROWS_PER_LANE>
void launch(sycl::queue& queue, const uint8_t* weights, const Q81Block* activations, float* output, int n_in,
            int n_out) {
    using Kernel = MatVecKernel<Format, SUB_GROUP_SIZE, COLUMNS, LANES_PER_ROW, ROWS_PER_LANE>;
    const std::size_t q81_blocks_per_column = (std::size_t) n_in / VALUES_PER_Q8_1_BLOCK;
    const std::size_t work_groups = ((std::size_t) n_out + Kernel::ROWS_PER_WORK_GROUP - 1) / Kernel::ROWS_PER_WORK_GROUP;
    const std::size_t lanes_per_work_group = (std::size_t) SUB_GROUPS_PER_WORK_GROUP * SUB_GROUP_SIZE;
    queue.submit([&](sycl::handler& handler) {
        sycl::local_accessor<sycl::int4, 1> staged_codes(
            sycl::range<1>(COLUMNS * q81_blocks_per_column * ACTIVATION_HALVES), handler);
        sycl::local_accessor<ActivationFactors, 1> staged_factors(sycl::range<1>(COLUMNS * q81_blocks_per_column), handler);
        handler.parallel_for(sycl::nd_range<1>(work_groups * lanes_per_work_group, lanes_per_work_group),
                             Kernel{weights, activations, output, n_in, n_out, staged_codes, staged_factors});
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

template<typename Format, int COLUMNS, int ROWS_PER_LANE>
void launch_for_row_width(sycl::queue& queue, const uint8_t* weights, const Q81Block* activations, float* output,
                          int n_in, int n_out) {
    const int blocks_per_row = n_in / VALUES_PER_SUPER_BLOCK;
    const int min_blocks = min_blocks_per_lane_setting();
    auto lanes_fit = [&](int lanes_per_row) { return blocks_per_row >= lanes_per_row * min_blocks; };
    if (lanes_fit(SUB_GROUP_SIZE))
        launch<Format, COLUMNS, SUB_GROUP_SIZE, ROWS_PER_LANE>(queue, weights, activations, output, n_in, n_out);
    else if (lanes_fit(SUB_GROUP_SIZE / 2))
        launch<Format, COLUMNS, SUB_GROUP_SIZE / 2, ROWS_PER_LANE>(queue, weights, activations, output, n_in, n_out);
    else if (lanes_fit(SUB_GROUP_SIZE / 4))
        launch<Format, COLUMNS, SUB_GROUP_SIZE / 4, ROWS_PER_LANE>(queue, weights, activations, output, n_in, n_out);
    else launch<Format, COLUMNS, SUB_GROUP_SIZE / 8, ROWS_PER_LANE>(queue, weights, activations, output, n_in, n_out);
}

// How many rows a lane holds: the most (of 4, 2, 1) whose weight blocks and activations fit the register file the
// device offers - the large one where it builds kernels with it (DeviceFit), else the default.  More rows read
// each staged activation vector for more rows: on the B60, 3 columns of Q4_K attn_q (4096 x 8192) took 87 us
// with 1 row, 47 with 2 and 45 with 4 (mmvq_bench, 2026-12-14; measured on the B60 only).
// STRATA_B60_MMVQ_ROWS=1|2|4 caps it (an experiment's setting).
template<typename Format, int COLUMNS, int ROWS_PER_LANE>
bool fits_register_file(bool has_large_register_file) {
    return has_large_register_file
           || !MatVecKernel<Format, SUB_GROUP_SIZE, COLUMNS, SUB_GROUP_SIZE, ROWS_PER_LANE>::NEEDS_LARGE_REGISTER_FILE;
}

int rows_per_lane_cap() {
    static const int cap = [] {
        const char* value = std::getenv("STRATA_B60_MMVQ_ROWS");
        return value ? std::atoi(value) : 0;   // 0: no cap
    }();
    return cap;
}

template<typename Format, int COLUMNS>
void launch_for_columns(sycl::queue& queue, const DeviceFit& fit, const uint8_t* weights, const Q81Block* activations,
                        float* output, int n_in, int n_out) {
    const int cap = rows_per_lane_cap();
    const bool large = fit.has_large_register_file;
    if ((cap == 0 || cap >= 4) && fits_register_file<Format, COLUMNS, 4>(large))
        launch_for_row_width<Format, COLUMNS, 4>(queue, weights, activations, output, n_in, n_out);
    else if ((cap == 0 || cap >= 2) && fits_register_file<Format, COLUMNS, 2>(large))
        launch_for_row_width<Format, COLUMNS, 2>(queue, weights, activations, output, n_in, n_out);
    else launch_for_row_width<Format, COLUMNS, 1>(queue, weights, activations, output, n_in, n_out);
}

// Purpose: the body of b60_q4_k_mmvq and b60_q6_k_rows_mmvq (their arguments, see b60_mmvq.hpp), for one weight
// format.  Checks what the layout needs of the call and of the device, then picks the kernel's shape (columns,
// rows a lane, lanes a row) and enqueues it.
// Returns true when enqueued; false, with nothing enqueued, where the layout does not apply.
template<typename Format>
bool try_launch(const void* weights, const void* activations_q8_1, float* output, int n_in, int n_out, int columns,
                void* stream) {
    if (!b60_mmvq_enabled() || n_in % VALUES_PER_SUPER_BLOCK != 0 || n_out <= 0 || columns < 1
        || columns > MAX_ACTIVATION_COLUMNS)
        return false;
    // the weight pieces are read as 16-byte vectors, the activations as 4-byte words
    if (!Format::fits(weights, n_in / VALUES_PER_SUPER_BLOCK)
        || reinterpret_cast<uintptr_t>(activations_q8_1) % BYTES_PER_WORD != 0)
        return false;
    auto& queue = core::Runtime::get().stream(stream);
    const DeviceFit& fit = device_fit(queue);
    const std::size_t staged_bytes = (std::size_t) columns * (n_in / VALUES_PER_Q8_1_BLOCK)
                                     * (WORDS_PER_SUB_BLOCK * BYTES_PER_WORD + sizeof(ActivationFactors));
    if (!fit.has_sub_group_size || staged_bytes > fit.local_memory_bytes) return false;
    const auto* weight_bytes = static_cast<const uint8_t*>(weights);
    const auto* activations = static_cast<const Q81Block*>(activations_q8_1);
    switch (columns) {
        case 1: launch_for_columns<Format, 1>(queue, fit, weight_bytes, activations, output, n_in, n_out); break;
        case 2: launch_for_columns<Format, 2>(queue, fit, weight_bytes, activations, output, n_in, n_out); break;
        case 3: launch_for_columns<Format, 3>(queue, fit, weight_bytes, activations, output, n_in, n_out); break;
        case 4: launch_for_columns<Format, 4>(queue, fit, weight_bytes, activations, output, n_in, n_out); break;
    }
    return true;
}

// -1: not set by b60_mmvq_set_enabled, so STRATA_B60_MMVQ decides; 0 or 1: set
std::atomic<int> enabled_override{-1};
}  // namespace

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

bool b60_q4_k_mmvq(const void* weights, const void* activations_q8_1, float* output, int n_in, int n_out, int columns,
                   void* stream) {
    return try_launch<Q4KFormat>(weights, activations_q8_1, output, n_in, n_out, columns, stream);
}

bool b60_q6_k_rows_mmvq(const void* weights, const void* activations_q8_1, float* output, int n_in, int n_out,
                        int columns, void* stream) {
    return try_launch<Q6KRowsFormat>(weights, activations_q8_1, output, n_in, n_out, columns, stream);
}
}  // namespace strata::kernels
