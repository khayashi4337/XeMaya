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
//  2. The activations (a few KB to a few tens of KB) are read straight from global memory, as 16-byte vectors
//     (load_activations says why), where the caches hold them for all the rows; the factors that depend only on them (d8, d8 * the sum of the codes, the sums of each
//     half's codes) are computed as they are read, once for all the rows a lane holds.  An earlier version copied
//     them into local memory first: the copy, the barrier after it and the local memory it took (up to 55 KB a
//     work-group, which let fewer work-groups run at once) cost more than they saved.  On the B60 a forward pass
//     of the decode's products went from 257 to 307 GB/s (3 columns) and 319 to 357 (1 column) without it
//     (mmvq_bench, 2026-12-14).
//  3. A lane may hold several rows' blocks in registers (ROWS_PER_LANE) and apply each activation vector it reads
//     to all of them.
// A format (Q4KFormat, Q6KRowsFormat below) says how a lane loads its block into registers and how one 32-value
// sub-block of it meets one sub-block of activations.
//
// The arithmetic of a block is ggml's (vec_dot_q4_K_q8_1, vec_dot_q6_K_q8_1); the float sums run in another
// order than the native kernels', so the results differ from theirs by a few ulp.
#include "strata/kernels/b60_mmvq.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "cuda_intrinsics.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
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

// One sub-block of activations as a lane uses it: its codes (two 16-byte halves, beside) and its factors.
struct ActivationFactors {
    float d8;                    // the codes' scale
    float d8_times_code_sum;     // d8 * sum of the 32 codes (Q4_K's min term)
    int first_half_code_sum;     // sum of codes 0..15 and of 16..31 (Q6_K's offset of 32, a scale every 16)
    int second_half_code_sum;
};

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
    // words: the block as load_block left it; sub_block: 0..7; codes, factors: that sub-block's
    // activations for each column; sums (in, out): the row's running sum for each column.
    // A Q4_K value is d * scale * code - dmin * min (code 0..15), so with activations d8 * q8 a sub-block gives
    //   d * scale * d8 * sum(code * q8)  -  dmin * min * d8 * sum(q8)
    // where the second sum is the factors' d8_times_code_sum.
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
    // 16-value half (the factors' half sums); the integers are those of ggml's vec_dot_q6_K_q8_1.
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
// Sub-groups of a work-group.  The sub-groups share nothing (no local memory, no barrier), so this only sets how
// the rows are handed out.  8 (a 128-lane work-group) is the size the read-only probes
// (experiments/mmvq-own/pattern*.cpp) reached 443-450 GB/s with on the B60; 2, 4 and 16 gave the same or less
// for these kernels, within mmvq_bench's run-to-run noise of about 10% (2026-12-14).
constexpr int SUB_GROUPS_PER_WORK_GROUP = 8;
constexpr int MAX_ACTIVATION_COLUMNS = 4;      // the decode's verify window is at most 3 tokens
// The default register file is 128 registers of 64 bytes for 16 lanes: 512 bytes a lane.  A kernel whose
// weight blocks and activations in flight need more than this share of it asks for the large register file
// (256 registers), which halves the threads an execution unit runs at once, so it is asked for only when needed.
// REGISTER_BYTES_LEFT_FOR_THE_REST is an estimate of the rest a lane keeps live (indices, the sums, a
// sub-block's unpacked codes): with it, Q4_K's 2 rows and 1 column (336 bytes) stay in the default file, and
// IGC's dump of that kernel shows numGRF=128 and no spills (2026-12-14, IGC 2.28.4); 2 rows and 3 columns do not.
constexpr int DEFAULT_REGISTER_BYTES_PER_LANE = 512;
constexpr int LARGE_REGISTER_BYTES_PER_LANE = 1024;   // 256 registers of 64 bytes for 16 lanes
constexpr int REGISTER_BYTES_LEFT_FOR_THE_REST = 112;

// The activations a lane reads at once: the Q8_1 blocks of one column that a weight block's sub-blocks meet are
// consecutive in memory (8 blocks of 36 bytes, 288 bytes), and start on a 16-byte boundary when the activations
// do (a column is n_in / 256 such stretches).  A lane reads ACTIVATION_SUB_BLOCKS_PER_LOAD of them (144 bytes)
// as 9 16-byte vectors, instead of 9 4-byte words each: with 3 columns the 4-byte reads, not the weights', set
// the pace (on the B60, q, k and v read at 246 GB/s with 1 row a lane against 389 with the activations' reads
// left out; mmvq_bench, 2026-12-14).  4 sub-blocks is the fewest whose bytes are whole 16-byte vectors.
constexpr int ACTIVATION_SUB_BLOCKS_PER_LOAD = 4;
constexpr int ACTIVATION_LOADS_PER_BLOCK = SUB_BLOCKS_PER_BLOCK / ACTIVATION_SUB_BLOCKS_PER_LOAD;
constexpr int ACTIVATION_WORDS_PER_LOAD = ACTIVATION_SUB_BLOCKS_PER_LOAD * (int) sizeof(Q81Block) / BYTES_PER_WORD;
static_assert(ACTIVATION_SUB_BLOCKS_PER_LOAD * sizeof(Q81Block) % sizeof(Vector16Bytes) == 0,
              "an activation load must be whole 16-byte vectors");
constexpr int ACTIVATION_VECTORS_PER_LOAD = ACTIVATION_WORDS_PER_LOAD / WORDS_PER_VECTOR;
constexpr int Q81_WORDS = sizeof(Q81Block) / BYTES_PER_WORD;   // a block in words: d and sum, then 8 of codes
constexpr int Q81_FIRST_CODE_WORD = offsetof(Q81Block, codes) / BYTES_PER_WORD;

// Matrices of one format and one n_in that multiply the same activations, taken in one launch as if their rows
// were one matrix's, one after another (the decode's q, k and v projections, for example).  One launch reads
// them faster than one each: on the B60 the 3 x 18.9 MB of q, k and v read at 417 GB/s as one launch against
// 374 one each, 1 column (mmvq_bench, 2026-12-14); a launch's start and end, where the GPU is not full, weigh
// less against more rows.
constexpr int MAX_MATRICES_IN_A_GROUP = 4;
struct MatrixGroup {
    const uint8_t* weights[MAX_MATRICES_IN_A_GROUP];
    float* outputs[MAX_MATRICES_IN_A_GROUP];          // each COLUMNS columns of its own n_out floats
    int first_row[MAX_MATRICES_IN_A_GROUP + 1];       // matrix m's rows are first_row[m] .. first_row[m + 1] - 1
    int count;                                        // 1 .. MAX_MATRICES_IN_A_GROUP

    int total_rows() const { return first_row[count]; }
    // Purpose: which matrix a row of the group is in.  group_row: 0 .. total_rows() - 1.  Returns 0 .. count - 1.
    int matrix_of(int group_row) const {
        int matrix = 0;
        #pragma unroll
        for (int candidate = 1; candidate < MAX_MATRICES_IN_A_GROUP; ++candidate)
            if (candidate < count && group_row >= first_row[candidate]) matrix = candidate;
        return matrix;
    }
};

template<typename Format, int SUB_GROUP_SIZE, int COLUMNS, int LANES_PER_ROW, int ROWS_PER_LANE>
struct MatVecKernel {
    MatrixGroup matrices;
    const Q81Block* activations;     // COLUMNS columns of n_in / 32 Q81Blocks
    int n_in;
    static constexpr int ROWS_SHARING_A_SUB_GROUP = SUB_GROUP_SIZE / LANES_PER_ROW;
    static constexpr int ROWS_PER_WORK_GROUP = ROWS_SHARING_A_SUB_GROUP * SUB_GROUPS_PER_WORK_GROUP * ROWS_PER_LANE;
    static constexpr int REGISTER_BYTES_IN_FLIGHT =
        ROWS_PER_LANE * Format::WORDS_IN_REGISTERS * BYTES_PER_WORD                                // the blocks
        + COLUMNS * ACTIVATION_WORDS_PER_LOAD * BYTES_PER_WORD;                                     // a load
    static constexpr bool NEEDS_LARGE_REGISTER_FILE =
        REGISTER_BYTES_IN_FLIGHT > DEFAULT_REGISTER_BYTES_PER_LANE - REGISTER_BYTES_LEFT_FOR_THE_REST;
    // a shape whose blocks and activations would not fit even the large register file is not launched (they would
    // spill to memory)
    static constexpr bool FITS_LARGE_REGISTER_FILE =
        REGISTER_BYTES_IN_FLIGHT <= LARGE_REGISTER_BYTES_PER_LANE - REGISTER_BYTES_LEFT_FOR_THE_REST;

    // Purpose: read ACTIVATION_SUB_BLOCKS_PER_LOAD consecutive sub-blocks of one column's activations from global
    // memory, as 16-byte vectors.  column, block_in_row: which weight block they meet; first_sub_block: the first
    // of them (a multiple of ACTIVATION_SUB_BLOCKS_PER_LOAD); words (out): their Q8_1 blocks as they are in memory.
    void load_activations(int column, int block_in_row, int first_sub_block, uint32_t* words) const {
        const auto* vectors = reinterpret_cast<const Vector16Bytes*>(
            activations + (std::size_t) column * (n_in / VALUES_PER_Q8_1_BLOCK) + block_in_row * SUB_BLOCKS_PER_BLOCK
            + first_sub_block);
        #pragma unroll
        for (int vector_index = 0; vector_index < ACTIVATION_VECTORS_PER_LOAD; ++vector_index) {
            const Vector16Bytes vector = vectors[vector_index];
            #pragma unroll
            for (int word_in_vector = 0; word_in_vector < WORDS_PER_VECTOR; ++word_in_vector)
                words[WORDS_PER_VECTOR * vector_index + word_in_vector] = vector[word_in_vector];
        }
    }

    // Purpose: one sub-block's codes and factors, as Format::accumulate takes them, from the words load_activations
    // read.  words: those words; sub_block_in_load: 0 .. ACTIVATION_SUB_BLOCKS_PER_LOAD - 1; codes, factors (out).
    static void unpack_activations(const uint32_t* words, int sub_block_in_load, sycl::int4 (&codes)[ACTIVATION_HALVES],
                                   ActivationFactors& factors) {
        const uint32_t* block_words = words + Q81_WORDS * sub_block_in_load;
        int half_sums[ACTIVATION_HALVES] = {};
        #pragma unroll
        for (int word = 0; word < WORDS_PER_SUB_BLOCK; ++word) {
            const int half = word / WORDS_PER_ACTIVATION_HALF;
            const int code_word = (int) block_words[Q81_FIRST_CODE_WORD + word];
            codes[half][word % WORDS_PER_ACTIVATION_HALF] = code_word;
            half_sums[half] = dp4a(ONE_IN_EACH_BYTE, code_word, half_sums[half]);
        }
        const float d8 = (float) sycl::bit_cast<sycl::half2>(block_words[0])[0];   // d_and_sum is the first word
        factors = ActivationFactors{d8, d8 * (float) (half_sums[0] + half_sums[1]), half_sums[0], half_sums[1]};
    }

    void operator()(sycl::nd_item<1> item) const {
        const int blocks_per_row = n_in / VALUES_PER_SUPER_BLOCK;
        const sycl::sub_group sub_group = item.get_sub_group();
        const int lane = (int) sub_group.get_local_linear_id();
        const int lane_in_row = lane % LANES_PER_ROW;
        // this lane's rows: first_row + row_slot * ROWS_SHARING_A_SUB_GROUP for row_slot < ROWS_PER_LANE
        const int sub_group_index = (int) (item.get_group(0) * SUB_GROUPS_PER_WORK_GROUP + sub_group.get_group_linear_id());
        // rows of the group (all the matrices' rows, one matrix after another)
        const int first_row = sub_group_index * ROWS_SHARING_A_SUB_GROUP * ROWS_PER_LANE + lane / LANES_PER_ROW;
        const int total_rows = matrices.total_rows();

        uint32_t block_words[ROWS_PER_LANE][Format::WORDS_IN_REGISTERS];
        float sums[ROWS_PER_LANE][COLUMNS] = {};
        for (int block_in_row = lane_in_row; block_in_row < blocks_per_row; block_in_row += LANES_PER_ROW) {
            #pragma unroll
            for (int row_slot = 0; row_slot < ROWS_PER_LANE; ++row_slot) {
                // a row past the end reads the last row (a valid address) and its sums are not written
                const int group_row = sycl::min(first_row + row_slot * ROWS_SHARING_A_SUB_GROUP, total_rows - 1);
                const int matrix = matrices.matrix_of(group_row);
                Format::load_block(matrices.weights[matrix], group_row - matrices.first_row[matrix], block_in_row,
                                   blocks_per_row, block_words[row_slot]);
            }
            #pragma unroll
            for (int activation_load = 0; activation_load < ACTIVATION_LOADS_PER_BLOCK; ++activation_load) {
                // these sub-blocks' activations, read once for all the lane's rows
                const int first_sub_block = activation_load * ACTIVATION_SUB_BLOCKS_PER_LOAD;
                uint32_t activation_words[COLUMNS][ACTIVATION_WORDS_PER_LOAD];
                #pragma unroll
                for (int column = 0; column < COLUMNS; ++column)
                    load_activations(column, block_in_row, first_sub_block, activation_words[column]);
                #pragma unroll
                for (int sub_block_in_load = 0; sub_block_in_load < ACTIVATION_SUB_BLOCKS_PER_LOAD; ++sub_block_in_load) {
                    sycl::int4 activation_codes[COLUMNS][ACTIVATION_HALVES];
                    ActivationFactors activation_factors[COLUMNS];
                    #pragma unroll
                    for (int column = 0; column < COLUMNS; ++column)
                        unpack_activations(activation_words[column], sub_block_in_load, activation_codes[column],
                                           activation_factors[column]);
                    #pragma unroll
                    for (int row_slot = 0; row_slot < ROWS_PER_LANE; ++row_slot)
                        Format::template accumulate<COLUMNS>(block_words[row_slot], first_sub_block + sub_block_in_load,
                                                             activation_codes, activation_factors, sums[row_slot]);
                }
            }
        }
        // Add up the lanes of each row and write it: the LANES_PER_ROW lanes of a row are neighbours (lane /
        // LANES_PER_ROW is the row), so exchanging with the lane `offset` away (offset = LANES_PER_ROW / 2, ..., 1)
        // stays inside the row; after the last step every lane of the row holds the row's total.
        #pragma unroll
        for (int row_slot = 0; row_slot < ROWS_PER_LANE; ++row_slot) {
            const int group_row = first_row + row_slot * ROWS_SHARING_A_SUB_GROUP;
            const int matrix = matrices.matrix_of(sycl::min(group_row, total_rows - 1));
            const int row = group_row - matrices.first_row[matrix];
            const int n_out = matrices.first_row[matrix + 1] - matrices.first_row[matrix];
            #pragma unroll
            for (int column = 0; column < COLUMNS; ++column) {
                float value = sums[row_slot][column];
                #pragma unroll
                for (int offset = LANES_PER_ROW / 2; offset > 0; offset /= 2)
                    value += sycl::permute_group_by_xor(sub_group, value, offset);
                if (lane_in_row == 0 && group_row < total_rows)
                    matrices.outputs[matrix][(std::size_t) column * n_out + row] = value;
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
    // The large register file: building a kernel that asks for it throws where the device or its compiler does
    // not offer it (as xmx_gemm.cpp's large_grf_ok checks).  The probe is the largest kernel this file launches,
    // so a device that builds it builds every one that needs the large file.
    try {
        using Probe = MatVecKernel<Q4KFormat, SUB_GROUP_SIZE, 1, SUB_GROUP_SIZE, 4>;
        static_assert(Probe::NEEDS_LARGE_REGISTER_FILE && Probe::FITS_LARGE_REGISTER_FILE);
        (void) sycl::get_kernel_bundle<sycl::bundle_state::executable>(queue.get_context(), {device},
                                                                         {sycl::get_kernel_id<Probe>()});
        fit.has_large_register_file = true;
    } catch (const sycl::exception&) {
        fit.has_large_register_file = false;
    }
    return by_device.emplace(key, fit).first->second;
}

template<typename Format, int COLUMNS, int LANES_PER_ROW, int ROWS_PER_LANE>
void launch(sycl::queue& queue, const MatrixGroup& matrices, const Q81Block* activations, int n_in) {
    using Kernel = MatVecKernel<Format, SUB_GROUP_SIZE, COLUMNS, LANES_PER_ROW, ROWS_PER_LANE>;
    const std::size_t work_groups =
        ((std::size_t) matrices.total_rows() + Kernel::ROWS_PER_WORK_GROUP - 1) / Kernel::ROWS_PER_WORK_GROUP;
    const std::size_t lanes_per_work_group = (std::size_t) SUB_GROUPS_PER_WORK_GROUP * SUB_GROUP_SIZE;
    queue.parallel_for(sycl::nd_range<1>(work_groups * lanes_per_work_group, lanes_per_work_group),
                       Kernel{matrices, activations, n_in});
}

// How many lanes share a row: the sub-group's lanes split a row's blocks, and a row with fewer blocks than that
// shares the sub-group with other rows (a power-of-two share each).  STRATA_B60_MMVQ_MIN_BLOCKS (an experiment's
// setting, default 1): the fewest blocks a lane should read, by giving a row fewer lanes.  On the B60 2 instead
// of 1 changed a forward pass of the decode's products by less than mmvq_bench's noise (2026-12-14).
int min_blocks_per_lane_setting() {
    static const int blocks = [] {
        const char* value = std::getenv("STRATA_B60_MMVQ_MIN_BLOCKS");
        return value ? std::max(1, std::atoi(value)) : 1;
    }();
    return blocks;
}

template<typename Format, int COLUMNS, int ROWS_PER_LANE>
void launch_for_row_width(sycl::queue& queue, const MatrixGroup& matrices, const Q81Block* activations, int n_in) {
    const int blocks_per_row = n_in / VALUES_PER_SUPER_BLOCK;
    const int min_blocks = min_blocks_per_lane_setting();
    auto lanes_fit = [&](int lanes_per_row) { return blocks_per_row >= lanes_per_row * min_blocks; };
    if (lanes_fit(SUB_GROUP_SIZE))
        launch<Format, COLUMNS, SUB_GROUP_SIZE, ROWS_PER_LANE>(queue, matrices, activations, n_in);
    else if (lanes_fit(SUB_GROUP_SIZE / 2))
        launch<Format, COLUMNS, SUB_GROUP_SIZE / 2, ROWS_PER_LANE>(queue, matrices, activations, n_in);
    else if (lanes_fit(SUB_GROUP_SIZE / 4))
        launch<Format, COLUMNS, SUB_GROUP_SIZE / 4, ROWS_PER_LANE>(queue, matrices, activations, n_in);
    else launch<Format, COLUMNS, SUB_GROUP_SIZE / 8, ROWS_PER_LANE>(queue, matrices, activations, n_in);
}

// How many rows a lane holds: 2 where its weight blocks and activations fit the register file the device offers
// (the large one where it builds kernels with it, DeviceFit, else the default), else 1.  More rows use each
// activation read for more rows, fewer give the GPU more sub-groups to run at once.  On the B60, with the
// activations read as 16-byte vectors, 2 was the best or within the noise of the best for every shape of
// mmvq_bench at 1 and 3 columns; at 1 column, q, k and v read at 398, 418 and 411 GB/s with 1, 2 and 4 rows, and
// the KDA output projection (4096 rows) at 346, 381 and 339 (2026-12-14; measured on the B60 only).
// STRATA_B60_MMVQ_ROWS=1|2|4 asks for another count (an experiment's setting; still only where it fits).
template<typename Format, int COLUMNS, int ROWS_PER_LANE>
bool fits_register_file(bool has_large_register_file) {
    using Kernel = MatVecKernel<Format, SUB_GROUP_SIZE, COLUMNS, SUB_GROUP_SIZE, ROWS_PER_LANE>;
    return (has_large_register_file && Kernel::FITS_LARGE_REGISTER_FILE) || !Kernel::NEEDS_LARGE_REGISTER_FILE;
}

int rows_per_lane_setting() {
    static const int cap = [] {
        const char* value = std::getenv("STRATA_B60_MMVQ_ROWS");
        return value ? std::atoi(value) : 0;   // 0: not set
    }();
    return cap;
}

constexpr int DEFAULT_ROWS_PER_LANE = 2;

// Purpose: launch with the rows a lane holds chosen as above.  Returns false, launching nothing, where not even
// one row's block and activations fit the device's register file (they would spill to memory).
template<typename Format, int COLUMNS>
bool launch_for_columns(sycl::queue& queue, const DeviceFit& fit, const MatrixGroup& matrices,
                        const Q81Block* activations, int n_in) {
    const int asked = rows_per_lane_setting() > 0 ? rows_per_lane_setting() : DEFAULT_ROWS_PER_LANE;
    const bool large = fit.has_large_register_file;
    if (asked >= 4 && fits_register_file<Format, COLUMNS, 4>(large))
        launch_for_row_width<Format, COLUMNS, 4>(queue, matrices, activations, n_in);
    else if (asked >= 2 && fits_register_file<Format, COLUMNS, 2>(large))
        launch_for_row_width<Format, COLUMNS, 2>(queue, matrices, activations, n_in);
    else if (fits_register_file<Format, COLUMNS, 1>(large))
        launch_for_row_width<Format, COLUMNS, 1>(queue, matrices, activations, n_in);
    else return false;
    return true;
}

// Purpose: the body of every entry point (their arguments, see b60_mmvq.hpp), for one weight format.  Checks what
// the layout needs of the call and of the device, then picks the kernel's shape (columns, rows a lane, lanes a
// row) and enqueues it.
// count, weights, outputs, n_outs: the group's matrices (count of them, 1 .. MAX_MATRICES_IN_A_GROUP).
// Returns true when enqueued; false, with nothing enqueued, where the layout does not apply.
template<typename Format>
bool try_launch(int count, const void* const* weights, float* const* outputs, const int* n_outs,
                const void* activations_q8_1, int n_in, int columns, void* stream) {
    if (!b60_mmvq_enabled() || count < 1 || count > MAX_MATRICES_IN_A_GROUP || n_in % VALUES_PER_SUPER_BLOCK != 0
        || columns < 1 || columns > MAX_ACTIVATION_COLUMNS)
        return false;
    // the activations and each matrix's pieces are read as 16-byte vectors (load_activations, Format::fits)
    if (reinterpret_cast<uintptr_t>(activations_q8_1) % sizeof(Vector16Bytes) != 0) return false;
    MatrixGroup matrices{};
    matrices.count = count;
    long long total_rows = 0;
    for (int matrix = 0; matrix < count; ++matrix) {
        if (n_outs[matrix] <= 0 || !Format::fits(weights[matrix], n_in / VALUES_PER_SUPER_BLOCK)) return false;
        matrices.weights[matrix] = static_cast<const uint8_t*>(weights[matrix]);
        matrices.outputs[matrix] = outputs[matrix];
        matrices.first_row[matrix] = (int) total_rows;
        total_rows += n_outs[matrix];
    }
    if (total_rows > std::numeric_limits<int>::max()) return false;   // the kernel counts rows in int
    matrices.first_row[count] = (int) total_rows;
    auto& queue = core::Runtime::get().stream(stream);
    const DeviceFit& fit = device_fit(queue);
    if (!fit.has_sub_group_size) return false;
    const auto* activations = static_cast<const Q81Block*>(activations_q8_1);
    switch (columns) {
        case 1: return launch_for_columns<Format, 1>(queue, fit, matrices, activations, n_in);
        case 2: return launch_for_columns<Format, 2>(queue, fit, matrices, activations, n_in);
        case 3: return launch_for_columns<Format, 3>(queue, fit, matrices, activations, n_in);
        case 4: return launch_for_columns<Format, 4>(queue, fit, matrices, activations, n_in);
    }
    return false;
}

// The type ids the group entry takes (native_mmvq's: GGML's, and the engine's own row orders)
constexpr int GGML_TYPE_Q4_K = 12;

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
    return try_launch<Q4KFormat>(1, &weights, &output, &n_out, activations_q8_1, n_in, columns, stream);
}

bool b60_q6_k_rows_mmvq(const void* weights, const void* activations_q8_1, float* output, int n_in, int n_out,
                        int columns, void* stream) {
    return try_launch<Q6KRowsFormat>(1, &weights, &output, &n_out, activations_q8_1, n_in, columns, stream);
}

bool b60_mmvq_group(int weight_type, int count, const void* const* weights, float* const* outputs, const int* n_outs,
                    const void* activations_q8_1, int n_in, int columns, void* stream) {
    if (weight_type == GGML_TYPE_Q4_K)
        return try_launch<Q4KFormat>(count, weights, outputs, n_outs, activations_q8_1, n_in, columns, stream);
    if (weight_type == kNativeQ6KRows)
        return try_launch<Q6KRowsFormat>(count, weights, outputs, n_outs, activations_q8_1, n_in, columns, stream);
    return false;
}
}  // namespace strata::kernels
