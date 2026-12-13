// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// XeMaya experiment (b60-decode): the decode's Q4_K / Q6_K matrix-vector products alone, at GLM-5.3-Flash's
// shapes: time per call and the weight bytes read per second, to compare with what the GPU's memory delivers.
// Random blocks: the time does not depend on the values.
//
// Usage: mmvq_bench [columns] [b] [shape]
//   columns  the activation vectors a call multiplies (the decode's verify window: 3), default 3
//   b        run the B60 kernels (b60_mmvq.hpp) where they apply, after checking their results against the native
//            kernels' (the "rel" column: the relative error); without it, the native kernels
//   shape    a part of a shape's name: run only the shapes whose names contain it
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/b60_mmvq.hpp"
#include "parity_device.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>

namespace parity = strata::parity;
namespace kernels = strata::kernels;

namespace {
// the weight formats the shapes use, by native_mmvq's type id
constexpr int GGML_TYPE_Q4_K = 12;
constexpr std::size_t Q4K_BLOCK_BYTES = 144, Q6K_BLOCK_BYTES = 210, VALUES_PER_BLOCK = 256;
// where a Q6_K row (kNativeQ6KRows' order) keeps its blocks' d values: after ql (128 bytes a block), qh (64)
// and the scales (16)
constexpr std::size_t Q6K_BYTES_BEFORE_D = 128 + 64 + 16;
constexpr std::size_t HALF_BYTES = 2;
// The FP16 scale every block gets (d, and Q4_K's dmin): 0x2c00 is 0.0625, finite and small, so the sums stay
// far from overflow whatever the random codes are.
constexpr uint16_t SMALL_HALF_SCALE = 0x2c00;
constexpr int MAX_MATRICES = 4;          // b60_mmvq_group's limit
constexpr int WARM_UP_CALLS = 5;         // calls before the timing, so the first timed call is not the first
constexpr int TIMING_TRIALS = 5;         // the best of these is reported
constexpr int CALLS_PER_TRIAL = 50;
constexpr double GPU_MEMORY_GB_PER_SECOND = 456;   // the B60's GDDR6 by its data sheet, for the "at" column

// One product of the decode, as the engine calls it.
struct Shape {
    const char* name;
    int type_id;        // native_mmvq's: GGML_TYPE_Q4_K, or kernels::kNativeQ6KRows
    int n_in, n_out;    // n_out: all the matrices' rows together
    int calls_per_token;   // the calls a token's forward pass makes
    int matrices;       // how many matrices (n_out / matrices rows each) a call takes: one launch with the B60
                        // kernels (b60_mmvq_group), one call each with the native kernels
};
}  // namespace

int main(int argc, char** argv) {
    sycl::queue& queue = strata::core::Runtime::get().compute();
    void* stream = parity::stream();
    // MMVQ_BENCH_STREAMS=2: the timed calls alternate between the engine's stream and a second in-order stream, so a
    // call may start while the one before it is still finishing (how much the gap between launches costs; the two
    // streams write the same output, which the timing does not read)
    const char* streams_setting = std::getenv("MMVQ_BENCH_STREAMS");
    const bool alternate_streams = streams_setting != nullptr && std::atoi(streams_setting) == 2;
    sycl::queue* second_queue = alternate_streams ? strata::core::Runtime::get().create_stream(false) : nullptr;
    void* timing_stream = stream;
    const int columns = argc > 1 ? std::atoi(argv[1]) : 3;
    const bool use_b60_kernels = argc > 2 && argv[2][0] == 'b';
    const char* only_shape = argc > 3 ? argv[3] : nullptr;
    const int q6k = kernels::kNativeQ6KRows;
    const Shape shapes[] = {
        // q, k and v of a KDA layer: one launch for the three (the engine's call), and one each (for comparison)
        {"attn_q/k/v (KDA)", GGML_TYPE_Q4_K, 4096, 3 * 8192, 24, 3},
        {"attn_q/k/v one each", GGML_TYPE_Q4_K, 4096, 8192, 0, 1},
        {"attn_output (KDA)", GGML_TYPE_Q4_K, 8192, 4096, 24, 1},
        {"attn_output (DSA)", GGML_TYPE_Q4_K, 16384, 4096, 7, 1},
        {"attn_q_b (DSA)", GGML_TYPE_Q4_K, 1536, 16384, 7, 1},
        {"attn_q_a (DSA)", GGML_TYPE_Q4_K, 4096, 1536, 7, 1},
        {"kv_a_mqa (DSA)", GGML_TYPE_Q4_K, 4096, 512, 7, 1},
        {"shexp gate/up", GGML_TYPE_Q4_K, 4096, 2 * 2048, 28, 2},
        {"shexp down", GGML_TYPE_Q4_K, 2048, 4096, 28, 1},
        {"ffn gate/up (dense)", q6k, 4096, 2 * 12288, 3, 2},
        {"ffn down (dense)", q6k, 12288, 4096, 3, 1},
        {"output (lm head)", q6k, 4096, 154880, 1, 1},
    };
    std::mt19937 random_numbers(7);
    double total_milliseconds = 0, total_bytes = 0;
    std::printf("%-22s %6s %6s %9s %9s %8s %7s %9s\n", "shape", "n_in", "n_out", "MB", "us/call", "GB/s", "x/tok",
                "ms/token");
    const std::size_t cache_bytes = queue.get_device().get_info<sycl::info::device::global_mem_cache_size>();
    // Warm the GPU up before the first shape: from idle, its clocks take a while to rise, and the first shape
    // read 10-25% low without this (the B60, 2026-12-14).  The warm-up writes a buffer of a few times the
    // last-level cache's size, for WARM_UP_SECONDS.
    {
        constexpr double WARM_UP_SECONDS = 1.0;
        constexpr std::size_t WARM_UP_CACHE_MULTIPLE = 4;
        const std::size_t warm_up_bytes = WARM_UP_CACHE_MULTIPLE * cache_bytes;
        auto* warm_up_buffer = sycl::malloc_device<uint8_t>(warm_up_bytes, queue);
        const auto warm_up_start = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_up_start).count() < WARM_UP_SECONDS)
            queue.memset(warm_up_buffer, 1, warm_up_bytes).wait();
        sycl::free(warm_up_buffer, queue);
    }
    for (const Shape& shape : shapes) {
        if (only_shape && !std::strstr(shape.name, only_shape)) continue;
        const bool is_q4k = shape.type_id == GGML_TYPE_Q4_K;
        const std::size_t block_bytes = is_q4k ? Q4K_BLOCK_BYTES : Q6K_BLOCK_BYTES;
        const std::size_t blocks_per_row = (std::size_t) shape.n_in / VALUES_PER_BLOCK;
        const std::size_t weight_bytes = blocks_per_row * shape.n_out * block_bytes;
        std::vector<uint8_t> host_weights(weight_bytes);
        for (std::size_t offset = 0; offset < weight_bytes; offset += sizeof(uint32_t)) {
            const uint32_t random_word = random_numbers();
            std::memcpy(&host_weights[offset], &random_word, std::min(sizeof(uint32_t), weight_bytes - offset));
        }
        if (is_q4k) {   // d and dmin at each block's start
            for (std::size_t block = 0; block < blocks_per_row * shape.n_out; ++block) {
                uint8_t* block_start = &host_weights[block * block_bytes];
                std::memcpy(block_start, &SMALL_HALF_SCALE, HALF_BYTES);
                std::memcpy(block_start + HALF_BYTES, &SMALL_HALF_SCALE, HALF_BYTES);
            }
        } else {   // each row's d values, after its other arrays (kNativeQ6KRows: the model's Q6_K row order)
            const std::size_t row_bytes = blocks_per_row * block_bytes;
            for (int row = 0; row < shape.n_out; ++row)
                for (std::size_t block = 0; block < blocks_per_row; ++block)
                    std::memcpy(&host_weights[row * row_bytes + blocks_per_row * Q6K_BYTES_BEFORE_D + block * HALF_BYTES],
                                &SMALL_HALF_SCALE, HALF_BYTES);
        }
        // copies of the weights, read in turn, so that together they exceed the GPU's last-level cache a few times
        // over: one small matrix read again and again would come from the cache, not from memory
        constexpr std::size_t CACHE_MULTIPLE = 4;
        const std::size_t weight_copy_count =
            std::max<std::size_t>(1, (CACHE_MULTIPLE * cache_bytes + weight_bytes - 1) / weight_bytes);
        std::vector<void*> weight_copies(weight_copy_count);
        for (void*& copy : weight_copies) {
            copy = sycl::malloc_device(weight_bytes, queue);
            queue.memcpy(copy, host_weights.data(), weight_bytes).wait();
        }
        std::size_t next_copy = 0;
        void* current_weights = weight_copies[0];
        std::vector<float> host_input((std::size_t) shape.n_in * columns);
        for (float& value : host_input) value = std::uniform_real_distribution<float>(-1, 1)(random_numbers);
        float* input = sycl::malloc_device<float>(host_input.size(), queue);
        queue.memcpy(input, host_input.data(), host_input.size() * sizeof(float)).wait();
        void* input_q8_1 = sycl::malloc_device(kernels::native_q8_1_bytes(shape.n_in, columns), queue);
        const std::size_t output_count = (std::size_t) shape.n_out * columns;
        float* output = sycl::malloc_device<float>(output_count, queue);
        kernels::native_quantize_q8_1(input, input_q8_1, shape.n_in, columns, stream);
        // the call's matrices: consecutive parts of the weights, and of the output (each its own columns)
        const int rows_per_matrix = shape.n_out / shape.matrices;
        const std::size_t weight_bytes_per_matrix = weight_bytes / shape.matrices;
        auto matrix_weights = [&](int matrix) {
            return static_cast<const uint8_t*>(current_weights) + matrix * weight_bytes_per_matrix;
        };
        auto matrix_output = [&](int matrix) { return output + (std::size_t) matrix * rows_per_matrix * columns; };
        auto one_call_each = [&] {
            for (int matrix = 0; matrix < shape.matrices; ++matrix)
                kernels::native_mmvq(shape.type_id, matrix_weights(matrix), input_q8_1, matrix_output(matrix),
                                     shape.n_in, rows_per_matrix, columns, stream);
        };
        auto native_kernels = [&] {   // the CUDA-layout kernels: the B60 kernels switched off
            kernels::b60_mmvq_set_enabled(false);
            one_call_each();
        };
        auto b60_kernels_one_launch_each = [&] {
            kernels::b60_mmvq_set_enabled(true);
            one_call_each();
        };
        auto use_next_copy = [&] {
            current_weights = weight_copies[next_copy];
            next_copy = (next_copy + 1) % weight_copy_count;
        };
        auto timed_call = [&] {   // the call as the engine makes it
            if (use_b60_kernels) {
                kernels::b60_mmvq_set_enabled(true);
                const void* group_weights[MAX_MATRICES];
                float* group_outputs[MAX_MATRICES];
                int group_rows[MAX_MATRICES];
                for (int matrix = 0; matrix < shape.matrices; ++matrix) {
                    group_weights[matrix] = matrix_weights(matrix);
                    group_outputs[matrix] = matrix_output(matrix);
                    group_rows[matrix] = rows_per_matrix;
                }
                if (kernels::b60_mmvq_group(shape.type_id, shape.matrices, group_weights, group_outputs, group_rows,
                                            input_q8_1, shape.n_in, columns, timing_stream))
                    return;
            }
            native_kernels();
        };
        double relative_error = 0;
        if (use_b60_kernels) {
            auto result_of = [&](auto&& call) {
                std::vector<float> result(output_count);
                call();
                queue.wait();
                queue.memcpy(result.data(), output, output_count * sizeof(float)).wait();
                return result;
            };
            const std::vector<float> native_result = result_of(native_kernels);
            const std::vector<float> one_each_result = result_of(b60_kernels_one_launch_each);
            const std::vector<float> grouped_result = result_of(timed_call);
            // one launch for the group must give one launch each's results bit for bit
            if (std::memcmp(grouped_result.data(), one_each_result.data(), output_count * sizeof(float)) != 0)
                std::printf("%s: one launch for the group differs from one launch each\n", shape.name);
            double squared_difference = 0, squared_native = 0;
            for (std::size_t index = 0; index < output_count; ++index) {
                const double difference = (double) native_result[index] - grouped_result[index];
                squared_difference += difference * difference;
                squared_native += (double) native_result[index] * native_result[index];
            }
            constexpr double AVOID_DIVIDING_BY_ZERO = 1e-30;
            relative_error = std::sqrt(squared_difference / (squared_native + AVOID_DIVIDING_BY_ZERO));
        }
        for (int call = 0; call < WARM_UP_CALLS; ++call) timed_call();
        queue.wait();
        double best_microseconds = 1e30;
        for (int trial = 0; trial < TIMING_TRIALS; ++trial) {
            const auto trial_start = std::chrono::steady_clock::now();
            for (int call = 0; call < CALLS_PER_TRIAL; ++call) {
                use_next_copy();
                if (alternate_streams) timing_stream = call % 2 ? static_cast<void*>(second_queue) : stream;
                timed_call();
            }
            queue.wait();
            if (second_queue != nullptr) second_queue->wait();
            timing_stream = stream;
            const double microseconds =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - trial_start).count();
            best_microseconds = std::min(best_microseconds, microseconds / CALLS_PER_TRIAL);
        }
        const double gigabytes_per_second = (double) weight_bytes / (best_microseconds * 1e-6) / 1e9;
        const double milliseconds_per_token = best_microseconds * shape.calls_per_token / 1000.0;
        total_milliseconds += milliseconds_per_token;
        total_bytes += (double) weight_bytes * shape.calls_per_token;
        std::printf("%-22s %6d %6d %9.1f %9.1f %8.1f %7d %9.2f  rel %.1e\n", shape.name, shape.n_in, shape.n_out,
                    weight_bytes / 1e6, best_microseconds, gigabytes_per_second, shape.calls_per_token,
                    milliseconds_per_token, relative_error);
        for (void* copy : weight_copies) sycl::free(copy, queue);
        sycl::free(input, queue);
        sycl::free(input_q8_1, queue);
        sycl::free(output, queue);
    }
    std::printf("all: %.2f ms a forward pass (%d columns), %.0f MB read, %.1f GB/s; at %.0f GB/s: %.2f ms\n",
                total_milliseconds, columns, total_bytes / 1e6, total_bytes / (total_milliseconds * 1e-3) / 1e9,
                GPU_MEMORY_GB_PER_SECOND, total_bytes / (GPU_MEMORY_GB_PER_SECOND * 1e9) * 1e3);
    return 0;
}
