// XeMaya experiment (b60-decode): the decode's Q4_K / Q6_K matrix-vector products alone, at GLM-5.3-Flash's
// shapes and the verify window's 3 columns: time per call and the weight bytes read per second (the B60's
// GDDR6 is about 456 GB/s).  Random blocks: the time does not depend on the values.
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

namespace P = strata::parity;
namespace k = strata::kernels;

int main(int argc, char** argv) {
    sycl::queue& q = strata::core::Runtime::get().compute();
    void* s = P::stream();
    const int ncols = argc > 1 ? std::atoi(argv[1]) : 3;
    const bool own = argc > 2 && argv[2][0] == 'b';   // "b": the B60 kernels where they apply, checked against native
    struct Shape { const char* name; int type; int n_in, n_out, per_token; };   // type 4: Q4_K, 6: Q6_K
    const Shape shapes[] = {
        {"attn_q/k/v (KDA)", 4, 4096, 8192, 72},
        // q, k and v of a KDA layer in one launch (they share the input): 0 a token, only to see a launch's size
        {"attn_qkv as one (KDA)", 4, 4096, 3 * 8192, 0},  {"attn_output (KDA)", 4, 8192, 4096, 24},
        {"attn_output (DSA)", 4, 16384, 4096, 7}, {"attn_q_b (DSA)", 4, 1536, 16384, 7},
        {"attn_q_a (DSA)", 4, 4096, 1536, 7},     {"kv_a_mqa (DSA)", 4, 4096, 512, 7},
        {"shexp gate/up", 4, 4096, 2048, 56},     {"shexp down", 4, 2048, 4096, 28},
        {"ffn gate/up (dense)", 6, 4096, 12288, 6}, {"ffn down (dense)", 6, 12288, 4096, 3},
        {"output (lm head)", 6, 4096, 154880, 1},
    };
    std::mt19937 rng(7);
    double total_ms = 0, total_bytes = 0;
    std::printf("%-22s %6s %6s %9s %9s %8s %7s %9s\n", "shape", "n_in", "n_out", "MB", "us/call", "GB/s", "x/tok",
                "ms/token");
    const char* only_shape = argc > 3 ? argv[3] : nullptr;   // a part of a shape's name: run only those shapes
    for (const Shape& sh : shapes) {
        if (only_shape && !std::strstr(sh.name, only_shape)) continue;
        const size_t bpb = sh.type == 4 ? 144 : 210, blocks = (size_t) sh.n_in / 256 * sh.n_out;
        const size_t wbytes = blocks * bpb;
        std::vector<uint8_t> hw(wbytes);
        for (size_t i = 0; i < wbytes; i += 4) { const uint32_t r = rng(); std::memcpy(&hw[i], &r, std::min<size_t>(4, wbytes - i)); }
        // finite, small FP16 scales (d, dmin / d at the block's start or end): 0x2c00 = 0.0625
        const uint16_t h = 0x2c00;
        if (sh.type == 4) {
            for (size_t b = 0; b < blocks; ++b) { uint8_t* blk = &hw[b * bpb]; std::memcpy(blk, &h, 2); std::memcpy(blk + 2, &h, 2); }
        } else {
            // Q6_K in the engine's split row order (kNativeQ6KRows, the order the model's Q6_K matrices are kept in):
            // a row's ql, qh and scales arrays, then its blocks' d values (2 bytes each)
            const size_t blocks_per_row = (size_t) sh.n_in / 256, row_bytes = blocks_per_row * bpb;
            for (int row = 0; row < sh.n_out; ++row)
                for (size_t b = 0; b < blocks_per_row; ++b) std::memcpy(&hw[row * row_bytes + blocks_per_row * 208 + b * 2], &h, 2);
        }
        // copies of the weights, read in turn, so that together they exceed the GPU's last-level cache a few times
        // over: one small matrix read again and again would come from the cache, not from memory
        const std::size_t cache_bytes = q.get_device().get_info<sycl::info::device::global_mem_cache_size>();
        constexpr std::size_t CACHE_MULTIPLE = 4;
        const std::size_t weight_copies = std::max<std::size_t>(1, (CACHE_MULTIPLE * cache_bytes + wbytes - 1) / wbytes);
        std::vector<void*> weight_copy(weight_copies);
        for (void*& copy : weight_copy) {
            copy = sycl::malloc_device(wbytes, q);
            q.memcpy(copy, hw.data(), wbytes).wait();
        }
        std::size_t next_copy = 0;
        void* w = weight_copy[0];
        std::vector<float> hx((size_t) sh.n_in * ncols);
        for (float& v : hx) v = std::uniform_real_distribution<float>(-1, 1)(rng);
        float* x = sycl::malloc_device<float>(hx.size(), q);
        q.memcpy(x, hx.data(), hx.size() * 4).wait();
        void* xq = sycl::malloc_device(k::native_q8_1_bytes(sh.n_in, ncols), q);
        float* y = sycl::malloc_device<float>((size_t) sh.n_out * ncols, q);
        k::native_quantize_q8_1(x, xq, sh.n_in, ncols, s);
        auto native = [&] {   // the CUDA-layout kernels: native_q4_k_mmvq with the B60 kernel switched off
            k::b60_mmvq_set_enabled(false);
            if (sh.type == 4) k::native_q4_k_mmvq(w, xq, y, sh.n_in, sh.n_out, ncols, s);
            else k::native_mmvq(k::kNativeQ6KRows, w, xq, y, sh.n_in, sh.n_out, ncols, s);
        };
        auto run_on_next_copy = [&] {
            w = weight_copy[next_copy];
            next_copy = (next_copy + 1) % weight_copies;
        };
        auto run = [&] {
            if (own) {
                k::b60_mmvq_set_enabled(true);
                if (sh.type == 4 && k::b60_q4_k_mmvq(w, xq, y, sh.n_in, sh.n_out, ncols, s)) return;
                if (sh.type == 6 && k::b60_q6_k_rows_mmvq(w, xq, y, sh.n_in, sh.n_out, ncols, s)) return;
            }
            native();
        };
        double relerr = 0;
        if (own) {
            const size_t ny = (size_t) sh.n_out * ncols;
            std::vector<float> a(ny), b(ny);
            native(); q.wait(); q.memcpy(a.data(), y, ny * 4).wait();
            run(); q.wait(); q.memcpy(b.data(), y, ny * 4).wait();
            double num = 0, den = 0;
            for (size_t i = 0; i < ny; ++i) { num += (a[i] - b[i]) * (double) (a[i] - b[i]); den += (double) a[i] * a[i]; }
            relerr = std::sqrt(num / (den + 1e-30));
        }
        for (int i = 0; i < 5; ++i) run();
        q.wait();
        double best = 1e30;
        for (int t = 0; t < 5; ++t) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 50; ++i) {
                run_on_next_copy();
                run();
            }
            q.wait();
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50);
        }
        const double gbs = (double) wbytes / (best * 1e-6) / 1e9, ms_tok = best * sh.per_token / 1000.0;
        total_ms += ms_tok;
        total_bytes += (double) wbytes * sh.per_token;
        std::printf("%-22s %6d %6d %9.1f %9.1f %8.1f %7d %9.2f  rel %.1e\n", sh.name, sh.n_in, sh.n_out, wbytes / 1e6, best, gbs,
                    sh.per_token, ms_tok, relerr);
        for (void* copy : weight_copy) sycl::free(copy, q);
        sycl::free(x, q); sycl::free(xq, q); sycl::free(y, q);
    }
    std::printf("all: %.2f ms a forward pass (%d columns), %.0f MB read, %.1f GB/s; at 456 GB/s: %.2f ms\n", total_ms,
                ncols, total_bytes / 1e6, total_bytes / (total_ms * 1e-3) / 1e9, total_bytes / 456e9 * 1e3);
    return 0;
}
