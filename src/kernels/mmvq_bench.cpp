// XeMaya experiment (b60-decode): the decode's Q4_K / Q6_K matrix-vector products alone, at GLM-5.3-Flash's
// shapes and the verify window's 3 columns: time per call and the weight bytes read per second (the B60's
// GDDR6 is about 456 GB/s).  Random blocks: the time does not depend on the values.
#include "strata/kernels/native_mmvq.hpp"
#include "parity_device.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace P = strata::parity;
namespace k = strata::kernels;

int main(int argc, char** argv) {
    sycl::queue& q = strata::core::Runtime::get().compute();
    void* s = P::stream();
    const int ncols = argc > 1 ? std::atoi(argv[1]) : 3;
    struct Shape { const char* name; int type; int n_in, n_out, per_token; };   // type 4: Q4_K, 6: Q6_K
    const Shape shapes[] = {
        {"attn_q/k/v (KDA)", 4, 4096, 8192, 72},  {"attn_output (KDA)", 4, 8192, 4096, 24},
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
    for (const Shape& sh : shapes) {
        const size_t bpb = sh.type == 4 ? 144 : 210, blocks = (size_t) sh.n_in / 256 * sh.n_out;
        const size_t wbytes = blocks * bpb;
        std::vector<uint8_t> hw(wbytes);
        for (size_t i = 0; i < wbytes; i += 4) { const uint32_t r = rng(); std::memcpy(&hw[i], &r, std::min<size_t>(4, wbytes - i)); }
        // finite, small FP16 scales (d, dmin / d at the block's start or end): 0x2c00 = 0.0625
        for (size_t b = 0; b < blocks; ++b) {
            uint8_t* blk = &hw[b * bpb];
            const uint16_t h = 0x2c00;
            if (sh.type == 4) { std::memcpy(blk, &h, 2); std::memcpy(blk + 2, &h, 2); }
            else std::memcpy(blk + 208, &h, 2);
        }
        void* w = sycl::malloc_device(wbytes, q);
        q.memcpy(w, hw.data(), wbytes).wait();
        std::vector<float> hx((size_t) sh.n_in * ncols);
        for (float& v : hx) v = std::uniform_real_distribution<float>(-1, 1)(rng);
        float* x = sycl::malloc_device<float>(hx.size(), q);
        q.memcpy(x, hx.data(), hx.size() * 4).wait();
        void* xq = sycl::malloc_device(k::native_q8_1_bytes(sh.n_in, ncols), q);
        float* y = sycl::malloc_device<float>((size_t) sh.n_out * ncols, q);
        k::native_quantize_q8_1(x, xq, sh.n_in, ncols, s);
        auto run = [&] {
            if (sh.type == 4) k::native_q4_k_mmvq(w, xq, y, sh.n_in, sh.n_out, ncols, s);
            else k::native_q6_k_mmvq(w, xq, y, sh.n_in, sh.n_out, ncols, s);
        };
        for (int i = 0; i < 5; ++i) run();
        q.wait();
        double best = 1e30;
        for (int t = 0; t < 5; ++t) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 50; ++i) run();
            q.wait();
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50);
        }
        const double gbs = (double) wbytes / (best * 1e-6) / 1e9, ms_tok = best * sh.per_token / 1000.0;
        total_ms += ms_tok;
        total_bytes += (double) wbytes * sh.per_token;
        std::printf("%-22s %6d %6d %9.1f %9.1f %8.1f %7d %9.2f\n", sh.name, sh.n_in, sh.n_out, wbytes / 1e6, best, gbs,
                    sh.per_token, ms_tok);
        sycl::free(w, q); sycl::free(x, q); sycl::free(xq, q); sycl::free(y, q);
    }
    std::printf("all: %.2f ms a forward pass (%d columns), %.0f MB read, %.1f GB/s; at 456 GB/s: %.2f ms\n", total_ms,
                ncols, total_bytes / 1e6, total_bytes / (total_ms * 1e-3) / 1e9, total_bytes / 456e9 * 1e3);
    return 0;
}
