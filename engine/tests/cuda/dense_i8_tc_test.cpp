// tests/cuda/dense_i8_tc_test.cpp - Parity & throughput test for clean-room MIT INT8 TC dense GEMM (sm_80+).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Validates dense_i8_tc_mmvq (T = 1, 4, 8, 16) against native_mmvq AND dense_i8_tc_prefill (T = 64, 512, 2048)
// against dequant_f16 + FP16 cuBLAS across Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14), IQ4_XS (23).
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dense_i8_tc_test: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fill_weights(int ggml_type, int n_in, int n_out, std::vector<uint8_t>& buf, std::mt19937& rng) {
    buf.resize(strata::kernels::iq_row_bytes(ggml_type, n_in) * (size_t) n_out);
    if (ggml_type == 8) {
        const int nb = n_in / 32;
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + ((size_t) r * nb + b) * 34u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.005f + 0.01f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 0; j < 32; ++j) p[2 + j] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
            }
        }
    } else if (ggml_type == 10) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 84u;
                for (int j = 0; j < 80; ++j) p[j] = (uint8_t) (rng() & 0xffu);
                const half2 dm = __floats2half2_rn(0.005f + 0.006f * ((float) (rng() & 255) / 255.0f),
                                                   0.003f + 0.005f * ((float) (rng() & 255) / 255.0f));
                std::memcpy(p + 80, &dm, 4);
            }
        }
    } else if (ggml_type == 11) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 110u;
                for (int j = 0; j < 108; ++j) p[j] = (uint8_t) (rng() & 0xffu);
                const uint16_t d = __half_as_ushort(__float2half_rn(0.003f + 0.005f * ((float) (rng() & 255) / 255.0f)));
                p[108] = (uint8_t) (d & 0xffu); p[109] = (uint8_t) (d >> 8);
            }
        }
    } else if (ggml_type == 12) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 144u;
                const half2 dm = __floats2half2_rn(0.004f + 0.006f * ((float) (rng() & 255) / 255.0f),
                                                   0.003f + 0.005f * ((float) (rng() & 255) / 255.0f));
                std::memcpy(p, &dm, 4);
                for (int j = 4; j < 144; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    } else if (ggml_type == 13) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 176u;
                const half2 dm = __floats2half2_rn(0.003f + 0.004f * ((float) (rng() & 255) / 255.0f),
                                                   0.002f + 0.004f * ((float) (rng() & 255) / 255.0f));
                std::memcpy(p, &dm, 4);
                for (int j = 4; j < 176; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    } else if (ggml_type == 14) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 210u;
                for (int j = 0; j < 192; ++j) p[j] = (uint8_t) (rng() & 0xffu);
                for (int s = 0; s < 16; ++s) p[192 + s] = (uint8_t) (int8_t) ((int) (rng() % 63) - 31);
                const uint16_t d = __half_as_ushort(__float2half_rn(0.003f + 0.006f * ((float) (rng() & 255) / 255.0f)));
                p[208] = (uint8_t) (d & 0xffu); p[209] = (uint8_t) (d >> 8);
            }
        }
    } else if (ggml_type == 18) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 98u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.002f + 0.003f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 2; j < 98; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    } else if (ggml_type == 20) {
        const int nb = n_in / 32;
        for (int r = 0; r < n_out; ++r) {
            for (int b = 0; b < nb; ++b) {
                uint8_t* p = buf.data() + ((size_t) r * nb + b) * 18u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.003f + 0.004f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 2; j < 18; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    } else if (ggml_type == 21) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 110u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.002f + 0.003f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 2; j < 110; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    } else if (ggml_type == 23) {
        const int nsb = n_in / 256;
        for (int r = 0; r < n_out; ++r) {
            for (int sb = 0; sb < nsb; ++sb) {
                uint8_t* p = buf.data() + ((size_t) r * nsb + sb) * 136u;
                const uint16_t d = __half_as_ushort(__float2half_rn(0.001f + 0.002f * ((float) (rng() & 255) / 255.0f)));
                p[0] = (uint8_t) (d & 0xffu); p[1] = (uint8_t) (d >> 8);
                for (int j = 2; j < 136; ++j) p[j] = (uint8_t) (rng() & 0xffu);
            }
        }
    }
}

void run_ref_mmvq(int ggml_type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (ggml_type == 10 || ggml_type == 20) {
        strata::kernels::iq_mmvq(ggml_type, w, xq, y, n_in, n_out, ncols, s);
    } else {
        strata::kernels::native_mmvq(ggml_type, w, xq, y, n_in, n_out, ncols, s);
    }
}

void test_decode_type(int ggml_type, const char* name, int n_in, int n_out, bool bench, cudaStream_t s) {
    std::mt19937 rng(9000u + (unsigned) ggml_type);
    std::vector<uint8_t> h_w;
    fill_weights(ggml_type, n_in, n_out, h_w, rng);
    std::vector<float> h_x((size_t) 32 * (size_t) n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : h_x) v = nd(rng);

    void *d_w = nullptr, *d_xq = nullptr;
    float *d_x = nullptr, *d_ref = nullptr, *d_got = nullptr;
    ck(cudaMalloc(&d_w, h_w.size()), "malloc w");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_xq, 4u * strata::kernels::native_q8_1_bytes(n_in, 8)), "malloc xq");
    ck(cudaMalloc(&d_ref, (size_t) 32 * (size_t) n_out * sizeof(float)), "malloc ref");
    ck(cudaMalloc(&d_got, (size_t) 32 * (size_t) n_out * sizeof(float)), "malloc got");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "H2D w");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D x");

    for (int T : {1, 4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32}) {
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = std::min(8, T - t0);
            strata::kernels::native_quantize_q8_1(
                d_x + (size_t) t0 * n_in,
                reinterpret_cast<uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                n_in, nt, s);
        }
        for (int t0 = 0; t0 < T; t0 += 4) {
            const int nt = std::min(4, T - t0);
            run_ref_mmvq(
                ggml_type, d_w,
                reinterpret_cast<const uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                d_ref + (size_t) t0 * n_out, n_in, n_out, nt, s);
        }
        if (!strata::kernels::dense_i8_tc_mmvq(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s)) {
            std::fprintf(stderr, "dense_i8_tc_mmvq returned false for %s T=%d\n", name, T);
            std::exit(1);
        }
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<float> h_ref((size_t) T * n_out), h_got((size_t) T * n_out);
        ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ref");
        ck(cudaMemcpy(h_got.data(), d_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H got");

        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            const double df = (double) h_got[i] - (double) h_ref[i];
            num += df * df;
            den += (double) h_ref[i] * (double) h_ref[i];
        }
        const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
        // IQ3_XXS / IQ3_S decode dot uses integer division truncation ((ls*sum + sum/2)/2) while TC uses exact float scale -> ~2e-3 diff.
        const double tol = (ggml_type == 18 || ggml_type == 21) ? 5e-3 : 1e-4;
        if (!std::isfinite(rel_rms) || rel_rms > tol) {
            std::fprintf(stderr, "FAIL decode %s %dx%d T=%d: rel_rms=%.6e (tol %.1e)\n", name, n_out, n_in, T, rel_rms, tol);
            std::exit(1);
        }
        const char* async = std::getenv("STRATA_DENSE_I8_TC_CPASYNC");
        if (async && std::atoi(async) != 0 && (ggml_type == 8 || ggml_type == 20) && T > 8) {
            // Four-byte aligned but not 16-byte aligned, forcing the ordinary path.
            uint8_t *bad_x = nullptr, *bad_w = nullptr;
            const size_t xbytes = 4u * strata::kernels::native_q8_1_bytes(n_in, 8);
            ck(cudaMalloc(&bad_x, xbytes + 4), "malloc unaligned xq");
            ck(cudaMalloc(&bad_w, h_w.size() + 4), "malloc unaligned w");
            ck(cudaMemcpyAsync(bad_x + 4, d_xq, xbytes, cudaMemcpyDeviceToDevice, s), "copy unaligned xq");
            ck(cudaMemcpyAsync(bad_w + 4, d_w, h_w.size(), cudaMemcpyDeviceToDevice, s), "copy unaligned w");
            for (int which = 0; which < 2; ++which) {
                const void* ww = which ? bad_w + 4 : d_w;
                const void* xx = which ? d_xq : bad_x + 4;
                if (!strata::kernels::dense_i8_tc_mmvq(ggml_type, ww, xx, d_ref, n_in, n_out, T, s)) std::exit(1);
                ck(cudaStreamSynchronize(s), "unaligned sync");
                ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "unaligned D2H");
                if (std::memcmp(h_ref.data(), h_got.data(), h_ref.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL cp.async %s %dx%d T=%d fallback=%d\n", name, n_out, n_in, T, which);
                    std::exit(1);
                }
            }
            ck(cudaFree(bad_x), "free unaligned xq"); ck(cudaFree(bad_w), "free unaligned w");
        }
        const char* split_env = std::getenv("STRATA_DENSE_I8_TC_SPLITK");
        if (split_env && std::atoi(split_env) != 0 && ggml_type == 8 && n_in == 4096 && n_out == 2048 &&
            (T == 9 || T == 16 || T == 24 || T == 32)) {
            std::vector<float> repeat(h_got.size());
            if (!strata::kernels::dense_i8_tc_mmvq(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s)) std::exit(1);
            ck(cudaStreamSynchronize(s), "split repeat sync");
            ck(cudaMemcpy(repeat.data(), d_got, repeat.size() * sizeof(float), cudaMemcpyDeviceToHost), "split repeat");
            if (std::memcmp(h_got.data(), repeat.data(), repeat.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL split nondeterministic T=%d\n", T);
                std::exit(1);
            }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "split graph begin");
            if (!strata::kernels::dense_i8_tc_mmvq(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s)) std::exit(1);
            ck(cudaStreamEndCapture(s, &graph), "split graph end");
            ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "split graph instantiate");
            for (int run = 0; run < 2; ++run) {
                ck(cudaGraphLaunch(exec, s), "split graph launch");
                ck(cudaStreamSynchronize(s), "split graph sync");
                ck(cudaMemcpy(repeat.data(), d_got, repeat.size() * sizeof(float), cudaMemcpyDeviceToHost), "split graph result");
                if (std::memcmp(h_got.data(), repeat.data(), repeat.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL split graph T=%d run=%d\n", T, run);
                    std::exit(1);
                }
            }
            if (T == 32) {
                cudaStream_t s1 = nullptr, s2 = nullptr;
                float* d_other = nullptr;
                ck(cudaStreamCreate(&s1), "split stream1"); ck(cudaStreamCreate(&s2), "split stream2");
                ck(cudaMalloc(&d_other, repeat.size() * sizeof(float)), "split concurrent output");
                if (!strata::kernels::dense_i8_tc_mmvq(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s1) ||
                    !strata::kernels::dense_i8_tc_mmvq(ggml_type, d_w, d_xq, d_other, n_in, n_out, T, s2)) std::exit(1);
                ck(cudaStreamSynchronize(s1), "split stream1 sync"); ck(cudaStreamSynchronize(s2), "split stream2 sync");
                ck(cudaMemcpy(repeat.data(), d_got, repeat.size() * sizeof(float), cudaMemcpyDeviceToHost), "split stream1 result");
                if (std::memcmp(h_got.data(), repeat.data(), repeat.size() * sizeof(float)) != 0) std::exit(1);
                ck(cudaMemcpy(repeat.data(), d_other, repeat.size() * sizeof(float), cudaMemcpyDeviceToHost), "split stream2 result");
                if (std::memcmp(h_got.data(), repeat.data(), repeat.size() * sizeof(float)) != 0) std::exit(1);
                ck(cudaFree(d_other), "split concurrent free");
                ck(cudaStreamDestroy(s1), "split stream1 destroy"); ck(cudaStreamDestroy(s2), "split stream2 destroy");
            }
            ck(cudaGraphExecDestroy(exec), "split graph exec destroy");
            ck(cudaGraphDestroy(graph), "split graph destroy");
        }

        if (bench && (T == 4 || T == 8 || T == 16)) {
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
            constexpr int NITER = 30;
            for (int i = 0; i < 5; ++i)
                for (int t0 = 0; t0 < T; t0 += 4)
                    run_ref_mmvq(ggml_type, d_w,
                        reinterpret_cast<const uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                        d_ref + (size_t) t0 * n_out, n_in, n_out, std::min(4, T - t0), s);
            ck(cudaEventRecord(e0, s), "r0");
            for (int i = 0; i < NITER; ++i)
                for (int t0 = 0; t0 < T; t0 += 4)
                    run_ref_mmvq(ggml_type, d_w,
                        reinterpret_cast<const uint8_t*>(d_xq) + (size_t) t0 * strata::kernels::native_q8_1_bytes(n_in, 1),
                        d_ref + (size_t) t0 * n_out, n_in, n_out, std::min(4, T - t0), s);
            ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
            float ms_ref = 0.0f; ck(cudaEventElapsedTime(&ms_ref, e0, e1), "el"); ms_ref /= NITER;

            for (int i = 0; i < 5; ++i) strata::kernels::dense_i8_tc_mmvq(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s);
            ck(cudaEventRecord(e0, s), "r0");
            for (int i = 0; i < NITER; ++i) strata::kernels::dense_i8_tc_mmvq(ggml_type, d_w, d_xq, d_got, n_in, n_out, T, s);
            ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
            float ms_tc = 0.0f; ck(cudaEventElapsedTime(&ms_tc, e0, e1), "el"); ms_tc /= NITER;

            std::printf("  DECODE %-6s %dx%d T=%2d: rel_rms=%.2e | mmvq=%.3f ms  i8_tc=%.3f ms  speedup=%.2fx\n",
                        name, n_out, n_in, T, rel_rms, ms_ref, ms_tc, ms_ref / ms_tc);
            ck(cudaEventDestroy(e0), "d0"); ck(cudaEventDestroy(e1), "d1");
        } else {
            std::printf("  DECODE %-6s %dx%d T=%2d: rel_rms=%.2e OK\n", name, n_out, n_in, T, rel_rms);
        }
    }

    ck(cudaFree(d_w), "f"); ck(cudaFree(d_x), "f"); ck(cudaFree(d_xq), "f");
    ck(cudaFree(d_ref), "f"); ck(cudaFree(d_got), "f");
}

void test_prefill_type(int ggml_type, const char* name, int K, int N, int T, bool bench, cudaStream_t s) {
    std::mt19937 rng(19000u + (unsigned) ggml_type + (unsigned) T);
    std::vector<uint8_t> h_w;
    fill_weights(ggml_type, K, N, h_w, rng);
    std::vector<uint16_t> h_x((size_t) T * K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (uint16_t& v : h_x) v = __half_as_ushort(__float2half_rn(nd(rng)));

    void *d_w = nullptr, *d_scratch = nullptr;
    uint16_t* d_x = nullptr;
    float *d_ref = nullptr, *d_got = nullptr;
    const size_t sc_bytes = std::max<size_t>((size_t) N * K * 2u, strata::kernels::dense_i8_tc_prefill_scratch_bytes(T, K));
    ck(cudaMalloc(&d_w, h_w.size()), "mw");
    ck(cudaMalloc(&d_x, h_x.size() * 2u), "mx");
    ck(cudaMalloc(&d_scratch, sc_bytes), "ms");
    ck(cudaMalloc(&d_ref, (size_t) T * N * sizeof(float)), "mr");
    ck(cudaMalloc(&d_got, (size_t) T * N * sizeof(float)), "mg");
    ck(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "H2D w");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2u, cudaMemcpyHostToDevice), "H2D x");

    strata::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(s, (int64_t) N * K, err)) {
        std::fprintf(stderr, "Gemm::init failed: %s\n", err.c_str());
        std::exit(1);
    }
    auto run_ref_prefill = [&]() {
        if (ggml_type == 10 || ggml_type == 11) {
            strata::kernels::iq_dequant_f16(ggml_type, d_w, (int64_t) N * K, gemm.scratch(), s);
            gemm.f16(d_x, gemm.scratch(), d_ref, T, N, K, N, 0.0f);
        } else {
            gemm.native(d_x, ggml_type, d_w, d_ref, T, N, K, N, 0.0f);
        }
    };
    run_ref_prefill();
    if (!strata::kernels::dense_i8_tc_prefill(d_x, ggml_type, d_w, d_got, T, N, K, N, 0.0f, d_scratch, sc_bytes, s)) {
        std::fprintf(stderr, "dense_i8_tc_prefill returned false for %s\n", name);
        std::exit(1);
    }
    ck(cudaStreamSynchronize(s), "sync");

    std::vector<float> h_ref((size_t) T * N), h_got((size_t) T * N);
    ck(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H r");
    ck(cudaMemcpy(h_got.data(), d_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H g");

    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        const double df = (double) h_got[i] - (double) h_ref[i];
        num += df * df;
        den += (double) h_ref[i] * (double) h_ref[i];
    }
    const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
    if (!std::isfinite(rel_rms) || rel_rms > 0.015) {
        std::fprintf(stderr, "FAIL prefill %s %dx%d T=%d: rel_rms=%.6f\n", name, N, K, T, rel_rms);
        std::exit(1);
    }

    if (bench) {
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
        constexpr int NITER = 15;
        for (int i = 0; i < 3; ++i) run_ref_prefill();
        ck(cudaEventRecord(e0, s), "r0");
        for (int i = 0; i < NITER; ++i) run_ref_prefill();
        ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
        float ms_ref = 0.0f; ck(cudaEventElapsedTime(&ms_ref, e0, e1), "el"); ms_ref /= NITER;

        for (int i = 0; i < 3; ++i)
            strata::kernels::dense_i8_tc_prefill(d_x, ggml_type, d_w, d_got, T, N, K, N, 0.0f, d_scratch, sc_bytes, s);
        ck(cudaEventRecord(e0, s), "r0");
        for (int i = 0; i < NITER; ++i)
            strata::kernels::dense_i8_tc_prefill(d_x, ggml_type, d_w, d_got, T, N, K, N, 0.0f, d_scratch, sc_bytes, s);
        ck(cudaEventRecord(e1, s), "r1"); ck(cudaEventSynchronize(e1), "s1");
        float ms_tc = 0.0f; ck(cudaEventElapsedTime(&ms_tc, e0, e1), "el"); ms_tc /= NITER;

        std::printf("  PREFILL %-6s %dx%d T=%4d: rel_rms=%.4f | deq+cublas=%.3f ms  i8_tc=%.3f ms  speedup=%.2fx\n",
                    name, N, K, T, rel_rms, ms_ref, ms_tc, ms_ref / ms_tc);
        ck(cudaEventDestroy(e0), "d0"); ck(cudaEventDestroy(e1), "d1");
    } else {
        std::printf("  PREFILL %-6s %dx%d T=%4d: rel_rms=%.4f OK\n", name, N, K, T, rel_rms);
    }

    ck(cudaFree(d_w), "f"); ck(cudaFree(d_x), "f"); ck(cudaFree(d_scratch), "f");
    ck(cudaFree(d_ref), "f"); ck(cudaFree(d_got), "f");
}

#if STRATA_VERIFY_MAX_T >= 32
void test_bf16_wide(cudaStream_t s) {
    constexpr int K = 64, N = 64, LDX = 66, LDY = 70, T = 32;
    std::vector<float> x(T * LDX), ref(T * LDY), got(T * LDY);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 31) - 15) * 0.125f;
    std::vector<uint16_t> w(N * K, 0x3f80); // bf16 1.0
    float *dx = nullptr, *dr = nullptr, *dg = nullptr;
    uint16_t* dw = nullptr;
    ck(cudaMalloc(&dx, x.size() * sizeof(float)), "bf x");
    ck(cudaMalloc(&dr, ref.size() * sizeof(float)), "bf ref");
    ck(cudaMalloc(&dg, got.size() * sizeof(float)), "bf got");
    ck(cudaMalloc(&dw, w.size() * sizeof(uint16_t)), "bf w");
    ck(cudaMemset(dr, 0, ref.size() * sizeof(float)), "bf ref zero");
    ck(cudaMemset(dg, 0, got.size() * sizeof(float)), "bf got zero");
    ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "bf x H2D");
    ck(cudaMemcpy(dw, w.data(), w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "bf w H2D");
    for (int t = 0; t < T; ++t)
        strata::kernels::bf16_gemv_fp32_mmvf_multi(dx + t * LDX, LDX, dw, dr + t * LDY, LDY, K, N, 1, s);
    for (int n : {17, 24, 31, 32}) {
        strata::kernels::bf16_gemv_fp32_mmvf_multi(dx, LDX, dw, dg, LDY, K, N, n, s);
        ck(cudaStreamSynchronize(s), "bf sync");
        ck(cudaMemcpy(ref.data(), dr, ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "bf ref D2H");
        ck(cudaMemcpy(got.data(), dg, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "bf got D2H");
        for (int t = 0; t < n; ++t) for (int j = 0; j < N; ++j) {
            if (ref[t * LDY + j] != got[t * LDY + j]) {
                std::fprintf(stderr, "FAIL bf16 wide n=%d row=%d output=%d\n", n, t, j);
                std::exit(1);
            }
        }
    }
    ck(cudaFree(dx), "bf free x"); ck(cudaFree(dr), "bf free ref");
    ck(cudaFree(dg), "bf free got"); ck(cudaFree(dw), "bf free w");
}
#endif

// Run with STRATA_DENSE_I8_TC_CPASYNC=1. A 4-byte offset preserves Q8_1
// alignment but deliberately forces the ordinary non-cp.async implementation.
void test_cpasync(int ty, int K, cudaStream_t s) {
    constexpr int MAX_T = 32;
    std::mt19937 rng(100000u + ty + K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(MAX_T * K);
    for (float& value : x) value = nd(rng);
    float* dx = nullptr;
    uint8_t *xq = nullptr, *xq_unaligned_storage = nullptr;
    const size_t xbytes = 4 * strata::kernels::native_q8_1_bytes(K, 8);
    ck(cudaMalloc(&dx, x.size() * sizeof(float)), "async x");
    ck(cudaMalloc(&xq, xbytes), "async xq");
    ck(cudaMalloc(&xq_unaligned_storage, xbytes + 4), "async xq unaligned");
    ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "async x H2D");
    for (int t = 0; t < MAX_T; t += 8)
        strata::kernels::native_quantize_q8_1(dx + t * K,
            xq + t * strata::kernels::native_q8_1_bytes(K, 1), K, 8, s);
    ck(cudaMemcpyAsync(xq_unaligned_storage + 4, xq, xbytes, cudaMemcpyDeviceToDevice, s), "async copy xq");
    const int widths[] = {33, 48, 17};
    void* w[3] = {};
    uint8_t* wbad = nullptr;
    float* a[3] = {}, *b[3] = {};
    strata::kernels::DenseI8TcStackTarget ta[3], tb[3];
    for (int i = 0; i < 3; ++i) {
        std::vector<uint8_t> host_w;
        fill_weights(ty, K, widths[i], host_w, rng);
        ck(cudaMalloc(&w[i], host_w.size()), "async w");
        ck(cudaMemcpy(w[i], host_w.data(), host_w.size(), cudaMemcpyHostToDevice), "async w H2D");
        ck(cudaMalloc(&a[i], MAX_T * widths[i] * sizeof(float)), "async a");
        ck(cudaMalloc(&b[i], MAX_T * widths[i] * sizeof(float)), "async b");
        ta[i] = {w[i], a[i], widths[i]}; tb[i] = {w[i], b[i], widths[i]};
    }
    const size_t wbytes = strata::kernels::iq_row_bytes(ty, K) * (size_t) widths[0];
    ck(cudaMalloc(&wbad, wbytes + 4), "async w unaligned");
    ck(cudaMemcpyAsync(wbad + 4, w[0], wbytes, cudaMemcpyDeviceToDevice, s), "async copy w");
    for (int T = 9; T <= 32; ++T) {
        for (int i = 0; i < 3; ++i) {
            if (!strata::kernels::dense_i8_tc_mmvq(ty, w[i], xq, a[i], K, widths[i], T, s) ||
                !strata::kernels::dense_i8_tc_mmvq(ty, w[i], xq_unaligned_storage + 4, b[i], K, widths[i], T, s)) std::exit(1);
        }
        ck(cudaStreamSynchronize(s), "async ordinary sync");
        for (int i = 0; i < 3; ++i) {
            std::vector<float> va(T * widths[i]), vb(va.size());
            ck(cudaMemcpy(va.data(), a[i], va.size() * sizeof(float), cudaMemcpyDeviceToHost), "async ordinary A");
            ck(cudaMemcpy(vb.data(), b[i], vb.size() * sizeof(float), cudaMemcpyDeviceToHost), "async ordinary B");
            if (std::memcmp(va.data(), vb.data(), va.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL async ordinary type=%d K=%d T=%d target=%d\n", ty, K, T, i);
                std::exit(1);
            }
        }
        if (!strata::kernels::dense_i8_tc_mmvq(ty, wbad + 4, xq, b[0], K, widths[0], T, s)) std::exit(1);
        ck(cudaStreamSynchronize(s), "async weight fallback sync");
        {
            std::vector<float> va(T * widths[0]), vb(va.size());
            ck(cudaMemcpy(va.data(), a[0], va.size() * sizeof(float), cudaMemcpyDeviceToHost), "async weight A");
            ck(cudaMemcpy(vb.data(), b[0], vb.size() * sizeof(float), cudaMemcpyDeviceToHost), "async weight B");
            if (std::memcmp(va.data(), vb.data(), va.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL async weight fallback type=%d K=%d T=%d\n", ty, K, T);
                std::exit(1);
            }
        }
        const bool sa = strata::kernels::dense_i8_tc_mmvq_stack(ty, xq, ta, 3, K, T, s);
        const bool sb = strata::kernels::dense_i8_tc_mmvq_stack(ty, xq_unaligned_storage + 4, tb, 3, K, T, s);
        if (sa != sb) std::exit(1);
        if (sa) {
            ck(cudaStreamSynchronize(s), "async stack sync");
            for (int i = 0; i < 3; ++i) {
                std::vector<float> va(T * widths[i]), vb(va.size());
                ck(cudaMemcpy(va.data(), a[i], va.size() * sizeof(float), cudaMemcpyDeviceToHost), "async stack A");
                ck(cudaMemcpy(vb.data(), b[i], vb.size() * sizeof(float), cudaMemcpyDeviceToHost), "async stack B");
                if (std::memcmp(va.data(), vb.data(), va.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL async stack type=%d K=%d T=%d target=%d\n", ty, K, T, i);
                    std::exit(1);
                }
            }
        }
    }
    for (int i = 0; i < 3; ++i) { ck(cudaFree(w[i]), "async free w"); ck(cudaFree(a[i]), "async free a"); ck(cudaFree(b[i]), "async free b"); }
    ck(cudaFree(dx), "async free x"); ck(cudaFree(xq), "async free xq"); ck(cudaFree(xq_unaligned_storage), "async free fallback");
    ck(cudaFree(wbad), "async free w fallback");
}

// Unaligned Q8_1 forces the existing non-async split producer, making this
// a same-partition, same-layout reference for 32-row and wide raw banks.
void test_cpasync_raw_wide(int ty, cudaStream_t s) {
    constexpr int K = 8192, N = 256, MAX_T = 128;
    std::mt19937 rng(4511u + ty); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx((size_t)MAX_T * K); for (float& v : hx) v = nd(rng);
    std::vector<uint8_t> hw; fill_weights(ty, K, N, hw, rng);
    const size_t qrow = strata::kernels::native_q8_1_bytes(K, 1);
    const size_t qbytes = qrow * MAX_T, pbytes = (size_t)16 * MAX_T * N * sizeof(float);
    void *w = nullptr, *xq = nullptr; uint8_t* xbad = nullptr;
    float *x = nullptr, *actual = nullptr, *expected = nullptr;
    ck(cudaMalloc(&w, hw.size()), "raw async w"); ck(cudaMalloc(&x, hx.size()*sizeof(float)), "raw async x");
    ck(cudaMalloc(&xq, qbytes), "raw async xq"); ck(cudaMalloc(&xbad, qbytes+4), "raw async xbad");
    ck(cudaMalloc(&actual, pbytes), "raw async actual"); ck(cudaMalloc(&expected, pbytes), "raw async expected");
    ck(cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice), "raw async w upload");
    ck(cudaMemcpy(x, hx.data(), hx.size()*sizeof(float), cudaMemcpyHostToDevice), "raw async x upload");
    for (int t=0; t<MAX_T; t+=8)
        strata::kernels::native_quantize_q8_1(x + (size_t)t*K, (uint8_t*)xq + (size_t)t*qrow, K, 8, s);
    ck(cudaMemcpyAsync(xbad+4, xq, qbytes, cudaMemcpyDeviceToDevice, s), "raw async unalign");
    const char* old = std::getenv("STRATA_DENSE_I8_TC_L2ACT");
    const bool had_old = old != nullptr; const std::string saved = old ? old : "";
#ifdef _WIN32
    _putenv_s("STRATA_DENSE_I8_TC_L2ACT", "0");
#else
    setenv("STRATA_DENSE_I8_TC_L2ACT", "0", 1);
#endif
    for (int T : {9, 16, 24, 32, 33, 40, 64, 65, 128}) for (int parts : {8, 16}) {
        const size_t bytes = (size_t)parts*T*N*sizeof(float); int pa=0, pb=0;
        if (!strata::kernels::dense_i8_tc_mmvq_split_raw_ex(ty,w,xq,actual,bytes,K,N,T,parts,s,pa) ||
            !strata::kernels::dense_i8_tc_mmvq_split_raw_ex(ty,w,xbad+4,expected,bytes,K,N,T,parts,s,pb) ||
            pa != parts || pb != parts) { std::fprintf(stderr,"raw async dispatch failed\n"); std::exit(1); }
        ck(cudaStreamSynchronize(s), "raw async sync");
        std::vector<uint8_t> a(bytes), b(bytes);
        ck(cudaMemcpy(a.data(), actual, bytes, cudaMemcpyDeviceToHost), "raw async D2H");
        ck(cudaMemcpy(b.data(), expected, bytes, cudaMemcpyDeviceToHost), "raw async ref D2H");
        if (std::memcmp(a.data(), b.data(), bytes)) {
            std::fprintf(stderr,"raw async mismatch type=%d T=%d parts=%d\n",ty,T,parts); std::exit(1);
        }
    }
#ifdef _WIN32
    _putenv_s("STRATA_DENSE_I8_TC_L2ACT", had_old ? saved.c_str() : "");
#else
    if (had_old) setenv("STRATA_DENSE_I8_TC_L2ACT", saved.c_str(), 1); else unsetenv("STRATA_DENSE_I8_TC_L2ACT");
#endif
    cudaFree(w); cudaFree(x); cudaFree(xq); cudaFree(xbad); cudaFree(actual); cudaFree(expected);
}

void test_raw_split(int ty, cudaStream_t s) {
    constexpr int K = 8192, N = 256, MAX_T = 32, PARTS = 8;
    std::mt19937 rng(9500u + (unsigned) ty);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(MAX_T * K);
    for (float& v : x) v = nd(rng);
    std::vector<uint8_t> hw;
    fill_weights(ty, K, N, hw, rng);
    float *dx = nullptr, *out = nullptr, *raw = nullptr;
    void *w = nullptr, *xq = nullptr;
    ck(cudaMalloc(&dx, x.size() * sizeof(float)), "raw x");
    ck(cudaMalloc(&xq, 4 * strata::kernels::native_q8_1_bytes(K, 8)), "raw xq");
    ck(cudaMalloc(&w, hw.size()), "raw w");
    ck(cudaMalloc(&out, MAX_T * N * sizeof(float)), "raw out");
    ck(cudaMalloc(&raw, PARTS * MAX_T * N * sizeof(float)), "raw partial");
    ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "raw x H2D");
    ck(cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice), "raw w H2D");
    for (int t = 0; t < MAX_T; t += 8)
        strata::kernels::native_quantize_q8_1(dx + t * K, static_cast<uint8_t*>(xq) +
            t * strata::kernels::native_q8_1_bytes(K, 1), K, 8, s);
    const char* enabled = std::getenv("STRATA_DENSE_I8_TC_SPLITK");
    const bool on = enabled && std::atoi(enabled) != 0;
    for (int T : {16, 32}) {
        const size_t count = size_t(T) * N, bytes = PARTS * count * sizeof(float);
        int parts = -1;
        if (strata::kernels::dense_i8_tc_mmvq_split_raw(ty, w, xq, raw, bytes - 1, K, N, T, s, parts) || parts != 0) std::exit(1);
        const bool launched = strata::kernels::dense_i8_tc_mmvq_split_raw(ty, w, xq, raw, bytes, K, N, T, s, parts);
        if (launched != on || (launched && parts != PARTS)) std::exit(1);
        if (!launched) continue;
        ck(cudaStreamSynchronize(s), "raw sync");
        std::vector<float> partial(PARTS * count), repeat(partial.size()), result(count), expected(count);
        ck(cudaMemcpy(partial.data(), raw, bytes, cudaMemcpyDeviceToHost), "raw D2H");
        for (size_t j = 0; j < count; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < PARTS; ++p) sum += partial[size_t(p) * count + j];
            expected[j] = sum;
        }
        // The normal split path requires device memory-pool support.
        int dev = 0, pools = 0;
        ck(cudaGetDevice(&dev), "raw device");
        ck(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, dev), "raw pools");
        if (pools) {
            if (!strata::kernels::dense_i8_tc_mmvq(ty, w, xq, out, K, N, T, s)) std::exit(1);
            ck(cudaStreamSynchronize(s), "raw normal sync");
            ck(cudaMemcpy(result.data(), out, count * sizeof(float), cudaMemcpyDeviceToHost), "raw normal D2H");
            if (std::memcmp(expected.data(), result.data(), count * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL raw sum type=%d T=%d\n", ty, T); std::exit(1);
            }
        }
        if (strata::kernels::dense_i8_tc_mmvq(ty, w, xq, out, K, N, T, s, raw, bytes - 1)) std::exit(1);
        if (!strata::kernels::dense_i8_tc_mmvq(ty, w, xq, out, K, N, T, s, raw, bytes)) std::exit(1);
        ck(cudaStreamSynchronize(s), "caller scratch sync");
        ck(cudaMemcpy(result.data(), out, count * sizeof(float), cudaMemcpyDeviceToHost), "caller scratch D2H");
        if (std::memcmp(expected.data(), result.data(), count * sizeof(float)) != 0) std::exit(1);
        cudaGraph_t caller_graph = nullptr;
        cudaGraphExec_t caller_exec = nullptr;
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "caller capture begin");
        if (!strata::kernels::dense_i8_tc_mmvq(ty, w, xq, out, K, N, T, s, raw, bytes)) std::exit(1);
        ck(cudaStreamEndCapture(s, &caller_graph), "caller capture end");
        size_t node_count = 0;
        ck(cudaGraphGetNodes(caller_graph, nullptr, &node_count), "caller graph count");
        if (node_count != 2) {
            std::fprintf(stderr, "FAIL caller graph node count: %zu\n", node_count);
            std::exit(1);
        }
        std::vector<cudaGraphNode_t> nodes(node_count);
        ck(cudaGraphGetNodes(caller_graph, nodes.data(), &node_count), "caller graph nodes");
        for (auto node : nodes) {
            cudaGraphNodeType type;
            ck(cudaGraphNodeGetType(node, &type), "caller graph node type");
            if (type == cudaGraphNodeTypeMemAlloc || type == cudaGraphNodeTypeMemFree) std::exit(1);
        }
        ck(cudaGraphInstantiate(&caller_exec, caller_graph, nullptr, nullptr, 0), "caller graph instantiate");
        for (int run = 0; run < 2; ++run) {
            ck(cudaGraphLaunch(caller_exec, s), "caller graph launch"); ck(cudaStreamSynchronize(s), "caller graph sync");
            ck(cudaMemcpy(result.data(), out, count * sizeof(float), cudaMemcpyDeviceToHost), "caller graph D2H");
            if (std::memcmp(expected.data(), result.data(), count * sizeof(float)) != 0) std::exit(1);
        }
        ck(cudaGraphExecDestroy(caller_exec), "caller exec destroy"); ck(cudaGraphDestroy(caller_graph), "caller graph destroy");
        cudaStream_t s1 = nullptr, s2 = nullptr;
        float *raw2 = nullptr, *out2 = nullptr;
        ck(cudaStreamCreate(&s1), "caller stream1"); ck(cudaStreamCreate(&s2), "caller stream2");
        ck(cudaMalloc(&raw2, bytes), "caller scratch2"); ck(cudaMalloc(&out2, count * sizeof(float)), "caller out2");
        if (!strata::kernels::dense_i8_tc_mmvq(ty, w, xq, out, K, N, T, s1, raw, bytes) ||
            !strata::kernels::dense_i8_tc_mmvq(ty, w, xq, out2, K, N, T, s2, raw2, bytes)) std::exit(1);
        ck(cudaStreamSynchronize(s1), "caller stream1 sync"); ck(cudaStreamSynchronize(s2), "caller stream2 sync");
        for (float* device : {out, out2}) {
            ck(cudaMemcpy(result.data(), device, count * sizeof(float), cudaMemcpyDeviceToHost), "caller concurrent D2H");
            if (std::memcmp(expected.data(), result.data(), count * sizeof(float)) != 0) std::exit(1);
        }
        ck(cudaFree(raw2), "caller free scratch2"); ck(cudaFree(out2), "caller free out2");
        ck(cudaStreamDestroy(s1), "caller destroy stream1"); ck(cudaStreamDestroy(s2), "caller destroy stream2");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "raw capture begin");
        if (!strata::kernels::dense_i8_tc_mmvq_split_raw(ty, w, xq, raw, bytes, K, N, T, s, parts)) std::exit(1);
        ck(cudaStreamEndCapture(s, &graph), "raw capture end");
        ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "raw graph instantiate");
        for (int run = 0; run < 2; ++run) {
            ck(cudaGraphLaunch(exec, s), "raw graph launch"); ck(cudaStreamSynchronize(s), "raw graph sync");
            ck(cudaMemcpy(repeat.data(), raw, bytes, cudaMemcpyDeviceToHost), "raw graph D2H");
            if (std::memcmp(repeat.data(), partial.data(), bytes) != 0) std::exit(1);
        }
        ck(cudaGraphExecDestroy(exec), "raw exec destroy"); ck(cudaGraphDestroy(graph), "raw graph destroy");
    }
    ck(cudaFree(dx), "raw free x"); ck(cudaFree(xq), "raw free xq"); ck(cudaFree(w), "raw free w");
    ck(cudaFree(out), "raw free out"); ck(cudaFree(raw), "raw free partial");
}

void test_banks(int ty, cudaStream_t s) {
    constexpr int K = 2048, N = 33, MAX_T = 64;
    std::mt19937 rng(7600u + (unsigned) ty);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(MAX_T * K);
    for (float& v : x) v = nd(rng);
    std::vector<uint8_t> hw;
    fill_weights(ty, K, N, hw, rng);
    float *dx = nullptr, *actual = nullptr, *ref = nullptr, *actual2 = nullptr, *ref2 = nullptr;
    float* scratch = nullptr;
    void *w = nullptr, *xq = nullptr;
    ck(cudaMalloc(&dx, x.size() * sizeof(float)), "banks x");
    ck(cudaMalloc(&xq, 8 * strata::kernels::native_q8_1_bytes(K, 8)), "banks xq");
    ck(cudaMalloc(&w, hw.size()), "banks w");
    ck(cudaMalloc(&actual, MAX_T * N * sizeof(float)), "banks actual");
    ck(cudaMalloc(&ref, MAX_T * N * sizeof(float)), "banks ref");
    ck(cudaMalloc(&actual2, MAX_T * N * sizeof(float)), "banks actual2");
    ck(cudaMalloc(&ref2, MAX_T * N * sizeof(float)), "banks ref2");
    constexpr size_t scratch_bytes = 2u * 32u * N * sizeof(float);
    ck(cudaMalloc(&scratch, scratch_bytes), "banks scratch");
    ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "banks x H2D");
    ck(cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice), "banks w H2D");
    for (int t = 0; t < MAX_T; t += 8)
        strata::kernels::native_quantize_q8_1(dx + t * K, static_cast<uint8_t*>(xq) +
            t * strata::kernels::native_q8_1_bytes(K, 1), K, 8, s);
    auto* x2 = static_cast<uint8_t*>(xq) + 32 * strata::kernels::native_q8_1_bytes(K, 1);
    for (int T : {33, 48, 64}) {
        if (!strata::kernels::dense_i8_tc_mmvq(ty, w, xq, actual, K, N, T, s) ||
            !strata::kernels::dense_i8_tc_mmvq(ty, w, xq, ref, K, N, 32, s) ||
            !strata::kernels::dense_i8_tc_mmvq(ty, w, x2, ref + 32 * N, K, N, T - 32, s)) std::exit(1);
        ck(cudaStreamSynchronize(s), "banks direct sync");
        std::vector<float> a(T * N), b(a.size());
        ck(cudaMemcpy(a.data(), actual, a.size() * sizeof(float), cudaMemcpyDeviceToHost), "banks A");
        ck(cudaMemcpy(b.data(), ref, b.size() * sizeof(float), cudaMemcpyDeviceToHost), "banks B");
        if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL bank direct type=%d T=%d\n", ty, T); std::exit(1);
        }
        int dev = 0, pools = 0;
        ck(cudaGetDevice(&dev), "banks device");
        ck(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, dev), "banks pools");
        const char* split_flag = std::getenv("STRATA_DENSE_I8_TC_SPLITK");
        const bool split_on = split_flag && std::atoi(split_flag) != 0;
        if (pools || !split_on) {
            if (!strata::kernels::dense_i8_tc_mmvq(ty, w, xq, actual2, K, N, T, s, scratch, scratch_bytes)) std::exit(1);
            ck(cudaStreamSynchronize(s), "banks scratch sync");
            ck(cudaMemcpy(a.data(), actual2, a.size() * sizeof(float), cudaMemcpyDeviceToHost), "banks scratch D2H");
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL bank scratch type=%d T=%d\n", ty, T); std::exit(1);
            }
        }
        strata::kernels::DenseI8TcStackTarget ta[2] = {{w, actual, N}, {w, actual2, N}};
        strata::kernels::DenseI8TcStackTarget tb[2] = {{w, ref, N}, {w, ref2, N}};
        strata::kernels::DenseI8TcStackTarget tc[2] = {{w, ref + 32 * N, N}, {w, ref2 + 32 * N, N}};
        const bool whole = strata::kernels::dense_i8_tc_mmvq_stack(ty, xq, ta, 2, K, T, s);
        if (!whole) continue;
        if (!strata::kernels::dense_i8_tc_mmvq_stack(ty, xq, tb, 2, K, 32, s) ||
            !strata::kernels::dense_i8_tc_mmvq_stack(ty, x2, tc, 2, K, T - 32, s)) std::exit(1);
        ck(cudaStreamSynchronize(s), "banks stack sync");
        for (int i = 0; i < 2; ++i) {
            ck(cudaMemcpy(a.data(), i ? actual2 : actual, a.size() * sizeof(float), cudaMemcpyDeviceToHost), "banks stack A");
            ck(cudaMemcpy(b.data(), i ? ref2 : ref, b.size() * sizeof(float), cudaMemcpyDeviceToHost), "banks stack B");
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL bank stack type=%d T=%d target=%d\n", ty, T, i); std::exit(1);
            }
        }
    }
    ck(cudaFree(dx), "banks free x"); ck(cudaFree(xq), "banks free xq"); ck(cudaFree(w), "banks free w");
    ck(cudaFree(actual), "banks free actual"); ck(cudaFree(ref), "banks free ref");
    ck(cudaFree(actual2), "banks free actual2"); ck(cudaFree(ref2), "banks free ref2");
    ck(cudaFree(scratch), "banks free scratch");
}

void test_stack(int ty, const std::vector<int>& widths, const std::vector<int>& times, cudaStream_t s) {
    constexpr int K = 2048, MAX_T = 32;
    std::mt19937 rng(17000u + (unsigned) ty + (unsigned) widths.size());
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(MAX_T * K);
    for (float& value : x) value = nd(rng);
    float* dx = nullptr;
    void* xq = nullptr;
    ck(cudaMalloc(&dx, x.size() * sizeof(float)), "stack x");
    ck(cudaMalloc(&xq, 4 * strata::kernels::native_q8_1_bytes(K, 8)), "stack xq");
    ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "stack x H2D");
    for (int t = 0; t < MAX_T; t += 8)
        strata::kernels::native_quantize_q8_1(dx + t * K,
            static_cast<uint8_t*>(xq) + t * strata::kernels::native_q8_1_bytes(K, 1), K, 8, s);
    std::vector<void*> weights(widths.size());
    std::vector<float*> ref(widths.size()), got(widths.size());
    std::vector<strata::kernels::DenseI8TcStackTarget> targets(widths.size());
    for (size_t i = 0; i < widths.size(); ++i) {
        std::vector<uint8_t> w;
        fill_weights(ty, K, widths[i], w, rng);
        ck(cudaMalloc(&weights[i], w.size()), "stack weight");
        ck(cudaMemcpy(weights[i], w.data(), w.size(), cudaMemcpyHostToDevice), "stack weight H2D");
        ck(cudaMalloc(&ref[i], (size_t) MAX_T * widths[i] * sizeof(float)), "stack ref");
        ck(cudaMalloc(&got[i], (size_t) MAX_T * widths[i] * sizeof(float)), "stack got");
        targets[i] = {weights[i], got[i], widths[i]};
    }
    auto overlap = targets;
    overlap[1].y = overlap[0].y + 1;
    if (strata::kernels::dense_i8_tc_mmvq_stack(ty, xq, overlap.data(), (int) overlap.size(), K, 1, s) ||
        strata::kernels::dense_i8_tc_mmvq_stack(ty, xq, targets.data(), 1, K, 1, s) ||
        strata::kernels::dense_i8_tc_mmvq_stack(ty, xq, targets.data(), 4, K, 1, s)) {
        std::fprintf(stderr, "FAIL stack accepted invalid targets\n");
        std::exit(1);
    }
    for (int T : times) {
        for (size_t i = 0; i < widths.size(); ++i)
            for (int first = 0; first < T; first += 16) {
                const int count = std::min(16, T - first);
                const void* x_start = static_cast<const uint8_t*>(xq) + first * strata::kernels::native_q8_1_bytes(K, 1);
                if (!strata::kernels::dense_i8_tc_mmvq(ty, weights[i], x_start, ref[i] + (size_t) first * widths[i], K, widths[i], count, s)) std::exit(1);
            }
        const bool launched = strata::kernels::dense_i8_tc_mmvq_stack(ty, xq, targets.data(),
                                                                      (int) targets.size(), K, T, s);
        if (!launched) {
            std::fprintf(stderr, "FAIL stack dispatch type=%d T=%d\n", ty, T);
            std::exit(1);
        }
        ck(cudaStreamSynchronize(s), "stack sync");
        for (size_t i = 0; i < widths.size(); ++i) {
            std::vector<float> a((size_t) T * widths[i]), b(a.size());
            ck(cudaMemcpy(a.data(), ref[i], a.size() * sizeof(float), cudaMemcpyDeviceToHost), "stack ref D2H");
            ck(cudaMemcpy(b.data(), got[i], b.size() * sizeof(float), cudaMemcpyDeviceToHost), "stack got D2H");
            if (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL stack bits type=%d T=%d target=%zu width=%d\n", ty, T, i, widths[i]);
                std::exit(1);
            }
        }
    }
    for (size_t i = 0; i < widths.size(); ++i) {
        ck(cudaFree(weights[i]), "stack free weight"); ck(cudaFree(ref[i]), "stack free ref");
        ck(cudaFree(got[i]), "stack free got");
    }
    ck(cudaFree(dx), "stack free x"); ck(cudaFree(xq), "stack free xq");
}

void bench_l2act_stack(const std::vector<int>& widths, cudaStream_t s) {
    constexpr int K = 2048, TMAX = 128;
    std::mt19937 rng(881); std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx((size_t)K * TMAX); for (float& v : hx) v = nd(rng);
    float* x = nullptr; void* xq = nullptr;
    const size_t qrow = strata::kernels::native_q8_1_bytes(K, 1);
    ck(cudaMalloc(&x, hx.size() * sizeof(float)), "stack bench x"); ck(cudaMalloc(&xq, TMAX * qrow), "stack bench xq");
    ck(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "stack bench x upload");
    for (int t = 0; t < TMAX; t += 8) strata::kernels::native_quantize_q8_1(x + (size_t)t*K, (uint8_t*)xq + t*qrow, K, 8, s);
    std::vector<void*> w(widths.size());
    std::vector<float*> out[2]; out[0].resize(widths.size()); out[1].resize(widths.size());
    for (size_t i = 0; i < widths.size(); ++i) {
        std::vector<uint8_t> hw; fill_weights(8, K, widths[i], hw, rng);
        ck(cudaMalloc(&w[i], hw.size()), "stack bench weight"); ck(cudaMemcpy(w[i], hw.data(), hw.size(), cudaMemcpyHostToDevice), "stack bench weight upload");
        for (int m = 0; m < 2; ++m) ck(cudaMalloc(&out[m][i], (size_t)TMAX * widths[i] * sizeof(float)), "stack bench output");
    }
    ck(cudaStreamSynchronize(s), "stack bench quant sync");
    for (int T : {64, 128}) {
        cudaGraph_t graph[2]; cudaGraphExec_t exec[2];
        for (int m = 0; m < 2; ++m) {
#ifdef _WIN32
            _putenv_s("STRATA_DENSE_I8_TC_L2ACT", m ? "1" : "0");
#else
            setenv("STRATA_DENSE_I8_TC_L2ACT", m ? "1" : "0", 1);
#endif
            std::vector<strata::kernels::DenseI8TcStackTarget> targets(widths.size());
            for (size_t i = 0; i < widths.size(); ++i) targets[i] = {w[i], out[m][i], widths[i]};
            if (m) {
                auto overlap = targets; overlap[1].y = overlap[0].y + 1;
                if (strata::kernels::dense_i8_tc_mmvq_stack(8, xq, overlap.data(), (int)overlap.size(), K, T, s)) {
                    std::fprintf(stderr, "stack bench accepted overlapping outputs\n"); std::exit(1);
                }
            }
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "stack bench capture");
            if (!strata::kernels::dense_i8_tc_mmvq_stack(8, xq, targets.data(), (int)targets.size(), K, T, s)) { std::fprintf(stderr, "stack bench declined\n"); std::exit(1); }
            ck(cudaStreamEndCapture(s, &graph[m]), "stack bench end");
            size_t nodes = 0; ck(cudaGraphGetNodes(graph[m], nullptr, &nodes), "stack bench nodes");
            if (m && nodes != (size_t)(T + 63) / 64) { std::fprintf(stderr, "stack bench unexpected nodes: %zu\n", nodes); std::exit(1); }
            ck(cudaGraphInstantiate(&exec[m], graph[m], nullptr, nullptr, 0), "stack bench instantiate");
            ck(cudaGraphLaunch(exec[m], s), "stack bench initial");
        }
        ck(cudaStreamSynchronize(s), "stack bench sync");
        size_t diffs = 0, total = 0;
        for (size_t i = 0; i < widths.size(); ++i) {
            const size_t n = (size_t)T * widths[i]; std::vector<float> a(n), b(n);
            ck(cudaMemcpy(a.data(), out[0][i], n*sizeof(float), cudaMemcpyDeviceToHost), "stack bench ref");
            ck(cudaMemcpy(b.data(), out[1][i], n*sizeof(float), cudaMemcpyDeviceToHost), "stack bench got");
            for (size_t j = 0; j < n; ++j) diffs += std::memcmp(&a[j], &b[j], sizeof(float)) != 0;
            total += n;
        }
        if (diffs) { std::fprintf(stderr, "stack bench bit mismatch %zu/%zu\n", diffs, total); std::exit(1); }
        cudaEvent_t a, b; ck(cudaEventCreate(&a), "stack bench event"); ck(cudaEventCreate(&b), "stack bench event"); float ms[2]{};
        for (int m = 0; m < 2; ++m) {
            for (int i = 0; i < 2; ++i) ck(cudaGraphLaunch(exec[m], s), "stack bench warmup");
            ck(cudaEventRecord(a, s), "stack bench start");
            for (int i = 0; i < 10; ++i) ck(cudaGraphLaunch(exec[m], s), "stack bench replay");
            ck(cudaEventRecord(b, s), "stack bench stop"); ck(cudaEventSynchronize(b), "stack bench wait");
            ck(cudaEventElapsedTime(&ms[m], a, b), "stack bench elapsed"); ms[m] /= 10;
        }
        std::printf("L2ACT stack targets=%zu widths=%d,%d,%d T=%d ref=%.5fms candidate=%.5fms bit-diffs=%zu/%zu\n", widths.size(), widths[0], widths[1], widths.size() == 3 ? widths[2] : 0, T, ms[0], ms[1], diffs, total);
        cudaEventDestroy(a); cudaEventDestroy(b);
        for (int m = 0; m < 2; ++m) { cudaGraphExecDestroy(exec[m]); cudaGraphDestroy(graph[m]); }
    }
    for (size_t i = 0; i < widths.size(); ++i) { cudaFree(w[i]); cudaFree(out[0][i]); cudaFree(out[1][i]); }
    cudaFree(x); cudaFree(xq);
}

// Compare the opt-in against the same binary's ordinary 32-row banks. Set
// STRATA_DENSE_I8_TC_SPLITK=1 before launch to compare against split-K too.
// Compare raw [parts,T,N] images against the legacy split kernel with exactly
// the same partition count; a different partition count changes FP32 order.
void bench_hc_raw(cudaStream_t s) {
    constexpr int K = 8192, N = 256, TMAX = 128;
    int dev = 0; cudaDeviceProp prop{}; ck(cudaGetDevice(&dev), "hc device");
    ck(cudaGetDeviceProperties(&prop, dev), "hc properties");
    if (prop.major < 8) { std::printf("hc raw: sm80+ required (skipped)\n"); return; }
    std::mt19937 rng(1319); std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint8_t> hw; fill_weights(8, K, N, hw, rng);
    std::vector<float> hx((size_t)K*TMAX); for (float& v : hx) v = nd(rng);
    void *w = nullptr, *xq = nullptr; float *x = nullptr, *ref = nullptr, *got = nullptr;
    const size_t qrow = strata::kernels::native_q8_1_bytes(K, 1);
    const size_t max_bytes = (size_t)16*TMAX*N*sizeof(float);
    ck(cudaMalloc(&w, hw.size()), "hc w"); ck(cudaMalloc(&x, hx.size()*sizeof(float)), "hc x");
    ck(cudaMalloc(&xq, qrow*TMAX), "hc xq"); ck(cudaMalloc(&ref, max_bytes), "hc ref"); ck(cudaMalloc(&got, max_bytes), "hc got");
    ck(cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice), "hc w upload");
    ck(cudaMemcpy(x, hx.data(), hx.size()*sizeof(float), cudaMemcpyHostToDevice), "hc x upload");
    for (int t = 0; t < TMAX; t += 8)
        strata::kernels::native_quantize_q8_1(x + (size_t)t*K, (uint8_t*)xq + (size_t)t*qrow, K, 8, s);
    ck(cudaStreamSynchronize(s), "hc quant sync");
    for (int T : {32, 33, 64, 65, 128}) for (int parts : {8, 16}) {
        const size_t bytes = (size_t)parts*T*N*sizeof(float); int actual = -1;
        if (strata::kernels::dense_i8_tc_mmvq_split_raw_ex(8,w,xq,got,bytes-1,K,N,T,parts,s,actual) || actual != 0) {
            std::fprintf(stderr, "hc raw accepted short scratch\n"); std::exit(1);
        }
        if (strata::kernels::dense_i8_tc_mmvq_split_raw_ex(8,w,xq,got,bytes,K,N,T,7,s,actual) || actual != 0) {
            std::fprintf(stderr, "hc raw accepted invalid parts\n"); std::exit(1);
        }
        if (strata::kernels::dense_i8_tc_mmvq_split_raw_ex(8,w,xq,got,bytes,K-256,N,T,parts,s,actual) || actual != 0) {
            std::fprintf(stderr, "hc raw accepted non-divisible K\n"); std::exit(1);
        }
        const char* modes[] = {"0", "1", "2", "auto"};
        cudaGraph_t graph[4]; cudaGraphExec_t exec[4];
        for (int m = 0; m < 4; ++m) {
#ifdef _WIN32
            _putenv_s("STRATA_DENSE_I8_TC_L2ACT", modes[m]);
#else
            setenv("STRATA_DENSE_I8_TC_L2ACT", modes[m], 1);
#endif
            ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "hc capture begin");
            actual = 0;
            if (!strata::kernels::dense_i8_tc_mmvq_split_raw_ex(8,w,xq,m ? got : ref,bytes,K,N,T,parts,s,actual) || actual != parts) {
                std::fprintf(stderr, "hc raw declined T=%d parts=%d mode=%s actual=%d\n", T, parts, modes[m], actual); std::exit(1);
            }
            ck(cudaStreamEndCapture(s, &graph[m]), "hc capture end");
            size_t nodes = 0; ck(cudaGraphGetNodes(graph[m], nullptr, &nodes), "hc graph nodes");
            const bool l2 = T > 32 && (m == 1 || m == 2 || (m == 3 && prop.l2CacheSize >= (32 << 20)));
            const size_t expected = l2 ? (T+63)/64 : (T+31)/32;
            if (nodes != expected) { std::fprintf(stderr,"hc raw nodes=%zu expected=%zu\n", nodes, expected); std::exit(1); }
            ck(cudaGraphInstantiate(&exec[m], graph[m], nullptr, nullptr, 0), "hc instantiate");
            ck(cudaGraphLaunch(exec[m], s), "hc initial"); ck(cudaStreamSynchronize(s), "hc sync");
            if (m) {
                std::vector<uint8_t> a(bytes), b(bytes);
                ck(cudaMemcpy(a.data(), ref, bytes, cudaMemcpyDeviceToHost), "hc ref read");
                ck(cudaMemcpy(b.data(), got, bytes, cudaMemcpyDeviceToHost), "hc got read");
                size_t diffs = 0; for (size_t i=0; i<bytes; i+=4) diffs += std::memcmp(a.data()+i,b.data()+i,4) != 0;
                if (diffs) { std::fprintf(stderr,"hc raw bits T=%d parts=%d mode=%s diffs=%zu\n",T,parts,modes[m],diffs); std::exit(1); }
            }
        }
        cudaEvent_t begin, end; ck(cudaEventCreate(&begin), "hc event"); ck(cudaEventCreate(&end), "hc event");
        float ms[4]{}; for (int m=0; m<4; ++m) {
            for (int i=0;i<2;++i) ck(cudaGraphLaunch(exec[m],s), "hc warmup");
            ck(cudaEventRecord(begin,s), "hc time begin");
            for (int i=0;i<20;++i) ck(cudaGraphLaunch(exec[m],s), "hc replay");
            ck(cudaEventRecord(end,s), "hc time end"); ck(cudaEventSynchronize(end), "hc time sync");
            ck(cudaEventElapsedTime(&ms[m],begin,end), "hc elapsed"); ms[m] /= 20;
        }
        std::printf("hc raw K=%d N=%d T=%d parts=%d baseline=%.5fms mode1=%.5fms mode2=%.5fms auto=%.5fms bit-diffs=0/%zu\n",K,N,T,parts,ms[0],ms[1],ms[2],ms[3],bytes/4);
        cudaEventDestroy(begin); cudaEventDestroy(end);
        for (int m=0;m<4;++m) { cudaGraphExecDestroy(exec[m]); cudaGraphDestroy(graph[m]); }
    }
    cudaFree(w); cudaFree(x); cudaFree(xq); cudaFree(ref); cudaFree(got);
}

void bench_l2act(cudaStream_t s) {
    struct Shape { int k, n; const char* name; };
    const Shape shapes[] = {{256,35,"tails"}, {2048,8192,"qkv"}, {4096,2048,"out"}, {2048,1024,"shared"}, {2048,248320,"head"}};
    std::mt19937 rng(1731); std::normal_distribution<float> nd(0.0f, 1.0f);
    const char* split = std::getenv("STRATA_DENSE_I8_TC_SPLITK");
    std::printf("L2ACT baseline split-K env=%s (mode 2 preserves legacy split-K)\n", split ? split : "unset");
    for (const auto& sh : shapes) {
        std::vector<uint8_t> hw; fill_weights(8, sh.k, sh.n, hw, rng);
        void* w = nullptr; ck(cudaMalloc(&w, hw.size()), "L2 weight alloc");
        ck(cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice), "L2 weight upload");
        hw.clear(); hw.shrink_to_fit();
        const std::vector<int> sizes = sh.n == 35 ? std::vector<int>{33, 63, 64, 65, 127, 128} : std::vector<int>{64, 128};
        for (int T : sizes) {
            std::vector<float> hx((size_t)T * sh.k); for (float& v : hx) v = nd(rng);
            float *x = nullptr, *ref = nullptr, *got = nullptr, *got2 = nullptr, *scratch = nullptr; void* xq = nullptr;
            const size_t qrow = strata::kernels::native_q8_1_bytes(sh.k, 1), outn = (size_t)T * sh.n;
            ck(cudaMalloc(&x, hx.size() * 4), "L2 x alloc"); ck(cudaMalloc(&xq, qrow * T), "L2 xq alloc");
            ck(cudaMalloc(&ref, outn * 4), "L2 ref alloc"); ck(cudaMalloc(&got, outn * 4), "L2 got alloc");
            ck(cudaMalloc(&got2, outn * 4), "L2 got2 alloc");
            const size_t scratch_bytes = 524288u * sizeof(float); // verify's exact 2 MiB arena
            ck(cudaMalloc(&scratch, scratch_bytes), "L2 scratch alloc");
            ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "L2 x upload");
            for (int t = 0; t < T; t += 8)
                strata::kernels::native_quantize_q8_1(x + (size_t)t * sh.k, (uint8_t*)xq + (size_t)t * qrow, sh.k, std::min(8, T - t), s);
            ck(cudaStreamSynchronize(s), "L2 quant sync");
            cudaGraph_t graphs[3]; cudaGraphExec_t exec[3];
            float* outputs[] = {ref, got, got2};
            for (int mode = 0; mode < 3; ++mode) {
#ifdef _WIN32
                _putenv_s("STRATA_DENSE_I8_TC_L2ACT", mode == 0 ? "0" : mode == 1 ? "1" : "2");
#else
                setenv("STRATA_DENSE_I8_TC_L2ACT", mode == 0 ? "0" : mode == 1 ? "1" : "2", 1);
#endif
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "L2 capture begin");
                const bool launched = strata::kernels::dense_i8_tc_mmvq(8, w, xq, outputs[mode], sh.k, sh.n, T, s, scratch, scratch_bytes);
                if (!launched) { std::fprintf(stderr, "L2 dispatch failed mode=%d\n", mode); std::exit(1); }
                ck(cudaStreamEndCapture(s, &graphs[mode]), "L2 capture end");
                size_t nodes = 0; ck(cudaGraphGetNodes(graphs[mode], nullptr, &nodes), "L2 nodes");
                const bool eligible = split && std::atoi(split) != 0 && sh.k >= 2048 && sh.n <= 2048;
                const size_t expected_nodes = (T + 63) / 64 * (eligible ? 2 : 1);
                if (mode == 1 && nodes != expected_nodes) { std::fprintf(stderr, "L2 expected %zu kernel nodes, got %zu\n", expected_nodes, nodes); std::exit(1); }
                ck(cudaGraphInstantiate(&exec[mode], graphs[mode], nullptr, nullptr, 0), "L2 graph instantiate");
                ck(cudaGraphLaunch(exec[mode], s), "L2 initial graph");
            }
            ck(cudaStreamSynchronize(s), "L2 initial sync");
            std::vector<float> a(outn), b(outn);
            ck(cudaMemcpy(a.data(), ref, outn * 4, cudaMemcpyDeviceToHost), "L2 ref read");
            ck(cudaMemcpy(b.data(), got, outn * 4, cudaMemcpyDeviceToHost), "L2 got read");
            double err = 0.0, norm = 0.0, maxerr = 0.0; size_t bits = 0;
            for (size_t i = 0; i < outn; ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { std::fprintf(stderr, "L2 nonfinite output\n"); std::exit(1); }
                const double d = (double)a[i] - b[i]; err += d*d; norm += (double)a[i]*a[i]; maxerr = std::max(maxerr, std::fabs(d));
                bits += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
            }
            const double rel = std::sqrt(err / std::max(norm, 1e-30));
            if (!(rel < 1e-5)) { std::fprintf(stderr, "L2 parity FAIL shape=%s T=%d rel-rms=%g\n", sh.name, T, rel); std::exit(1); }
            if (bits) {
                std::fprintf(stderr, "L2 bit mismatch shape=%s T=%d diffs=%zu\n", sh.name, T, bits); std::exit(1);
            }
            std::vector<float> c(outn);
            ck(cudaMemcpy(c.data(), got2, outn * 4, cudaMemcpyDeviceToHost), "L2 mode2 read");
            double err2 = 0.0;
            for (size_t i = 0; i < outn; ++i) { const double d = (double)a[i] - c[i]; err2 += d*d; }
            if (!(std::sqrt(err2 / std::max(norm, 1e-30)) < 1e-5)) { std::fprintf(stderr, "L2 mode2 parity FAIL\n"); std::exit(1); }
            if (split && std::atoi(split) && sh.k == 4096 && sh.n == 2048 && T == 64) {
#ifdef _WIN32
                _putenv_s("STRATA_DENSE_I8_TC_L2ACT", "1");
#else
                setenv("STRATA_DENSE_I8_TC_L2ACT", "1", 1);
#endif
                cudaGraph_t fallback; cudaGraphExec_t fallback_exec;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal), "L2 fallback begin");
                if (!strata::kernels::dense_i8_tc_mmvq(8, w, xq, got2, sh.k, sh.n, T, s, scratch, scratch_bytes - 1)) {
                    std::fprintf(stderr, "L2 insufficient scratch fallback declined\n"); std::exit(1);
                }
                ck(cudaStreamEndCapture(s, &fallback), "L2 fallback end");
                size_t nodes = 0; ck(cudaGraphGetNodes(fallback, nullptr, &nodes), "L2 fallback nodes");
                if (nodes != 4) { std::fprintf(stderr, "L2 expected 4 fallback nodes, got %zu\n", nodes); std::exit(1); }
                ck(cudaGraphInstantiate(&fallback_exec, fallback, nullptr, nullptr, 0), "L2 fallback instantiate");
                ck(cudaGraphLaunch(fallback_exec, s), "L2 fallback launch"); ck(cudaStreamSynchronize(s), "L2 fallback sync");
                ck(cudaMemcpy(c.data(), got2, outn * 4, cudaMemcpyDeviceToHost), "L2 fallback read");
                if (std::memcmp(a.data(), c.data(), outn * 4)) { std::fprintf(stderr, "L2 fallback bit mismatch\n"); std::exit(1); }
                cudaGraphExecDestroy(fallback_exec); cudaGraphDestroy(fallback);
            }
            float ms[3] = {}; cudaEvent_t aev, bev; ck(cudaEventCreate(&aev), "L2 event"); ck(cudaEventCreate(&bev), "L2 event");
            const int iters = sh.n > 100000 ? 3 : 10;
            for (int mode = 0; mode < 3; ++mode) {
                for (int i = 0; i < 2; ++i) ck(cudaGraphLaunch(exec[mode], s), "L2 warmup");
                ck(cudaEventRecord(aev, s), "L2 timer start");
                for (int i = 0; i < iters; ++i) ck(cudaGraphLaunch(exec[mode], s), "L2 timed graph");
                ck(cudaEventRecord(bev, s), "L2 timer end"); ck(cudaEventSynchronize(bev), "L2 timer sync");
                ck(cudaEventElapsedTime(&ms[mode], aev, bev), "L2 elapsed"); ms[mode] /= iters;
            }
            std::printf("L2ACT shape=%s K=%d N=%d T=%d ref=%.5fms mode1=%.5fms mode2=%.5fms rel-rms=%.9g max-abs=%.9g bit-diffs=%zu/%zu replays=%d\n",
                        sh.name, sh.k, sh.n, T, ms[0], ms[1], ms[2], rel, maxerr, bits, outn, iters);
            cudaEventDestroy(aev); cudaEventDestroy(bev);
            for (int mode = 0; mode < 3; ++mode) { cudaGraphExecDestroy(exec[mode]); cudaGraphDestroy(graphs[mode]); }
            cudaFree(x); cudaFree(xq); cudaFree(ref); cudaFree(got); cudaFree(got2); cudaFree(scratch);
        }
        cudaFree(w);
    }
    bench_hc_raw(s);
    bench_l2act_stack({8192, 4096}, s);
    bench_l2act_stack({8192, 512, 512}, s);
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0 || !strata::kernels::dense_i8_tc_supported()) {
        std::printf("dense_i8_tc_test: sm_80+ CUDA GPU required (skipped)\n");
        return 77;
    }
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");
    if (argc == 2 && std::strcmp(argv[1], "--bench-l2act") == 0) {
        bench_l2act(s);
        ck(cudaStreamDestroy(s), "destroy");
        return 0;
    }
    for (int ty : {8, 20}) test_banks(ty, s);
    for (int ty : {8, 20}) test_raw_split(ty, s);
    const char* async_env = std::getenv("STRATA_DENSE_I8_TC_CPASYNC");
    if (async_env && std::atoi(async_env) != 0) {
        for (int ty : {8, 20}) for (int K : {2048, 4096}) test_cpasync(ty, K, s);
        for (int ty : {8, 20}) test_cpasync_raw_wide(ty, s);
    }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11020
    if (const char* v = std::getenv("STRATA_DENSE_I8_TC_SPLITK"); v && std::atoi(v) != 0) {
        int dev = 0, pools = 0;
        ck(cudaGetDevice(&dev), "split device");
        ck(cudaDeviceGetAttribute(&pools, cudaDevAttrMemoryPoolsSupported, dev), "split pool support");
        if (!pools) std::printf("split-K unavailable: testing unsplit fallback instead\n");
    }
#endif
    for (int ty : {8, 20}) {
        test_stack(ty, {8192, 4096}, {9, 16, 32}, s);
        test_stack(ty, {8192, 512, 512}, {9, 16, 32}, s);
    }
    test_stack(8, {512, 512}, {16, 32}, s);
    test_stack(8, {17, 31, 17}, {1, 8, 9, 16, 17, 24, 25, 32}, s);

    const std::pair<int, const char*> types[] = {
        {8, "Q8_0"}, {10, "Q2_K"}, {11, "Q3_K"}, {12, "Q4_K"}, {13, "Q5_K"},
        {14, "Q6_K"}, {18, "IQ3_XXS"}, {20, "IQ4_NL"}, {21, "IQ3_S"}, {23, "IQ4_XS"}
    };
    for (auto [ty, nm] : types) {
        test_decode_type(ty, nm, 2560, 8192, bench, s);
    }
    for (auto [ty, nm] : types) if (ty == 8 || ty == 20) {
        test_decode_type(ty, nm, 2048, 33, false, s);
        test_decode_type(ty, nm, 4096, 512, false, s);
        test_decode_type(ty, nm, 2592, 33, false, s);
    }
    test_decode_type(8, "Q8_0 split", 4096, 2048, false, s);
    for (auto [ty, nm] : types) {
        test_prefill_type(ty, nm, 2560, 8192, bench ? 2048 : 131, bench, s);
    }
    ck(cudaStreamDestroy(s), "destroy");
    std::printf("dense_i8_tc_test: ok\n");
    return 0;
}
