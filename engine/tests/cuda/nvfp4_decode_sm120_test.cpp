// tests/cuda/nvfp4_decode_sm120_test.cpp - Parity & benchmark for Blackwell sm_120a hardware NVFP4 grouped decode.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/nvfp4_decode_sm120.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include <cuda_fp16.h>

namespace strata::kernels { extern int nvfp4_nt_test_override; }

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void run_case(int n_groups, int entries_per_group, bool bench) {
    using namespace strata::kernels;
    constexpr int kN = 2560;
    constexpr int kFF = 640;
    constexpr int kTypeNVFP4 = 40;
    const NativeExpertLayout L = native_expert_layout(kTypeNVFP4, kTypeNVFP4, kN, kFF);
    const int total_entries = n_groups * entries_per_group;
    const int n_tok = std::max(1, entries_per_group);

    std::mt19937 rng(42 + n_groups * 7 + entries_per_group);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(16, 80); // valid non-NaN UE4M3 scales
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<uint8_t> h_blobs((size_t) n_groups * L.bytes);
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* bp = h_blobs.data() + (size_t) g * L.bytes;
        const size_t nblk = L.tail_off / 36;
        for (size_t b = 0; b < nblk; ++b) {
            for (int i = 0; i < 4; ++i) bp[b * 36 + i] = (uint8_t) sc_dist(rng);
            for (int i = 4; i < 36; ++i) bp[b * 36 + i] = (uint8_t) byte_dist(rng);
        }
        float* tail = reinterpret_cast<float*>(bp + L.tail_off);
        tail[0] = 0.015f;
        tail[1] = 0.018f;
        tail[2] = (1 + g % 4) * 0.00005f;
        tail[3] = 0.0f;
    }

    std::vector<float> h_x((size_t) n_tok * kN);
    for (float& v : h_x) v = fdist(rng);

    std::vector<int32_t> h_grp_start(n_groups + 1);
    std::vector<int32_t> h_ent_dst(total_entries);
    std::vector<int32_t> h_ent_tok(total_entries);
    for (int g = 0; g < n_groups; ++g) {
        h_grp_start[g] = g * entries_per_group;
        for (int j = 0; j < entries_per_group; ++j) {
            const int idx = g * entries_per_group + j;
            h_ent_dst[idx] = idx;
            h_ent_tok[idx] = j % n_tok;
        }
    }
    h_grp_start[n_groups] = total_entries;

    uint8_t* d_blobs = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    float *d_x = nullptr, *d_out_ref = nullptr, *d_out_new = nullptr;
    void *d_xq = nullptr, *d_scratch = nullptr;

    ck(cudaMalloc(&d_blobs, h_blobs.size()), "malloc blobs");
    ck(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice), "h2d blobs");

    std::vector<unsigned long long> h_grp_ptr(n_groups);
    for (int g = 0; g < n_groups; ++g) h_grp_ptr[g] = (unsigned long long) (d_blobs + (size_t) g * L.bytes);

    ck(cudaMalloc(&d_grp_ptr, (size_t) n_groups * sizeof(unsigned long long)), "malloc ptr");
    ck(cudaMalloc(&d_grp_start, (size_t) (n_groups + 1) * sizeof(int32_t)), "malloc start");
    ck(cudaMalloc(&d_n_groups, sizeof(int32_t)), "malloc ng");
    ck(cudaMalloc(&d_ent_dst, (size_t) total_entries * sizeof(int32_t)), "malloc dst");
    ck(cudaMalloc(&d_ent_tok, (size_t) total_entries * sizeof(int32_t)), "malloc tok");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_xq, (size_t) n_tok * (kN / 32) * 36), "malloc xq");
    const size_t fa = ((size_t) total_entries * kFF * sizeof(float) + 255) & ~(size_t) 255;
    const size_t scr_bytes = 3 * fa + (size_t) total_entries * (kFF / 32) * 36 + 4096;
    ck(cudaMalloc(&d_scratch, scr_bytes), "malloc scratch");
    ck(cudaMalloc(&d_out_ref, (size_t) total_entries * kN * sizeof(float)), "malloc ref");
    ck(cudaMalloc(&d_out_new, (size_t) total_entries * kN * sizeof(float)), "malloc new");

    ck(cudaMemcpy(d_grp_ptr, h_grp_ptr.data(), (size_t) n_groups * sizeof(unsigned long long), cudaMemcpyHostToDevice), "h2d ptr");
    ck(cudaMemcpy(d_grp_start, h_grp_start.data(), (size_t) (n_groups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d start");
    ck(cudaMemcpy(d_n_groups, &n_groups, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ng");
    ck(cudaMemcpy(d_ent_dst, h_ent_dst.data(), (size_t) total_entries * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d dst");
    ck(cudaMemcpy(d_ent_tok, h_ent_tok.data(), (size_t) total_entries * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d tok");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d x");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");

    for (int t0 = 0; t0 < n_tok; t0 += 4) {
        const int nt = std::min(4, n_tok - t0);
        native_quantize_q8_1(d_x + (size_t) t0 * kN, (uint8_t*) d_xq + (size_t) t0 * (kN / 32) * 36, kN, nt, st);
    }

    // Compare against the mode 0 DP4A result using identical blobs and activations.
    void* hq_ptr = (uint8_t*) d_scratch + 3 * fa;
    ck(cudaMemsetAsync(d_out_new, 0xff, (size_t) total_entries * kN * sizeof(float), st), "poison tensor core output");
    nvfp4_decode_sm120_set_override(1);
    if (!nvfp4_decode_sm120_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                    n_groups, total_entries, d_xq, hq_ptr, d_out_new, st)) {
        std::fprintf(stderr, "nvfp4_decode_sm120_grouped returned false\n");
        std::exit(1);
    }
    nvfp4_decode_sm120_set_override(0);
    native_expert_set_mode(0, 0);
    ck(cudaMemsetAsync(d_out_ref, 0xff, (size_t) total_entries * kN * sizeof(float), st), "poison reference output");
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                          n_groups, total_entries, d_xq, d_scratch, d_out_ref, st);
    nvfp4_decode_sm120_set_override(1);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<float> h_ref((size_t) total_entries * kN), h_new((size_t) total_entries * kN);
    ck(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h ref");
    ck(cudaMemcpy(h_new.data(), d_out_new, h_new.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h new");

    auto check = [&](const char* path, double rel_tol) {
        double num = 0.0, den = 0.0, max_abs = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            const double d = (double) h_new[i] - (double) h_ref[i];
            num += d * d;
            den += (double) h_ref[i] * (double) h_ref[i];
            max_abs = std::max(max_abs, std::abs(d));
        }
        const double rel_rms = den > 0.0 ? std::sqrt(num / den) : 0.0;
        const bool ok = den > 0.0 && std::isfinite(rel_rms) && rel_rms < rel_tol;
        std::printf("  NVFP4 %s G=%2d E/G=%2d: rel_rms=%.6f max_abs=%.6f %s\n",
                    path, n_groups, entries_per_group, rel_rms, max_abs, ok ? "OK" : "FAIL");
        if (!ok) std::exit(1);
    };
    check("sm120 tensor core", 5e-3);

    // Both grouped layouts route the 640-column down projection to the 8-lane kernel.
    nvfp4_decode_sm120_set_override(0);
    for (int mode : {8, 7}) {
        native_expert_set_mode(mode, 0);
        const int poison = mode == 7 ? 0x7f : 0xff;
        ck(cudaMemsetAsync(d_out_new, poison, h_new.size() * sizeof(float), st), "poison grouped output");
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              n_groups, total_entries, d_xq, d_scratch, d_out_new, st);
        ck(cudaStreamSynchronize(st), "grouped sync");
        ck(cudaMemcpy(h_new.data(), d_out_new, h_new.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h grouped");
        check(mode == 7 ? "grouped mode 7" : "grouped mode 8", 1e-5);
    }
    native_expert_set_mode(-1, 0);

    if (bench) {
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "ev a");
        ck(cudaEventCreate(&b), "ev b");
        const int iters = 40;
        nvfp4_decode_sm120_set_override(0);
        for (int i = 0; i < 5; ++i)
            native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                  n_groups, total_entries, d_xq, d_scratch, d_out_ref, st);
        ck(cudaEventRecord(a, st), "rec a");
        for (int i = 0; i < iters; ++i)
            native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                  n_groups, total_entries, d_xq, d_scratch, d_out_ref, st);
        ck(cudaEventRecord(b, st), "rec b");
        ck(cudaEventSynchronize(b), "sync b");
        float ms_ref = 0.0f;
        ck(cudaEventElapsedTime(&ms_ref, a, b), "elap ref");
        ms_ref /= iters;

        nvfp4_decode_sm120_set_override(1);

        for (int i = 0; i < 5; ++i)
            nvfp4_decode_sm120_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                       n_groups, total_entries, d_xq, hq_ptr, d_out_new, st);
        ck(cudaEventRecord(a, st), "rec a2");
        for (int i = 0; i < iters; ++i)
            nvfp4_decode_sm120_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                       n_groups, total_entries, d_xq, hq_ptr, d_out_new, st);
        ck(cudaEventRecord(b, st), "rec b2");
        ck(cudaEventSynchronize(b), "sync b2");
        float ms_new = 0.0f;
        ck(cudaEventElapsedTime(&ms_new, a, b), "elap new");
        ms_new /= iters;
        std::printf("  BENCH NVFP4 G=%2d E/G=%2d: ref=%.3f ms  sm120_hw=%.3f ms  speedup=%.2fx\n",
                    n_groups, entries_per_group, ms_ref, ms_new, ms_ref / ms_new);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }

    cudaStreamDestroy(st);
    cudaFree(d_blobs); cudaFree(d_grp_ptr); cudaFree(d_grp_start); cudaFree(d_n_groups);
    cudaFree(d_ent_dst); cudaFree(d_ent_tok); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_scratch); cudaFree(d_out_ref); cudaFree(d_out_new);
}

void fill_valid_quant_bytes(int ty, uint8_t* dst, size_t n_rows, size_t cols, std::mt19937& rng) {
    auto put_h = [](uint8_t* p, float v) {
        const uint16_t h = __half_as_ushort(__float2half_rn(v));
        p[0] = (uint8_t) (h & 0xFFu); p[1] = (uint8_t) (h >> 8);
    };
    const size_t row_b = strata::kernels::iq_row_bytes(ty, (int64_t) cols);
    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t* row = dst + r * row_b;
        if (ty == 40) {
            const size_t nb = cols / 64;
            for (size_t b = 0; b < nb; ++b) {
                for (int i = 0; i < 4; ++i) row[b * 36 + i] = (uint8_t) (24 + (rng() % 48));
                for (int i = 4; i < 36; ++i) row[b * 36 + i] = (uint8_t) (rng() & 0xFFu);
            }
        } else if (ty == 8) {
            const size_t nb = cols / 32;
            for (size_t b = 0; b < nb; ++b) {
                put_h(row + b * 34, 0.005f + 0.005f * ((float) (rng() & 255) / 255.0f));
                for (int i = 2; i < 34; ++i) row[b * 34 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
            }
        } else if (ty == 20) {
            const size_t nb = cols / 32;
            for (size_t b = 0; b < nb; ++b) {
                put_h(row + b * 18, 0.004f + 0.004f * ((float) (rng() & 255) / 255.0f));
                for (int i = 2; i < 18; ++i) row[b * 18 + i] = (uint8_t) (rng() & 0xFFu);
            }
        } else if (ty == 42) {
            const size_t nb = cols / 64;
            for (size_t b = 0; b < nb; ++b) {
                put_h(row + b * 18, 0.01f + 0.01f * ((float) (rng() & 255) / 255.0f));
                for (int i = 2; i < 18; ++i) row[b * 18 + i] = (uint8_t) (rng() & 0xFFu);
            }
        } else if (ty == 10) {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * 84;
                for (int i = 0; i < 80; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
                put_h(bp + 80, 0.005f + 0.005f * ((float) (rng() & 255) / 255.0f));
                put_h(bp + 82, 0.004f + 0.004f * ((float) (rng() & 255) / 255.0f));
            }
        } else if (ty == 11) {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * 110;
                for (int i = 0; i < 108; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
                put_h(bp + 108, 0.004f + 0.004f * ((float) (rng() & 255) / 255.0f));
            }
        } else if (ty == 12 || ty == 13) {
            const size_t bs = ty == 12 ? 144u : 176u;
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * bs;
                put_h(bp + 0, 0.004f + 0.004f * ((float) (rng() & 255) / 255.0f));
                put_h(bp + 2, 0.003f + 0.003f * ((float) (rng() & 255) / 255.0f));
                for (size_t i = 4; i < bs; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
            }
        } else if (ty == 14) {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * 210;
                for (int i = 0; i < 192; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
                for (int i = 192; i < 208; ++i) bp[i] = (uint8_t) (int8_t) ((int) (rng() % 63) - 31);
                put_h(bp + 208, 0.003f + 0.004f * ((float) (rng() & 255) / 255.0f));
            }
        } else if (ty == 18 || ty == 21 || ty == 23) {
            const size_t bs = ty == 18 ? 98u : ty == 21 ? 110u : 136u;
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * bs;
                put_h(bp + 0, 0.003f + 0.003f * ((float) (rng() & 255) / 255.0f));
                for (size_t i = 2; i < bs; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
            }
        } else if (ty == 29) {
            const size_t nb = cols / 256;
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* bp = row + b * 56;
                for (int i = 0; i < 48; ++i) bp[i] = (uint8_t) (rng() & 0xFFu);
                const uint16_t dh = __half_as_ushort(__float2half_rn(0.01f));
                for (int k = 0; k < 4; ++k) {
                    const uint16_t sc = (uint16_t) ((rng() & 0x0FFFu) | (((dh >> (4 * k)) & 0xFu) << 12));
                    bp[48 + 2 * k] = (uint8_t) (sc & 0xFFu);
                    bp[48 + 2 * k + 1] = (uint8_t) (sc >> 8);
                }
            }
        }
    }
}

void run_grouped_pair_case(const char* label, int gu_type, int d_type, int n_embd, int n_ff,
                           int n_groups, int epg, size_t blob_shift, int had_block,
                           float sg, float su, float sd, bool bench) {
    using namespace strata::kernels;
    if (!native_expert_supported(gu_type, d_type, n_embd, n_ff)) {
        std::printf("  %-24s SKIP (not compiled in)\n", label);
        return;
    }
    NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
    L.had_block = had_block;
    const int total_entries = n_groups * epg;
    const int n_tok = std::max(1, epg);
    const size_t stride = ((L.bytes + blob_shift + 63) / 64) * 64;

    std::mt19937 rng(7000u + (unsigned) gu_type * 31u + (unsigned) d_type * 13u + (unsigned) had_block);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    std::vector<uint8_t> h_blobs((size_t) n_groups * stride, 0);
    for (int g = 0; g < n_groups; ++g) {
        uint8_t* bp = h_blobs.data() + (size_t) g * stride + blob_shift;
        fill_valid_quant_bytes(gu_type, bp, (size_t) n_ff, (size_t) n_embd, rng);
        fill_valid_quant_bytes(gu_type, bp + L.up_off, (size_t) n_ff, (size_t) n_embd, rng);
        fill_valid_quant_bytes(d_type, bp + L.down_off, (size_t) n_embd, (size_t) n_ff, rng);
        if (L.tail_off) {
            const float tail[4] = {sg, su, sd, 0.0f};
            std::memcpy(bp + L.tail_off, tail, 16);
        }
    }

    std::vector<float> h_x((size_t) n_tok * n_embd);
    for (float& v : h_x) v = fdist(rng);

    std::vector<int32_t> h_grp_start(n_groups + 1), h_ent_dst(total_entries), h_ent_tok(total_entries);
    for (int g = 0; g < n_groups; ++g) {
        h_grp_start[g] = g * epg;
        for (int j = 0; j < epg; ++j) {
            const int idx = g * epg + j;
            h_ent_dst[idx] = idx;
            h_ent_tok[idx] = j % n_tok;
        }
    }
    h_grp_start[n_groups] = total_entries;

    uint8_t* d_blobs = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
    float *d_x = nullptr, *d_out0 = nullptr, *d_out8 = nullptr;
    void *d_xq = nullptr, *d_scratch = nullptr;
    ck(cudaMalloc(&d_blobs, h_blobs.size()), "malloc blobs");
    ck(cudaMemcpy(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice), "h2d blobs");
    std::vector<unsigned long long> h_grp_ptr(n_groups);
    for (int g = 0; g < n_groups; ++g) h_grp_ptr[g] = (unsigned long long) (d_blobs + (size_t) g * stride + blob_shift);

    ck(cudaMalloc(&d_grp_ptr, (size_t) n_groups * sizeof(unsigned long long)), "malloc ptr");
    ck(cudaMalloc(&d_grp_start, (size_t) (n_groups + 1) * sizeof(int32_t)), "malloc start");
    ck(cudaMalloc(&d_n_groups, sizeof(int32_t)), "malloc ng");
    ck(cudaMalloc(&d_ent_dst, (size_t) total_entries * sizeof(int32_t)), "malloc dst");
    ck(cudaMalloc(&d_ent_tok, (size_t) total_entries * sizeof(int32_t)), "malloc tok");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_xq, (size_t) n_tok * (n_embd / 32) * 36), "malloc xq");
    ck(cudaMalloc(&d_scratch, native_expert_scratch_bytes(total_entries, n_ff) + 4096), "malloc scratch");
    ck(cudaMalloc(&d_out0, (size_t) total_entries * n_embd * sizeof(float)), "malloc out0");
    ck(cudaMalloc(&d_out8, (size_t) total_entries * n_embd * sizeof(float)), "malloc out8");

    ck(cudaMemcpy(d_grp_ptr, h_grp_ptr.data(), (size_t) n_groups * 8, cudaMemcpyHostToDevice), "h2d ptr");
    ck(cudaMemcpy(d_grp_start, h_grp_start.data(), (size_t) (n_groups + 1) * 4, cudaMemcpyHostToDevice), "h2d start");
    ck(cudaMemcpy(d_n_groups, &n_groups, 4, cudaMemcpyHostToDevice), "h2d ng");
    ck(cudaMemcpy(d_ent_dst, h_ent_dst.data(), (size_t) total_entries * 4, cudaMemcpyHostToDevice), "h2d dst");
    ck(cudaMemcpy(d_ent_tok, h_ent_tok.data(), (size_t) total_entries * 4, cudaMemcpyHostToDevice), "h2d tok");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice), "h2d x");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    quantize_q8_1_rows(d_x, n_tok, n_embd, d_xq, st);

    nvfp4_decode_sm120_set_override(0);
    native_expert_set_mode(0, 0);
    ck(cudaMemsetAsync(d_out0, 0xff, (size_t) total_entries * n_embd * 4, st), "poison 0");
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, n_groups, total_entries, d_xq, d_scratch, d_out0, st);

    native_expert_set_mode(8, 0);
    ck(cudaMemsetAsync(d_out8, 0x7f, (size_t) total_entries * n_embd * 4, st), "poison 8");
    native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, n_groups, total_entries, d_xq, d_scratch, d_out8, st);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<float> h0((size_t) total_entries * n_embd), h8((size_t) total_entries * n_embd);
    ck(cudaMemcpy(h0.data(), d_out0, h0.size() * 4, cudaMemcpyDeviceToHost), "d2h 0");
    ck(cudaMemcpy(h8.data(), d_out8, h8.size() * 4, cudaMemcpyDeviceToHost), "d2h 8");

    double num = 0.0, den = 0.0;
    size_t nonfinite = 0, bit_diff = 0;
    for (size_t i = 0; i < h0.size(); ++i) {
        if (!std::isfinite(h0[i]) || !std::isfinite(h8[i])) ++nonfinite;
        if (std::memcmp(&h0[i], &h8[i], 4) != 0) ++bit_diff;
        const double d = (double) h8[i] - (double) h0[i];
        num += d * d;
        den += (double) h0[i] * (double) h0[i];
    }
    const double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
    const char* gu16 = std::getenv("STRATA_NVFP4_GU_SUB16");
    const char* down8 = std::getenv("STRATA_NVFP4_DOWN_SUB8");
    const bool exact_qwen = gu_type == 40 && d_type == 40 && n_embd == 2048 && n_ff == 512 &&
                            gu16 && gu16[0] == '1' && down8 && down8[0] == '1';
    const bool ok = nonfinite == 0 && den > 0.0 && std::isfinite(rel) && rel < 1e-5 && (!exact_qwen || bit_diff == 0);
    if (!bench) {
        std::printf("  %-24s G=%2d E/G=%d shift=%zu had=%d: rel=%.2e bitdiff=%zu nonfin=%zu %s\n",
                    label, n_groups, epg, blob_shift, had_block, rel, bit_diff, nonfinite, ok ? "OK" : "FAIL");
    } else {
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "a"); ck(cudaEventCreate(&b), "b");
        auto time_mp = [&](int mode, int phase) -> float {
            native_expert_set_mode(mode, phase);
            for (int i = 0; i < 5; ++i)
                native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, n_groups, total_entries, d_xq, d_scratch, d_out8, st);
            ck(cudaEventRecord(a, st), "ra");
            constexpr int IT = 40;
            for (int i = 0; i < IT; ++i)
                native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, n_groups, total_entries, d_xq, d_scratch, d_out8, st);
            ck(cudaEventRecord(b, st), "rb");
            ck(cudaEventSynchronize(b), "sb");
            float ms = 0.0f; ck(cudaEventElapsedTime(&ms, a, b), "el");
            return ms / IT * 1000.0f;
        };
        const float full0 = time_mp(0, 0), full8 = time_mp(8, 0);
        const float down0 = time_mp(0, 2), down8 = time_mp(8, 2);
        std::printf("  %-24s rel=%.1e | full m0=%6.1fus m8=%6.1fus (%.2fx) | down m0=%5.1fus m8=%5.1fus (%.2fx) %s\n",
                    label, rel, full0, full8, full0 / full8, down0, down8, down0 / down8, ok ? "OK" : "FAIL");
        cudaEventDestroy(a); cudaEventDestroy(b);
    }
    native_expert_set_mode(-1, 0);
    cudaStreamDestroy(st);
    cudaFree(d_blobs); cudaFree(d_grp_ptr); cudaFree(d_grp_start); cudaFree(d_n_groups);
    cudaFree(d_ent_dst); cudaFree(d_ent_tok); cudaFree(d_x); cudaFree(d_xq);
    cudaFree(d_scratch); cudaFree(d_out0); cudaFree(d_out8);
    if (!ok) std::exit(1);
}

void run_nt_case(int T, bool bench, bool edges = false) {
    using namespace strata::kernels;
    constexpr int N=2048, FF=512;
    const int groups = (T == 64 ? 113 : 156), entries = T * 8, cap = entries + 5, cap_groups = groups + 3;
    const NativeExpertLayout L = native_expert_layout(40, 40, N, FF);
    std::vector<int> counts(groups,1);
    if (edges) {
        for (int g=0; g<32; ++g) counts[g] = g + 1;
        int remain = entries - std::accumulate(counts.begin(), counts.end(), 0);
        for (int g=32; remain>0; g=32+(g-31)%(groups-32)) { ++counts[g]; --remain; }
        std::printf("  T=%d NT edge coverage: group sizes 1..32\n", T);
    } else {
        // Synthetic aggregate-matched histogram; the actual per-expert counts were not supplied.
        if (T == 64) {
            for (int g=0; g<groups; ++g) counts[g] = g<13 ? 16 : g<24 ? 8 : g<62 ? 3 : 2;
        } else {
            for (int g=0; g<groups; ++g) counts[g] = g<27 ? 17 : g<56 ? 8 : g<89 ? 4 : 3;
        }
        const int high = std::accumulate(counts.begin(), counts.end(), 0, [](int n, int c) { return n + (c >= 16 ? c : 0); });
        const int mid = std::accumulate(counts.begin(), counts.end(), 0, [](int n, int c) { return n + (c >= 8 ? c : 0); });
        if (std::accumulate(counts.begin(), counts.end(), 0) != entries) { std::fprintf(stderr,"FAIL histogram size\n"); std::exit(1); }
        std::printf("  synthetic T=%d experts=%d entries=%d cnt>=8=%d (%.1f%%), cnt>=16=%d (%.1f%%)\n", T, groups, entries, mid, 100.0 * mid / entries, high, 100.0 * high / entries);
    }
    std::vector<int32_t> starts(groups+1), dst(entries), tok(entries), perm(entries);
    std::iota(perm.begin(),perm.end(),0);
    std::mt19937 rng(671 + T); std::shuffle(perm.begin(),perm.end(),rng);
    for (int g=0;g<groups;++g) starts[g+1]=starts[g]+counts[g];
    for (int e=0;e<entries;++e) { dst[e]=perm[e]; tok[e]=perm[e]%T; }
    std::uniform_int_distribution<int> bytes(0,255), scales(16,80);
    std::vector<uint8_t> blobs((size_t)groups*L.bytes);
    for (int g=0;g<groups;++g) {
        uint8_t* b=blobs.data()+(size_t)g*L.bytes;
        for (size_t i=0;i<L.tail_off/36;++i) {
            for (int j=0;j<4;++j) b[i*36+j]=(uint8_t)scales(rng);
            for (int j=4;j<36;++j) b[i*36+j]=(uint8_t)bytes(rng);
        }
        const float tail[4]={0.015f,0.018f,(1+g%4)*0.00005f,0.f};
        std::memcpy(b+L.tail_off,tail,sizeof(tail));
    }
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    std::vector<float> x((size_t)T*N); for (float& v:x) v=dist(rng);
    uint8_t* d_blobs=nullptr; unsigned long long* d_ptr=nullptr;
    int32_t *d_start=nullptr,*d_ng=nullptr,*d_dst=nullptr,*d_tok=nullptr;
    float *d_x=nullptr,*d_out=nullptr; void *d_xq=nullptr,*d_scratch=nullptr;
    ck(cudaMalloc(&d_blobs,blobs.size()),"NT blobs"); ck(cudaMemcpy(d_blobs,blobs.data(),blobs.size(),cudaMemcpyHostToDevice),"NT blobs H2D");
    std::vector<unsigned long long> ptrs(cap_groups,0);
    for (int g=0;g<groups;++g) ptrs[g]=(unsigned long long)(d_blobs+(size_t)g*L.bytes);
    ck(cudaMalloc(&d_ptr,ptrs.size()*8),"NT ptr"); ck(cudaMemcpy(d_ptr,ptrs.data(),ptrs.size()*8,cudaMemcpyHostToDevice),"NT ptr H2D");
    ck(cudaMalloc(&d_start,starts.size()*4),"NT starts"); ck(cudaMemcpy(d_start,starts.data(),starts.size()*4,cudaMemcpyHostToDevice),"NT starts H2D");
    ck(cudaMalloc(&d_ng,4),"NT ng"); ck(cudaMemcpy(d_ng,&groups,4,cudaMemcpyHostToDevice),"NT ng H2D");
    ck(cudaMalloc(&d_dst,dst.size()*4),"NT dst"); ck(cudaMemcpy(d_dst,dst.data(),dst.size()*4,cudaMemcpyHostToDevice),"NT dst H2D");
    ck(cudaMalloc(&d_tok,tok.size()*4),"NT tok"); ck(cudaMemcpy(d_tok,tok.data(),tok.size()*4,cudaMemcpyHostToDevice),"NT tok H2D");
    ck(cudaMalloc(&d_x,x.size()*4),"NT x"); ck(cudaMemcpy(d_x,x.data(),x.size()*4,cudaMemcpyHostToDevice),"NT x H2D");
    ck(cudaMalloc(&d_xq,(size_t)T*(N/32)*36),"NT xq");
    const size_t fa=((size_t)cap*FF*sizeof(float)+255)&~size_t(255);
    const size_t scratch_bytes=3*fa+(size_t)cap*(FF/32)*36;
    ck(cudaMalloc(&d_scratch,scratch_bytes+256),"NT scratch + guard");
    ck(cudaMemset(d_scratch,0xa5,scratch_bytes+256),"NT scratch guard init");
    ck(cudaMalloc(&d_out,(size_t)cap*N*4),"NT out");
    cudaStream_t stream; ck(cudaStreamCreate(&stream),"NT stream");
    for (int t=0;t<T;t+=4) native_quantize_q8_1(d_x+(size_t)t*N,(uint8_t*)d_xq+(size_t)t*(N/32)*36,N,4,stream);
    ck(cudaStreamSynchronize(stream),"NT quant sync");
    native_grouped_set_v1(false);
    native_expert_set_mode(8,0);
    std::vector<float> scalar((size_t)cap*N), got(scalar.size());
    auto capture = [&](int nt, std::vector<float>& result, const char* label) {
        nvfp4_nt_test_override=nt;
        nvfp4_decode_sm120_set_override(0);
        ck(cudaMemsetAsync(d_out,0xff,result.size()*4,stream),"NT poison");
        ck(cudaStreamSynchronize(stream),"NT poison sync");
        cudaGraph_t graph; cudaGraphExec_t exec;
        ck(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"NT begin");
        native_expert_grouped(L,d_ptr,d_start,d_ng,d_dst,d_tok,cap_groups,cap,d_xq,d_scratch,d_out,stream);
        ck(cudaStreamEndCapture(stream,&graph),"NT end");
        ck(cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0),"NT instantiate");
        // Change host controls after capture: graph node arguments must retain the tile size.
        nvfp4_nt_test_override = 4;
        nvfp4_decode_sm120_set_override(0);
        ck(cudaGraphLaunch(exec,stream),"NT replay"); ck(cudaStreamSynchronize(stream),"NT sync");
        ck(cudaMemcpy(result.data(),d_out,result.size()*4,cudaMemcpyDeviceToHost),"NT D2H");
        for (int rep=0;rep<2;++rep) {
            ck(cudaMemsetAsync(d_out,0xff,result.size()*4,stream),"NT repoison");
            ck(cudaGraphLaunch(exec,stream),"NT replay again"); ck(cudaStreamSynchronize(stream),"NT replay sync");
            std::vector<float> repeat(result.size());
            ck(cudaMemcpy(repeat.data(),d_out,repeat.size()*4,cudaMemcpyDeviceToHost),"NT replay D2H");
            if (std::memcmp(result.data(),repeat.data(),result.size()*4)) { std::fprintf(stderr,"FAIL %s graph bits\n",label); std::exit(1); }
        }
        if (bench) {
            cudaEvent_t a,b; ck(cudaEventCreate(&a),"bench start"); ck(cudaEventCreate(&b),"bench end");
            for (int j=0;j<5;++j) ck(cudaGraphLaunch(exec,stream),"bench warm"); ck(cudaEventRecord(a,stream),"bench record");
            for (int j=0;j<20;++j) ck(cudaGraphLaunch(exec,stream),"bench launch"); ck(cudaEventRecord(b,stream),"bench record end");
            ck(cudaEventSynchronize(b),"bench wait"); float ms=0; ck(cudaEventElapsedTime(&ms,a,b),"bench elapsed");
            std::printf("  T=%d %s %.4f ms/step\n",T,label,ms/20); cudaEventDestroy(a); cudaEventDestroy(b);
        }
        ck(cudaGraphExecDestroy(exec),"NT destroy exec"); ck(cudaGraphDestroy(graph),"NT destroy graph");
    };
    capture(4,scalar,"scalar-NT4");
    capture(8,got,"scalar-NT8");
    {
        auto check_bits = [&](const char* label) {
            size_t diff = 0;
            for (int e=0; e<entries; ++e) for (int r=0; r<N; ++r) {
                const size_t i = (size_t)dst[e]*N+r;
                if (!std::isfinite(scalar[i]) || !std::isfinite(got[i])) { std::fprintf(stderr,"FAIL nonfinite %s\n",label); std::exit(1); }
                diff += std::memcmp(&scalar[i], &got[i], sizeof(float)) != 0;
            }
            std::printf("  T=%d %s vs NT4 bitdiff=%zu\n",T,label,diff);
            if (diff) { std::fprintf(stderr,"FAIL %s parity\n",label); std::exit(1); }
        };
        check_bits("NT8");
        const std::vector<float> nt8 = got;
#ifdef _WIN32
        _putenv_s("STRATA_NVFP4_SCALE_LUT", "1");
#else
        setenv("STRATA_NVFP4_SCALE_LUT", "1", 1);
#endif
        capture(8,got,"scale-LUT-NT8");
#ifdef _WIN32
        _putenv_s("STRATA_NVFP4_SCALE_LUT", "0");
#else
        setenv("STRATA_NVFP4_SCALE_LUT", "0", 1);
#endif
        size_t lut_diff = 0;
        for (int e=0; e<entries; ++e) for (int r=0; r<N; ++r) {
            const size_t i = (size_t)dst[e]*N+r;
            if (!std::isfinite(nt8[i]) || !std::isfinite(got[i])) { std::fprintf(stderr,"FAIL nonfinite scale LUT\n"); std::exit(1); }
            lut_diff += std::memcmp(&nt8[i], &got[i], sizeof(float)) != 0;
        }
        std::printf("  T=%d scale-LUT vs NT8 bitdiff=%zu\n",T,lut_diff);
        if (lut_diff) { std::fprintf(stderr,"FAIL scale LUT parity\n"); std::exit(1); }
        capture(16,got,"scalar-GU16-DOWN8");
        check_bits("GU16-DOWN8");
    }
    std::vector<uint8_t> scratch_guard(256);
    ck(cudaMemcpy(scratch_guard.data(),(uint8_t*)d_scratch+scratch_bytes,scratch_guard.size(),cudaMemcpyDeviceToHost),"NT scratch guard D2H");
    if (!std::all_of(scratch_guard.begin(),scratch_guard.end(),[](uint8_t v){ return v == 0xa5; })) {
        std::fprintf(stderr,"FAIL NT scratch guard overwritten\n"); std::exit(1);
    }
    nvfp4_nt_test_override=-1;
    nvfp4_decode_sm120_set_override(-1); native_expert_set_mode(-1,0);
    cudaStreamDestroy(stream); cudaFree(d_blobs); cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng);
    cudaFree(d_dst); cudaFree(d_tok); cudaFree(d_x); cudaFree(d_xq); cudaFree(d_scratch); cudaFree(d_out);
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false, nt_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        else if (std::strcmp(argv[i], "--nt-bench") == 0) nt_bench = true;
    if (nt_bench) {
#ifdef _WIN32
        _putenv_s("STRATA_NVFP4_GU_SUB16", "1");
        _putenv_s("STRATA_NVFP4_DOWN_SUB8", "1");
        _putenv_s("STRATA_NVFP4_SCALE_LUT", "0");
#else
        setenv("STRATA_NVFP4_GU_SUB16", "1", 1);
        setenv("STRATA_NVFP4_DOWN_SUB8", "1", 1);
        setenv("STRATA_NVFP4_SCALE_LUT", "0", 1);
#endif
        int device = 0; cudaDeviceProp prop{};
        ck(cudaGetDevice(&device), "device"); ck(cudaGetDeviceProperties(&prop, device), "properties");
        if (prop.major < 8) return 77;
        run_nt_case(64, true); run_nt_case(128, true); run_nt_case(128, false, true);
        return 0;
    }
    strata::kernels::nvfp4_decode_sm120_set_override(1);
    if (!strata::kernels::nvfp4_decode_sm120_available()) {
        std::printf("nvfp4_decode_sm120_test: skipping (requires Blackwell sm_120a/sm_121a)\n");
        return 77;
    }
    run_case(10, 1, bench);
    run_case(24, 2, bench);
    run_case(24, 3, bench);
    run_case(32, 4, bench);
    run_case(32, 8, bench);

    // NVFP4 Mission 1 edge cases: s=0.003f, mixed gu/d with unaligned tail (2B shift), Hadamard-folded NVFP4
    run_grouped_pair_case("NVFP4 s=0.003", 40, 40, 2560, 640, 16, 2, 0, 0, 0.003f, 0.003f, 0.003f, false);
    run_grouped_pair_case("NVFP4 had=64", 40, 40, 2560, 640, 16, 2, 0, 64, 0.003f, 0.003f, 0.003f, false);
    run_grouped_pair_case("MIX Q8_0/NVFP4 sh=2", 8, 40, 2560, 640, 16, 2, 2, 0, 99.0f, 99.0f, 0.003f, false);
    run_grouped_pair_case("MIX NVFP4/Q8_0 sh=2", 40, 8, 2560, 640, 16, 2, 2, 0, 0.003f, 0.003f, 99.0f, false);
    run_grouped_pair_case("MIX NVFP4/IQ4_NL sh=2", 40, 20, 2560, 640, 16, 2, 2, 0, 0.003f, 0.003f, 99.0f, false);

    // Unsloth Mission 2 parity & A/B timing (mode 0 vs mode 8, full & down-only)
    run_grouped_pair_case("Q8_0/Q8_0 ff640", 8, 8, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q4_K/Q4_K ff512", 12, 12, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q5_K/Q5_K ff512", 13, 13, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q6_K/Q6_K ff512", 14, 14, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("IQ4_XS/IQ4_XS ff512", 23, 23, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("IQ3_XXS/IQ3_XXS ff512", 18, 18, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("IQ3_S/IQ3_S ff512", 21, 21, 2560, 512, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("IQ4_NL/IQ4_NL ff640", 20, 20, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q3_K/Q8_0 ff640", 11, 8, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q2_K/Q8_0 ff640", 10, 8, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("IQ1_M/IQ4_NL ff640", 29, 20, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("Q2_0/Q2_0 ff640", 42, 42, 2560, 640, 24, 2, 0, 0, 1.f, 1.f, 1.f, bench);
    run_grouped_pair_case("NVFP4/NVFP4 ff640", 40, 40, 2560, 640, 24, 2, 0, 0, 0.003f, 0.003f, 0.003f, bench);
    // The 512-wide NVFP4 paths and their opt-outs must preserve every output bit.
    for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16})
        run_grouped_pair_case("NVFP4 2048/512", 40, 40, 2048, 512, 2, n, 0, 0, 0.003f, 0.003f, 0.003f, bench);

    std::printf("nvfp4_decode_sm120_test: ok\n");
    return 0;
}
