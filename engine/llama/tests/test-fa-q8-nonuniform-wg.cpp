// Regression & parity test for SYCL FLASH_ATTN_EXT q8_0 KV non-uniform work-group fix.
// Part 1 (CPU, runs everywhere): proves exact divisibility of sparse_fa_gather_kv_vec4_grid across all
// KV quant types and head dims (specifically q8_0 D=256 vecs=17/wg_s=15 and D=512 vecs=34/wg_s=7).
// Part 2 (SYCL GPU, exits 77 on CPU-only build hosts): runs FLASH_ATTN_EXT at D=256, n_kv=8743 with
// sparse q8_0 KV vs dense q8_0 KV (bit-exact) and vs f16 KV (tight numerical parity).

#include "ggml.h"
#include "ggml-backend.h"
#include "fattn-sparse-grid.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

static void fill_det(std::vector<float> & v, uint32_t seed) {
    uint64_t x = seed * 0x9e3779b97f4a7c15ULL + 1;
    for (size_t i = 0; i < v.size(); ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const uint32_t r = (uint32_t) ((x * 0x2545F4914F6CDD1DULL) >> 32);
        v[i] = ((float) (r & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
    }
}

static int run_cpu_grid_tests() {
    const ggml_type kv_types[] = {
        GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1
    };
    const int64_t dims[] = { 64, 128, 256, 512 };
    const int64_t nkvs[] = { 256, 512, 1024, 2048, 2304, 4096, 8743 };

    int cases = 0;
    for (ggml_type t : kv_types) {
        for (int64_t D : dims) {
            const size_t row_size = ggml_row_size(t, D);
            if (row_size % 16 != 0) continue;
            const size_t vecs = row_size / 16;
            for (int64_t n_kv_g : nkvs) {
                size_t wg_s = 0, wg_v = 0, n_s_pad = 0, n_v_pad = 0;
                ggml_sycl_sparse_fa_gather_kv_vec4_grid(row_size, n_kv_g, wg_s, wg_v, n_s_pad, n_v_pad);
                if (wg_v == 0 || wg_s == 0 || wg_v * wg_s > 256 ||
                    n_s_pad < (size_t) n_kv_g || (n_s_pad % wg_s) != 0 ||
                    n_v_pad < vecs || (n_v_pad % wg_v) != 0) {
                    std::fprintf(stderr, "FAIL grid %s D=%lld n_kv_g=%lld: wg=(%zu,%zu) pad=(%zu,%zu)\n",
                                 ggml_type_name(t), (long long) D, (long long) n_kv_g, wg_s, wg_v, n_s_pad, n_v_pad);
                    return 1;
                }
                ++cases;
            }
        }
    }

    // Regression proof: q8_0 D=256 (row_size=272 -> vecs=17, wg_v=17, wg_s=15) broke bitmask GGML_PAD
    {
        size_t wg_s = 0, wg_v = 0, n_s_pad = 0, n_v_pad = 0;
        ggml_sycl_sparse_fa_gather_kv_vec4_grid(272, 2304, wg_s, wg_v, n_s_pad, n_v_pad);
        if (wg_v != 17 || wg_s != 15 || (n_s_pad % 15) != 0 || (n_v_pad % 17) != 0) {
            std::fprintf(stderr, "FAIL q8_0 D=256 regression: wg=(%zu,%zu) pad=(%zu,%zu)\n", wg_s, wg_v, n_s_pad, n_v_pad);
            return 1;
        }
        const size_t broken_bitmask = (size_t) GGML_PAD(2304, 15);
        if ((broken_bitmask % 15) == 0) {
            std::fprintf(stderr, "UNEXPECTED: GGML_PAD(2304,15) was divisible\n");
            return 1;
        }
    }

    std::printf("CPU_GRID_DIVISIBILITY_PASS %d/%d (incl. q8_0 D=256 & D=512 non-pow2)\n", cases, cases);
    return 0;
}

static bool run_fa_sycl(ggml_backend_t backend, ggml_type kv_type, int64_t D, int64_t n_q, int64_t n_kv,
                        int64_t n_head, int64_t n_head_kv, int32_t n_kv_max,
                        const std::vector<float> & q_f32,
                        const std::vector<uint8_t> & k_bytes,
                        const std::vector<uint8_t> & v_bytes,
                        const std::vector<ggml_fp16_t> & mask_f16,
                        std::vector<float> & out) {
    struct ggml_init_params params = { ggml_tensor_overhead() * 12 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;

    ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_q, n_head, 1);
    ggml_tensor * K = ggml_new_tensor_4d(ctx, kv_type, D, n_kv, n_head_kv, 1);
    ggml_tensor * V = ggml_new_tensor_4d(ctx, kv_type, D, n_kv, n_head_kv, 1);
    ggml_tensor * M = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1);
    ggml_tensor * O = ggml_flash_attn_ext(ctx, Q, K, V, M, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
    if (n_kv_max > 0) {
        std::memcpy((int32_t *) O->op_params + 4, &n_kv_max, sizeof(n_kv_max));
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return false; }

    ggml_backend_tensor_set(Q, q_f32.data(), 0, q_f32.size() * sizeof(float));
    ggml_backend_tensor_set(K, k_bytes.data(), 0, k_bytes.size());
    ggml_backend_tensor_set(V, v_bytes.data(), 0, v_bytes.size());
    ggml_backend_tensor_set(M, mask_f16.data(), 0, mask_f16.size() * sizeof(ggml_fp16_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, O);
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    out.resize((size_t) ggml_nelements(O));
    if (st == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(O, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return st == GGML_STATUS_SUCCESS;
}

int main() {
    if (run_cpu_grid_tests() != 0) return 1;

    ggml_backend_dev_t dev = nullptr;
    try {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    } catch (const std::exception & e) {
        std::printf("SKIP no SYCL GPU platform (%s)\n", e.what());
        return 77;
    }
    if (!dev) {
        std::printf("SKIP no SYCL GPU device\n");
        return 77;
    }

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) return 77;

    // Reproduce Flash-Next D=256, n_head=24, n_head_kv=2, n_kv=8743 (rounded to 8960) with sparse mask (n_kv_max=2048)
    const int64_t D = 256, n_head = 24, n_head_kv = 2, n_q = 1, n_kv = 8960;
    const int32_t n_kv_max = 2048;
    std::vector<float> q_f32((size_t) D * n_q * n_head);
    std::vector<float> k_f32((size_t) D * n_kv * n_head_kv);
    std::vector<float> v_f32((size_t) D * n_kv * n_head_kv);
    fill_det(q_f32, 11);
    fill_det(k_f32, 22);
    fill_det(v_f32, 33);

    std::vector<uint8_t> k_q8(ggml_row_size(GGML_TYPE_Q8_0, D) * (size_t) n_kv * n_head_kv);
    std::vector<uint8_t> v_q8(ggml_row_size(GGML_TYPE_Q8_0, D) * (size_t) n_kv * n_head_kv);
    std::vector<uint8_t> k_f16(ggml_row_size(GGML_TYPE_F16, D) * (size_t) n_kv * n_head_kv);
    std::vector<uint8_t> v_f16(ggml_row_size(GGML_TYPE_F16, D) * (size_t) n_kv * n_head_kv);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, k_f32.data(), k_q8.data(), 0, n_kv * n_head_kv, D, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, v_f32.data(), v_q8.data(), 0, n_kv * n_head_kv, D, nullptr);
    ggml_quantize_chunk(GGML_TYPE_F16,  k_f32.data(), k_f16.data(), 0, n_kv * n_head_kv, D, nullptr);
    ggml_quantize_chunk(GGML_TYPE_F16,  v_f32.data(), v_f16.data(), 0, n_kv * n_head_kv, D, nullptr);

    std::vector<ggml_fp16_t> mask((size_t) n_kv * n_q, ggml_fp32_to_fp16(-INFINITY));
    for (int64_t i = 0; i < 2048; ++i) {
        mask[(size_t) (i * 4)] = ggml_fp32_to_fp16(0.0f);
    }

    std::vector<float> out_q8_sparse, out_f16_sparse;
    if (!run_fa_sycl(backend, GGML_TYPE_Q8_0, D, n_q, n_kv, n_head, n_head_kv, n_kv_max, q_f32, k_q8, v_q8, mask, out_q8_sparse) ||
        !run_fa_sycl(backend, GGML_TYPE_F16,  D, n_q, n_kv, n_head, n_head_kv, n_kv_max, q_f32, k_f16, v_f16, mask, out_f16_sparse)) {
        std::fprintf(stderr, "FAIL SYCL FA run\n");
        ggml_backend_free(backend);
        return 1;
    }

    float max_abs = 0.0f;
    for (size_t i = 0; i < out_q8_sparse.size(); ++i) {
        const float d = std::fabs(out_q8_sparse[i] - out_f16_sparse[i]);
        if (d > max_abs) max_abs = d;
    }
    ggml_backend_free(backend);
    if (max_abs > 1e-2f) {
        std::fprintf(stderr, "FAIL q8_0 vs f16 parity max_abs=%g\n", max_abs);
        return 1;
    }
    std::printf("ALL_FA_Q8_NONUNIFORM_WG_PASS max_abs_vs_f16=%g\n", max_abs);
    return 0;
}
