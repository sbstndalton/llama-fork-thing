#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl/hc_match.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

static ggml_context * make_ctx() {
    ggml_init_params p = { 16 * 1024 * 1024, nullptr, true };
    return ggml_init(p);
}

static bool always_split(ggml_backend_buffer_t) { return true; }

// Test 1: hc_write matches BOTH (mix, upd) and (upd, mix) adjacent orderings, and rejects separated non-adjacent order.
static void test_hc_write_ordering_and_adjacency() {
    ggml_context * ctx = make_ctx();
    const int64_t S = 3, N = 3072 * 3;

    // 1a. Adjacent (upd, mix) ordering — emitted when LLAMA_HC_WRITE_ADJACENT=1
    {
        ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, N);
        ggml_tensor * mix     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, S);
        ggml_tensor * weights = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
        ggml_tensor * update  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3072, 3);
        ggml_tensor * w       = ggml_reshape_2d(ctx, weights, 1, S);
        ggml_tensor * u       = ggml_reshape_2d(ctx, update, 1, N);
        ggml_tensor * mm_upd  = ggml_mul_mat(ctx, w, u);
        ggml_tensor * mm_mix  = ggml_mul_mat(ctx, mix, streams);
        ggml_tensor * out     = ggml_add(ctx, mm_upd, mm_mix);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        for (int i = 0; i < gf->n_nodes; ++i) { gf->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE; }

        int matched = 0;
        for (int i = 0; i < gf->n_nodes; ++i) {
            ggml_sycl_hc_write_match m = {};
            if (ggml_sycl_match_hc_write_impl(gf, i, m)) {
                ++matched;
                CHECK(m.mix == mix);
                CHECK(m.streams == streams);
                CHECK(m.w == w);
                CHECK(m.u == u);
                CHECK(m.dst == out);
                CHECK(m.skip >= 2);
                i += m.skip;
            }
        }
        CHECK(matched == 1);
    }

    // 1b. Non-adjacent ordering (intervening compute chain between mm_mix and mm_upd, like LLAMA_HC_WRITE_ADJACENT=0) -> MUST NOT match
    {
        ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, N);
        ggml_tensor * mix     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, S);
        ggml_tensor * weights = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
        ggml_tensor * inp     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3072, 3);
        ggml_tensor * mm_mix  = ggml_mul_mat(ctx, mix, streams);
        // Simulate attention/FFN compute nodes between mm_mix and mm_upd
        ggml_tensor * cur     = inp;
        for (int k = 0; k < 10; ++k) { cur = ggml_silu(ctx, cur); }
        ggml_tensor * w       = ggml_reshape_2d(ctx, weights, 1, S);
        ggml_tensor * u       = ggml_reshape_2d(ctx, cur, 1, N);
        ggml_tensor * mm_upd  = ggml_mul_mat(ctx, w, u);
        ggml_tensor * out     = ggml_add(ctx, mm_mix, mm_upd);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        for (int i = 0; i < gf->n_nodes; ++i) { gf->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE; }

        int matched = 0;
        for (int i = 0; i < gf->n_nodes; ++i) {
            ggml_sycl_hc_write_match m = {};
            if (ggml_sycl_match_hc_write_impl(gf, i, m)) { ++matched; }
        }
        CHECK(matched == 0);
    }

    ggml_free(ctx);
}

// Test 2: hc_read + reshape + rms_norm + mul positive cases (F32/F16 w, both MUL operand orders, direct without reshape)
static void test_hc_read_rms_norm_positive() {
    ggml_context * ctx = make_ctx();
    const int64_t S = 3, ncols = 3072;

    for (int order = 0; order < 2; ++order) {
        // ggml_mul(a, b) requires b to repeat to a, so reversed (norm_w, rn) is valid when nrows == 1
        const int64_t nrows = (order == 0) ? 3 : 1;
        const int64_t N = ncols * nrows;
        for (int use_f16 = 0; use_f16 < 2; ++use_f16) {
            ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, N);
            ggml_tensor * w       = ggml_new_tensor_2d(ctx, use_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32, S, 1);
            ggml_tensor * norm_w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ncols);
            ggml_tensor * sum     = ggml_mul_mat(ctx, w, streams);
            ggml_tensor * rsh     = ggml_reshape_2d(ctx, sum, ncols, nrows);
            ggml_tensor * rn      = ggml_rms_norm(ctx, rsh, 1e-6f);
            ggml_tensor * mul     = order == 0 ? ggml_mul(ctx, rn, norm_w) : ggml_mul(ctx, norm_w, rn);

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, mul);
            for (int i = 0; i < gf->n_nodes; ++i) { gf->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE; }

            int matched = 0;
            for (int i = 0; i < gf->n_nodes; ++i) {
                ggml_sycl_hc_read_rms_norm_match m = {};
                if (ggml_sycl_match_hc_read_rms_norm_impl(gf, i, m)) {
                    ++matched;
                    CHECK(m.w == w);
                    CHECK(m.streams == streams);
                    CHECK(m.norm_w == norm_w);
                    CHECK(m.dst == mul);
                    CHECK(std::fabs(m.eps - 1e-6f) < 1e-12f);
                    CHECK(m.skip >= 3);
                    i += m.skip;
                }
            }
            CHECK(matched == 1);
        }
    }
    ggml_free(ctx);
}

// Test 3: hc_read_rms_norm negative safety guards (multi-consumer, OUTPUT flag, split buffer, bad S, bad eps)
static void test_hc_read_rms_norm_negative_guards() {
    const int64_t S = 3, ncols = 64, nrows = 2, N = ncols * nrows;

    // 3a. Multi-consumer of mm (sum) -> MUST NOT match
    {
        ggml_context * ctx = make_ctx();
        ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, N);
        ggml_tensor * w       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, 1);
        ggml_tensor * norm_w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ncols);
        ggml_tensor * sum     = ggml_mul_mat(ctx, w, streams);
        ggml_tensor * rsh     = ggml_reshape_2d(ctx, sum, ncols, nrows);
        ggml_tensor * rn      = ggml_rms_norm(ctx, rsh, 1e-6f);
        ggml_tensor * mul     = ggml_mul(ctx, rn, norm_w);
        ggml_tensor * extra   = ggml_scale(ctx, sum, 2.0f);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mul);
        ggml_build_forward_expand(gf, extra);
        for (int i = 0; i < gf->n_nodes; ++i) { gf->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE; }

        int matched = 0;
        for (int i = 0; i < gf->n_nodes; ++i) {
            ggml_sycl_hc_read_rms_norm_match m = {};
            if (ggml_sycl_match_hc_read_rms_norm_impl(gf, i, m)) { ++matched; }
        }
        CHECK(matched == 0);
        ggml_free(ctx);
    }

    // 3b. Multi-consumer of rn -> MUST NOT match
    {
        ggml_context * ctx = make_ctx();
        ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, N);
        ggml_tensor * w       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, 1);
        ggml_tensor * norm_w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ncols);
        ggml_tensor * sum     = ggml_mul_mat(ctx, w, streams);
        ggml_tensor * rsh     = ggml_reshape_2d(ctx, sum, ncols, nrows);
        ggml_tensor * rn      = ggml_rms_norm(ctx, rsh, 1e-6f);
        ggml_tensor * mul     = ggml_mul(ctx, rn, norm_w);
        ggml_tensor * extra   = ggml_scale(ctx, rn, 2.0f);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mul);
        ggml_build_forward_expand(gf, extra);
        for (int i = 0; i < gf->n_nodes; ++i) { gf->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE; }

        int matched = 0;
        for (int i = 0; i < gf->n_nodes; ++i) {
            ggml_sycl_hc_read_rms_norm_match m = {};
            if (ggml_sycl_match_hc_read_rms_norm_impl(gf, i, m)) { ++matched; }
        }
        CHECK(matched == 0);
        ggml_free(ctx);
    }

    // 3c. OUTPUT flag on intermediate mm or rn -> MUST NOT match
    for (int flag_rn = 0; flag_rn < 2; ++flag_rn) {
        ggml_context * ctx = make_ctx();
        ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, N);
        ggml_tensor * w       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, 1);
        ggml_tensor * norm_w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ncols);
        ggml_tensor * sum     = ggml_mul_mat(ctx, w, streams);
        ggml_tensor * rsh     = ggml_reshape_2d(ctx, sum, ncols, nrows);
        ggml_tensor * rn      = ggml_rms_norm(ctx, rsh, 1e-6f);
        ggml_tensor * mul     = ggml_mul(ctx, rn, norm_w);
        if (flag_rn) { rn->flags |= GGML_TENSOR_FLAG_OUTPUT; }
        else         { sum->flags |= GGML_TENSOR_FLAG_OUTPUT; }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mul);
        for (int i = 0; i < gf->n_nodes; ++i) { gf->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE; }

        int matched = 0;
        for (int i = 0; i < gf->n_nodes; ++i) {
            ggml_sycl_hc_read_rms_norm_match m = {};
            if (ggml_sycl_match_hc_read_rms_norm_impl(gf, i, m)) { ++matched; }
        }
        CHECK(matched == 0);
        ggml_free(ctx);
    }

    // 3d. Split buffer predicate returns true -> MUST NOT match
    {
        ggml_context * ctx = make_ctx();
        ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, N);
        ggml_tensor * w       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, 1);
        ggml_tensor * norm_w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ncols);
        int dummy_buf = 1;
        w->buffer = reinterpret_cast<ggml_backend_buffer_t>(&dummy_buf);
        ggml_tensor * sum     = ggml_mul_mat(ctx, w, streams);
        ggml_tensor * rsh     = ggml_reshape_2d(ctx, sum, ncols, nrows);
        ggml_tensor * rn      = ggml_rms_norm(ctx, rsh, 1e-6f);
        ggml_tensor * mul     = ggml_mul(ctx, rn, norm_w);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mul);
        for (int i = 0; i < gf->n_nodes; ++i) { gf->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE; }

        int matched = 0;
        for (int i = 0; i < gf->n_nodes; ++i) {
            ggml_sycl_hc_read_rms_norm_match m = {};
            if (ggml_sycl_match_hc_read_rms_norm_impl(gf, i, m, always_split)) { ++matched; }
        }
        CHECK(matched == 0);
        ggml_free(ctx);
    }

    // 3e. S=1 or S=9 out of range -> MUST NOT match
    for (int64_t bad_s : { (int64_t) 1, (int64_t) 9 }) {
        ggml_context * ctx = make_ctx();
        ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bad_s, N);
        ggml_tensor * w       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bad_s, 1);
        ggml_tensor * norm_w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ncols);
        ggml_tensor * sum     = ggml_mul_mat(ctx, w, streams);
        ggml_tensor * rsh     = ggml_reshape_2d(ctx, sum, ncols, nrows);
        ggml_tensor * rn      = ggml_rms_norm(ctx, rsh, 1e-6f);
        ggml_tensor * mul     = ggml_mul(ctx, rn, norm_w);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mul);
        for (int i = 0; i < gf->n_nodes; ++i) { gf->nodes[i]->flags |= GGML_TENSOR_FLAG_COMPUTE; }

        int matched = 0;
        for (int i = 0; i < gf->n_nodes; ++i) {
            ggml_sycl_hc_read_rms_norm_match m = {};
            if (ggml_sycl_match_hc_read_rms_norm_impl(gf, i, m)) { ++matched; }
        }
        CHECK(matched == 0);
        ggml_free(ctx);
    }
}

// Test 4: Numerical equivalence between fused hc_read+rms_norm+mul reference and unfused ggml CPU graph across n_tokens 1..33
static void test_hc_read_rms_norm_numerical_sweep() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);
    const int64_t S = 3;
    const int64_t ncols = 128;
    const float eps = 1e-6f;

    for (int64_t n_tokens : { (int64_t) 1, (int64_t) 2, (int64_t) 3, (int64_t) 7, (int64_t) 31, (int64_t) 32, (int64_t) 33 }) {
        const int64_t N = ncols * n_tokens;
        ggml_context * ctx = make_ctx();
        ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, N);
        ggml_tensor * w       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, 1);
        ggml_tensor * norm_w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ncols);
        ggml_tensor * sum     = ggml_mul_mat(ctx, w, streams);
        ggml_tensor * rsh     = ggml_reshape_2d(ctx, sum, ncols, n_tokens);
        ggml_tensor * rn      = ggml_rms_norm(ctx, rsh, eps);
        ggml_tensor * mul     = ggml_mul(ctx, rn, norm_w);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        CHECK(buf != nullptr);

        std::vector<float> h_streams(S * N), h_w(S), h_nw(ncols), h_out(N);
        for (int64_t i = 0; i < S; ++i) { h_w[i] = 0.25f * (float)(i + 1) - 0.1f; }
        for (int64_t i = 0; i < ncols; ++i) { h_nw[i] = 0.5f + 0.01f * (float)(i % 37); }
        for (int64_t i = 0; i < S * N; ++i) { h_streams[i] = std::sin(0.013f * (float)(i + 1)); }

        ggml_backend_tensor_set(streams, h_streams.data(), 0, h_streams.size() * sizeof(float));
        ggml_backend_tensor_set(w, h_w.data(), 0, h_w.size() * sizeof(float));
        ggml_backend_tensor_set(norm_w, h_nw.data(), 0, h_nw.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mul);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(mul, h_out.data(), 0, h_out.size() * sizeof(float));

        double max_err = 0.0;
        for (int64_t t = 0; t < n_tokens; ++t) {
            std::vector<float> v(ncols);
            float ss = 0.0f;
            for (int64_t c = 0; c < ncols; ++c) {
                float acc = 0.0f;
                for (int64_t k = 0; k < S; ++k) {
                    acc += h_w[k] * h_streams[(t * ncols + c) * S + k];
                }
                v[c] = acc;
                ss += acc * acc;
            }
            const float sc = 1.0f / std::sqrt(ss / (float) ncols + eps);
            for (int64_t c = 0; c < ncols; ++c) {
                const float expected = (sc * v[c]) * h_nw[c];
                const double err = std::fabs((double) h_out[t * ncols + c] - (double) expected);
                if (err > max_err) { max_err = err; }
            }
        }
        CHECK(max_err < 1e-5);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_free(cpu);
}


static void test_f32_to_f16_rte_exact() {
    // Exhaustive edge-case parity against ggml_fp16_to_fp32(ggml_fp32_to_fp16(x))
    const uint32_t mantissas[] = {
        0u, 1u, 0xfffu, 0x1000u, 0x1001u, 0x1fffu, 0x2000u, 0x2001u, 0x3000u, 0x3001u,
        0x3fffffu, 0x400000u, 0x400001u, 0x7fefffu, 0x7ff000u, 0x7ff001u, 0x7ffffeu, 0x7fffffu
    };
    int mismatches = 0;
    for (uint32_t exp = 0; exp < 256; ++exp) {
        for (uint32_t m : mantissas) {
            for (uint32_t s : { 0u, 0x80000000u }) {
                const uint32_t u = s | (exp << 23) | m;
                float x = 0.0f;
                std::memcpy(&x, &u, sizeof(x));
                const float got = ggml_sycl_round_f32_to_f16_rte(x);
                const float ref = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
                if (std::isnan(ref)) {
                    if (!std::isnan(got)) { ++mismatches; }
                } else {
                    uint32_t bg = 0, br = 0;
                    std::memcpy(&bg, &got, sizeof(bg));
                    std::memcpy(&br, &ref, sizeof(br));
                    if (bg != br) { ++mismatches; }
                }
            }
        }
    }
    CHECK(mismatches == 0);

    // Dense subnormal transition sweep [0x33000000 .. 0x38802000]
    int sub_mismatches = 0;
    for (uint32_t u = 0x33000000u; u <= 0x38802000u; u += 4096u) {
        for (int delta = -1; delta <= 1; ++delta) {
            const uint32_t uu = (uint32_t) ((int64_t) u + delta);
            float x = 0.0f;
            std::memcpy(&x, &uu, sizeof(x));
            const float got = ggml_sycl_round_f32_to_f16_rte(x);
            const float ref = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
            uint32_t bg = 0, br = 0;
            std::memcpy(&bg, &got, sizeof(bg));
            std::memcpy(&br, &ref, sizeof(br));
            if (bg != br) { ++sub_mismatches; }
        }
    }
    CHECK(sub_mismatches == 0);
}

static void test_sycl_graph_shape_key() {
    ggml_init_params params = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    // Shared leading RESHAPE/view node so two distinct splits genuinely collide on BOTH
    // first_node and n_nodes while differing only in compute-node shape (ne[0..1] or ne[2..3]).
    ggml_tensor * base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 3);
    ggml_tensor * shared_view = ggml_reshape_2d(ctx, base, 32, 6);

    ggml_tensor * a1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 3, 2, 1);
    ggml_tensor * b1 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 3, 2, 1);
    ggml_tensor * add1 = ggml_add(ctx, a1, b1);
    ggml_tensor * trail_rsh = ggml_reshape_2d(ctx, add1, 32, 12);

    ggml_tensor * a2 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 1, 2, 1);
    ggml_tensor * b2 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 1, 2, 1);
    ggml_tensor * add2 = ggml_add(ctx, a2, b2);

    ggml_tensor * a3 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 3, 4, 1); // differs only in ne[2]
    ggml_tensor * b3 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 3, 4, 1);
    ggml_tensor * add3 = ggml_add(ctx, a3, b3);

    ggml_tensor * a4 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 3, 2, 2); // differs only in ne[3]
    ggml_tensor * b4 = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, 3, 2, 2);
    ggml_tensor * add4 = ggml_add(ctx, a4, b4);

    // Construct 4 synthetic splits with IDENTICAL nodes[0] == shared_view and IDENTICAL n_nodes == 3
    // (leading view, compute op, trailing view).
    shared_view->flags |= GGML_TENSOR_FLAG_COMPUTE;
    trail_rsh->flags   |= GGML_TENSOR_FLAG_COMPUTE;
    auto make_split = [&](ggml_tensor * comp) {
        comp->flags |= GGML_TENSOR_FLAG_COMPUTE;
        ggml_cgraph * g = ggml_new_graph(ctx);
        g->nodes[0] = shared_view;
        g->nodes[1] = comp;
        g->nodes[2] = trail_rsh;
        g->n_nodes  = 3;
        return g;
    };

    ggml_cgraph * g_a = make_split(add1);
    ggml_cgraph * g_b = make_split(add2);
    ggml_cgraph * g_c = make_split(add3);
    ggml_cgraph * g_d = make_split(add4);

    // Default-OFF (key_by_shape=false): only first_node is populated, so all 4 collide
    const ggml_sycl_graph_shape_key off_a = ggml_sycl_compute_graph_shape_key(g_a, false);
    const ggml_sycl_graph_shape_key off_b = ggml_sycl_compute_graph_shape_key(g_b, false);
    CHECK(off_a == off_b);
    CHECK(off_a.first_node == shared_view && off_a.n_nodes == 0);
    CHECK(off_a.fne[0] == 0 && off_a.fne[1] == 0 && off_a.fne[2] == 0 && off_a.fne[3] == 0);
    CHECK(off_a.lne[0] == 0 && off_a.lne[1] == 0 && off_a.lne[2] == 0 && off_a.lne[3] == 0);

    // Opt-in (key_by_shape=true): skips leading & trailing RESHAPE views and captures compute ne[0..3]
    const ggml_sycl_graph_shape_key on_a = ggml_sycl_compute_graph_shape_key(g_a, true);
    const ggml_sycl_graph_shape_key on_b = ggml_sycl_compute_graph_shape_key(g_b, true);
    const ggml_sycl_graph_shape_key on_c = ggml_sycl_compute_graph_shape_key(g_c, true);
    const ggml_sycl_graph_shape_key on_d = ggml_sycl_compute_graph_shape_key(g_d, true);

    // Confirm genuine collision on BOTH first_node AND n_nodes
    CHECK(on_a.first_node == on_b.first_node && on_a.n_nodes == on_b.n_nodes);
    CHECK(on_a.first_node == on_c.first_node && on_a.n_nodes == on_c.n_nodes);
    CHECK(on_a.first_node == on_d.first_node && on_a.n_nodes == on_d.n_nodes);

    // Check extracted compute dimensions (not leading/trailing view dims)
    CHECK(on_a.fne[0] == 64 && on_a.fne[1] == 3 && on_a.fne[2] == 2 && on_a.fne[3] == 1);
    CHECK(on_a.lne[0] == 64 && on_a.lne[1] == 3 && on_a.lne[2] == 2 && on_a.lne[3] == 1);
    CHECK(on_b.fne[0] == 64 && on_b.fne[1] == 1 && on_b.fne[2] == 2 && on_b.fne[3] == 1);
    CHECK(on_c.fne[2] == 4 && on_d.fne[3] == 2);

    // Distinct keys even with identical first_node and n_nodes (differing in ne[1], ne[2], or ne[3])
    CHECK(!(on_a == on_b));
    CHECK(!(on_a == on_c));
    CHECK(!(on_a == on_d));
    CHECK(!(on_c == on_d));

    // Multi-compute-node splits where first_node, n_nodes, AND first_comp (fne[0..3]) all match,
    // differing ONLY in last_comp (lne[0..3]).
    auto make_two_comp_split = [&](ggml_tensor * first_c, ggml_tensor * last_c) {
        first_c->flags |= GGML_TENSOR_FLAG_COMPUTE;
        last_c->flags  |= GGML_TENSOR_FLAG_COMPUTE;
        ggml_cgraph * g = ggml_new_graph(ctx);
        g->nodes[0] = shared_view;
        g->nodes[1] = first_c;
        g->nodes[2] = last_c;
        g->nodes[3] = trail_rsh;
        g->n_nodes  = 4;
        return g;
    };
    ggml_cgraph * g_two_a = make_two_comp_split(add1, add2);
    ggml_cgraph * g_two_b = make_two_comp_split(add1, add3);
    const ggml_sycl_graph_shape_key k_two_a = ggml_sycl_compute_graph_shape_key(g_two_a, true);
    const ggml_sycl_graph_shape_key k_two_b = ggml_sycl_compute_graph_shape_key(g_two_b, true);
    CHECK(k_two_a.first_node == k_two_b.first_node && k_two_a.n_nodes == k_two_b.n_nodes);
    CHECK(k_two_a.fne[0] == k_two_b.fne[0] && k_two_a.fne[1] == k_two_b.fne[1] &&
          k_two_a.fne[2] == k_two_b.fne[2] && k_two_a.fne[3] == k_two_b.fne[3]);
    CHECK(k_two_a.lne[1] == 1 && k_two_b.lne[1] == 3 && k_two_b.lne[2] == 4);
    CHECK(!(k_two_a == k_two_b));

    ggml_free(ctx);
}

static void test_sycl_graph_lru_cache() {
    struct mock_graph_entry {
        int64_t last_used_time = 0;
        int     tag            = -1;
    };

    ggml_sycl_graph_lru_cache<mock_graph_entry> cache;
    CHECK(cache.size() == 0);
    CHECK(cache.max_entries == 64);

    auto make_key = [](int id) {
        ggml_sycl_graph_shape_key k;
        k.first_node = reinterpret_cast<const void *>(static_cast<uintptr_t>(0x1000));
        k.n_nodes    = 4;
        k.fne[0]     = 3072;
        k.fne[1]     = id;
        return k;
    };

    // 1. Cache miss inserts new entry and sets last_used_time
    mock_graph_entry * e0 = cache.lookup(make_key(0), 1000, 60);
    CHECK(e0 != nullptr && e0->tag == -1 && e0->last_used_time == 1000);
    e0->tag = 100;
    CHECK(cache.size() == 1);

    // 2. Cache hit returns identical pointer and refreshes last_used_time
    mock_graph_entry * e0_hit = cache.lookup(make_key(0), 2000, 60);
    CHECK(e0_hit == e0 && e0_hit->tag == 100 && e0_hit->last_used_time == 2000);
    CHECK(cache.size() == 1);

    // 3a. LRU eviction at default cap (64 entries): populate 0..63, touch key 0, insert key 64 -> evicts key 1
    cache.clear();
    cache.last_eviction_sweep = 0;
    for (int i = 0; i < 64; ++i) {
        auto * e = cache.lookup(make_key(i), 10000 + i, 60);
        e->tag = i;
    }
    CHECK(cache.size() == 64);
    CHECK(cache.lookup(make_key(0), 20000, 60)->tag == 0);
    auto * e64 = cache.lookup(make_key(64), 20001, 60);
    CHECK(e64->tag == -1);
    e64->tag = 64;
    CHECK(cache.size() == 64);
    CHECK(cache.entries.find(make_key(1)) == cache.entries.end());
    CHECK(cache.entries.find(make_key(0)) != cache.entries.end());
    CHECK(cache.entries.find(make_key(64)) != cache.entries.end());

    // 3b. LRU eviction at max cap (256 entries): populate 0..255, touch key 0, insert key 256 -> evicts key 1
    cache.clear();
    cache.max_entries = 256;
    cache.last_eviction_sweep = 0;
    for (int i = 0; i < 256; ++i) {
        auto * e = cache.lookup(make_key(i), 10000 + i, 60);
        e->tag = i;
    }
    CHECK(cache.size() == 256);
    mock_graph_entry * refreshed0 = cache.lookup(make_key(0), 20000, 60);
    CHECK(refreshed0->tag == 0);
    mock_graph_entry * e256 = cache.lookup(make_key(256), 20001, 60);
    CHECK(e256->tag == -1);
    e256->tag = 256;
    CHECK(cache.size() == 256);
    CHECK(cache.entries.find(make_key(1)) == cache.entries.end());
    CHECK(cache.entries.find(make_key(0)) != cache.entries.end());
    CHECK(cache.entries.find(make_key(256)) != cache.entries.end());
    cache.max_entries = ggml_sycl_graph_lru_cache<mock_graph_entry>::DEFAULT_MAX_ENTRIES;

    // 4. Timeout eviction: insert stale (t = 1s) and fresh (t = 8s), lookup at t = 13s with timeout = 10s
    //    -> stale (age 12s >= 10s) evicted, fresh (age 5s < 10s) retained.
    cache.clear();
    cache.last_eviction_sweep = 0;
    auto * stale = cache.lookup(make_key(10), 1000000LL, 10);
    stale->tag = 10;
    auto * fresh = cache.lookup(make_key(11), 8000000LL, 10);
    fresh->tag = 11;
    CHECK(cache.size() == 2);

    // last_eviction_sweep was updated at t=8s; next half-timeout sweep fires at t>=13s (8s + 5s).
    auto * trigger = cache.lookup(make_key(12), 13000000LL, 10);
    trigger->tag = 12;
    CHECK(cache.entries.find(make_key(10)) == cache.entries.end());
    CHECK(cache.entries.find(make_key(11)) != cache.entries.end());
    CHECK(cache.entries.find(make_key(12)) != cache.entries.end());
    CHECK(cache.size() == 2);

    // 5. Clamping of timeout_s <= 0 to >= 1 second (1,000,000 us)
    CHECK(ggml_sycl_graph_lru_cache<mock_graph_entry>::clamp_timeout_us(0) == 1000000LL);
    CHECK(ggml_sycl_graph_lru_cache<mock_graph_entry>::clamp_timeout_us(-7) == 1000000LL);
    CHECK(ggml_sycl_graph_lru_cache<mock_graph_entry>::clamp_timeout_us(15) == 15000000LL);

    cache.clear();
    cache.last_eviction_sweep = 0;
    auto * k_clamp = cache.lookup(make_key(20), 10000000LL, 0);
    k_clamp->tag = 20;
    // 0.5s later with timeout_s = -5: must NOT evict k_clamp because timeout is clamped to 1s
    auto * k_clamp2 = cache.lookup(make_key(21), 10500000LL, -5);
    k_clamp2->tag = 21;
    CHECK(cache.entries.find(make_key(20)) != cache.entries.end());
    CHECK(cache.size() == 2);
    // 1.1s after k_clamp with timeout_s = 0: now k_clamp (age 1.1s >= 1.0s) IS evicted
    cache.lookup(make_key(22), 11100000LL, 0);
    CHECK(cache.entries.find(make_key(20)) == cache.entries.end());
    CHECK(cache.entries.find(make_key(21)) != cache.entries.end());

    // 6. Multi-entry shrink eviction when max_entries drops below current cache.size()
    cache.clear();
    cache.max_entries = 10;
    cache.last_eviction_sweep = 0;
    for (int i = 0; i < 10; ++i) {
        cache.lookup(make_key(100 + i), 1000 + i, 60)->tag = i;
    }
    CHECK(cache.size() == 10);
    cache.max_entries = 4;
    cache.lookup(make_key(200), 2000, 60)->tag = 200;
    CHECK(cache.size() == 4);
    for (int i = 0; i < 7; ++i) {
        CHECK(cache.entries.find(make_key(100 + i)) == cache.entries.end());
    }
    for (int i = 7; i < 10; ++i) {
        CHECK(cache.entries.find(make_key(100 + i)) != cache.entries.end());
    }
    CHECK(cache.entries.find(make_key(200)) != cache.entries.end());
}

static bool fail_graph_props_allocation = false;

template <typename T>
struct graph_props_test_allocator : std::allocator<T> {
    template <typename U> struct rebind { using other = graph_props_test_allocator<U>; };

    T * allocate(size_t count) {
        if (fail_graph_props_allocation) {
            fail_graph_props_allocation = false;
            throw std::bad_alloc();
        }
        return std::allocator<T>::allocate(count);
    }
};

static void test_sycl_graph_update_invalidation() {
    ggml_init_params params = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    float buf_a[128] = {};
    float buf_b[128] = {};
    float buf_c[128] = {};
    float buf_alt[128] = {};

    ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 2, 2);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, 2, 2);
    a->data = buf_a;
    b->data = buf_b;
    ggml_tensor * add  = ggml_add(ctx, a, b);
    ggml_tensor * add2 = ggml_add(ctx, a, b);
    add->data  = buf_c;
    add2->data = buf_c;

    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, add);
    g->uid = 42;

    uint64_t cached_uid = 0;
    std::vector<ggml_sycl_graph_node_props> cached_props;

    // 1. First call populates node_props and requires update/record
    CHECK(ggml_sycl_graph_props_update_required(cached_uid, cached_props, g) == true);
    CHECK(cached_uid == 42);
    CHECK((int) cached_props.size() == g->n_nodes);

    // 2. Exact same uid -> fast-path reuse (no update)
    CHECK(ggml_sycl_graph_props_update_required(cached_uid, cached_props, g) == false);

    // 3. New uid with identical tensor pointers/shapes/strides -> no update
    g->uid = 43;
    CHECK(ggml_sycl_graph_props_update_required(cached_uid, cached_props, g) == false);
    CHECK(cached_uid == 43); // the UID is published even when nothing changed

    // 4. Mutating src[0]->data on colliding graph -> forces invalidation
    g->uid = 44;
    a->data = buf_alt;
    CHECK(ggml_sycl_graph_props_update_required(cached_uid, cached_props, g) == true);
    g->uid = 45;
    CHECK(ggml_sycl_graph_props_update_required(cached_uid, cached_props, g) == false);

    // 5. Mutating node shape ne[1] -> forces invalidation
    g->uid = 46;
    add->ne[1] = 1;
    CHECK(ggml_sycl_graph_props_update_required(cached_uid, cached_props, g) == true);

    // 6. Mutating src[0]->ne[2] -> forces invalidation
    g->uid = 47;
    a->ne[2] = 1;
    CHECK(ggml_sycl_graph_props_update_required(cached_uid, cached_props, g) == true);

    // 7. Mutating src[0]->nb[1] -> forces invalidation
    g->uid = 48;
    a->nb[1] += 4;
    CHECK(ggml_sycl_graph_props_update_required(cached_uid, cached_props, g) == true);

    // 8. Changing n_nodes -> forces invalidation
    g->uid = 49;
    g->nodes[g->n_nodes++] = add2;
    CHECK(ggml_sycl_graph_props_update_required(cached_uid, cached_props, g) == true);
    CHECK((int) cached_props.size() == g->n_nodes);

    // 9. Grow under the same first-node key, then retry the same UID after a failed resize.
    using props = ggml_sycl_graph_node_props;
    std::vector<props, graph_props_test_allocator<props>> retry_props;
    uint64_t retry_uid = 0;
    g->n_nodes = 1;
    g->uid = 50;
    CHECK(ggml_sycl_graph_props_update_required(retry_uid, retry_props, g));
    props previous;
    std::memcpy(&previous, &retry_props.front(), sizeof(previous));

    g->n_nodes = static_cast<int>(retry_props.capacity()) + 1;
    for (int i = 1; i < g->n_nodes; ++i) {
        g->nodes[i] = add2;
    }
    g->uid = 51;
    fail_graph_props_allocation = true;
    bool threw_bad_alloc = false;
    try {
        ggml_sycl_graph_props_update_required(retry_uid, retry_props, g);
    } catch (const std::bad_alloc &) {
        threw_bad_alloc = true;
    }
    fail_graph_props_allocation = false;
    CHECK(threw_bad_alloc);
    CHECK(retry_uid == 50 && retry_props.size() == 1);
    CHECK(std::memcmp(&retry_props.front(), &previous, sizeof(previous)) == 0);
    CHECK(ggml_sycl_graph_props_update_required(retry_uid, retry_props, g));
    CHECK(retry_uid == 51 && static_cast<int>(retry_props.size()) == g->n_nodes);
    CHECK(!ggml_sycl_graph_props_update_required(retry_uid, retry_props, g));

    ggml_free(ctx);
}

static void test_hc_read_above_onednn_threshold_and_f16_w() {
    ggml_init_params params = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    // 1. nrows=2048, ncols=3072, S=3 -> gemm_flops = 1 * (3072*2048) * 3 = 18,874,368 > 16,777,216
    //    (SYCL_F32_DNNL_MIN_GEMM_FLOPS). Matcher must still match independently of the oneDNN threshold.
    const int64_t S = 3, ncols = 3072, nrows = 2048;
    ggml_tensor * w       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, 1);
    ggml_tensor * streams = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, ncols * nrows);
    ggml_tensor * norm_w  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ncols);
    ggml_tensor * mm      = ggml_mul_mat(ctx, w, streams);
    ggml_tensor * rsh     = ggml_reshape_2d(ctx, mm, ncols, nrows);
    ggml_tensor * rn      = ggml_rms_norm(ctx, rsh, 1e-6f);
    ggml_tensor * out     = ggml_mul(ctx, rn, norm_w);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    int mm_idx = -1;
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i] == mm) { mm_idx = i; break; }
    }
    CHECK(mm_idx >= 0);
    ggml_sycl_hc_read_rms_norm_match m = {};
    CHECK(ggml_sycl_match_hc_read_rms_norm_impl(gf, mm_idx, m));
    CHECK(m.w == w && m.streams == streams && m.norm_w == norm_w && m.dst == out && m.mm == mm);

    // 2. F16 weight w matcher acceptance for both HC read and HC write + RTE rounding identity check
    ggml_tensor * w16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, 1);
    ggml_tensor * mm16 = ggml_mul_mat(ctx, w16, streams);
    ggml_tensor * rsh16 = ggml_reshape_2d(ctx, mm16, ncols, nrows);
    ggml_tensor * rn16 = ggml_rms_norm(ctx, rsh16, 1e-6f);
    ggml_tensor * out16 = ggml_mul(ctx, rn16, norm_w);
    ggml_cgraph * gf16 = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf16, out16);
    int mm16_idx = -1;
    for (int i = 0; i < gf16->n_nodes; ++i) {
        if (gf16->nodes[i] == mm16) { mm16_idx = i; break; }
    }
    CHECK(mm16_idx >= 0);
    ggml_sycl_hc_read_rms_norm_match m16 = {};
    CHECK(ggml_sycl_match_hc_read_rms_norm_impl(gf16, mm16_idx, m16));
    CHECK(m16.w == w16);

    ggml_tensor * mix16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, S);
    ggml_tensor * ww16  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1, S);
    ggml_tensor * u_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, ncols * 4);
    ggml_tensor * s_in  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, S, ncols * 4);
    ggml_tensor * m_mix = ggml_mul_mat(ctx, mix16, s_in);
    ggml_tensor * m_upd = ggml_mul_mat(ctx, ww16, u_in);
    ggml_tensor * m_add = ggml_add(ctx, m_mix, m_upd);
    ggml_cgraph * gfw = ggml_new_graph(ctx);
    ggml_build_forward_expand(gfw, m_add);
    int mix_idx = -1;
    for (int i = 0; i < gfw->n_nodes; ++i) {
        if (gfw->nodes[i] == m_mix) { mix_idx = i; break; }
    }
    CHECK(mix_idx >= 0);
    ggml_sycl_hc_write_match mw = {};
    CHECK(ggml_sycl_match_hc_write_impl(gfw, mix_idx, mw));
    CHECK(mw.mix == mix16 && mw.w == ww16 && mw.u == u_in && mw.mm_mix == m_mix && mw.mm_upd == m_upd);

    // Verify F16 activation rounding matches ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)) for sample inputs
    const float samples[] = { 0.1f, -3.14159265f, 1e-5f, 65504.0f, 65520.0f, -6.1035156e-5f };
    for (float x : samples) {
        CHECK(ggml_sycl_round_f32_to_f16_rte(x) == ggml_fp16_to_fp32(ggml_fp32_to_fp16(x)));
    }

    ggml_free(ctx);
}

static uint64_t test_compat_extra_bits(const ggml_tensor * node, void * user) {
    (void) node;
    return user ? *static_cast<const uint64_t *>(user) : 0ULL;
}

static void test_sycl_graph_compat_cache() {
    using log_t = ggml_sycl_graph_compat_log_kind;

    // 1. Mode clamp
    CHECK(ggml_sycl_graph_compat_clamp_mode(-5) == 0);
    CHECK(ggml_sycl_graph_compat_clamp_mode(0) == 0);
    CHECK(ggml_sycl_graph_compat_clamp_mode(1) == 1);
    CHECK(ggml_sycl_graph_compat_clamp_mode(2) == 2);
    CHECK(ggml_sycl_graph_compat_clamp_mode(99) == 2);

    // Build synthetic graphs simulating alternating compatible/incompatible splits.
    ggml_init_params ip = { 4 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
    ggml_tensor * c = ggml_add(ctx, a, b);
    ggml_cgraph * ga = ggml_new_graph(ctx);
    ggml_build_forward_expand(ga, c);

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, 64);
    ggml_tensor * mm = ggml_mul_mat(ctx, w, b);
    ggml_cgraph * gb = ggml_new_graph(ctx);
    ggml_build_forward_expand(gb, mm);

    const uint64_t cfg0 = 0x1234ULL;
    const uint64_t cfg1 = 0x1235ULL;
    uint64_t extra0 = 0ULL;
    uint64_t extra1 = 8ULL;

    const uint64_t fp_a0 = ggml_sycl_compute_graph_topology_fp(ga, cfg0, test_compat_extra_bits, &extra0);
    const uint64_t fp_a0_rep = ggml_sycl_compute_graph_topology_fp(ga, cfg0, test_compat_extra_bits, &extra0);
    const uint64_t fp_a_cfg = ggml_sycl_compute_graph_topology_fp(ga, cfg1, test_compat_extra_bits, &extra0);
    const uint64_t fp_a_extra = ggml_sycl_compute_graph_topology_fp(ga, cfg0, test_compat_extra_bits, &extra1);
    const uint64_t fp_b0 = ggml_sycl_compute_graph_topology_fp(gb, cfg0, test_compat_extra_bits, &extra0);

    CHECK(fp_a0 == fp_a0_rep);
    CHECK(fp_a0 != fp_a_cfg);
    CHECK(fp_a0 != fp_a_extra);
    CHECK(fp_a0 != fp_b0);

    // Null / empty graphs produce deterministic non-crashing decisions.
    {
        ggml_sycl_graph_compat_ctx_state cs;
        ggml_sycl_graph_compat_entry_state es;
        const uint64_t fp_null = ggml_sycl_compute_graph_topology_fp(nullptr, cfg0);
        const auto d_null = ggml_sycl_graph_compat_decide(1, true, cs, &es, 1, fp_null, false);
        CHECK(!d_null.need_scan && !d_null.use_graph && d_null.log_kind == log_t::NONE);
        const auto d_no_entry = ggml_sycl_graph_compat_decide(1, true, cs, nullptr, 1, fp_a0, true);
        CHECK(!d_no_entry.need_scan && !d_no_entry.use_graph && d_no_entry.log_kind == log_t::NONE);
    }

    // 2. Mode 0 (legacy): fresh uid per split forces rescan and INFO flip-flop every alternation.
    {
        ggml_sycl_graph_compat_ctx_state cs;
        ggml_sycl_graph_compat_entry_state ea, eb;
        int info_count = 0;
        int scan_count = 0;
        uint64_t uid = 1;
        for (int iter = 0; iter < 5; ++iter) {
            auto da = ggml_sycl_graph_compat_decide(0, true, cs, &ea, uid, fp_a0, true);
            CHECK(da.need_scan);
            ++scan_count;
            auto la = ggml_sycl_graph_compat_record_scan(0, cs, ea, uid++, fp_a0, true);
            if (la == log_t::INFO_ENABLED || la == log_t::INFO_DISABLED) { ++info_count; }

            auto db = ggml_sycl_graph_compat_decide(0, true, cs, &eb, uid, fp_b0, true);
            CHECK(db.need_scan);
            ++scan_count;
            auto lb = ggml_sycl_graph_compat_record_scan(0, cs, eb, uid++, fp_b0, false);
            if (lb == log_t::INFO_ENABLED || lb == log_t::INFO_DISABLED) { ++info_count; }
        }
        CHECK(scan_count == 10);
        CHECK(info_count == 10);

        // Same non-zero uid hits cache in legacy mode; uid=0 always rescans.
        auto d_same = ggml_sycl_graph_compat_decide(0, true, cs, &ea, ea.compatible_uid, fp_a0, true);
        CHECK(!d_same.need_scan && d_same.use_graph);
        auto d_zero = ggml_sycl_graph_compat_decide(0, true, cs, &ea, 0, fp_a0, true);
        CHECK(d_zero.need_scan);
        ggml_sycl_graph_compat_record_scan(0, cs, ea, 0, fp_a0, true);
        auto d_zero_again = ggml_sycl_graph_compat_decide(0, true, cs, &ea, 0, fp_a0, true);
        CHECK(d_zero_again.need_scan);
    }

    // 3. Mode 1 (topology-cached): scans each topology once even as uid bumps or uid=0,
    //    emits at most 1 INFO_ENABLED + 1 INFO_DISABLED per context, and preserves decode graphs.
    {
        ggml_sycl_graph_compat_ctx_state cs;
        ggml_sycl_graph_compat_entry_state ea, eb;
        int info_en = 0, info_dis = 0, dbg = 0, scans = 0;
        uint64_t uid = 100;
        for (int iter = 0; iter < 16; ++iter) {
            const uint64_t cur_uid = (iter % 4 == 0) ? 0 : uid++;
            auto da = ggml_sycl_graph_compat_decide(1, true, cs, &ea, cur_uid, fp_a0, true);
            if (da.need_scan) {
                ++scans;
                auto l = ggml_sycl_graph_compat_record_scan(1, cs, ea, cur_uid, fp_a0, true);
                if (l == log_t::INFO_ENABLED) { ++info_en; }
                else if (l == log_t::INFO_DISABLED) { ++info_dis; }
                else if (l == log_t::DEBUG_ENABLED || l == log_t::DEBUG_DISABLED) { ++dbg; }
            } else {
                CHECK(da.use_graph);
            }

            const uint64_t cur_uid_b = (iter % 4 == 1) ? 0 : uid++;
            auto db = ggml_sycl_graph_compat_decide(1, true, cs, &eb, cur_uid_b, fp_b0, true);
            if (db.need_scan) {
                ++scans;
                auto l = ggml_sycl_graph_compat_record_scan(1, cs, eb, cur_uid_b, fp_b0, false);
                if (l == log_t::INFO_ENABLED) { ++info_en; }
                else if (l == log_t::INFO_DISABLED) { ++info_dis; }
                else if (l == log_t::DEBUG_ENABLED || l == log_t::DEBUG_DISABLED) { ++dbg; }
            } else {
                CHECK(!db.use_graph);
            }
        }
        CHECK(scans == 2);
        CHECK(info_en == 1);
        CHECK(info_dis == 1);
        CHECK(dbg == 0);

        // Topology change on entry A triggers rescan; flip true->false logs DEBUG_DISABLED (not INFO).
        auto d_chg = ggml_sycl_graph_compat_decide(1, true, cs, &ea, uid++, fp_a_cfg, true);
        CHECK(d_chg.need_scan);
        auto l_chg = ggml_sycl_graph_compat_record_scan(1, cs, ea, uid - 1, fp_a_cfg, false);
        CHECK(l_chg == log_t::DEBUG_DISABLED);

        // Flip back false->true logs DEBUG_ENABLED (not INFO).
        auto d_chg2 = ggml_sycl_graph_compat_decide(1, true, cs, &ea, uid++, fp_a_extra, true);
        CHECK(d_chg2.need_scan);
        auto l_chg2 = ggml_sycl_graph_compat_record_scan(1, cs, ea, uid - 1, fp_a_extra, true);
        CHECK(l_chg2 == log_t::DEBUG_ENABLED);

        // Cache eviction recreates a fresh entry_state; rescans once without re-emitting INFO.
        ggml_sycl_graph_compat_entry_state ea_evicted;
        auto d_ev = ggml_sycl_graph_compat_decide(1, true, cs, &ea_evicted, uid++, fp_a0, true);
        CHECK(d_ev.need_scan);
        auto l_ev = ggml_sycl_graph_compat_record_scan(1, cs, ea_evicted, uid - 1, fp_a0, true);
        CHECK(l_ev == log_t::NONE);
    }

    // 4. Mode 2 (permanent fallback): first incompatible split disables graphs context-wide.
    {
        ggml_sycl_graph_compat_ctx_state cs;
        ggml_sycl_graph_compat_entry_state ea, eb;
        auto da = ggml_sycl_graph_compat_decide(2, true, cs, &ea, 1, fp_a0, true);
        CHECK(da.need_scan);
        CHECK(ggml_sycl_graph_compat_record_scan(2, cs, ea, 1, fp_a0, true) == log_t::INFO_ENABLED);

        auto db = ggml_sycl_graph_compat_decide(2, true, cs, &eb, 2, fp_b0, true);
        CHECK(db.need_scan);
        CHECK(ggml_sycl_graph_compat_record_scan(2, cs, eb, 2, fp_b0, false) == log_t::INFO_DISABLED);
        CHECK(cs.permanently_disabled);

        // Subsequent calls on BOTH A (even with new topology) and B never scan and return use_graph=false.
        auto da2 = ggml_sycl_graph_compat_decide(2, true, cs, &ea, 3, fp_a_cfg, true);
        CHECK(!da2.need_scan && !da2.use_graph && da2.log_kind == log_t::NONE);
        auto db2 = ggml_sycl_graph_compat_decide(2, true, cs, &eb, 4, fp_b0, true);
        CHECK(!db2.need_scan && !db2.use_graph && db2.log_kind == log_t::NONE);
    }

    // 5. Device without graph support logs INFO_DISABLED once in all modes.
    for (int mode = 0; mode <= 2; ++mode) {
        ggml_sycl_graph_compat_ctx_state cs;
        ggml_sycl_graph_compat_entry_state es;
        auto d1 = ggml_sycl_graph_compat_decide(mode, false, cs, &es, 1, fp_a0, true);
        auto d2 = ggml_sycl_graph_compat_decide(mode, false, cs, &es, 2, fp_b0, true);
        CHECK(!d1.need_scan && !d1.use_graph && d1.log_kind == log_t::INFO_DISABLED);
        CHECK(!d2.need_scan && !d2.use_graph && d2.log_kind == log_t::NONE);
    }

    // 6. Shape/op/view sensitivity: view/noop nodes (e.g. RESHAPE) and compute node dims affect fp (M2).
    {
        ggml_tensor * rsh = ggml_reshape_2d(ctx, c, 1024, 1);
        ggml_cgraph * ga_v = ggml_new_graph(ctx);
        ggml_build_forward_expand(ga_v, rsh);
        CHECK(ggml_sycl_compute_graph_topology_fp(ga, cfg0) != ggml_sycl_compute_graph_topology_fp(ga_v, cfg0));

        ggml_tensor * d = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 16);
        ggml_tensor * e = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 16);
        ggml_tensor * f = ggml_add(ctx, d, e);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, f);
        CHECK(ggml_sycl_compute_graph_topology_fp(ga, cfg0) != ggml_sycl_compute_graph_topology_fp(gf, cfg0));
    }

    // 7. Reorder post-scan fingerprint updates cache entry so call #2 hits immediately.
    {
        ggml_sycl_graph_compat_ctx_state cs;
        ggml_sycl_graph_compat_entry_state es;
        auto d1 = ggml_sycl_graph_compat_decide(1, true, cs, &es, 10, fp_a0, true);
        CHECK(d1.need_scan);
        ggml_sycl_graph_compat_record_scan(1, cs, es, 10, fp_a_extra, true);
        auto d2 = ggml_sycl_graph_compat_decide(1, true, cs, &es, 11, fp_a_extra, true);
        CHECK(!d2.need_scan && d2.use_graph);
        auto d3 = ggml_sycl_graph_compat_decide(1, true, cs, &es, 12, fp_a0, true);
        CHECK(d3.need_scan);
    }

    // 8. Negative/out-of-range modes behave like clamped 0/2.
    {
        ggml_sycl_graph_compat_ctx_state cs;
        ggml_sycl_graph_compat_entry_state ea, eb;
        auto d_neg = ggml_sycl_graph_compat_decide(-1, true, cs, &ea, 1, fp_a0, true);
        CHECK(d_neg.need_scan);
        CHECK(ggml_sycl_graph_compat_record_scan(-1, cs, ea, 1, fp_a0, true) == log_t::INFO_ENABLED);
        auto d_neg2 = ggml_sycl_graph_compat_decide(-1, true, cs, &ea, 2, fp_a0, true);
        CHECK(d_neg2.need_scan); // mode 0 semantics on fresh uid

        ggml_sycl_graph_compat_ctx_state cs2;
        auto d_hi = ggml_sycl_graph_compat_decide(9, true, cs2, &eb, 1, fp_b0, true);
        CHECK(d_hi.need_scan);
        CHECK(ggml_sycl_graph_compat_record_scan(9, cs2, eb, 1, fp_b0, false) == log_t::INFO_DISABLED);
        CHECK(cs2.permanently_disabled); // mode 2 semantics
    }

    // 9. Mode 1 records same-verdict rescan on topology change silently (NONE).
    {
        ggml_sycl_graph_compat_ctx_state cs;
        ggml_sycl_graph_compat_entry_state ea;
        ggml_sycl_graph_compat_decide(1, true, cs, &ea, 1, fp_a0, true);
        CHECK(ggml_sycl_graph_compat_record_scan(1, cs, ea, 1, fp_a0, true) == log_t::INFO_ENABLED);
        auto d2 = ggml_sycl_graph_compat_decide(1, true, cs, &ea, 2, fp_a_cfg, true);
        CHECK(d2.need_scan);
        CHECK(ggml_sycl_graph_compat_record_scan(1, cs, ea, 2, fp_a_cfg, true) == log_t::NONE);
    }

    // 10. Mode 1 preserves compatible entry B even after entry A is incompatible, and
    //     entry-local flags / op_params affect topology fingerprint.
    {
        ggml_tensor * p = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
        ggml_tensor * q = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
        ggml_tensor * r = ggml_add(ctx, p, q);
        ggml_cgraph * gr = ggml_new_graph(ctx);
        ggml_build_forward_expand(gr, r);
        const uint64_t fp_before = ggml_sycl_compute_graph_topology_fp(gr, cfg0);
        r->op_params[0] = 42;
        const uint64_t fp_after_param = ggml_sycl_compute_graph_topology_fp(gr, cfg0);
        CHECK(fp_before != fp_after_param);
        r->flags |= GGML_TENSOR_FLAG_OUTPUT;
        const uint64_t fp_after_flag = ggml_sycl_compute_graph_topology_fp(gr, cfg0);
        CHECK(fp_after_param != fp_after_flag);
    }

    // 11. L4 mutation coverage: fp == 0 first call still scans (has_verdict guard),
    //     node/source nb, source type, view_src, and src_mask all change topology_fp.
    {
        ggml_sycl_graph_compat_ctx_state cs;
        ggml_sycl_graph_compat_entry_state es;
        const auto d_zero_fp = ggml_sycl_graph_compat_decide(1, true, cs, &es, 1, 0ULL, true);
        CHECK(d_zero_fp.need_scan);
        ggml_sycl_graph_compat_record_scan(1, cs, es, 1, 0ULL, true);
        const auto d_zero_hit = ggml_sycl_graph_compat_decide(1, true, cs, &es, 2, 0ULL, true);
        CHECK(!d_zero_hit.need_scan && d_zero_hit.use_graph);

        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
        ggml_tensor * y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
        ggml_tensor * z = ggml_add(ctx, x, y);
        ggml_cgraph * gz = ggml_new_graph(ctx);
        ggml_build_forward_expand(gz, z);
        const uint64_t fp_base = ggml_sycl_compute_graph_topology_fp(gz, cfg0);

        const size_t orig_z_nb1 = z->nb[1];
        z->nb[1] *= 2;
        CHECK(ggml_sycl_compute_graph_topology_fp(gz, cfg0) != fp_base);
        z->nb[1] = orig_z_nb1;
        CHECK(ggml_sycl_compute_graph_topology_fp(gz, cfg0) == fp_base);

        const size_t orig_x_nb1 = x->nb[1];
        x->nb[1] *= 2;
        CHECK(ggml_sycl_compute_graph_topology_fp(gz, cfg0) != fp_base);
        x->nb[1] = orig_x_nb1;

        const ggml_type orig_y_type = y->type;
        y->type = GGML_TYPE_F16;
        CHECK(ggml_sycl_compute_graph_topology_fp(gz, cfg0) != fp_base);
        y->type = orig_y_type;

        z->view_src = x;
        CHECK(ggml_sycl_compute_graph_topology_fp(gz, cfg0) != fp_base);
        z->view_src = nullptr;

        ggml_tensor * extra_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
        z->src[3] = extra_src;
        const uint64_t fp_src3 = ggml_sycl_compute_graph_topology_fp(gz, cfg0);
        CHECK(fp_src3 != fp_base);
        z->src[3] = nullptr;
        z->src[4] = extra_src;
        CHECK(ggml_sycl_compute_graph_topology_fp(gz, cfg0) != fp_src3);
        z->src[4] = nullptr;
        CHECK(ggml_sycl_compute_graph_topology_fp(gz, cfg0) == fp_base);
    }

    // 12. M2 HC DAG-wiring & view/noop fingerprint sensitivity:
    //     two graphs with identical compute-node ops/shapes/types/strides differing ONLY in
    //     HC producer edges, consumer fan-out, or intermediate RESHAPE view_offs/OUTPUT get
    //     distinct fingerprints; freshly allocated equivalent graphs match deterministically.
    {
        auto build_hc_read = [](ggml_context * c, bool swap_edge, bool extra_consumer,
                                size_t rsh_view_offs, bool rsh_output, int extra_noops) -> ggml_cgraph * {
            ggml_tensor * w       = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, 1);
            ggml_tensor * streams = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, 16);
            ggml_tensor * mm      = ggml_mul_mat(c, w, streams);
            ggml_tensor * decoy   = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, 16);
            ggml_tensor * rsh     = ggml_reshape_2d(c, swap_edge ? decoy : mm, 4, 4);
            rsh->view_offs = rsh_view_offs;
            if (rsh_output) {
                rsh->flags |= GGML_TENSOR_FLAG_OUTPUT;
            }
            ggml_tensor * rn     = ggml_rms_norm(c, rsh, 1e-5f);
            ggml_tensor * norm_w = ggml_new_tensor_1d(c, GGML_TYPE_F32, 4);
            ggml_tensor * mul    = ggml_mul(c, rn, norm_w);
            ggml_cgraph * g      = ggml_new_graph(c);
            ggml_build_forward_expand(g, mm);
            for (int n = 0; n < extra_noops; ++n) {
                ggml_tensor * noop = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, 1);
                noop->op = GGML_OP_NONE;
                noop->flags |= GGML_TENSOR_FLAG_COMPUTE;
                g->nodes[g->n_nodes++] = noop;
            }
            ggml_build_forward_expand(g, mul);
            if (extra_consumer) {
                ggml_tensor * fan = ggml_reshape_2d(c, mm, 16, 1);
                g->nodes[g->n_nodes++] = fan;
            }
            return g;
        };

        ggml_init_params ip2 = { 4 * 1024 * 1024, nullptr, false };
        ggml_context * c1 = ggml_init(ip2);
        ggml_context * c2 = ggml_init(ip2);
        ggml_cgraph * g_ref       = build_hc_read(c1, false, false, 0,  false, 0);
        ggml_cgraph * g_ref_fresh = build_hc_read(c2, false, false, 0,  false, 0);
        ggml_cgraph * g_swap      = build_hc_read(c1, true,  false, 0,  false, 0);
        ggml_cgraph * g_fanout    = build_hc_read(c1, false, true,  0,  false, 0);
        ggml_cgraph * g_voffs     = build_hc_read(c1, false, false, 16, false, 0);
        ggml_cgraph * g_vout      = build_hc_read(c1, false, false, 0,  true,  0);
        ggml_cgraph * g_dist      = build_hc_read(c1, false, false, 0,  false, 1);

        const uint64_t fp_ref = ggml_sycl_compute_graph_topology_fp(g_ref, cfg0);
        CHECK(fp_ref == ggml_sycl_compute_graph_topology_fp(g_ref_fresh, cfg0));
        CHECK(fp_ref != ggml_sycl_compute_graph_topology_fp(g_swap, cfg0));
        CHECK(fp_ref != ggml_sycl_compute_graph_topology_fp(g_fanout, cfg0));
        CHECK(fp_ref != ggml_sycl_compute_graph_topology_fp(g_voffs, cfg0));
        CHECK(fp_ref != ggml_sycl_compute_graph_topology_fp(g_vout, cfg0));
        CHECK(fp_ref != ggml_sycl_compute_graph_topology_fp(g_dist, cfg0));

        ggml_free(c2);
        ggml_free(c1);
    }

    // 13. M3 fallback invalidation simulation: flipping a cached compatible entry to false
    //     on record/replay exception disables graph reuse for that topology in Mode 1 and
    //     permanently disables graphs in Mode 2.
    {
        ggml_sycl_graph_compat_ctx_state cs1;
        ggml_sycl_graph_compat_entry_state e1;
        ggml_sycl_graph_compat_decide(1, true, cs1, &e1, 1, fp_a0, true);
        ggml_sycl_graph_compat_record_scan(1, cs1, e1, 1, fp_a0, true);
        ggml_sycl_graph_compat_record_scan(1, cs1, e1, 2, fp_a0, false);
        const auto d_after = ggml_sycl_graph_compat_decide(1, true, cs1, &e1, 3, fp_a0, true);
        CHECK(!d_after.need_scan && !d_after.use_graph);

        ggml_sycl_graph_compat_ctx_state cs2;
        ggml_sycl_graph_compat_entry_state e2;
        ggml_sycl_graph_compat_decide(2, true, cs2, &e2, 1, fp_a0, true);
        ggml_sycl_graph_compat_record_scan(2, cs2, e2, 1, fp_a0, true);
        ggml_sycl_graph_compat_record_scan(2, cs2, e2, 2, fp_a0, false);
        CHECK(cs2.permanently_disabled);
    }

    // 14. R4 mutation coverage:
    //     - ggml_sycl_topo_id_table::grow_rehash() and reset() with >64 nodes & externals
    //     - two-in-graph-producer swap (mm0 vs mm1 with identical shapes/types/strides)
    //     - external ID #1 vs in-graph node index 0 disjointness
    //     - isolated view_src, src[0], n->op, n->type, n->ne, s->ne, !is_compute, slot reorder, trailing null
    {
        ggml_init_params ip3 = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * c1 = ggml_init(ip3);
        ggml_context * c2 = ggml_init(ip3);

        // 14a. grow_rehash() + reset() across high-node graphs (forces multiple rehashes past initial cap)
        auto build_large = [](ggml_context * c, bool flip_late_edge) -> ggml_cgraph * {
            ggml_cgraph * g = ggml_new_graph_custom(c, 512, false);
            ggml_tensor * prev = ggml_new_tensor_2d(c, GGML_TYPE_F32, 16, 4);
            ggml_tensor * chain[80];
            for (int i = 0; i < 80; ++i) {
                ggml_tensor * ext = ggml_new_tensor_2d(c, GGML_TYPE_F32, 16, 4);
                ggml_tensor * rhs = (flip_late_edge && i == 79) ? chain[0] : ext;
                chain[i] = ggml_add(c, prev, rhs);
                g->nodes[g->n_nodes++] = chain[i];
                prev = chain[i];
            }
            return g;
        };
        ggml_cgraph * gl1 = build_large(c1, false);
        ggml_cgraph * gl2 = build_large(c2, false);
        ggml_cgraph * gl_flip = build_large(c1, true);
        // Exercise direct table grow_rehash() with small initial cap
        {
            ggml_sycl_topo_id_table tbl;
            tbl.reset(4); // cap=64, rehash threshold at used=43
            ggml_tensor * dummy[128] = {};
            for (int i = 0; i < 128; ++i) {
                dummy[i] = ggml_new_tensor_1d(c1, GGML_TYPE_F32, 4);
                tbl.register_node(dummy[i], static_cast<uint64_t>(i));
            }
            CHECK(tbl.slots.size() >= 256);
            CHECK(tbl.used == 128);
            for (int i = 0; i < 128; ++i) {
                CHECK(tbl.resolve(dummy[i]) == ((static_cast<uint64_t>(i) + 1ULL) << 1));
            }
            ggml_tensor * ext_a = ggml_new_tensor_1d(c1, GGML_TYPE_F32, 4);
            CHECK((tbl.resolve(ext_a) & 1ULL) == 1ULL);
            // Reset must zero used while preserving allocated capacity
            const size_t cap_before = tbl.slots.size();
            tbl.reset(4);
            CHECK(tbl.used == 0);
            CHECK(tbl.slots.size() == cap_before);
            CHECK(tbl.resolve(dummy[0]) == 3ULL); // first external after reset
        }
        const uint64_t fp_gl1 = ggml_sycl_compute_graph_topology_fp(gl1, cfg0);
        CHECK(fp_gl1 == ggml_sycl_compute_graph_topology_fp(gl2, cfg0));
        CHECK(fp_gl1 != ggml_sycl_compute_graph_topology_fp(gl_flip, cfg0));

        // 14b. Two-in-graph-producer swap (mm0 vs mm1 with identical shape/type/strides/op_params)
        {
            ggml_tensor * w0 = ggml_new_tensor_2d(c1, GGML_TYPE_F32, 4, 1);
            ggml_tensor * s0 = ggml_new_tensor_2d(c1, GGML_TYPE_F32, 4, 16);
            ggml_tensor * mm0 = ggml_mul_mat(c1, w0, s0);
            ggml_tensor * mm1 = ggml_mul_mat(c1, w0, s0);
            ggml_tensor * rsh0 = ggml_reshape_2d(c1, mm0, 4, 4);
            ggml_cgraph * g2 = ggml_new_graph(c1);
            g2->nodes[g2->n_nodes++] = mm0;
            g2->nodes[g2->n_nodes++] = mm1;
            g2->nodes[g2->n_nodes++] = rsh0;
            const uint64_t fp_mm0 = ggml_sycl_compute_graph_topology_fp(g2, cfg0);

            // Swap both view_src and src[0] from mm0 to mm1
            rsh0->view_src = mm1;
            rsh0->src[0]   = mm1;
            const uint64_t fp_mm1 = ggml_sycl_compute_graph_topology_fp(g2, cfg0);
            CHECK(fp_mm0 != fp_mm1);

            // Isolated view_src swap (src[0] stays mm0)
            rsh0->src[0] = mm0;
            const uint64_t fp_vsrc_only = ggml_sycl_compute_graph_topology_fp(g2, cfg0);
            CHECK(fp_mm0 != fp_vsrc_only);

            // Isolated src[0] swap (view_src stays mm0)
            rsh0->view_src = mm0;
            rsh0->src[0]   = mm1;
            const uint64_t fp_src0_only = ggml_sycl_compute_graph_topology_fp(g2, cfg0);
            CHECK(fp_mm0 != fp_src0_only);
        }

        // 14c. Disjointness of in-graph node index 0 vs first external tensor ID #1
        {
            ggml_tensor * t0 = ggml_new_tensor_2d(c1, GGML_TYPE_F32, 8, 2);
            ggml_tensor * t1 = ggml_new_tensor_2d(c1, GGML_TYPE_F32, 8, 2);
            ggml_tensor * n0 = ggml_add(c1, t0, t1);
            ggml_tensor * ext0 = ggml_new_tensor_2d(c1, GGML_TYPE_F32, 8, 2);
            ggml_tensor * consumer = ggml_add(c1, n0, t1);
            ggml_cgraph * gd = ggml_new_graph(c1);
            gd->nodes[gd->n_nodes++] = n0;
            gd->nodes[gd->n_nodes++] = consumer;
            const uint64_t fp_node = ggml_sycl_compute_graph_topology_fp(gd, cfg0);
            consumer->src[0] = ext0;
            const uint64_t fp_ext = ggml_sycl_compute_graph_topology_fp(gd, cfg0);
            CHECK(fp_node != fp_ext);

            // Direct tag-bit verification on ggml_sycl_topo_id_table
            ggml_sycl_topo_id_table t;
            t.reset(64);
            t.register_node(n0, 0);
            const uint64_t id_node0 = t.resolve(n0);
            const uint64_t id_ext1  = t.resolve(ext0);
            CHECK((id_node0 & 1ULL) == 0ULL && id_node0 == 2ULL);
            CHECK((id_ext1  & 1ULL) == 1ULL && id_ext1  == 3ULL);
            CHECK(id_node0 != id_ext1);
        }

        // 14d. Isolated field mutations: !is_compute, slot index order, n->op, n->type, n->ne, s->ne, trailing null
        {
            ggml_tensor * u = ggml_new_tensor_2d(c1, GGML_TYPE_F32, 8, 2);
            ggml_tensor * v = ggml_new_tensor_2d(c1, GGML_TYPE_F32, 8, 2);
            ggml_tensor * n_a = ggml_add(c1, u, v);
            ggml_tensor * n_b = ggml_add(c1, u, v);
            n_a->flags |= GGML_TENSOR_FLAG_COMPUTE;
            n_b->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_cgraph * gi = ggml_new_graph(c1);
            gi->nodes[gi->n_nodes++] = n_a;
            gi->nodes[gi->n_nodes++] = n_b;
            const uint64_t fp_i0 = ggml_sycl_compute_graph_topology_fp(gi, cfg0);

            // !is_compute toggle
            const int32_t orig_flags = n_a->flags;
            n_a->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            CHECK(ggml_sycl_compute_graph_topology_fp(gi, cfg0) != fp_i0);
            n_a->flags = orig_flags;

            // Swap node slot order (same node count, same tensors with distinct op_params)
            n_a->op_params[0] = 1;
            n_b->op_params[0] = 2;
            const uint64_t fp_ab = ggml_sycl_compute_graph_topology_fp(gi, cfg0);
            std::swap(gi->nodes[0], gi->nodes[1]);
            CHECK(ggml_sycl_compute_graph_topology_fp(gi, cfg0) != fp_ab);
            std::swap(gi->nodes[0], gi->nodes[1]);
            n_a->op_params[0] = 0;
            n_b->op_params[0] = 0;

            // Isolated n->op flip
            const ggml_op orig_op = n_a->op;
            n_a->op = GGML_OP_MUL;
            CHECK(ggml_sycl_compute_graph_topology_fp(gi, cfg0) != fp_i0);
            n_a->op = orig_op;

            // Isolated n->type flip (nb unchanged)
            const ggml_type orig_nt = n_a->type;
            n_a->type = GGML_TYPE_F16;
            CHECK(ggml_sycl_compute_graph_topology_fp(gi, cfg0) != fp_i0);
            n_a->type = orig_nt;

            // Isolated n->ne[0] flip (nb unchanged)
            const int64_t orig_nne0 = n_a->ne[0];
            n_a->ne[0] = 4;
            CHECK(ggml_sycl_compute_graph_topology_fp(gi, cfg0) != fp_i0);
            n_a->ne[0] = orig_nne0;

            // Isolated s->ne[0] flip (nb unchanged)
            const int64_t orig_sne0 = u->ne[0];
            u->ne[0] = 4;
            CHECK(ggml_sycl_compute_graph_topology_fp(gi, cfg0) != fp_i0);
            u->ne[0] = orig_sne0;

            // Trailing nullptr slot changes n_nodes
            gi->nodes[gi->n_nodes++] = nullptr;
            CHECK(ggml_sycl_compute_graph_topology_fp(gi, cfg0) != fp_i0);
            gi->n_nodes--;
            CHECK(ggml_sycl_compute_graph_topology_fp(gi, cfg0) == fp_i0);
        }

        ggml_free(c2);
        ggml_free(c1);
    }

    // 15. R1 exception-safe recording unwind state machine (ggml_sycl_graph_record_with_unwind)
    {
        struct fake_sycl_ex : std::exception {
            const char * msg;
            explicit fake_sycl_ex(const char * m) : msg(m) {}
            const char * what() const noexcept override { return msg; }
        };

        int begins = 0, bodies = 0, ends = 0, unwinds = 0, logs = 0;
        auto reset_cnt = [&]() { begins = bodies = ends = unwinds = logs = 0; };

        // 15a. Happy path
        reset_cnt();
        CHECK(ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
            [&]() { ++begins; }, [&]() { ++bodies; }, [&]() { ++ends; }, [&]() { ++unwinds; },
            [&](const char *) { ++logs; }) == true);
        CHECK(begins == 1 && bodies == 1 && ends == 1 && unwinds == 0 && logs == 0);

        // 15b. SyclEx before recording begins: caught, no end_unwind
        reset_cnt();
        CHECK(ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
            [&]() { ++begins; throw fake_sycl_ex("begin"); }, [&]() { ++bodies; },
            [&]() { ++ends; }, [&]() { ++unwinds; }, [&](const char *) { ++logs; }) == false);
        CHECK(begins == 1 && bodies == 0 && ends == 0 && unwinds == 0 && logs == 1);

        // 15c. SyclEx during recording: caught, end_unwind called once
        reset_cnt();
        CHECK(ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
            [&]() { ++begins; }, [&]() { ++bodies; throw fake_sycl_ex("body"); },
            [&]() { ++ends; }, [&]() { ++unwinds; }, [&](const char *) { ++logs; }) == false);
        CHECK(begins == 1 && bodies == 1 && ends == 0 && unwinds == 1 && logs == 1);

        // 15d. std::exception (e.g. dnnl::error) before recording begins: MUST propagate
        reset_cnt();
        bool caught_outer = false;
        try {
            ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
                [&]() { ++begins; throw std::runtime_error("outside"); }, [&]() { ++bodies; },
                [&]() { ++ends; }, [&]() { ++unwinds; }, [&](const char *) { ++logs; });
        } catch (std::runtime_error const &) {
            caught_outer = true;
        }
        CHECK(caught_outer && unwinds == 0 && logs == 0);

        // 15e. std::exception during recording: caught, end_unwind called once
        reset_cnt();
        CHECK(ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
            [&]() { ++begins; }, [&]() { ++bodies; throw std::runtime_error("dnnl"); },
            [&]() { ++ends; }, [&]() { ++unwinds; }, [&](const char *) { ++logs; }) == false);
        CHECK(begins == 1 && bodies == 1 && ends == 0 && unwinds == 1 && logs == 1);

        // 15f. Unknown exception before recording begins: MUST propagate
        reset_cnt();
        caught_outer = false;
        try {
            ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
                [&]() { ++begins; throw 42; }, [&]() { ++bodies; },
                [&]() { ++ends; }, [&]() { ++unwinds; }, [&](const char *) { ++logs; });
        } catch (int v) {
            caught_outer = (v == 42);
        }
        CHECK(caught_outer && unwinds == 0 && logs == 0);

        // 15g. Unknown exception during recording: caught, end_unwind called once
        reset_cnt();
        CHECK(ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
            [&]() { ++begins; }, [&]() { ++bodies; throw 42; },
            [&]() { ++ends; }, [&]() { ++unwinds; }, [&](const char *) { ++logs; }) == false);
        CHECK(begins == 1 && bodies == 1 && ends == 0 && unwinds == 1 && logs == 1);

        // 15h. Exception thrown inside end_fn: does NOT double-call end_unwind
        reset_cnt();
        CHECK(ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
            [&]() { ++begins; }, [&]() { ++bodies; },
            [&]() { ++ends; throw std::runtime_error("end"); }, [&]() { ++unwinds; },
            [&](const char *) { ++logs; }) == false);
        CHECK(begins == 1 && bodies == 1 && ends == 1 && unwinds == 0 && logs == 1);

        // 15i. Exception thrown inside end_unwind itself is swallowed safely
        reset_cnt();
        CHECK(ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
            [&]() { ++begins; }, [&]() { ++bodies; throw std::runtime_error("body"); },
            [&]() { ++ends; }, [&]() { ++unwinds; throw 99; },
            [&](const char *) { ++logs; }) == false);
        CHECK(begins == 1 && bodies == 1 && ends == 0 && unwinds == 1 && logs == 1);

        // Mode 0 propagates non-SYCL body errors without an explicit unwind.
        reset_cnt();
        caught_outer = false;
        try {
            ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
                [&]() { ++begins; }, [&]() { ++bodies; throw std::runtime_error("body"); },
                [&]() { ++ends; }, [&]() { ++unwinds; }, [&](const char *) { ++logs; }, true);
        } catch (const std::runtime_error &) {
            caught_outer = true;
        }
        CHECK(caught_outer && begins == 1 && bodies == 1 && ends == 0 && unwinds == 0 && logs == 0);

        // Mode 0 retries end on a SYCL error and leaves the legacy fallback to the caller.
        reset_cnt();
        caught_outer = false;
        try {
            ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
                [&]() { ++begins; }, [&]() { ++bodies; },
                [&]() { ++ends; throw fake_sycl_ex("end"); }, [&]() { ++unwinds; throw fake_sycl_ex("unwind"); },
                [&](const char *) { ++logs; }, true);
        } catch (const fake_sycl_ex & e) {
            caught_outer = std::strcmp(e.what(), "end") == 0;
        }
        CHECK(caught_outer && begins == 1 && bodies == 1 && ends == 1 && unwinds == 1 && logs == 0);

        // Mode 0 propagates an unknown body error too.
        reset_cnt();
        caught_outer = false;
        try {
            ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
                [&]() { ++begins; }, [&]() { ++bodies; throw 42; },
                [&]() { ++ends; }, [&]() { ++unwinds; }, [&](const char *) { ++logs; }, true);
        } catch (int v) {
            caught_outer = (v == 42);
        }
        CHECK(caught_outer && begins == 1 && bodies == 1 && ends == 0 && unwinds == 0 && logs == 0);

        // The recovering flag is set only around a recoverable body, and always restored.
        for (bool legacy : { false, true }) {
            bool in_begin = true, in_body = legacy, in_end = true;
            CHECK(ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
                [&]() { in_begin = ggml_sycl_graph_recovering; },
                [&]() { in_body = ggml_sycl_graph_recovering; },
                [&]() { in_end = ggml_sycl_graph_recovering; },
                [&]() {}, [&](const char *) {}, legacy));
            CHECK(!in_begin && in_body == !legacy && !in_end && !ggml_sycl_graph_recovering);
        }
        CHECK(!ggml_sycl_graph_record_with_unwind<fake_sycl_ex>(
            [&]() {}, [&]() { throw fake_sycl_ex("body"); }, [&]() {},
            [&]() { CHECK(!ggml_sycl_graph_recovering); }, [&](const char *) {}));
        CHECK(!ggml_sycl_graph_recovering);

        // A fatal handler rethrows only while recovering.
        auto handled = [](bool recovering) {
            const ggml_sycl_graph_recovering_scope scope(recovering);
            try {
                try {
                    throw fake_sycl_ex("op");
                } catch (const fake_sycl_ex &) {
                    GGML_SYCL_RETHROW_IF_RECOVERING();
                }
            } catch (const fake_sycl_ex &) {
                return false;
            }
            return true;
        };
        CHECK(handled(false));
        CHECK(!handled(true));
        CHECK(!ggml_sycl_graph_recovering);
    }

    // 16. Flag-0 (GGML_SYCL_GRAPH_COMPAT_CACHE=0) legacy identity check
    {
        CHECK(ggml_sycl_graph_compat_clamp_mode(0) == 0);
        ggml_sycl_graph_compat_ctx_state cs0;
        ggml_sycl_graph_compat_entry_state es0;

        // First call with uid=101 scans even when topo_fp=0.
        auto d0 = ggml_sycl_graph_compat_decide(0, true, cs0, &es0, 101, 0, true);
        CHECK(d0.need_scan && d0.log_kind == ggml_sycl_graph_compat_log_kind::NONE);
        auto l0 = ggml_sycl_graph_compat_record_scan(0, cs0, es0, 101, 0x1111ULL, true);
        CHECK(l0 == ggml_sycl_graph_compat_log_kind::INFO_ENABLED);
        CHECK(cs0.legacy_compatible && !cs0.permanently_disabled);

        // Mode 0 ignores topo_fp: same uid with different topo_fp (and topo_fp=0) hits cache.
        auto d1 = ggml_sycl_graph_compat_decide(0, true, cs0, &es0, 101, 0x9999ULL, true);
        CHECK(!d1.need_scan && d1.use_graph);
        auto d2 = ggml_sycl_graph_compat_decide(0, true, cs0, &es0, 101, 0, true);
        CHECK(!d2.need_scan && d2.use_graph);

        // Mode 0 always rescans when cgraph_uid == 0.
        auto d3 = ggml_sycl_graph_compat_decide(0, true, cs0, &es0, 0, 0x1111ULL, true);
        CHECK(d3.need_scan);

        // Mode 0 never sets permanently_disabled on failure and keeps legacy INFO flip behavior.
        auto l1 = ggml_sycl_graph_compat_record_scan(0, cs0, es0, 102, 0x2222ULL, false);
        CHECK(l1 == ggml_sycl_graph_compat_log_kind::INFO_DISABLED);
        CHECK(!cs0.legacy_compatible && !cs0.permanently_disabled);
        auto l2 = ggml_sycl_graph_compat_record_scan(0, cs0, es0, 103, 0x3333ULL, false);
        CHECK(l2 == ggml_sycl_graph_compat_log_kind::NONE);
        CHECK(!cs0.permanently_disabled);
        auto l3 = ggml_sycl_graph_compat_record_scan(0, cs0, es0, 104, 0x4444ULL, true);
        CHECK(l3 == ggml_sycl_graph_compat_log_kind::INFO_ENABLED);
        CHECK(cs0.legacy_compatible && !cs0.permanently_disabled);
    }

    ggml_free(ctx);
}

int main() {
    test_hc_write_ordering_and_adjacency();
    test_hc_read_rms_norm_positive();
    test_hc_read_rms_norm_negative_guards();
    test_hc_read_rms_norm_numerical_sweep();
    test_f32_to_f16_rte_exact();
    test_sycl_graph_shape_key();
    test_sycl_graph_lru_cache();
    test_sycl_graph_update_invalidation();
    test_hc_read_above_onednn_threshold_and_f16_w();
    test_sycl_graph_compat_cache();

    std::printf("test-hc-fusion: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
