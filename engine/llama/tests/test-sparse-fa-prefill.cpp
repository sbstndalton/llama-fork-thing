// GGML_SYCL_SPARSE_FA_PREFILL: the index arithmetic that the kernels use (fattn-sparse-plan.hpp), run on the CPU.
//  1. switch and limits, 2. the plan stays inside its scratch and covers every row, 3. every output is computed once,
//  4. attention over the tile lists, driven by the same functions, equals GGML_OP_FLASH_ATTN_EXT of the CPU backend.
// The ESIMD arithmetic itself needs a card: test-backend-ops -o FLASH_ATTN_EXT with the switch set.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "fattn-sparse-plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int n_checks = 0;
static int n_failed = 0;

#define CHECK(c, ...) do { ++n_checks; if (!(c)) { if (++n_failed <= 20) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static void test_switch() {
    CHECK(!ggml_sycl_sparse_fa_pp_parse_on(nullptr), "unset must be off");
    for (const char * e : {"", "0", "-1", "off"}) { CHECK(!ggml_sycl_sparse_fa_pp_parse_on(e), "'%s' must be off", e); }
    CHECK(ggml_sycl_sparse_fa_pp_parse_on("1"), "1 must be on");
    CHECK(ggml_sycl_sparse_fa_pp_parse_min_kv(nullptr) == 32768, "default");
    CHECK(ggml_sycl_sparse_fa_pp_parse_min_kv("0") == 32768, "0 = default");
    CHECK(ggml_sycl_sparse_fa_pp_parse_min_kv("100") == 4096, "floor");
    CHECK(ggml_sycl_sparse_fa_pp_parse_min_kv("65536") == 65536, "value");

    // rows, cells, hint, row cap of the decode path, min cells
    CHECK( ggml_sycl_sparse_fa_pp_wanted( 512, 131072, 2051, 16, 32768), "prompt");
    CHECK( ggml_sycl_sparse_fa_pp_wanted(  64,  32768, 2051, 16, 32768), "smallest");
    CHECK(!ggml_sycl_sparse_fa_pp_wanted(  63, 131072, 2051, 16, 32768), "short batch stays dense");
    CHECK(!ggml_sycl_sparse_fa_pp_wanted(   1, 131072, 2051, 16, 32768), "decode");
    CHECK(!ggml_sycl_sparse_fa_pp_wanted(  16, 131072, 2051, 16, 32768), "draft verify");
    CHECK(!ggml_sycl_sparse_fa_pp_wanted( 100, 131072, 2051, 128, 32768), "rows of the decode path");
    CHECK(!ggml_sycl_sparse_fa_pp_wanted( 512,  32767, 2051, 16, 32768), "short chat");
    CHECK(!ggml_sycl_sparse_fa_pp_wanted( 512, 131072,    0, 16, 32768), "no selection");
    CHECK(!ggml_sycl_sparse_fa_pp_wanted( 512,   8000, 4001, 16,  4096), "selection is most of the cache");
}

static void test_plan() {
    for (int64_t n_kv : {4096, 32768, 33000, 131072, 180224, 262144, 1048576, 8388608}) {
        for (int64_t n_q : {64, 65, 77, 95, 96, 511, 512, 1024, 2048}) {
            const auto p = ggml_sycl_sparse_fa_pp_make_plan(n_q, n_kv);
            const int64_t bytes = p.chunk_tiles * ggml_sycl_sparse_fa_pp_tile_bytes(n_kv, p.n_blk);
            CHECK(p.chunk_tiles >= 1 && p.chunk_tiles <= p.n_tiles, "chunk %lld", (long long) p.chunk_tiles);
            CHECK(bytes <= 24LL*1024*1024 || p.chunk_tiles == 1, "scratch %lld", (long long) bytes);
            CHECK(p.n_blk * SPARSE_FA_PP_SCAN_BLK >= n_kv && (p.n_blk - 1) * SPARSE_FA_PP_SCAN_BLK < n_kv, "blocks");
            // what the kernels allocate per tile
            CHECK(ggml_sycl_sparse_fa_pp_tile_bytes(n_kv, p.n_blk) == n_kv*4 + 4 + p.n_blk*4 + p.n_blk*256, "tile bytes");
            CHECK(p.n_tiles * SPARSE_FA_PP_BQ >= n_q && (p.n_tiles - 1) * SPARSE_FA_PP_BQ < n_q, "tiles");
        }
    }
}

static void test_scan() {
    std::mt19937 rng(1);
    for (int64_t n_kv : {1, 2, 3, 4, 5, 1023, 1024, 1025}) {
        std::vector<uint8_t> live(3 * n_kv);
        for (auto & x : live) { x = rng() % 5 == 0; }
        for (int64_t base = 0; base < n_kv + 8; base += 4) {
            const uint32_t m = ggml_sycl_sparse_fa_pp_scan(base, n_kv, 3, [&](int64_t r, int64_t i) {
                CHECK(i < n_kv, "read past the mask");
                return live[r * n_kv + std::min(i, n_kv - 1)] != 0;
            });
            for (int j = 0; j < 4; ++j) {
                const int64_t i = base + j;
                const bool want = i < n_kv && (live[i] || live[n_kv + i] || live[2 * n_kv + i]);
                CHECK(((m >> j) & 1u) == (want ? 1u : 0u), "cell %lld of %lld", (long long) i, (long long) n_kv);
            }
        }
    }
}

// chunks x groups x items: each (head, row) once, inside its tile, and inside the mask rows its group shares
static void test_map() {
    for (int wg : {16, 32}) {
        for (int gqa : {1, 2, 3, 6, 8, 12, 16, 32}) {
            for (int hkv : {1, 2, 4}) {
                for (int64_t n_q : {64, 77, 100, 512}) {
                    const int64_t n_kv = 1048576; // several chunks
                    const auto p = ggml_sycl_sparse_fa_pp_make_plan(n_q, n_kv);
                    const auto g = ggml_sycl_sparse_fa_pp_make_grid(wg, gqa);
                    std::vector<int> seen(n_q * hkv * gqa, 0);
                    for (int64_t t0 = 0; t0 < p.n_tiles; t0 += p.chunk_tiles) {
                        const int64_t nt    = std::min(p.chunk_tiles, p.n_tiles - t0);
                        const int64_t q_off = t0 * SPARSE_FA_PP_BQ;
                        const int64_t nqc   = std::min(nt * SPARSE_FA_PP_BQ, n_q - q_off);
                        for (int gr = 0; gr < hkv * nt * g.n_wg_per_kv; ++gr) {
                            for (int l = 0; l < wg; ++l) {
                                const auto it = ggml_sycl_sparse_fa_pp_map(g, gqa, (int) nt, (int) q_off, (int) nqc, gr, l);
                                CHECK(it.tile >= 0 && it.tile < nt && it.hkv >= 0 && it.hkv < hkv, "tile/head");
                                CHECK(it.q_wg_rows > 0, "mask rows");
                                if (!it.active) { continue; }
                                CHECK(it.h / gqa == it.hkv, "query head %d reads K/V head %d", it.h, it.hkv);
                                for (int r = 0; r < SPARSE_FA_PP_RQ; ++r) {
                                    const int q = it.q_base + r;
                                    if (q >= it.q_tile_end) { break; }
                                    CHECK((q - q_off) / SPARSE_FA_PP_BQ == it.tile, "row %d in tile %d", q, it.tile);
                                    CHECK(q >= it.q_wg_start && q < it.q_wg_start + it.q_wg_rows, "row outside the shared mask");
                                    if (q < n_q && it.h < hkv * gqa) { seen[q * hkv * gqa + it.h]++; }
                                    else { CHECK(false, "output out of range"); }
                                }
                            }
                        }
                    }
                    CHECK(std::all_of(seen.begin(), seen.end(), [](int x) { return x == 1; }), "wg %d gqa %d hkv %d n_q %d: not once each", wg, gqa, hkv, (int) n_q);
                }
            }
        }
    }
}

static void test_attention(ggml_type type, int64_t D, int64_t n_kv, int64_t n_q, int64_t n_sel, int gqa, double max_err) {
    const int64_t Hkv = 2, H = Hkv * gqa;
    ggml_init_params ip = { (size_t) 1 << 30, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, n_q, H);
    ggml_tensor * k = ggml_new_tensor_3d(ctx, type, D, n_kv, Hkv);
    ggml_tensor * v = ggml_new_tensor_3d(ctx, type, D, n_kv, Hkv);
    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_q);

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < ggml_nelements(q); ++i) { ((float *) q->data)[i] = nd(rng); }
    std::vector<float> kf(D * n_kv * Hkv), vf(D * n_kv * Hkv);
    for (auto & x : kf) { x = nd(rng); }
    for (auto & x : vf) { x = nd(rng); }
    ggml_quantize_chunk(type, kf.data(), k->data, 0, n_kv * Hkv, D, nullptr);
    ggml_quantize_chunk(type, vf.data(), v->data, 0, n_kv * Hkv, D, nullptr);
    // what the cache holds
    if (type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) k->data, kf.data(), kf.size());
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) v->data, vf.data(), vf.size());
    } else {
        ggml_get_type_traits(type)->to_float(k->data, kf.data(), kf.size());
        ggml_get_type_traits(type)->to_float(v->data, vf.data(), vf.size());
    }
    // neighbouring rows share part of their selection, the last cell and row 5 (sees nothing) are edge cases
    ggml_fp16_t * mask = (ggml_fp16_t *) m->data;
    const ggml_fp16_t inf = ggml_fp32_to_fp16(-INFINITY), zero = ggml_fp32_to_fp16(0.0f);
    std::fill(mask, mask + n_kv * n_q, inf);
    for (int64_t r = 0; r < n_q; ++r) {
        if (r == 5) { continue; }
        std::mt19937 shared(100 + r / 8);
        for (int64_t s = 0; s < n_sel; ++s) { mask[r * n_kv + ((s % 2 ? rng() : shared()) % n_kv)] = zero; }
        mask[r * n_kv + n_kv - 1] = zero;
    }

    const float scale = 1.0f / std::sqrt((float) D);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(out, (int32_t) n_sel + 1);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, 6);

    // the tile lists, as sparse_fa_pp_compact writes them, then the work-items of the kernel
    const auto p = ggml_sycl_sparse_fa_pp_make_plan(n_q, n_kv);
    const auto g = ggml_sycl_sparse_fa_pp_make_grid(32, gqa);
    std::vector<float> res(D * H * n_q, NAN);
    for (int64_t t0 = 0; t0 < p.n_tiles; t0 += p.chunk_tiles) {
        const int64_t nt = std::min(p.chunk_tiles, p.n_tiles - t0), q_off = t0 * SPARSE_FA_PP_BQ;
        const int64_t nqc = std::min(nt * SPARSE_FA_PP_BQ, n_q - q_off);
        std::vector<std::vector<int32_t>> cells(nt);
        for (int64_t t = 0; t < nt; ++t) {
            const int64_t q0 = q_off + t * SPARSE_FA_PP_BQ, bq = std::min(SPARSE_FA_PP_BQ, n_q - q0);
            for (int64_t base = 0; base < p.n_blk * SPARSE_FA_PP_SCAN_BLK; base += SPARSE_FA_PP_SCAN_PER) {
                const uint32_t b = ggml_sycl_sparse_fa_pp_scan(base, n_kv, bq, [&](int64_t r, int64_t i) { return mask[(q0 + r) * n_kv + i] != inf; });
                for (int j = 0; j < 4; ++j) { if (b & (1u << j)) { cells[t].push_back((int32_t) (base + j)); } }
            }
        }
        for (int gr = 0; gr < Hkv * nt * g.n_wg_per_kv; ++gr) {
            for (int l = 0; l < g.wg; ++l) {
                const auto it = ggml_sycl_sparse_fa_pp_map(g, gqa, (int) nt, (int) q_off, (int) nqc, gr, l);
                if (!it.active) { continue; }
                for (int64_t r = it.q_base; r < std::min<int64_t>(it.q_base + SPARSE_FA_PP_RQ, it.q_tile_end); ++r) {
                    const float * qr = (const float *) q->data + (it.h * n_q + r) * D;
                    std::vector<double> o(D, 0.0);
                    double mx = -1e30, sum = 0.0;
                    for (int32_t c : cells[it.tile]) {
                        if (mask[r * n_kv + c] == inf) { continue; }
                        const float * kr = kf.data() + (it.hkv * n_kv + c) * D;
                        const float * vr = vf.data() + (it.hkv * n_kv + c) * D;
                        double s = 0.0;
                        for (int64_t d = 0; d < D; ++d) { s += (double) qr[d] * kr[d]; }
                        s *= scale;
                        if (s > mx) { const double a = std::exp(mx - s); sum *= a; for (auto & x : o) { x *= a; } mx = s; }
                        const double e = std::exp(s - mx);
                        sum += e;
                        for (int64_t d = 0; d < D; ++d) { o[d] += e * vr[d]; }
                    }
                    for (int64_t d = 0; d < D; ++d) { res[(r * H + it.h) * D + d] = sum > 0.0 ? (float) (o[d] / sum) : 0.0f; }
                }
            }
        }
    }
    const float * ref = (const float *) out->data;
    double num = 0.0, den = 0.0;
    int64_t bad = 0;
    for (size_t i = 0; i < res.size(); ++i) {
        const int64_t row = (int64_t) i / (D * H);
        if (row == 5) { bad += res[i] != 0.0f; continue; } // sees nothing: zeros, as oneDNN's inf_as_zero softmax gives
        if (!std::isfinite(res[i])) { ++bad; continue; }
        num += (res[i] - ref[i]) * (double) (res[i] - ref[i]);
        den += ref[i] * (double) ref[i];
    }
    printf("  %s D=%d n_kv=%d n_q=%d: error %.2e (limit %.0e)\n", ggml_type_name(type), (int) D, (int) n_kv, (int) n_q, num / den, max_err);
    CHECK(bad == 0 && num / den < max_err, "attention differs: %.3e, %lld bad", num / den, (long long) bad);
    ggml_free(ctx);
}

int main() {
    test_switch();
    test_plan();
    test_scan();
    test_map();
    test_attention(GGML_TYPE_F16,  256, 32768, 77, 400, 8, 1e-6);
    test_attention(GGML_TYPE_F16,  128, 33001, 64, 300, 3, 1e-6);
    test_attention(GGML_TYPE_Q8_0, 256, 33001, 100, 400, 8, 5e-4); // the CPU op rounds the query to q8_0 as well
    printf("test-sparse-fa-prefill: %d checks, %d failed\n", n_checks, n_failed);
    return n_failed ? 1 : 0;
}
