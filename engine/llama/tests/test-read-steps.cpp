// GGML_SYCL_READ_MMID, _HC_POST, _MOE_SUM: faster steps for prompt ubatches with the same result, bit for bit.
//   test-read-steps        the logic shared with the kernels (read-steps.hpp), on the CPU
//   test-read-steps gpu    on every SYCL card: each step on and off in one process, all bytes compared, and a count that
//                          proves the new path ran from 64 tokens on and never below (decode, draft verify)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "read-steps.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static int n_checks = 0;
static int n_failed = 0;

#define CHECK(c, ...) do { ++n_checks; if (!(c)) { if (++n_failed <= 20) { printf("FAIL line %d: ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static void test_switches() {
    CHECK(ggml_sycl_read_steps_parse(nullptr, nullptr, nullptr) == 0, "all off when unset");
    CHECK(ggml_sycl_read_steps_parse("0", "", "off") == 0, "all off");
    CHECK(ggml_sycl_read_steps_parse("1", nullptr, nullptr) == GGML_SYCL_READ_MMID, "mmid alone");
    CHECK(ggml_sycl_read_steps_parse(nullptr, "1", nullptr) == GGML_SYCL_READ_HC_POST, "hc_post alone");
    CHECK(ggml_sycl_read_steps_parse(nullptr, nullptr, "1") == GGML_SYCL_READ_MOE_SUM, "moe sum alone");
    for (ggml_sycl_read_step s : {GGML_SYCL_READ_MMID, GGML_SYCL_READ_HC_POST, GGML_SYCL_READ_MOE_SUM}) {
        for (int64_t n : {1, 2, 8, 16, 26, 63}) { CHECK(!ggml_sycl_read_step_wanted(7, s, n), "%d tokens keep their path", (int) n); }
        for (int64_t n : {64, 512})             { CHECK( ggml_sycl_read_step_wanted(7, s, n), "%d tokens", (int) n); }
        CHECK(!ggml_sycl_read_step_wanted(7u & ~s, s, 512), "a step ran on another step's switch");
    }
}

static void test_key() {
    std::vector<int32_t> mem(4096);
    int32_t * ids = mem.data() + 1024; // 64 tokens, 8 ids, 16 apart: bytes [0, 63*64 + 32)
    const ggml_sycl_read_schedule_key fresh = { ids, 64, 256, 8, 64, true };
    CHECK(fresh.matches(ids, 64, 256, 8, 64), "same");
    CHECK(!fresh.matches(ids + 1, 64, 256, 8, 64) && !fresh.matches(ids, 32, 256, 8, 64) && !fresh.matches(ids, 64, 128, 8, 64) &&
          !fresh.matches(ids, 64, 256, 4, 64) && !fresh.matches(ids, 64, 256, 8, 65), "another table");
    CHECK(!ggml_sycl_read_schedule_key().matches(nullptr, 0, 0, 0, 0), "empty");
    const char * b = (const char *) ids;
    const struct { const char * p; size_t n; bool keeps; } w[] = {
        { b - 64, 64, true }, { b - 64, 65, false }, { b, 4, false }, { b + 63*64 + 31, 1, false }, { b + 63*64 + 32, 64, true }, { b - 8, 8192, false },
    };
    for (const auto & x : w) {
        auto k = fresh;
        k.written(x.p, x.n);
        CHECK(k.matches(ids, 64, 256, 8, 64) == x.keeps, "write at %td, %zu bytes", x.p - b, x.n);
    }
    ggml_sycl_read_schedule_key same = { ids, 0, 256, 8, 64, true }; // every token the same row
    same.written(b + 28, 4);
    CHECK(!same.valid, "write into a row shared by all tokens");
}

// the packed B of the generic loop in fg_grouped_device_run() against the block-wise one
static void test_pack() {
    CHECK( ggml_sycl_read_pack_ok(32, 2, 2048, (void *) 64, 8192, 8192, (void *) 4), "fits");
    CHECK(!ggml_sycl_read_pack_ok(64, 2, 2048, (void *) 64, 8192, 8192, (void *) 4), "tile width");
    CHECK(!ggml_sycl_read_pack_ok(32, 1, 2048, (void *) 64, 8192, 8192, (void *) 4), "f32");
    CHECK(!ggml_sycl_read_pack_ok(32, 2, 2040, (void *) 64, 8192, 8192, (void *) 4), "K");
    CHECK(!ggml_sycl_read_pack_ok(32, 2, 2048, (void *) 68, 8192, 8192, (void *) 4), "start");
    CHECK(!ggml_sycl_read_pack_ok(32, 2, 2048, (void *) 64, 8196, 8192, (void *) 4), "nb1");
    CHECK(!ggml_sycl_read_pack_ok(32, 2, 2048, (void *) 64, 8192, 8200, (void *) 4), "nb2");
    CHECK(!ggml_sycl_read_pack_ok(32, 2, 2048, (void *) 64, 8192, 8192, (void *) 2), "out");

    const int K = 96, BN = 32, tiles = 3, Npad = tiles * BN, used[tiles] = { 32, 0, 7 };
    std::vector<uint16_t> in(K * Npad);
    for (size_t i = 0; i < in.size(); ++i) { in[i] = (uint16_t) (i + 1); }
    std::vector<uint16_t> want(K * Npad, 0xFFFF), got(K * Npad, 0xFFFF);
    std::vector<int> writes(K / 2 * Npad, 0);
    for (int kq = 0; kq < K / 2; ++kq) {
        for (int n = 0; n < Npad; ++n) {
            for (int v = 0; v < 2 && used[n / BN] > 0; ++v) {
                want[(kq * Npad + n) * 2 + v] = n % BN < used[n / BN] ? in[n * K + 2 * kq + v] : 0;
            }
        }
    }
    for (int t = 0; t < tiles; ++t) {
        for (int kb = 0; kb < K / GGML_SYCL_READ_PACK_K && used[t] > 0; ++kb) {
            std::vector<uint32_t> slm(GGML_SYCL_READ_PACK_SLOTS, 0xDEADBEEF);
            for (int l = 0; l < GGML_SYCL_READ_PACK_WG; ++l) {
                const auto r = ggml_sycl_read_pack_read(kb, l);
                CHECK(r.slot0 >= 0 && r.slot1 < GGML_SYCL_READ_PACK_SLOTS && r.k + 4 <= K && r.col < BN, "item %d out of range", l);
                const uint16_t * p = in.data() + (t * BN + r.col) * K + r.k;
                const bool live = r.col < used[t];
                slm[r.slot0] = live ? p[0] | (uint32_t) p[1] << 16 : 0;
                slm[r.slot1] = live ? p[2] | (uint32_t) p[3] << 16 : 0;
            }
            for (int l = 0; l < GGML_SYCL_READ_PACK_WG; ++l) {
                for (int n = 0; n < 2; ++n) {
                    const auto o = ggml_sycl_read_pack_write(kb, l, n);
                    const int at = o.kq * Npad + t * BN + o.col;
                    CHECK(o.kq < K / 2 && o.col < BN && o.slot < GGML_SYCL_READ_PACK_SLOTS, "output out of range");
                    if (at >= K / 2 * Npad || o.slot >= GGML_SYCL_READ_PACK_SLOTS) { continue; }
                    memcpy(&got[at * 2], &slm[o.slot], 4);
                    writes[at]++;
                }
            }
        }
    }
    CHECK(got == want, "packed values differ");
    for (int i = 0; i < K / 2 * Npad; ++i) { CHECK(writes[i] == (used[i % Npad / BN] > 0 ? 1 : 0), "pair %d written %d times", i, writes[i]); }
}

struct sum_opts { int64_t D = 64, K = 8, T = 80; bool swap = false, reuse = false, output = false, skip_one = false; };

// as llm_graph_context::build_moe_ffn() builds it
static ggml_tensor * build_sum(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * experts, ggml_tensor * weights, const sum_opts & o) {
    ggml_tensor * mul = ggml_mul(ctx, experts, weights);
    std::vector<ggml_tensor *> v;
    for (int64_t i = 0; i < experts->ne[1]; ++i) {
        v.push_back(ggml_view_2d(ctx, mul, mul->ne[0], mul->ne[2], mul->nb[2], (o.skip_one && i == 3 ? 2 : i) * mul->nb[1]));
        ggml_build_forward_expand(gf, v.back());
    }
    if (o.output) { ggml_set_output(mul); }
    if (o.swap)   { std::swap(v[2], v[3]); }
    ggml_tensor * sum = v[0];
    for (size_t i = 1; i < v.size(); ++i) {
        sum = ggml_add(ctx, sum, v[i]);
        ggml_build_forward_expand(gf, sum);
    }
    if (o.reuse) { ggml_build_forward_expand(gf, ggml_scale(ctx, v[1], 2.0f)); }
    return sum;
}

static void test_sum() {
    const auto run = [](sum_opts o, bool want, const char * what) {
        ggml_context * ctx = ggml_init({ (size_t) 64 << 20, nullptr, false });
        ggml_tensor * e = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, o.D, o.K, o.T);
        ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, o.K, o.T);
        std::mt19937 rng(3); std::normal_distribution<float> nd;
        for (int64_t i = 0; i < ggml_nelements(e); ++i) { ((float *) e->data)[i] = nd(rng); }
        for (int64_t i = 0; i < ggml_nelements(w); ++i) { ((float *) w->data)[i] = nd(rng); }
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_tensor * out = build_sum(ctx, gf, e, w, o);
        int at = 0;
        while (gf->nodes[at]->op != GGML_OP_MUL) { ++at; }
        ggml_sycl_read_moe_sum m;
        const bool hit = ggml_sycl_read_match_moe_sum(gf, at, m);
        CHECK(hit == want, "%s: match %d", what, (int) hit);
        CHECK(!ggml_sycl_read_match_moe_sum(gf, at + 1, m) || !want, "%s: matched at a view", what);
        if (hit && want) {
            CHECK(m.dst == out && gf->nodes[at + m.skip] == out && m.experts == e && m.weights == w, "%s: wrong nodes", what);
            // the order and rounding of ggml_sycl_read_moe_sum_f32() against the separate nodes of the CPU backend
            ggml_graph_compute_with_ctx(ctx, gf, 2);
            int64_t bad = 0;
            for (int64_t t = 0; t < o.T; ++t) {
                for (int64_t i = 0; i < o.D; ++i) {
                    volatile float sum = 0.0f;
                    for (int64_t k = 0; k < o.K; ++k) {
                        volatile float p = ((float *) e->data)[(t * o.K + k) * o.D + i] * ((float *) w->data)[t * o.K + k];
                        sum = k == 0 ? p : sum + p;
                    }
                    const float s = sum;
                    bad += memcmp(&s, (float *) out->data + t * o.D + i, 4) != 0;
                }
            }
            CHECK(bad == 0, "%s: %d values differ", what, (int) bad);
        }
        ggml_free(ctx);
    };
    sum_opts o;
    run(o, true, "8 experts");
    { auto x = o; x.K = 2; run(x, true, "2 experts"); }
    { auto x = o; x.K = 33; run(x, false, "33 experts"); }
    { auto x = o; x.D = 62; run(x, false, "width 62"); }
    { auto x = o; x.swap = true; run(x, false, "another order"); }
    { auto x = o; x.reuse = true; run(x, false, "a product used twice"); }
    { auto x = o; x.output = true; run(x, false, "products are an output"); }
    { auto x = o; x.skip_one = true; run(x, false, "an expert taken twice"); }
}

// ---- card ----

typedef void     (*set_fn)(uint32_t);
typedef uint64_t (*count_fn)(int);

struct card_graph {
    ggml_context * ctx_in = ggml_init({ ggml_tensor_overhead() * 64, nullptr, true });
    ggml_context * ctx    = ggml_init({ ggml_tensor_overhead() * 512 + ggml_graph_overhead(), nullptr, true });
    ggml_cgraph *  gf     = ggml_new_graph(ctx);
    std::vector<ggml_tensor *> outs;
    ~card_graph() { ggml_free(ctx); ggml_free(ctx_in); }
};

static std::vector<uint8_t> run_card(ggml_backend_t backend, card_graph & g) {
    std::vector<uint8_t> all;
    if (ggml_backend_graph_compute(backend, g.gf) != GGML_STATUS_SUCCESS) { return all; }
    for (ggml_tensor * t : g.outs) {
        const size_t at = all.size();
        all.resize(at + ggml_nbytes(t));
        ggml_backend_tensor_get(t, all.data() + at, 0, ggml_nbytes(t));
    }
    return all;
}

static void fill(ggml_tensor * t, int n_as, std::mt19937 & rng) {
    std::normal_distribution<float> nd;
    if (t->type == GGML_TYPE_I32) {
        std::vector<int32_t> v(ggml_nelements(t));
        for (auto & x : v) { x = rng() % 29 == 0 ? -1 : (int32_t) (rng() % n_as); }
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        return;
    }
    // of the expert weights 4 are random, the others repeat them: quantizing all of them would take minutes
    const int64_t n_mat = t->type == GGML_TYPE_F32 ? t->ne[2] : std::min<int64_t>(t->ne[2], 4);
    std::vector<float> f(t->ne[0] * t->ne[1] * n_mat);
    for (auto & x : f) { x = nd(rng); }
    std::vector<uint8_t> q(ggml_nbytes(t));
    if (t->type == GGML_TYPE_F32) { memcpy(q.data(), f.data(), q.size()); }
    else { ggml_quantize_chunk(t->type, f.data(), q.data(), 0, t->ne[1] * n_mat, t->ne[0], nullptr); }
    for (int64_t i = n_mat; i < t->ne[2]; ++i) { memcpy(q.data() + i * t->nb[2], q.data() + (i % n_mat) * t->nb[2], t->nb[2]); }
    ggml_backend_tensor_set(t, q.data(), 0, q.size());
}

// two layers as Qwen4 has them: gate, up, GLU, down over the same ids, the weighted sum, hc_post with its gate.
// the second layer's ids are computed in the graph, so they can land where the first layer's were
static void build_layers(card_graph & g, ggml_type type, int64_t T, bool gated, bool comb) {
    const int64_t D = 1024, M = 256, n_as = 128, K = 8;
    ggml_context * in = g.ctx_in;
    ggml_tensor * gate = ggml_new_tensor_3d(in, type, D, M, n_as);
    ggml_tensor * up   = ggml_new_tensor_3d(in, type, D, M, n_as);
    ggml_tensor * down = ggml_new_tensor_3d(in, type, M, D, n_as);
    ggml_tensor * res  = ggml_new_tensor_3d(in, GGML_TYPE_F32, D, 4, T);
    ggml_tensor * x    = ggml_new_tensor_3d(in, GGML_TYPE_F32, D, 1, T);
    for (int layer = 0; layer < 2; ++layer) {
        ggml_tensor * ids_in = ggml_new_tensor_2d(in, GGML_TYPE_I32, K, T);
        ggml_tensor * w      = ggml_new_tensor_3d(in, GGML_TYPE_F32, 1, K, T);
        ggml_tensor * post   = ggml_new_tensor_2d(in, GGML_TYPE_F32, 4, T);
        ggml_tensor * cmb    = comb ? ggml_new_tensor_3d(in, GGML_TYPE_F32, 4, 4, T) : nullptr;
        ggml_tensor * ids = ggml_cont(g.ctx, ids_in);
        ggml_build_forward_expand(g.gf, ids);
        ggml_tensor * a = ggml_mul_mat_id(g.ctx, gate, x, ids);
        ggml_tensor * b = ggml_mul_mat_id(g.ctx, up, x, ids);
        ggml_tensor * e = ggml_mul_mat_id(g.ctx, down, ggml_swiglu_split(g.ctx, a, b), ids);
        ggml_tensor * s = build_sum(g.ctx, g.gf, e, w, {});
        ggml_tensor * p = gated ? ggml_scale(g.ctx, ggml_sigmoid(g.ctx, ggml_scale(g.ctx, post, 0.25f)), 2.0f) : post;
        ggml_tensor * h = ggml_dsv4_hc_post(g.ctx, s, res, p, cmb);
        ggml_set_output(h);
        ggml_build_forward_expand(g.gf, h);
        g.outs.push_back(h);
    }
}

static int test_cards() {
    int n_cards = 0;
    for (size_t d = 0; d < ggml_backend_dev_count(); ++d) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(d);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const auto set   = (set_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_read_steps_set");
        const auto count = (count_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_sycl_read_steps_count");
        if (!set || !count) { continue; }
        ++n_cards;
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        printf("%s\n", ggml_backend_dev_name(dev));
        for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
            for (int64_t T : {1, 8, 26, 63, 64, 65, 77, 512}) {
                const bool gated = T % 2 == 0 || T == 65 || T == 77, comb = T == 77 || T == 26;  // T = 65: gated without mixing, partial blocks
                card_graph g;
                build_layers(g, type, T, gated, comb);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(g.ctx_in, backend);
                ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
                ggml_gallocr_alloc_graph(alloc, g.gf);
                std::mt19937 rng((unsigned) T);
                for (ggml_tensor * t = ggml_get_first_tensor(g.ctx_in); t; t = ggml_get_next_tensor(g.ctx_in, t)) { fill(t, 128, rng); }

                set(0);
                run_card(backend, g); // the first run may change the layout of the weights
                uint64_t c0[4]; for (int i = 0; i < 4; ++i) { c0[i] = count(i); }
                const auto ref = run_card(backend, g);
                for (int i = 0; i < 4; ++i) { CHECK(count(i) == c0[i], "off, but step %d ran", i); }
                CHECK(!ref.empty() && run_card(backend, g) == ref, "%s T=%d: today's path differs from itself", ggml_type_name(type), (int) T);
                for (uint32_t mask : {1u, 2u, 4u, 7u}) {
                    set(mask);
                    for (int i = 0; i < 4; ++i) { c0[i] = count(i); }
                    const auto now = run_card(backend, g);
                    size_t bad = 0;
                    for (size_t i = 0; i < ref.size() && i < now.size(); i += 4) { bad += memcmp(&ref[i], &now[i], 4) != 0; }
                    CHECK(now.size() == ref.size() && bad == 0, "%s T=%d step %u: %zu of %zu values differ", ggml_type_name(type), (int) T, mask, bad, ref.size() / 4);
                    // tables built and reused, hc_post, sums: per run of two layers
                    const uint64_t want[4] = { mask & 1 ? 2u : 0u, mask & 1 ? 4u : 0u, (mask & 2) && !comb ? 2u : 0u, mask & 4 ? 2u : 0u };
                    for (int i = 0; i < 4; ++i) {
                        const uint64_t ran = count(i) - c0[i];
                        CHECK(ran == (T >= 64 ? want[i] : 0), "%s T=%d step %u: count %d is %d", ggml_type_name(type), (int) T, mask, i, (int) ran);
                    }
                }
                set(0);
                ggml_gallocr_free(alloc);
                ggml_backend_buffer_free(buf);
            }
        }
        ggml_backend_free(backend);
    }
    return n_cards;
}

int main(int argc, char ** argv) {
    if (argc > 1 && std::string(argv[1]) == "gpu") {
        const int n = test_cards();
        printf("test-read-steps gpu: %d cards, %d checks, %d failed\n", n, n_checks, n_failed);
        return n == 0 ? 77 : (n_failed ? 1 : 0);
    }
    test_switches();
    test_key();
    test_pack();
    test_sum();
    printf("test-read-steps: %d checks, %d failed\n", n_checks, n_failed);
    return n_failed ? 1 : 0;
}
