// Unit test for CPU 5-op SCALE -> TANH -> SCALE -> RELU -> SQR fusion (HIGH-1 aliasing & LOW-4 NaN parity)
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static float ref_op(float x, float inv_limit, float limit) {
    // Unfused chain: s0 = x * inv_limit; u1 = tanh(s0); s2 = u1 * limit; u3 = relu(s2); u4 = u3 * u3
    // Unfused RELU(v) = (v > 0.0f ? v : 0.0f), so NaN -> 0.0f.
    const float s0 = x * inv_limit;
    const float u1 = tanhf(s0);
    const float s2 = u1 * limit;
    const float u3 = (s2 > 0.0f) ? s2 : 0.0f;
    return u3 * u3;
}

static bool run_case(const char * label, int n, int n_threads, int shift_elems, bool inplace) {
    // Allocate backing float buffer large enough for shifted aliasing test
    const int total = n + (shift_elems > 0 ? shift_elems : 0) + 64;
    std::vector<float> buf(total, 0.0f);
    std::vector<float> src_copy(n, 0.0f);

    for (int i = 0; i < n; ++i) {
        float v;
        if (i % 19 == 0) {
            v = std::numeric_limits<float>::quiet_NaN();
        } else if (i % 7 == 0) {
            v = 0.0f;
        } else if (i % 3 == 0) {
            v = -15.0f + 0.03f * (float) i;
        } else {
            v = -3.0f + 0.01f * (float) (i % 800);
        }
        buf[i] = v;
        src_copy[i] = v;
    }

    const float limit     = 7.0f;
    const float inv_limit = 1.0f / limit;

    // Build graph manually with no_alloc=true so we control exact pointer aliasing between s0->src[0] and u4
    size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 65536;
    std::vector<char> ctx_mem(ctx_size);
    struct ggml_init_params ip = { ctx_size, ctx_mem.data(), true };
    struct ggml_context * ctx = ggml_init(ip);

    struct ggml_tensor * inp = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    struct ggml_tensor * s0  = ggml_scale(ctx, inp, inv_limit);
    struct ggml_tensor * u1  = ggml_tanh(ctx, s0);
    struct ggml_tensor * s2  = ggml_scale(ctx, u1, limit);
    struct ggml_tensor * u3  = ggml_relu(ctx, s2);
    struct ggml_tensor * u4  = ggml_sqr(ctx, u3);

    // Scratch buffers for intermediate nodes when fusion is refused
    std::vector<float> tmp0(n), tmp1(n), tmp2(n), tmp3(n), dst_disjoint(n);
    inp->data = buf.data();
    s0->data  = tmp0.data();
    u1->data  = tmp1.data();
    s2->data  = tmp2.data();
    u3->data  = tmp3.data();
    if (inplace) {
        u4->data = buf.data();
    } else if (shift_elems > 0) {
        // Deliberate partial overlap aliasing (dst_d != src_d, |dst - src| < nbytes)
        u4->data = buf.data() + shift_elems;
    } else {
        u4->data = dst_disjoint.data();
    }

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, u4);

    struct ggml_cplan cplan = ggml_graph_plan(gf, n_threads, nullptr);
    std::vector<uint8_t> work(cplan.work_size + 64);
    cplan.work_data = work.data();
    ggml_graph_compute(gf, &cplan);

    const float * out = (const float *) u4->data;
    int bad = 0;
    for (int i = 0; i < n; ++i) {
        const float want = ref_op(src_copy[i], inv_limit, limit);
        const float got  = out[i];
        if (std::isnan(got) || fabsf(got - want) > 1e-4f) {
            if (bad < 5) {
                fprintf(stderr, "FAIL %s idx=%d in=%g got=%g want=%g\n", label, i, src_copy[i], got, want);
            }
            ++bad;
        }
    }
    ggml_free(ctx);
    if (bad > 0) {
        fprintf(stderr, "test-cpu-relu-sqr-fusion [%s]: %d mismatches\n", label, bad);
        return false;
    }
    printf("test-cpu-relu-sqr-fusion [%s]: PASS (%d elems, %d threads)\n", label, n, n_threads);
    return true;
}

int main() {
    bool ok = true;
    ok = ok && run_case("disjoint_mt",       4096, 8,  0, false);
    ok = ok && run_case("inplace_mt",        4096, 8,  0, true);
    ok = ok && run_case("partial_overlap_16",4096, 8, 16, false);
    ok = ok && run_case("partial_overlap_1", 4096, 8,  1, false);
    if (!ok) {
        return 1;
    }
    printf("test-cpu-relu-sqr-fusion: ALL 4 CASES PASSED\n");
    return 0;
}
