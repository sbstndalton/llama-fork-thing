#include "qwen4_ple.hpp"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>

static int ggml_sycl_ple_fuse_mask() {
    static const int mask = ggml_sycl_get_env("GGML_SYCL_PLE_FUSED", 0);
    return mask;
}

static bool tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->buffer || !b->buffer) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_nbytes(a);
    const char * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static const ggml_tensor * unwrap_reshape(const ggml_tensor * t) {
    while (t && t->op == GGML_OP_RESHAPE && t->src[0]) {
        t = t->src[0];
    }
    return t;
}

static bool is_allowed_exact_alias(const ggml_tensor * dst, const ggml_tensor * src,
                                   const ggml_tensor * const * allow_exact, int n_allow_exact) {
    if (!dst || !src || dst->data != src->data || ggml_nbytes(dst) != ggml_nbytes(src)) {
        return false;
    }
    const ggml_tensor * base = unwrap_reshape(src);
    for (int a = 0; a < n_allow_exact; ++a) {
        if (allow_exact[a] && (allow_exact[a] == src || allow_exact[a] == base)) {
            return true;
        }
    }
    return false;
}

static bool check_memory_ranges(const ggml_cgraph * cgraph, int node_idx, int node_count,
                                const int * output_indices, int num_outputs,
                                const ggml_tensor * const * allow_exact, int n_allow_exact) {
    for (int o = 0; o < num_outputs; ++o) {
        const ggml_tensor * dst = cgraph->nodes[output_indices[o]];
        for (int o2 = o + 1; o2 < num_outputs; ++o2) {
            if (tensors_overlap(dst, cgraph->nodes[output_indices[o2]])) {
                return false;
            }
        }
        for (int k = 0; k < node_count; ++k) {
            const int           idx = node_idx + k;
            const ggml_tensor * nd  = cgraph->nodes[idx];
            for (int s = 0; s < GGML_MAX_SRC && nd->src[s]; ++s) {
                const ggml_tensor * src      = nd->src[s];
                bool                internal = false;
                for (int p = 0; p < node_count; ++p) {
                    if (cgraph->nodes[node_idx + p] == src) {
                        internal = true;
                        break;
                    }
                }
                if (internal) {
                    continue;
                }
                if (tensors_overlap(dst, src) && !is_allowed_exact_alias(dst, src, allow_exact, n_allow_exact)) {
                    return false;
                }
            }
        }
    }
    return true;
}

// ============================================================================
// 1. PLE Gate + Norm: key_rn .. nm (16 compute ops -> 1 SYCL kernel)
// ============================================================================
template <int WG>
static void launch_ple_gate_norm_f32(
        dpct::queue_ptr stream,
        const float *                key_ptr,
        const float * __restrict__   q_ptr,
        const float *                v3_ptr,
        const float * __restrict__   wk_ptr,
        const float * __restrict__   wq_ptr,
        const float * __restrict__   wc_ptr,
        float *                      ga_dst,
        float *                      nm_dst,
        int n_embd, int hc, int n_tokens,
        float eps_k, float eps_q, float eps_g,
        float scale_val, float scale_bias,
        float cmin, float cmax) {
    const int n_rows = hc * n_tokens;
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_rows, WG), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> item) {
            const int row = (int) item.get_group(0);
            const int tid = (int) item.get_local_id(1);
            const int h   = row % hc;
            const auto grp = item.get_group();

            const size_t r_off = (size_t) row * (size_t) n_embd;
            const size_t w_off = (size_t) h * (size_t) n_embd;

            const float * kp  = key_ptr + r_off;
            const float * qp  = q_ptr   + r_off;
            const float * vp  = v3_ptr  + r_off;
            const float * wk  = wk_ptr  + w_off;
            const float * wq  = wq_ptr  + w_off;
            const float * wc  = wc_ptr  + w_off;
            float *       gao = ga_dst  + r_off;
            float *       nmo = nm_dst  + r_off;

            float sk = 0.0f;
            float sq = 0.0f;
            for (int col = tid; col < n_embd; col += WG) {
                const float kv = kp[col];
                const float qv = qp[col];
                sk += kv * kv;
                sq += qv * qv;
            }
            sk = sycl::reduce_over_group(grp, sk, sycl::plus<float>());
            sq = sycl::reduce_over_group(grp, sq, sycl::plus<float>());

            const float inv_k = sycl::rsqrt(sk / (float) n_embd + eps_k);
            const float inv_q = sycl::rsqrt(sq / (float) n_embd + eps_q);

            float dot = 0.0f;
            for (int col = tid; col < n_embd; col += WG) {
                const float kn = (kp[col] * inv_k) * wk[col];
                const float qn = (qp[col] * inv_q) * wq[col];
                dot += kn * qn;
            }
            dot = sycl::reduce_over_group(grp, dot, sycl::plus<float>());
            sycl::group_barrier(grp);

            const float s     = dot * scale_val + scale_bias;
            const float sgn_s = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
            const float mag   = sycl::sqrt(sycl::fmin(sycl::fmax(sycl::fabs(s), cmin), cmax));
            const float gate  = 1.0f / (1.0f + sycl::exp(-(sgn_s * mag)));

            float sg = 0.0f;
            for (int col = tid; col < n_embd; col += WG) {
                const float g = vp[col] * gate;
                gao[col] = g;
                sg += g * g;
            }
            sg = sycl::reduce_over_group(grp, sg, sycl::plus<float>());
            const float inv_g = sycl::rsqrt(sg / (float) n_embd + eps_g);

            for (int col = tid; col < n_embd; col += WG) {
                nmo[col] = (gao[col] * inv_g) * wc[col];
            }
        });
}

static void log_ple_diag_once(int mask, const char * kind, const ggml_cgraph * cgraph, int i, const char * why) {
    if ((mask & 4) == 0) {
        return;
    }
    static std::atomic<int> count{0};
    if (count.fetch_add(1, std::memory_order_relaxed) >= 8) {
        return;
    }
    std::string seq;
    for (int k = 0; k < 20 && i + k < cgraph->n_nodes; ++k) {
        const auto * t = cgraph->nodes[i + k];
        if (!seq.empty()) {
            seq += ",";
        }
        seq += ggml_op_name(t->op);
        if (ggml_op_is_empty(t->op)) {
            seq += "(e)";
        }
    }
    GGML_LOG_INFO("[sycl-qwen4-ple] miss(%s): %s ops=[%s]\n", kind, why, seq.c_str());
}

static int try_fuse_ple_gate_norm(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i, int mask) {
    if (cgraph->nodes[i]->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    // Check if the candidate even looks like PLE before expensive scanning.
    const ggml_tensor * first = cgraph->nodes[i];
    if (first->ne[2] <= 0 || first->ne[1] <= 1 || first->ne[3] != 1) {
        return 0;
    }

    int     idxs[24];
    ggml_op ops[24];
    int     n_sub = 0;
    int     k     = i;
    while (n_sub < 16 && k < cgraph->n_nodes && (k - i) < 28) {
        const ggml_tensor * nd = cgraph->nodes[k];
        if (ggml_op_is_empty(nd->op)) {
            if (nd->op != GGML_OP_RESHAPE) {
                break;
            }
            k++;
            continue;
        }
        idxs[n_sub] = k;
        ops[n_sub]  = nd->op;
        n_sub++;
        k++;
    }
    if (n_sub < 16) {
        return 0;
    }

    static const ggml_op expected[16] = {
        GGML_OP_RMS_NORM, GGML_OP_MUL,
        GGML_OP_RMS_NORM, GGML_OP_MUL,
        GGML_OP_MUL,
        GGML_OP_SUM_ROWS,
        GGML_OP_SCALE,
        GGML_OP_UNARY,    // SGN
        GGML_OP_UNARY,    // ABS
        GGML_OP_CLAMP,
        GGML_OP_SQRT,
        GGML_OP_MUL,
        GGML_OP_UNARY,    // SIGMOID
        GGML_OP_MUL,      // gated
        GGML_OP_RMS_NORM, // gn
        GGML_OP_MUL,      // nm
    };
    for (int s = 0; s < 16; ++s) {
        if (ops[s] != expected[s]) {
            if (s >= 6) {
                log_ple_diag_once(mask, "gate_norm", cgraph, i, "op-mismatch");
            }
            return 0;
        }
    }

    const ggml_tensor * key_rn = cgraph->nodes[idxs[0]];
    const ggml_tensor * key_m  = cgraph->nodes[idxs[1]];
    const ggml_tensor * q_rn   = cgraph->nodes[idxs[2]];
    const ggml_tensor * q_m    = cgraph->nodes[idxs[3]];
    const ggml_tensor * kq     = cgraph->nodes[idxs[4]];
    const ggml_tensor * sr     = cgraph->nodes[idxs[5]];
    const ggml_tensor * sc     = cgraph->nodes[idxs[6]];
    const ggml_tensor * sg     = cgraph->nodes[idxs[7]];
    const ggml_tensor * ab     = cgraph->nodes[idxs[8]];
    const ggml_tensor * cl     = cgraph->nodes[idxs[9]];
    const ggml_tensor * sq     = cgraph->nodes[idxs[10]];
    const ggml_tensor * sm     = cgraph->nodes[idxs[11]];
    const ggml_tensor * gt     = cgraph->nodes[idxs[12]];
    ggml_tensor *       ga     = cgraph->nodes[idxs[13]];
    const ggml_tensor * gn     = cgraph->nodes[idxs[14]];
    ggml_tensor *       nm     = cgraph->nodes[idxs[15]];

    auto other_src = [](const ggml_tensor * mul, const ggml_tensor * a) -> const ggml_tensor * {
        if (mul->src[0] == a) return mul->src[1];
        if (mul->src[1] == a) return mul->src[0];
        return nullptr;
    };
    auto is_mul_of = [](const ggml_tensor * mul, const ggml_tensor * a, const ggml_tensor * b) {
        return (mul->src[0] == a && mul->src[1] == b) || (mul->src[0] == b && mul->src[1] == a);
    };

    const ggml_tensor * wk = other_src(key_m, key_rn);
    const ggml_tensor * wq = other_src(q_m, q_rn);
    const ggml_tensor * v3 = other_src(ga, gt);
    const ggml_tensor * wc = other_src(nm, gn);

    if (!wk || !wq || !v3 || !wc ||
        !is_mul_of(kq, key_m, q_m) || sr->src[0] != kq || sc->src[0] != sr ||
        ggml_get_unary_op(sg) != GGML_UNARY_OP_SGN || sg->src[0] != sc ||
        ggml_get_unary_op(ab) != GGML_UNARY_OP_ABS || ab->src[0] != sc ||
        cl->src[0] != ab || sq->src[0] != cl ||
        !is_mul_of(sm, sg, sq) ||
        ggml_get_unary_op(gt) != GGML_UNARY_OP_SIGMOID || gt->src[0] != sm ||
        unwrap_reshape(gn->src[0]) != ga) {
        log_ple_diag_once(mask, "gate_norm", cgraph, i, "edge-mismatch");
        return 0;
    }

    const ggml_tensor * key_in = key_rn->src[0];
    const ggml_tensor * q_in   = q_rn->src[0];
    const int64_t n_embd   = key_in->ne[0];
    const int64_t hc       = key_in->ne[1];
    const int64_t n_tokens = key_in->ne[2];
    if (n_embd <= 0 || hc <= 0 || n_tokens <= 0 || key_in->ne[3] != 1) {
        return 0;
    }

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ key_in, q_in, v3, ga, nm }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
            t->ne[0] != n_embd || t->ne[1] != hc || t->ne[2] != n_tokens || t->ne[3] != 1) {
            log_ple_diag_once(mask, "gate_norm", cgraph, i, "shape-or-type");
            return 0;
        }
    }
    for (const ggml_tensor * w : { wk, wq, wc }) {
        if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
            w->ne[0] != n_embd || w->ne[1] != hc || w->ne[2] != 1 || w->ne[3] != 1) {
            log_ple_diag_once(mask, "gate_norm", cgraph, i, "weight-shape");
            return 0;
        }
    }

    const int n      = k - i;
    const int outs[2] = { idxs[13], idxs[15] };
    const ggml_tensor * allow_exact[2] = { key_in, v3 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2) ||
        !check_memory_ranges(cgraph, i, n, outs, 2, allow_exact, 2)) {
        log_ple_diag_once(mask, "gate_norm", cgraph, i, "can_fuse-or-alias");
        return 0;
    }

    float eps_k = 1e-6f, eps_q = 1e-6f, eps_g = 1e-6f;
    std::memcpy(&eps_k, key_rn->op_params, sizeof(float));
    std::memcpy(&eps_q, q_rn->op_params, sizeof(float));
    std::memcpy(&eps_g, gn->op_params, sizeof(float));
    const float scale_val  = ggml_get_op_params_f32(sc, 0);
    const float scale_bias = ggml_get_op_params_f32(sc, 1);
    const float cmin       = ggml_get_op_params_f32(cl, 0);
    const float cmax       = ggml_get_op_params_f32(cl, 1);

    static std::atomic<bool> logged_hit{false};
    if (!logged_hit.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[sycl-qwen4-ple] fused gate_norm active (n_embd=%" PRId64 ", hc=%" PRId64 ", T=%" PRId64 ", nodes=%d)\n",
                      n_embd, hc, n_tokens, n);
    }

    launch_ple_gate_norm_f32<256>(
        ctx.stream(),
        (const float *) key_in->data,
        (const float *) q_in->data,
        (const float *) v3->data,
        (const float *) wk->data,
        (const float *) wq->data,
        (const float *) wc->data,
        (float *) ga->data,
        (float *) nm->data,
        (int) n_embd, (int) hc, (int) n_tokens,
        eps_k, eps_q, eps_g,
        scale_val, scale_bias,
        cmin, cmax);

    return n - 1;
}

// ============================================================================
// 2. PLE Dilated Conv1d + SiLU + Residual Adds: im2col .. a2 (10 nodes -> 1 kernel)
// ============================================================================
template <typename WType, int WG>
static void launch_ple_conv_add_f32(
        dpct::queue_ptr stream,
        const float * __restrict__ pad_ptr,
        const WType * __restrict__ w_ptr,
        const float *                gated_ptr,
        const float *                hidden_ptr,
        float *                      dst_ptr,
        int kern, int dil, int pad_len, int n_seq_tokens, int hc_dim, int n_seqs) {
    const int64_t total = (int64_t) hc_dim * n_seq_tokens * n_seqs;
    const int64_t wg_n  = ((total + WG - 1) / WG) * WG;
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) wg_n), sycl::range<1>((size_t) WG)),
        [=](sycl::nd_item<1> item) {
            const int64_t idx = (int64_t) item.get_global_id(0);
            if (idx >= total) {
                return;
            }
            const int c   = (int) (idx % hc_dim);
            const int tok = (int) (idx / hc_dim);
            const int t   = tok % n_seq_tokens;
            const int s   = tok / n_seq_tokens;

            const WType * wp = w_ptr + (int64_t) c * kern;
            const float * pp = pad_ptr + ((int64_t) s * hc_dim + c) * pad_len + t;

            float acc = 0.0f;
            for (int k = 0; k < kern; ++k) {
                acc += float(wp[k]) * pp[(int64_t) k * dil];
            }
            const float conv = acc / (1.0f + sycl::exp(-acc));
            dst_ptr[idx] = hidden_ptr[idx] + (gated_ptr[idx] + conv);
        });
}

static int try_fuse_ple_conv_add(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i, int mask) {
    if (cgraph->nodes[i]->op != GGML_OP_IM2COL || i + 10 > cgraph->n_nodes) {
        return 0;
    }

    static const ggml_op expected[10] = {
        GGML_OP_IM2COL,
        GGML_OP_RESHAPE,
        GGML_OP_MUL_MAT,
        GGML_OP_PERMUTE,
        GGML_OP_CONT,
        GGML_OP_RESHAPE,
        GGML_OP_UNARY, // SILU
        GGML_OP_RESHAPE,
        GGML_OP_ADD,
        GGML_OP_ADD,
    };
    for (int s = 0; s < 10; ++s) {
        if (cgraph->nodes[i + s]->op != expected[s]) {
            if (s >= 2) {
                log_ple_diag_once(mask, "conv_add", cgraph, i, "op-mismatch");
            }
            return 0;
        }
    }

    const ggml_tensor * im = cgraph->nodes[i + 0];
    const ggml_tensor * rx = cgraph->nodes[i + 1];
    const ggml_tensor * mm = cgraph->nodes[i + 2];
    const ggml_tensor * pm = cgraph->nodes[i + 3];
    const ggml_tensor * ct = cgraph->nodes[i + 4];
    const ggml_tensor * r1 = cgraph->nodes[i + 5];
    const ggml_tensor * si = cgraph->nodes[i + 6];
    const ggml_tensor * r2 = cgraph->nodes[i + 7];
    const ggml_tensor * a1 = cgraph->nodes[i + 8];
    ggml_tensor *       a2 = cgraph->nodes[i + 9];

    const int32_t s0    = ggml_get_op_params_i32(im, 0);
    const int32_t p0    = ggml_get_op_params_i32(im, 2);
    const int32_t dil   = ggml_get_op_params_i32(im, 4);
    const int32_t is_2d = ggml_get_op_params_i32(im, 6);
    if (is_2d != 0 || s0 != 1 || p0 != 0 || dil < 1) {
        return 0;
    }
    if (ggml_get_unary_op(si) != GGML_UNARY_OP_SILU ||
        rx->src[0] != im ||
        mm->src[1] != rx ||
        pm->src[0] != mm ||
        ct->src[0] != pm ||
        r1->src[0] != ct ||
        si->src[0] != r1 ||
        r2->src[0] != si) {
        log_ple_diag_once(mask, "conv_add", cgraph, i, "edge-mismatch");
        return 0;
    }
    if (pm->ne[0] != mm->ne[2] || pm->ne[1] != mm->ne[1] || pm->ne[2] != mm->ne[0] || pm->ne[3] != mm->ne[3] ||
        pm->nb[0] != mm->nb[2] || pm->nb[1] != mm->nb[1] || pm->nb[2] != mm->nb[0] || pm->nb[3] != mm->nb[3]) {
        log_ple_diag_once(mask, "conv_add", cgraph, i, "perm-mismatch");
        return 0;
    }

    const ggml_tensor * gated  = (a1->src[1] == r2) ? a1->src[0] : ((a1->src[0] == r2) ? a1->src[1] : nullptr);
    const ggml_tensor * hidden = (a2->src[0] == a1) ? a2->src[1] : ((a2->src[1] == a1) ? a2->src[0] : nullptr);
    if (!gated || !hidden) {
        log_ple_diag_once(mask, "conv_add", cgraph, i, "add-src-mismatch");
        return 0;
    }

    const ggml_tensor * pad = im->src[1];
    const ggml_tensor * w   = mm->src[0];
    const int64_t kern         = im->ne[0];
    const int64_t n_seq_tokens = im->ne[1];
    const int64_t pad_len      = pad->ne[0];
    const int64_t hc_dim       = w->ne[2];
    const int64_t n_seqs       = im->ne[2] / hc_dim;

    if (kern <= 0 || kern > 8 || n_seq_tokens <= 0 || hc_dim <= 0 || n_seqs <= 0 ||
        im->ne[2] != hc_dim * n_seqs ||
        pad->type != GGML_TYPE_F32 || !ggml_is_contiguous(pad) ||
        pad->ne[1] != 1 || pad->ne[2] != hc_dim * n_seqs || pad->ne[3] != 1 ||
        pad_len != (kern - 1) * dil + n_seq_tokens ||
        (w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_F32) || !ggml_is_contiguous(w) ||
        w->ne[0] != kern || w->ne[1] != 1 || w->ne[3] != 1) {
        log_ple_diag_once(mask, "conv_add", cgraph, i, "shape-mismatch");
        return 0;
    }

    const int64_t total_elems = hc_dim * n_seq_tokens * n_seqs;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ gated, hidden, a2 }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nelements(t) != total_elems) {
            log_ple_diag_once(mask, "conv_add", cgraph, i, "res-shape-mismatch");
            return 0;
        }
    }

    const int out_idx = i + 9;
    const ggml_tensor * allow_exact[2] = { gated, hidden };
    if (!ggml_can_fuse_subgraph(cgraph, i, 10, expected, &out_idx, 1) ||
        !check_memory_ranges(cgraph, i, 10, &out_idx, 1, allow_exact, 2)) {
        log_ple_diag_once(mask, "conv_add", cgraph, i, "can_fuse-or-alias");
        return 0;
    }

    static std::atomic<bool> logged_hit{false};
    if (!logged_hit.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[sycl-qwen4-ple] fused conv_add active (kern=%" PRId64 ", dil=%d, hc_dim=%" PRId64 ", T_s=%" PRId64 ", seqs=%" PRId64 ", w_type=%s)\n",
                      kern, dil, hc_dim, n_seq_tokens, n_seqs, ggml_type_name(w->type));
    }

    if (w->type == GGML_TYPE_F16) {
        launch_ple_conv_add_f32<sycl::half, 256>(
            ctx.stream(),
            (const float *) pad->data,
            (const sycl::half *) w->data,
            (const float *) gated->data,
            (const float *) hidden->data,
            (float *) a2->data,
            (int) kern, (int) dil, (int) pad_len, (int) n_seq_tokens, (int) hc_dim, (int) n_seqs);
    } else {
        launch_ple_conv_add_f32<float, 256>(
            ctx.stream(),
            (const float *) pad->data,
            (const float *) w->data,
            (const float *) gated->data,
            (const float *) hidden->data,
            (float *) a2->data,
            (int) kern, (int) dil, (int) pad_len, (int) n_seq_tokens, (int) hc_dim, (int) n_seqs);
    }

    return 9;
}

int ggml_sycl_try_fuse_qwen4_ple(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    const int mask = ggml_sycl_ple_fuse_mask();
    if ((mask & 3) == 0) {
        return 0;
    }

    const ggml_tensor * node = cgraph->nodes[i];
    if (node->op == GGML_OP_RMS_NORM && (mask & 1)) {
        return try_fuse_ple_gate_norm(ctx, cgraph, i, mask);
    }
    if (node->op == GGML_OP_IM2COL && (mask & 2)) {
        return try_fuse_ple_conv_add(ctx, cgraph, i, mask);
    }
    return 0;
}
