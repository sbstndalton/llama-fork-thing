#pragma once

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>

struct moe_width_env_config {
    float   top_p   = 0.0f; // 0.0f = OFF; (0, 1) = cumulative router probability threshold
    int     min_k   = 2;    // minimum active experts per token when top_p > 0 (default 2)
    int     max_k   = 0;    // explicit cap (0 = OFF)
    int64_t delta_k = 0;    // relative delta from n_expert_used (0 = OFF)
};

inline bool moe_width_parse_float_strict(const char * s, float & out) {
    if (!s || !*s) {
        return false;
    }
    // Reject leading whitespace to avoid permissive strtof parsing
    if (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r' || *s == '\v' || *s == '\f') {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const float v = std::strtof(s, &end);
    if (errno == ERANGE || end == s || *end != '\0' || !std::isfinite(v)) {
        return false;
    }
    out = v;
    return true;
}

inline bool moe_width_parse_i64_strict(const char * s, int64_t & out) {
    if (!s || !*s) {
        return false;
    }
    if (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r' || *s == '\v' || *s == '\f') {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const long long v = std::strtoll(s, &end, 10);
    if (errno == ERANGE || end == s || *end != '\0') {
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

inline moe_width_env_config parse_moe_width_env_values(
        const char * top_p_s,
        const char * min_k_s,
        const char * max_k_s,
        const char * delta_k_s) {
    moe_width_env_config cfg;

    float fp = 0.0f;
    if (moe_width_parse_float_strict(top_p_s, fp) && fp > 0.0f && fp < 1.0f) {
        cfg.top_p = fp;
    }

    int64_t iv = 0;
    if (moe_width_parse_i64_strict(min_k_s, iv) && iv >= 1) {
        cfg.min_k = static_cast<int>(std::min<int64_t>(iv, INT_MAX));
    } else {
        cfg.min_k = 2; // malformed, non-positive, or out-of-range -> default 2
    }

    if (moe_width_parse_i64_strict(max_k_s, iv) && iv >= 1) {
        cfg.max_k = static_cast<int>(std::min<int64_t>(iv, INT_MAX));
    } else {
        cfg.max_k = 0; // malformed or <= 0 -> OFF
    }

    if (moe_width_parse_i64_strict(delta_k_s, iv)) {
        cfg.delta_k = iv;
    } else {
        cfg.delta_k = 0; // malformed or out-of-range -> OFF
    }

    return cfg;
}

inline int compute_moe_width_eff_max_k(int n_expert_used, const moe_width_env_config & cfg) {
    if (n_expert_used <= 1) {
        return n_expert_used;
    }
    int64_t eff = static_cast<int64_t>(n_expert_used);
    if (cfg.delta_k != 0) {
        // Avoid signed overflow in eff + cfg.delta_k even for LLONG_MAX / LLONG_MIN
        if (cfg.delta_k > 0 && eff > INT64_MAX - cfg.delta_k) {
            eff = static_cast<int64_t>(n_expert_used);
        } else if (cfg.delta_k < 0 && eff < INT64_MIN - cfg.delta_k) {
            eff = 1;
        } else {
            eff = std::clamp<int64_t>(eff + cfg.delta_k, 1, static_cast<int64_t>(n_expert_used));
        }
    }
    if (cfg.max_k > 0) {
        eff = std::clamp<int64_t>(std::min<int64_t>(eff, static_cast<int64_t>(cfg.max_k)), 1, static_cast<int64_t>(n_expert_used));
    }
    return static_cast<int>(eff);
}

inline float compute_moe_width_renorm(float total_w, float kept_sum) {
    if (!std::isfinite(total_w) || total_w <= 0.0f || !std::isfinite(kept_sum) || kept_sum <= 0.0f) {
        return 1.0f;
    }
    const float r = total_w / kept_sum;
    if (!std::isfinite(r) || r <= 0.0f) {
        return 1.0f;
    }
    return r;
}

inline float apply_moe_width_renorm_lane(float kept_w, float renorm) {
    return (kept_w == 0.0f) ? 0.0f : (kept_w * renorm);
}

// Host reference matching topk_moe_kernel pruning + renorm logic exactly (for unit testing).
inline void moe_width_prune_host_ref(
        float *   weights,
        int32_t * ids,
        int       n_expert_used,
        float     top_p,
        int       min_k,
        int       max_k,
        int       warp_size = 32) {
    const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);
    if (!((use_top_p || max_k < n_expert_used) && n_expert_used > 0 && n_expert_used <= warp_size)) {
        return;
    }
    const int eff_min_k = std::max(1, min_k);
    const int eff_max_k = std::clamp(max_k, 1, n_expert_used);

    float total_w = 0.0f;
    for (int lane = 0; lane < n_expert_used; ++lane) {
        total_w += weights[lane];
    }
    const bool finite_total = std::isfinite(total_w) && total_w > 0.0f;

    float excl_cum = 0.0f;
    bool  keep[64] = {};
    float kept_sum = 0.0f;
    for (int lane = 0; lane < n_expert_used; ++lane) {
        const float w_lane = weights[lane];
        const float p_lane = (finite_total && std::isfinite(w_lane)) ? (w_lane / total_w) : 0.0f;
        const bool  k      = (lane < eff_max_k) && (!use_top_p || lane < eff_min_k || excl_cum < top_p);
        keep[lane]         = k;
        if (k) {
            kept_sum += w_lane;
        }
        excl_cum += p_lane;
    }

    const float renorm = compute_moe_width_renorm(total_w, kept_sum);
    for (int lane = 0; lane < n_expert_used; ++lane) {
        if (keep[lane]) {
            weights[lane] = apply_moe_width_renorm_lane(weights[lane], renorm);
        } else {
            weights[lane] = 0.0f;
            ids[lane]     = -1;
        }
    }
}

inline bool moe_width_parse_bool_flag_strict(const char * s) {
    return s != nullptr && s[0] == '1' && s[1] == '\0';
}

inline bool moe_width_is_active(int n_expert_used, const moe_width_env_config & cfg, int warp_size = 32) {
    if (n_expert_used <= 0 || n_expert_used > warp_size) {
        return false;
    }
    const bool use_top_p = (cfg.top_p > 0.0f && cfg.top_p < 1.0f);
    const int  eff_max_k = compute_moe_width_eff_max_k(n_expert_used, cfg);
    return use_top_p || eff_max_k < n_expert_used;
}

enum class topk_moe_overlap_mode {
    NONE,        // no input/output overlap (or n_rows <= 1): standard multi-WG kernel
    WG_BARRIER,  // logits overlap only, 1 < n_rows <= max_barrier_rows: 1-WG kernel with group_barrier
    POOL_STAGE,  // logits/bias overlap with n_rows > max_barrier_rows or bias overlap: pool-staged multi-WG
    REFUSE,      // unsafe overlap (outputs alias, unexpected external src overlap, or overlap disabled)
};

inline bool moe_ranges_overlap(uintptr_t a_start, size_t a_size, uintptr_t b_start, size_t b_size) {
    if (a_size == 0 || b_size == 0) {
        return false;
    }
    const uintptr_t a_end = (a_start > UINTPTR_MAX - a_size) ? UINTPTR_MAX : (a_start + a_size);
    const uintptr_t b_end = (b_start > UINTPTR_MAX - b_size) ? UINTPTR_MAX : (b_start + b_size);
    return (b_start < a_end) && (a_start < b_end);
}

// Deliberate safety fix over pre-#50 main: leaf (GGML_OP_NONE) logits and prob_bias tensors
// are included in overlap scanning so multi-row output aliasing against leaf inputs is caught
// (while unrelated leaf tensors remain skipped, and safe n_rows <= 1 logits/bias overlap still
// selects NONE).
inline bool topk_moe_should_scan_overlap_src(
        const void * src,
        bool         src_is_leaf_op,
        const void * logits,
        const void * prob_bias) {
    if (src == nullptr) {
        return false;
    }
    if (src_is_leaf_op && src != logits && src != prob_bias) {
        return false;
    }
    return true;
}

// Exact alias check for delayed_softmax (probs_reshaped): accepts either logits itself or a
// same-data, same-span GGML_OP_RESHAPE view directly over logits.
inline bool topk_moe_is_logits_alias(
        const void * src,
        bool         src_is_reshape_op,
        const void * src0,
        const void * src_data,
        size_t       src_span_bytes,
        const void * logits,
        const void * logits_data,
        size_t       logits_span_bytes) {
    if (src == nullptr || logits == nullptr) {
        return false;
    }
    if (src == logits) {
        return true;
    }
    return src_is_reshape_op &&
           src0 == logits &&
           src_data != nullptr &&
           src_data == logits_data &&
           src_span_bytes > 0 &&
           src_span_bytes == logits_span_bytes;
}

// Deliberate safety fix over pre-#50 main: outputs_overlap (ids/weights aliasing) and
// unexpected_src_overlap always return REFUSE even for n_rows <= 1 and flag-OFF, falling back
// safely to unfused ops rather than corrupting outputs in place.
inline topk_moe_overlap_mode select_topk_moe_overlap_mode(
        int  n_rows,
        bool outputs_overlap,
        bool unexpected_src_overlap,
        bool logits_overlap,
        bool bias_overlap,
        bool allow_overlap,
        int  max_barrier_rows) {
    if (outputs_overlap || unexpected_src_overlap) {
        return topk_moe_overlap_mode::REFUSE;
    }
    if (!logits_overlap && !bias_overlap) {
        return topk_moe_overlap_mode::NONE;
    }
    if (n_rows <= 1) {
        return topk_moe_overlap_mode::NONE;
    }
    if (!allow_overlap) {
        return topk_moe_overlap_mode::REFUSE;
    }
    if (!bias_overlap && max_barrier_rows >= 2 && n_rows <= max_barrier_rows) {
        return topk_moe_overlap_mode::WG_BARRIER;
    }
    return topk_moe_overlap_mode::POOL_STAGE;
}

struct topk_moe_overlap_plan {
    topk_moe_overlap_mode mode           = topk_moe_overlap_mode::REFUSE;
    bool                  logits_overlap = false;
    bool                  bias_overlap   = false;
};

#if defined(GGML_MAX_SRC) && defined(GGML_BACKEND_API)
inline size_t topk_moe_tensor_span_bytes(const ggml_tensor * t) {
    if (!t || !t->buffer) {
        return 0;
    }
    size_t span = ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(t->buffer), t);
    if (t->ne[0] > 0 && t->ne[1] > 0 && t->ne[2] > 0 && t->ne[3] > 0) {
        const size_t elem_bytes = ggml_type_size(t->type);
        const size_t max_off =
            (size_t) (t->ne[0] - 1) * t->nb[0] +
            (size_t) (t->ne[1] - 1) * t->nb[1] +
            (size_t) (t->ne[2] - 1) * t->nb[2] +
            (size_t) (t->ne[3] - 1) * t->nb[3];
        if (max_off <= SIZE_MAX - elem_bytes) {
            span = std::max(span, max_off + elem_bytes);
        }
    }
    return span;
}

inline bool topk_moe_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
        return false;
    }
    return moe_ranges_overlap(
        reinterpret_cast<uintptr_t>(a->data), topk_moe_tensor_span_bytes(a),
        reinterpret_cast<uintptr_t>(b->data), topk_moe_tensor_span_bytes(b));
}

// Host-side overlap planner shared directly between ggml_sycl_plan_topk_moe_overlap and unit tests.
// Queries `max_barrier_rows_fn` lazily only when multi-row overlap handling is active.
template <typename MaxBarrierRowsFn>
inline topk_moe_overlap_plan topk_moe_plan_graph_overlap(
        const ggml_tensor * const * nodes,
        const int                   node_idx,
        const int                   node_count,
        const int *                 out_nodes,
        const int                   out_count,
        const ggml_tensor *         logits,
        const ggml_tensor *         prob_bias,
        const ggml_tensor *         ids,
        const ggml_tensor *         weights,
        const bool                  allow_overlap,
        MaxBarrierRowsFn &&         max_barrier_rows_fn) {
    topk_moe_overlap_plan plan;
    const bool outputs_overlap = topk_moe_tensors_overlap(ids, weights);
    bool       unexpected_src_overlap = false;

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = nodes[out_nodes[i]];
        for (int j = node_idx; j < node_idx + node_count; ++j) {
            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = nodes[j]->src[src_idx];
                if (!topk_moe_should_scan_overlap_src(
                        src, src != nullptr && src->op == GGML_OP_NONE, logits, prob_bias)) {
                    continue;
                }
                if (topk_moe_tensors_overlap(dst, src)) {
                    bool elided = false;
                    for (int k = node_idx; k < j; ++k) {
                        if (nodes[k] == src) {
                            elided = true;
                            break;
                        }
                    }
                    if (!elided) {
                        const bool is_logits_alias = topk_moe_is_logits_alias(
                            src,
                            src->op == GGML_OP_RESHAPE,
                            src->src[0],
                            src->data,
                            topk_moe_tensor_span_bytes(src),
                            logits,
                            logits != nullptr ? logits->data : nullptr,
                            topk_moe_tensor_span_bytes(logits));
                        if (is_logits_alias) {
                            plan.logits_overlap = true;
                        } else if (prob_bias != nullptr && src == prob_bias) {
                            plan.bias_overlap = true;
                        } else {
                            unexpected_src_overlap = true;
                        }
                    }
                }
            }
        }
    }

    const int n_rows = (int) ggml_nrows(nodes[node_idx]);
    int max_barrier_rows = 16;
    if (allow_overlap && (plan.logits_overlap || plan.bias_overlap) && n_rows > 1) {
        max_barrier_rows = max_barrier_rows_fn();
    }
    plan.mode = select_topk_moe_overlap_mode(
        n_rows, outputs_overlap, unexpected_src_overlap,
        plan.logits_overlap, plan.bias_overlap, allow_overlap, max_barrier_rows);
    return plan;
}
#endif
