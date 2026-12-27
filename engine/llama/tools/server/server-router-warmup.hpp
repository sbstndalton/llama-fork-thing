#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <string>

// Opt-in post-load decode warm-up helper (Issue #32).
//
// Runs inside the child server at the end of load_model() BEFORE SERVER_STATE_READY
// is emitted, so:
//   - server_monitor is never blocked (no pipe deadlock or control-plane stall),
//   - unload/shutdown during LOADING terminates the child cleanly without racing LOADED,
//   - slots, slot.prompt, --cache-ram prompt_cache, and HTTP metrics are never touched,
//   - KV / recurrent memory is explicitly cleared and perf counters reset immediately after.
//
// Controlled via env var LLAMA_ROUTER_WARMUP_TOKENS (default unset/0 = strict no-op).
// Values are strictly decimal unsigned integers, clamped to [0, 512] and to n_ctx - 1.

static constexpr int32_t LLAMA_ROUTER_WARMUP_MAX_TOKENS = 512;

// Strict decimal parser: rejects nullptr, empty, leading/trailing whitespace, signs,
// non-digits, and ERANGE overflow (all return 0). Positive values clamp to [1, 512].
static inline int32_t server_parse_router_warmup_tokens(const char * val) {
    if (val == nullptr || *val == 0) {
        return 0;
    }
    // Reject leading whitespace, signs, or any non-digit character
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(val); *p != 0; ++p) {
        if (!std::isdigit(*p)) {
            return 0;
        }
    }
    errno = 0;
    char * end = nullptr;
    const unsigned long parsed = std::strtoul(val, &end, 10);
    if (errno == ERANGE || end == val || *end != 0 || parsed == 0) {
        return 0;
    }
    if (parsed > (unsigned long) LLAMA_ROUTER_WARMUP_MAX_TOKENS) {
        return LLAMA_ROUTER_WARMUP_MAX_TOKENS;
    }
    return static_cast<int32_t>(parsed);
}

struct server_warmup_context_info {
    bool    is_resume     = false; // skip on sleep wakeup
    bool    is_embedding  = false; // skip on --embeddings
    bool    has_pooling   = false; // skip on rerank / pooled models
    bool    is_decision   = false; // skip on decision classifier models
    bool    has_decoder   = true;  // skip on encoder-only models
    bool    has_encoder   = false; // skip on enc-dec models (different decode setup)
    int32_t n_ctx         = 0;     // target context size
};

struct server_warmup_plan {
    int32_t n_tokens = 0;

    bool should_run() const {
        return n_tokens > 0;
    }
};

static inline server_warmup_plan server_plan_post_load_warmup(
        const char * env_val,
        const server_warmup_context_info & info) {
    server_warmup_plan plan;
    const int32_t requested = server_parse_router_warmup_tokens(env_val);
    if (requested <= 0) {
        return plan;
    }
    if (info.is_resume || info.is_embedding || info.has_pooling ||
        info.is_decision || !info.has_decoder || info.has_encoder) {
        return plan;
    }
    if (info.n_ctx <= 1) {
        return plan;
    }
    plan.n_tokens = std::min(requested, info.n_ctx - 1);
    return plan;
}

struct server_warmup_result {
    bool    ran         = false;
    bool    ok          = true;
    int32_t steps_done  = 0;
};

// Executes the planned sequential decode steps [0, plan.n_tokens) and ALWAYS invokes
// clear_fn() afterwards (even if a decode step fails), ensuring zero residual KV/state.
template <typename DecodeStepFn, typename ClearFn>
static inline server_warmup_result server_run_post_load_warmup(
        const server_warmup_plan & plan,
        DecodeStepFn && decode_step_fn,
        ClearFn && clear_fn) {
    server_warmup_result res;
    if (!plan.should_run()) {
        return res;
    }
    res.ran = true;
    for (int32_t pos = 0; pos < plan.n_tokens; ++pos) {
        if (!decode_step_fn(pos)) {
            res.ok = false;
            break;
        }
        res.steps_done++;
    }
    clear_fn();
    return res;
}
