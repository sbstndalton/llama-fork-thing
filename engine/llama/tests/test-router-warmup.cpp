// Release-safe unit tests for post-load child decode warm-up (Issue #32 / PR #33).
// Uses CHECK() macro so every check executes under Release (-O3 -DNDEBUG).

#include "../tools/server/server-router-warmup.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_checks = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static void test_strict_parser() {
    // Default / empty / zero -> 0
    CHECK(server_parse_router_warmup_tokens(nullptr) == 0);
    CHECK(server_parse_router_warmup_tokens("") == 0);
    CHECK(server_parse_router_warmup_tokens("0") == 0);
    CHECK(server_parse_router_warmup_tokens("000") == 0);

    // Reject signs, whitespace (leading or trailing), non-digits, overflow (ERANGE)
    CHECK(server_parse_router_warmup_tokens("-1") == 0);
    CHECK(server_parse_router_warmup_tokens("+16") == 0);
    CHECK(server_parse_router_warmup_tokens(" 64") == 0);
    CHECK(server_parse_router_warmup_tokens("64 ") == 0);
    CHECK(server_parse_router_warmup_tokens("\t32") == 0);
    CHECK(server_parse_router_warmup_tokens("64x") == 0);
    CHECK(server_parse_router_warmup_tokens("abc") == 0);
    CHECK(server_parse_router_warmup_tokens("999999999999999999999999999999999") == 0);

    // Valid values + clamping at 512
    CHECK(server_parse_router_warmup_tokens("1") == 1);
    CHECK(server_parse_router_warmup_tokens("32") == 32);
    CHECK(server_parse_router_warmup_tokens("512") == 512);
    CHECK(server_parse_router_warmup_tokens("513") == 512);
    CHECK(server_parse_router_warmup_tokens("10000") == 512);
}

static void test_plan_gates() {
    server_warmup_context_info ok_info;
    ok_info.n_ctx = 4096;

    // Default off -> strict no-op
    CHECK(!server_plan_post_load_warmup(nullptr, ok_info).should_run());
    CHECK(!server_plan_post_load_warmup("0", ok_info).should_run());
    CHECK(server_plan_post_load_warmup("64", ok_info).n_tokens == 64);

    // Skip on sleep wakeup (is_resume)
    {
        auto info = ok_info;
        info.is_resume = true;
        CHECK(!server_plan_post_load_warmup("64", info).should_run());
    }
    // Skip on embedding, pooling/rerank, decision, encoder-only, enc-dec
    {
        auto info = ok_info;
        info.is_embedding = true;
        CHECK(!server_plan_post_load_warmup("64", info).should_run());
    }
    {
        auto info = ok_info;
        info.has_pooling = true;
        CHECK(!server_plan_post_load_warmup("64", info).should_run());
    }
    {
        auto info = ok_info;
        info.is_decision = true;
        CHECK(!server_plan_post_load_warmup("64", info).should_run());
    }
    {
        auto info = ok_info;
        info.has_decoder = false;
        CHECK(!server_plan_post_load_warmup("64", info).should_run());
    }
    {
        auto info = ok_info;
        info.has_encoder = true;
        CHECK(!server_plan_post_load_warmup("64", info).should_run());
    }

    // Clamp to n_ctx - 1; skip if n_ctx <= 1
    {
        auto info = ok_info;
        info.n_ctx = 17;
        CHECK(server_plan_post_load_warmup("64", info).n_tokens == 16);
        info.n_ctx = 1;
        CHECK(!server_plan_post_load_warmup("64", info).should_run());
    }
}

static void test_driver_execution_and_cleanup() {
    server_warmup_context_info ok_info;
    ok_info.n_ctx = 4096;

    // 1. Default-off plan executes 0 decode steps and 0 clear calls
    {
        int steps = 0, clears = 0;
        const auto plan = server_plan_post_load_warmup("0", ok_info);
        const auto res = server_run_post_load_warmup(
            plan,
            [&](int32_t) { steps++; return true; },
            [&]() { clears++; });
        CHECK(!res.ran);
        CHECK(res.ok);
        CHECK(res.steps_done == 0);
        CHECK(steps == 0);
        CHECK(clears == 0);
    }

    // 2. Active plan runs exact sequential positions 0..31 and clears KV once
    {
        std::vector<int32_t> seen_pos;
        int clears = 0;
        const auto plan = server_plan_post_load_warmup("32", ok_info);
        const auto res = server_run_post_load_warmup(
            plan,
            [&](int32_t pos) { seen_pos.push_back(pos); return true; },
            [&]() { clears++; });
        CHECK(res.ran);
        CHECK(res.ok);
        CHECK(res.steps_done == 32);
        CHECK(seen_pos.size() == 32);
        for (int32_t i = 0; i < 32; ++i) {
            CHECK(seen_pos[i] == i);
        }
        CHECK(clears == 1);
    }

    // 3. Fail-open on decode error at pos=5: stops immediately AND still clears KV once!
    {
        int steps = 0, clears = 0;
        const auto plan = server_plan_post_load_warmup("32", ok_info);
        const auto res = server_run_post_load_warmup(
            plan,
            [&](int32_t pos) {
                if (pos == 5) {
                    return false;
                }
                steps++;
                return true;
            },
            [&]() { clears++; });
        CHECK(res.ran);
        CHECK(!res.ok);
        CHECK(res.steps_done == 5);
        CHECK(steps == 5);
        CHECK(clears == 1);
    }
}

int main() {
    test_strict_parser();
    test_plan_gates();
    test_driver_execution_and_cleanup();
    std::printf("test-router-warmup: ALL 3 TESTS PASSED (%d checks executed)\n", g_checks);
    return 0;
}
