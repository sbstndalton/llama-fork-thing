// Clean-room MIT unit tests for PR-UP2 kill-switched Unsloth pins.
// Every switch is exercised through its real production function across unset,
// empty (""), "0", and "1" so inverting any switch or breaking empty==unset fails.

#include "llama-env-switch.h"
#include "../ggml/src/ggml-cpu/fa-env.h"
#include "llama-context.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-moe-cache.h"
#include "models.h"
#include "server-context.h"
#include "server-queue.h"
#include "speculative.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <thread>
#include <vector>

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
    } \
} while (0)

struct scoped_env {
    const char * name;
    explicit scoped_env(const char * n) : name(n) {}
    ~scoped_env() { unsetenv(name); }
};

static void test_env_parser_unified() {
    CHECK(llama_env_flag_parse(nullptr, true)  == true);
    CHECK(llama_env_flag_parse("",      true)  == true);
    CHECK(llama_env_flag_parse("1",     true)  == true);
    CHECK(llama_env_flag_parse("0",     true)  == false);

    CHECK(llama_env_flag_parse(nullptr, false) == false);
    CHECK(llama_env_flag_parse("",      false) == false);
    CHECK(llama_env_flag_parse("0",     false) == false);
    CHECK(llama_env_flag_parse("1",     false) == true);
}

// 1. #622 LLAMA_MOE_CACHE_SKIP_MTP (default ON; =0 disables)
static void test_skip_mtp_switch() {
    scoped_env guard("LLAMA_MOE_CACHE_SKIP_MTP");
    size_t b = 0, e = 0;

    // Unset -> enabled: target excludes layer 48, MTP excludes layers 0..47
    unsetenv("LLAMA_MOE_CACHE_SKIP_MTP");
    llama_moe_cache::layer_range_for(49, 48, 1, -1, LLAMA_CONTEXT_TYPE_DEFAULT, b, e);
    CHECK(b == 0 && e == 48);
    llama_moe_cache::layer_range_for(49, 48, 1, -1, LLAMA_CONTEXT_TYPE_MTP, b, e);
    CHECK(b == 48 && e == 49);

    // Empty "" behaves identically to unset
    setenv("LLAMA_MOE_CACHE_SKIP_MTP", "", 1);
    llama_moe_cache::layer_range_for(49, 48, 1, -1, LLAMA_CONTEXT_TYPE_DEFAULT, b, e);
    CHECK(b == 0 && e == 48);

    // Explicit "1" -> enabled
    setenv("LLAMA_MOE_CACHE_SKIP_MTP", "1", 1);
    llama_moe_cache::layer_range_for(49, 48, 1, -1, LLAMA_CONTEXT_TYPE_MTP, b, e);
    CHECK(b == 48 && e == 49);

    // Explicit "0" -> disabled: both target and MTP keep all 49 layers
    setenv("LLAMA_MOE_CACHE_SKIP_MTP", "0", 1);
    llama_moe_cache::layer_range_for(49, 48, 1, -1, LLAMA_CONTEXT_TYPE_DEFAULT, b, e);
    CHECK(b == 0 && e == 49);
    llama_moe_cache::layer_range_for(49, 48, 1, -1, LLAMA_CONTEXT_TYPE_MTP, b, e);
    CHECK(b == 0 && e == 49);

    // Models with router_layer >= 0 always keep all layers even when enabled
    setenv("LLAMA_MOE_CACHE_SKIP_MTP", "1", 1);
    llama_moe_cache::layer_range_for(49, 48, 1, 48, LLAMA_CONTEXT_TYPE_DEFAULT, b, e);
    CHECK(b == 0 && e == 49);
}

// 2. #585 LLAMA_QSA_ALLFIT_BYPASS (default OFF on this fork; =1 enables)
static void test_allfit_bypass_switch() {
    scoped_env guard("LLAMA_QSA_ALLFIT_BYPASS");

    unsetenv("LLAMA_QSA_ALLFIT_BYPASS");
    CHECK(llama_qwen4exp_qsa_allfit_enabled() == false);

    setenv("LLAMA_QSA_ALLFIT_BYPASS", "", 1);
    CHECK(llama_qwen4exp_qsa_allfit_enabled() == false);

    setenv("LLAMA_QSA_ALLFIT_BYPASS", "0", 1);
    CHECK(llama_qwen4exp_qsa_allfit_enabled() == false);

    setenv("LLAMA_QSA_ALLFIT_BYPASS", "1", 1);
    CHECK(llama_qwen4exp_qsa_allfit_enabled() == true);
}

// 3. #670 LLAMA_QSA_KPOOL_REUSE (default ON; =0 disables)
static void test_kpool_reuse_switch() {
    scoped_env guard("LLAMA_QSA_KPOOL_REUSE");

    llama_memory_hybrid_idx::kpool_scratch scr;
    std::vector<uint32_t> is_new, rep_gen;
    uint32_t gen = 0;

    // Disabled ("0"): kpool_take_scratch must NOT borrow or touch counters
    setenv("LLAMA_QSA_KPOOL_REUSE", "0", 1);
    scr.rep_gen.assign(32, 3);
    scr.is_new.assign(32, 0);
    scr.generation = 5;
    CHECK(llama_memory_hybrid_idx::kpool_take_scratch(scr, is_new, rep_gen, gen) == false);
    CHECK(scr.n_take == 0 && scr.n_reuse == 0);
    CHECK(scr.rep_gen.size() == 32 && rep_gen.empty());

    // Unset -> enabled: borrows existing tags and increments n_take & n_reuse
    unsetenv("LLAMA_QSA_KPOOL_REUSE");
    CHECK(llama_memory_hybrid_idx::kpool_take_scratch(scr, is_new, rep_gen, gen) == true);
    CHECK(scr.n_take == 1 && scr.n_reuse == 1);
    CHECK(rep_gen.size() == 32 && gen == 5 && scr.rep_gen.empty());

    // Empty "" -> behaves identically to unset (enabled)
    setenv("LLAMA_QSA_KPOOL_REUSE", "", 1);
    scr.rep_gen = std::move(rep_gen);
    scr.is_new  = std::move(is_new);
    scr.generation = 6;
    CHECK(llama_memory_hybrid_idx::kpool_take_scratch(scr, is_new, rep_gen, gen) == true);
    CHECK(scr.n_take == 2 && scr.n_reuse == 2 && gen == 6);

    // Explicit "1" -> enabled
    setenv("LLAMA_QSA_KPOOL_REUSE", "1", 1);
    CHECK(llama_memory_hybrid_idx::kpool_take_scratch(scr, is_new, rep_gen, gen) == true);
    CHECK(scr.n_take == 3 && scr.n_reuse == 2); // scr.rep_gen was empty on this call
}

// 4. #614 LLAMA_MTP_ASYNC_HROWS (default ON; =0 disables) - both speculative.cpp and llama-context.cpp
static void test_mtp_async_hrows_switch() {
    scoped_env guard("LLAMA_MTP_ASYNC_HROWS");

    unsetenv("LLAMA_MTP_ASYNC_HROWS");
    CHECK(common_speculative_mtp_async_hrows_enabled() == true);
    CHECK(llama_h_nextn_async_enabled() == true);

    setenv("LLAMA_MTP_ASYNC_HROWS", "", 1);
    CHECK(common_speculative_mtp_async_hrows_enabled() == true);
    CHECK(llama_h_nextn_async_enabled() == true);

    setenv("LLAMA_MTP_ASYNC_HROWS", "1", 1);
    CHECK(common_speculative_mtp_async_hrows_enabled() == true);
    CHECK(llama_h_nextn_async_enabled() == true);

    setenv("LLAMA_MTP_ASYNC_HROWS", "0", 1);
    CHECK(common_speculative_mtp_async_hrows_enabled() == false);
    CHECK(llama_h_nextn_async_enabled() == false);
}

// 5. #579 LLAMA_SPEC_STOP_TRIM (default ON; =0 disables)
static void test_spec_stop_trim_switch() {
    scoped_env guard("LLAMA_SPEC_STOP_TRIM");

    unsetenv("LLAMA_SPEC_STOP_TRIM");
    CHECK(server_spec_stop_trim_enabled() == true);

    setenv("LLAMA_SPEC_STOP_TRIM", "", 1);
    CHECK(server_spec_stop_trim_enabled() == true);

    setenv("LLAMA_SPEC_STOP_TRIM", "1", 1);
    CHECK(server_spec_stop_trim_enabled() == true);

    setenv("LLAMA_SPEC_STOP_TRIM", "0", 1);
    CHECK(server_spec_stop_trim_enabled() == false);
}

// 6. #607 LLAMA_SERVER_SPEC_PROMPT_COPY (default OFF -> skip; =1 forces copy) + full drafter-type table
static void test_spec_prompt_copy_switch_and_types() {
    scoped_env guard("LLAMA_SERVER_SPEC_PROMPT_COPY");

    unsetenv("LLAMA_SERVER_SPEC_PROMPT_COPY");
    CHECK(server_spec_prompt_force_copy() == false);

    setenv("LLAMA_SERVER_SPEC_PROMPT_COPY", "", 1);
    CHECK(server_spec_prompt_force_copy() == false);

    setenv("LLAMA_SERVER_SPEC_PROMPT_COPY", "0", 1);
    CHECK(server_spec_prompt_force_copy() == false);

    setenv("LLAMA_SERVER_SPEC_PROMPT_COPY", "1", 1);
    CHECK(server_spec_prompt_force_copy() == true);

    // Null speculative handle
    CHECK(common_speculative_need_prompt(nullptr) == false);

    // Drafters that NEVER read prompt
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE)   == false);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3)   == false);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)   == false);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)   == false);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)  == false);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) == false);

    // Drafters that DO read prompt (MTP restricted vocab scan, n-gram drafters, unknown/none)
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_DRAFT_MTP)      == true);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE)   == true);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K)    == true);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V)  == true);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_NGRAM_MOD)      == true);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE)    == true);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_NONE)           == true);
    CHECK(common_speculative_type_needs_prompt(COMMON_SPECULATIVE_TYPE_COUNT)          == true);
}

// 7. #644 LLAMA_SERVER_LAZY_YIELD (default ON; =0 restores eager wake)
static bool allow_metrics_or_slot_get(const server_task & task) {
    return task.type == SERVER_TASK_TYPE_METRICS || task.type == SERVER_TASK_TYPE_SLOT_GET;
}

static void run_lazy_yield_suppression_case(const char * env_val) {
    scoped_env guard("LLAMA_SERVER_LAZY_YIELD");
    if (env_val == nullptr) {
        unsetenv("LLAMA_SERVER_LAZY_YIELD");
    } else {
        setenv("LLAMA_SERVER_LAZY_YIELD", env_val, 1);
    }

    server_queue q;
    auto make_task = [&](server_task_type tp) {
        server_task t(tp);
        t.id = q.get_new_id();
        return t;
    };

    std::atomic<int> yield_cb_calls{0};
    std::atomic<int> non_yield_completions{0};
    std::atomic<int> yield_cycles{0};
    std::promise<void> done_p;
    auto done_f = done_p.get_future();

    q.on_yield_accepts(allow_metrics_or_slot_get);
    q.on_new_task([&](server_task && task, bool is_yielding) -> bool {
        if (is_yielding) {
            yield_cb_calls.fetch_add(1);
            return allow_metrics_or_slot_get(task);
        }
        if (task.type == SERVER_TASK_TYPE_COMPLETION) {
            non_yield_completions.fetch_add(1);
        }
        return true;
    });
    q.on_update_slots([&]() {
        const int cyc = yield_cycles.fetch_add(1);
        if (cyc == 0) {
            q.post(make_task(SERVER_TASK_TYPE_COMPLETION));
            q.yield_to_queue([&]() {
                q.post(make_task(SERVER_TASK_TYPE_COMPLETION));
            });
        } else if (non_yield_completions.load() >= 2) {
            q.terminate();
            done_p.set_value();
        }
    });

    std::thread loop_thr([&]() { q.start_loop(-1); });
    q.post(make_task(SERVER_TASK_TYPE_NEXT_RESPONSE));
    CHECK(done_f.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    loop_thr.join();

    CHECK(yield_cb_calls.load() == 0);
    CHECK(non_yield_completions.load() == 2);
}

static void test_lazy_yield_wakes_on_allowed_task_before_and_during_yield() {
    scoped_env guard("LLAMA_SERVER_LAZY_YIELD");
    setenv("LLAMA_SERVER_LAZY_YIELD", "1", 1);

    server_queue q;
    auto make_task = [&](server_task_type tp) {
        server_task t(tp);
        t.id = q.get_new_id();
        return t;
    };

    std::atomic<int> metrics_while_yielding{0};
    std::atomic<int> slot_get_while_yielding{0};
    std::atomic<int> declined_during_yield{0};
    std::atomic<int> completions_after_yield{0};
    std::atomic<int> phase{0};

    std::promise<void> slot_get_served_p;
    auto slot_get_served_f = slot_get_served_p.get_future();
    std::promise<void> done_p;
    auto done_f = done_p.get_future();

    q.on_yield_accepts(allow_metrics_or_slot_get);
    q.on_new_task([&](server_task && task, bool is_yielding) -> bool {
        if (is_yielding) {
            if (task.type == SERVER_TASK_TYPE_METRICS) {
                metrics_while_yielding.fetch_add(1);
                return true;
            }
            if (task.type == SERVER_TASK_TYPE_SLOT_GET) {
                slot_get_while_yielding.fetch_add(1);
                slot_get_served_p.set_value();
                return true;
            }
            declined_during_yield.fetch_add(1);
            return false;
        }
        if (task.type == SERVER_TASK_TYPE_COMPLETION) {
            completions_after_yield.fetch_add(1);
        }
        return true;
    });
    q.on_update_slots([&]() {
        const int p = phase.fetch_add(1);
        if (p == 0) {
            q.post(make_task(SERVER_TASK_TYPE_METRICS));
            q.yield_to_queue([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            });

            q.post(make_task(SERVER_TASK_TYPE_COMPLETION));
            q.yield_to_queue([&]() {
                q.post(make_task(SERVER_TASK_TYPE_SLOT_GET));
                CHECK(slot_get_served_f.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
            });
        } else if (completions_after_yield.load() >= 1) {
            q.terminate();
            done_p.set_value();
        }
    });

    std::thread loop_thr([&]() { q.start_loop(-1); });
    q.post(make_task(SERVER_TASK_TYPE_NEXT_RESPONSE));
    CHECK(done_f.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    loop_thr.join();

    CHECK(metrics_while_yielding.load() == 1);
    CHECK(slot_get_while_yielding.load() == 1);
    CHECK(declined_during_yield.load() >= 1);
    CHECK(completions_after_yield.load() == 1);
}

static void test_eager_yield_killswitch() {
    scoped_env guard("LLAMA_SERVER_LAZY_YIELD");
    setenv("LLAMA_SERVER_LAZY_YIELD", "0", 1);

    server_queue q;
    auto make_task = [&](server_task_type tp) {
        server_task t(tp);
        t.id = q.get_new_id();
        return t;
    };

    std::atomic<int> declined_while_yielding{0};
    std::atomic<int> completions_served{0};
    std::atomic<int> phase{0};
    std::promise<void> done_p;
    auto done_f = done_p.get_future();

    q.on_yield_accepts(allow_metrics_or_slot_get);
    q.on_new_task([&](server_task && task, bool is_yielding) -> bool {
        if (is_yielding) {
            if (!allow_metrics_or_slot_get(task)) {
                declined_while_yielding.fetch_add(1);
                return false;
            }
            return true;
        }
        if (task.type == SERVER_TASK_TYPE_COMPLETION) {
            completions_served.fetch_add(1);
        }
        return true;
    });
    q.on_update_slots([&]() {
        const int p = phase.fetch_add(1);
        if (p == 0) {
            q.post(make_task(SERVER_TASK_TYPE_COMPLETION));
            q.yield_to_queue([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            });
        } else if (completions_served.load() >= 1) {
            q.terminate();
            done_p.set_value();
        }
    });

    std::thread loop_thr([&]() { q.start_loop(-1); });
    q.post(make_task(SERVER_TASK_TYPE_NEXT_RESPONSE));
    CHECK(done_f.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    loop_thr.join();

    CHECK(declined_while_yielding.load() >= 1);
    CHECK(completions_served.load() == 1);
}


static void test_cpu_fa_q8_env_toggles() {
    for (const char * var : { "GGML_CPU_FA_Q8_PREFETCH", "GGML_CPU_FA_Q8_VNNI_PREFILL" }) {
        unsetenv(var);
        CHECK(!ggml_cpu_fa_env_is_one(var));
        setenv(var, "0", 1);
        CHECK(!ggml_cpu_fa_env_is_one(var));
        setenv(var, "\x01", 1);
        CHECK(!ggml_cpu_fa_env_is_one(var));
        setenv(var, "10", 1);
        CHECK(!ggml_cpu_fa_env_is_one(var));
        setenv(var, "1", 1);
        CHECK(ggml_cpu_fa_env_is_one(var));
        unsetenv(var);
    }
}

int main() {
    test_env_parser_unified();
    test_skip_mtp_switch();
    test_allfit_bypass_switch();
    test_kpool_reuse_switch();
    test_mtp_async_hrows_switch();
    test_spec_stop_trim_switch();
    test_spec_prompt_copy_switch_and_types();
    run_lazy_yield_suppression_case(nullptr);
    run_lazy_yield_suppression_case("");
    run_lazy_yield_suppression_case("1");
    test_lazy_yield_wakes_on_allowed_task_before_and_during_yield();
    test_eager_yield_killswitch();
    test_cpu_fa_q8_env_toggles();

    std::printf("test-up2-unsloth-pins: %d/%d checks passed\n", g_checks - g_failed, g_checks);
    return g_failed == 0 ? 0 : 1;
}
