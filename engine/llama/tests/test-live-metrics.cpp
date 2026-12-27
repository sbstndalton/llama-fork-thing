// Unit tests for timer-neutral live /metrics.

#include "server-common.h"
#include "server-queue.h"
#include "server-task.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <regex>
#include <sstream>
#include <string>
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

static std::map<std::string, std::pair<std::string, double>> parse_prometheus(const std::string & text) {
    std::map<std::string, std::string> types;
    std::map<std::string, std::pair<std::string, double>> out;
    std::istringstream iss(text);
    std::string line;
    const std::regex metric_re(R"(^llamacpp:([a-z_]+)\s+([^\s]+)$)");
    while (std::getline(iss, line)) {
        if (line.rfind("# TYPE llamacpp:", 0) == 0) {
            std::istringstream ls(line);
            std::string hash, kw, name, kind;
            ls >> hash >> kw >> name >> kind;
            types[name.substr(9)] = kind;
            continue;
        }
        std::smatch m;
        if (std::regex_match(line, m, metric_re)) {
            const std::string name = m[1].str();
            const double val = std::stod(m[2].str());
            CHECK(types.count(name) == 1);
            CHECK(text.find("# HELP llamacpp:" + name + " ") != std::string::npos);
            CHECK(std::isfinite(val) && val >= 0.0);
            out[name] = { types[name], val };
        }
    }
    return out;
}

static void test_lock_free_atomics() {
    server_live_metrics live;
    CHECK(live.n_requests_prompt.is_lock_free());
    CHECK(live.n_requests_generating.is_lock_free());
    CHECK(live.n_tokens_predicted_live_total.is_lock_free());
    CHECK(live.predicted_tokens_seconds_live.is_lock_free());
}

static void test_idle_and_phase_transitions() {
    server_live_metrics live;
    auto s = live.snapshot();
    CHECK(s.n_requests_prompt == 0);
    CHECK(s.n_requests_generating == 0);
    CHECK(s.n_tokens_predicted_live_total == 0);
    CHECK(s.predicted_tokens_seconds_live == 0.0);

    // prompt processing phase
    live.set_state(1, 0, 0.0);
    s = live.snapshot();
    CHECK(s.n_requests_prompt == 1);
    CHECK(s.n_requests_generating == 0);
    CHECK(s.predicted_tokens_seconds_live == 0.0);

    // generating phase with live token increments
    live.set_state(0, 1, 92.5);
    live.add_predicted_tokens(1);
    live.add_predicted_tokens(1);
    s = live.snapshot();
    CHECK(s.n_requests_prompt == 0);
    CHECK(s.n_requests_generating == 1);
    CHECK(s.n_tokens_predicted_live_total == 2);
    CHECK(std::fabs(s.predicted_tokens_seconds_live - 92.5) < 1e-9);

    // mixed multi-slot (1 prompt + 2 generating)
    live.set_state(1, 2, 185.25);
    live.add_predicted_tokens(3);
    s = live.snapshot();
    CHECK(s.n_requests_prompt == 1);
    CHECK(s.n_requests_generating == 2);
    CHECK(s.n_tokens_predicted_live_total == 5);
    CHECK(std::fabs(s.predicted_tokens_seconds_live - 185.25) < 1e-9);

    // back to idle: live gauges return to 0, monotonic counter stays at 5
    live.set_state(0, 0, 0.0);
    s = live.snapshot();
    CHECK(s.n_requests_prompt == 0);
    CHECK(s.n_requests_generating == 0);
    CHECK(s.n_tokens_predicted_live_total == 5);
    CHECK(s.predicted_tokens_seconds_live == 0.0);
}

static void test_sanitization() {
    server_live_metrics live;
    live.set_state(0, 1, std::numeric_limits<double>::quiet_NaN());
    CHECK(live.snapshot().predicted_tokens_seconds_live == 0.0);

    live.set_state(0, 1, std::numeric_limits<double>::infinity());
    CHECK(live.snapshot().predicted_tokens_seconds_live == 0.0);

    live.set_state(0, 1, -12.5);
    CHECK(live.snapshot().predicted_tokens_seconds_live == 0.0);
}

static void test_prometheus_format_and_scrape_idempotency() {
    server_live_metrics live;
    live.set_state(1, 2, 123.5);
    live.add_predicted_tokens(42);

    server_task_result_metrics r1;
    r1.n_processing_slots = 3;
    r1.metrics.predict.count = 10;
    r1.live = live.snapshot();
    const std::string t1 = r1.to_metrics();

    // second scrape with identical state must not reset live metrics
    server_task_result_metrics r2;
    r2.n_processing_slots = 3;
    r2.metrics.predict.count = 10;
    r2.live = live.snapshot();
    const std::string t2 = r2.to_metrics();

    CHECK(t1 == t2);

    const auto m = parse_prometheus(t1);
    CHECK(m.count("tokens_predicted_total") == 1);
    CHECK(m.at("tokens_predicted_total").first == "counter");
    CHECK(m.at("tokens_predicted_total").second == 10.0);

    CHECK(m.count("tokens_predicted_live_total") == 1);
    CHECK(m.at("tokens_predicted_live_total").first == "counter");
    CHECK(m.at("tokens_predicted_live_total").second == 42.0);

    CHECK(m.count("predicted_tokens_seconds_live") == 1);
    CHECK(m.at("predicted_tokens_seconds_live").first == "gauge");
    CHECK(std::fabs(m.at("predicted_tokens_seconds_live").second - 123.5) < 1e-6);

    CHECK(m.count("requests_processing") == 1);
    CHECK(m.at("requests_processing").first == "gauge");
    CHECK(m.at("requests_processing").second == 3.0);

    CHECK(m.count("requests_prompt") == 1);
    CHECK(m.at("requests_prompt").first == "gauge");
    CHECK(m.at("requests_prompt").second == 1.0);

    CHECK(m.count("requests_generating") == 1);
    CHECK(m.at("requests_generating").first == "gauge");
    CHECK(m.at("requests_generating").second == 2.0);

    // sanitize bad snapshot values inside to_metrics() too
    server_task_result_metrics r_bad;
    r_bad.live.predicted_tokens_seconds_live = std::numeric_limits<double>::infinity();
    const auto m_bad = parse_prometheus(r_bad.to_metrics());
    CHECK(m_bad.at("predicted_tokens_seconds_live").second == 0.0);
}

static void test_metrics_task_timer_neutral_and_does_not_wake() {
    server_queue q;
    std::atomic<int> metrics_seen{0};
    std::atomic<int> sleep_events{0};
    std::atomic<int> wake_events{0};

    q.on_yield_accepts([](const server_task & t) {
        return t.type == SERVER_TASK_TYPE_METRICS;
    });
    q.on_new_task([&](server_task && t, bool) -> bool {
        if (t.type == SERVER_TASK_TYPE_METRICS) {
            metrics_seen.fetch_add(1);
        }
        return true;
    });
    q.on_update_slots([]() {});
    q.on_sleeping_state([&](bool is_sleeping) {
        if (is_sleeping) {
            sleep_events.fetch_add(1);
        } else {
            wake_events.fetch_add(1);
        }
    });

    std::thread loop([&]() { q.start_loop(200); });

    // continuously scrape SERVER_TASK_TYPE_METRICS past the 200ms idle-sleep deadline
    for (int i = 0; i < 12; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        server_task t(SERVER_TASK_TYPE_METRICS);
        t.id = q.get_new_id();
        q.post(std::move(t), true);
    }

    CHECK(q.is_sleeping());
    CHECK(sleep_events.load() == 1);
    CHECK(wake_events.load() == 0);
    CHECK(metrics_seen.load() > 0);

    // posting another metrics task while sleeping must not wake the server
    server_task t(SERVER_TASK_TYPE_METRICS);
    t.id = q.get_new_id();
    q.post(std::move(t), true);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    CHECK(q.is_sleeping());
    CHECK(wake_events.load() == 0);

    q.terminate();
    loop.join();
}

static void test_concurrent_reader_monotonicity() {
    server_live_metrics live;
    std::atomic<bool> done{false};
    std::atomic<int> bad_reads{0};

    constexpr uint64_t kTokens = 20000;
    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&]() {
            uint64_t prev = 0;
            while (!done.load(std::memory_order_acquire)) {
                const auto s = live.snapshot();
                if (s.n_tokens_predicted_live_total < prev ||
                    s.n_requests_prompt < 0 ||
                    s.n_requests_generating < 0 ||
                    !std::isfinite(s.predicted_tokens_seconds_live) ||
                    s.predicted_tokens_seconds_live < 0.0) {
                    bad_reads.fetch_add(1);
                }
                prev = s.n_tokens_predicted_live_total;
            }
        });
    }

    for (uint64_t i = 0; i < kTokens; ++i) {
        if ((i % 100) < 30) {
            live.set_state(1, 0, 0.0);
        } else {
            live.set_state(0, 1, 50.0 + (double)(i % 50));
            live.add_predicted_tokens(1);
        }
    }
    live.set_state(0, 0, 0.0);
    done.store(true, std::memory_order_release);

    for (auto & th : readers) {
        th.join();
    }

    const auto final_s = live.snapshot();
    CHECK(bad_reads.load() == 0);
    CHECK(final_s.n_requests_prompt == 0);
    CHECK(final_s.n_requests_generating == 0);
    CHECK(final_s.predicted_tokens_seconds_live == 0.0);
    CHECK(final_s.n_tokens_predicted_live_total == (kTokens / 100) * 70);
}

static void test_slot_stats_first_token_exclusion() {
    server_slot_stats st;
    st.t_start = 1000;
    st.t_prompt_last = 2000;
    st.t_gen_last = 2000;
    st.n_gen = 1;
    CHECK(st.n_gen_steps() == 0);
    CHECK(st.n_gen_tps() == 0.0);

    st.n_gen = 11;
    st.t_gen_last = 102000; // 100 ms for 10 decode steps -> 100 tok/s
    CHECK(st.n_gen_steps() == 10);
    CHECK(std::fabs(st.n_gen_tps() - 100.0) < 1e-6);
}

int main() {
    test_lock_free_atomics();
    test_idle_and_phase_transitions();
    test_sanitization();
    test_prometheus_format_and_scrape_idempotency();
    test_metrics_task_timer_neutral_and_does_not_wake();
    test_concurrent_reader_monotonicity();
    test_slot_stats_first_token_exclusion();

    if (g_failed > 0) {
        std::fprintf(stderr, "test-live-metrics: %d/%d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("test-live-metrics: %d/%d checks PASSED\n", g_checks, g_checks);
    return 0;
}
