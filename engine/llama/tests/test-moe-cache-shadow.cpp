// Release-safe unit tests for moe_cache_shadow (async copy-queue shadow-slot adaptation).
// Uses CHECK() macro so every check executes under Release (-O3 -DNDEBUG).

#include "../src/llama-moe-cache-lru.h"
#include "../src/llama-moe-cache-shadow.h"

#include <cmath>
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

static void check_lru_invariants(const moe_cache_lru & lru, int32_t n_layer, const moe_cache_shadow & sh) {
    int32_t counted_reserved = 0;
    int32_t counted_filled   = 0;
    int32_t counted_pinned   = 0;
    std::vector<int> seen_slot(lru.n_slots, 0);

    for (int32_t s = 0; s < lru.n_slots; ++s) {
        if (lru.reserved[s]) {
            counted_reserved++;
            CHECK(lru.key_of[s] == -1);
            CHECK(lru.list_of[s] == -1);
            CHECK(lru.prev[s] == -1);
            CHECK(lru.next[s] == -1);
            CHECK(lru.pinned[s] == 0);
        } else {
            if (lru.key_of[s] >= 0) {
                counted_filled++;
                const int32_t il = lru.key_layer(lru.key_of[s]);
                const int32_t e  = lru.key_expert(lru.key_of[s]);
                CHECK(il >= 0 && il < n_layer);
                CHECK(e >= 0 && e < lru.n_expert);
                CHECK(lru.slot_map[il][e] == s);
            }
            if (lru.pinned[s]) {
                counted_pinned++;
            }
        }
    }
    CHECK(counted_reserved == lru.n_reserved);
    CHECK(counted_filled   == lru.n_filled);
    CHECK(counted_pinned   == lru.n_pinned);

    int32_t list_total = 0;
    for (int c = 0; c < moe_cache_lru::n_class; ++c) {
        int32_t prev_s = -1;
        for (int32_t s = lru.head[c]; s >= 0; s = lru.next[s]) {
            CHECK(s >= 0 && s < lru.n_slots);
            CHECK(!lru.reserved[s]);
            CHECK(lru.list_of[s] == c);
            CHECK(lru.prev[s] == prev_s);
            CHECK(seen_slot[s] == 0);
            seen_slot[s] = 1;
            prev_s = s;
            list_total++;
        }
        CHECK(lru.tail[c] == prev_s);
    }
    CHECK(list_total + lru.n_reserved == lru.n_slots);

    if (sh.cfg.enabled) {
        CHECK((int32_t) sh.total_shadow_slots() == lru.n_reserved);
        std::vector<int> sh_seen(lru.n_slots, 0);
        for (int32_t s : sh.free_slots) {
            CHECK(s >= 0 && s < lru.n_slots && lru.reserved[s] && sh_seen[s] == 0);
            sh_seen[s] = 1;
        }
        for (const auto & it : sh.inflight) {
            CHECK(it.slot >= 0 && it.slot < lru.n_slots && lru.reserved[it.slot] && sh_seen[it.slot] == 0);
            sh_seen[it.slot] = 1;
        }
        for (const auto & r : sh.retiring) {
            CHECK(r.slot >= 0 && r.slot < lru.n_slots && lru.reserved[r.slot] && sh_seen[r.slot] == 0);
            sh_seen[r.slot] = 1;
        }
    }
}

static void init_maps(moe_cache_lru & lru, int32_t n_layer, int32_t n_expert, std::vector<std::vector<int32_t>> & maps) {
    maps.assign(n_layer, std::vector<int32_t>(n_expert, lru.empty));
    for (int32_t il = 0; il < n_layer; ++il) {
        lru.slot_map[il] = maps[il].data();
    }
}

// Test 1: default-off is a strict no-op
static void test_default_off() {
    moe_cache_lru lru;
    lru.init(2, 32, 16, true);
    std::vector<std::vector<int32_t>> maps;
    init_maps(lru, 2, 32, maps);

    moe_cache_shadow sh;
    moe_cache_shadow::config cfg;
    sh.init(2, 32, 0, 4, cfg, lru);

    CHECK(!sh.cfg.enabled);
    CHECK(!sh.active());
    CHECK(lru.n_reserved == 0);
    CHECK(lru.active_slots() == 16);
    CHECK(sh.total_shadow_slots() == 0);

    int32_t ids[4] = { 0, 1, 2, 3 };
    sh.on_decode_layer(0, true, ids, 4);
    CHECK(sh.epoch == 0);
    CHECK(sh.poll_and_commit(0, ids, 4, lru, [](uint64_t) { return true; }) == 0);

    std::vector<moe_cache_lru::fill> cpu = { { 10, -1 } };
    std::vector<moe_cache_shadow::swap_req> reqs;
    sh.select_candidates(0, cpu, lru, reqs);
    CHECK(reqs.empty());
    check_lru_invariants(lru, 2, sh);
}

// Test 2: full lifecycle (FREE -> IN_FLIGHT -> COMMIT -> RETIRING -> FREE) + 2-epoch safety
static void test_lifecycle_and_two_epoch_retirement() {
    moe_cache_lru lru;
    lru.init(1, 32, 20, true);
    std::vector<std::vector<int32_t>> maps;
    init_maps(lru, 1, 32, maps);

    moe_cache_shadow sh;
    moe_cache_shadow::config cfg;
    cfg.enabled   = true;
    cfg.n_slots   = 4;
    cfg.budget    = 2;
    cfg.min_score = 1.5f;
    cfg.gain      = 1.25f;
    sh.init(1, 32, 0, 4, cfg, lru);

    CHECK(sh.cfg.enabled);
    CHECK(sh.active());
    CHECK(lru.n_reserved == 2);
    CHECK(lru.active_slots() == 18);
    CHECK(sh.free_slots.size() == 2);

    for (int32_t e = 0; e < 18; ++e) {
        int32_t s = -1;
        CHECK(lru.seed_slot(0, e, 1.0f, e < 4, s));
        sh.seed_score(0, e, 0.3f);
    }
    CHECK(lru.is_full());
    check_lru_invariants(lru, 1, sh);

    int32_t ids[2] = { 20, 21 };
    sh.on_decode_layer(0, true, ids, 2);
    std::vector<moe_cache_lru::fill> cpu = { { 20, -1 } };
    std::vector<moe_cache_shadow::swap_req> reqs;
    sh.select_candidates(0, cpu, lru, reqs);
    CHECK(reqs.empty());

    sh.on_decode_layer(0, true, ids, 2);
    sh.select_candidates(0, cpu, lru, reqs);
    CHECK(reqs.size() == 1);
    CHECK(reqs[0].il == 0 && reqs[0].expert == 20);
    const int32_t s_dst = reqs[0].slot;
    sh.record_enqueued(0, 20, s_dst, 101, 1024);
    CHECK(sh.inflight.size() == 1);
    CHECK(sh.free_slots.size() == 1);

    sh.select_candidates(0, cpu, lru, reqs);
    CHECK(reqs.empty());

    CHECK(sh.poll_and_commit(0, ids, 2, lru, [](uint64_t) { return false; }) == 0);
    CHECK(!lru.is_cached(maps[0][20]));

    sh.on_decode_layer(0, true, ids, 2);
    CHECK(sh.poll_and_commit(0, ids, 2, lru, [](uint64_t f) { return f == 101; }) == 1);
    CHECK(lru.is_cached(maps[0][20]));
    CHECK(maps[0][20] == s_dst);
    CHECK(sh.inflight.empty());
    CHECK(sh.retiring.size() == 1);
    const int32_t s_vic = sh.retiring[0].slot;
    CHECK(sh.retiring[0].retire_epoch == 3);
    check_lru_invariants(lru, 1, sh);

    int32_t other[1] = { 0 };
    sh.on_decode_layer(0, true, other, 1);
    CHECK(sh.retiring.size() == 1);
    CHECK(sh.free_slots.size() == 1);

    sh.on_decode_layer(0, true, other, 1);
    CHECK(sh.retiring.empty());
    CHECK(sh.free_slots.size() == 2);
    CHECK(sh.free_slots.back() == s_vic);
    CHECK(sh.n_reclaimed == 1);
    check_lru_invariants(lru, 1, sh);
}

// Test 3: all-pinned cancellation, already-cached cancellation, and drain_all
static void test_safety_edges_and_drain() {
    moe_cache_lru lru;
    lru.init(1, 32, 16, true);
    std::vector<std::vector<int32_t>> maps;
    init_maps(lru, 1, 32, maps);

    moe_cache_shadow sh;
    moe_cache_shadow::config cfg;
    cfg.enabled = true;
    cfg.n_slots = 2;
    sh.init(1, 32, 0, 4, cfg, lru);
    CHECK(lru.n_reserved == 2);

    for (int32_t e = 0; e < 14; ++e) {
        int32_t s = -1;
        CHECK(lru.seed_slot(0, e, 1.0f, true, s));
    }
    CHECK(lru.is_full());

    int32_t ids[1] = { 25 };
    sh.on_decode_layer(0, true, ids, 1);
    sh.on_decode_layer(0, true, ids, 1);
    int32_t s0 = sh.free_slots.back(); sh.free_slots.pop_back();
    sh.record_enqueued(0, 25, s0, 1, 512);
    CHECK(sh.poll_and_commit(0, ids, 1, lru, [](uint64_t) { return true; }) == 0);
    CHECK(sh.n_cancelled == 1);
    CHECK(sh.free_slots.size() == 2);
    check_lru_invariants(lru, 1, sh);

    s0 = sh.free_slots.back(); sh.free_slots.pop_back();
    sh.record_enqueued(0, 0, s0, 2, 512);
    CHECK(sh.poll_and_commit(0, ids, 1, lru, [](uint64_t) { return true; }) == 0);
    CHECK(sh.n_cancelled == 2);
    CHECK(sh.free_slots.size() == 2);

    s0 = sh.free_slots.back(); sh.free_slots.pop_back();
    sh.record_enqueued(0, 26, s0, 3, 512);
    int sync_calls = 0;
    sh.drain_all([&]() { sync_calls++; });
    CHECK(sync_calls == 1);
    CHECK(sh.inflight.empty());
    CHECK(sh.retiring.empty());
    CHECK(sh.free_slots.size() == 2);
    check_lru_invariants(lru, 1, sh);
}

// Test 4: topic-shift adaptation under strict per-token swap budget with 1-token DMA latency
static void test_topic_shift_adaptation() {
    const int32_t n_layer = 2;
    const int32_t n_expert = 64;
    const int32_t total_slots = 40;

    moe_cache_lru lru;
    lru.init(n_layer, n_expert, total_slots, true);
    std::vector<std::vector<int32_t>> maps;
    init_maps(lru, n_layer, n_expert, maps);

    moe_cache_shadow sh;
    moe_cache_shadow::config cfg;
    cfg.enabled   = true;
    cfg.n_slots   = 4;
    cfg.budget    = 2;
    cfg.min_score = 1.5f;
    cfg.gain      = 1.25f;
    sh.init(n_layer, n_expert, 0, 6, cfg, lru);
    CHECK(lru.n_reserved == 4);
    CHECK(lru.active_slots() == 36);

    for (int32_t il = 0; il < n_layer; ++il) {
        for (int32_t e = 0; e < 18; ++e) {
            int32_t s = -1;
            CHECK(lru.seed_slot(il, e, 1.0f, e < 5, s));
            sh.seed_score(il, e, 0.3f);
        }
    }
    CHECK(lru.is_full());
    CHECK(lru.n_pinned == 10);

    uint64_t next_fence = 1;
    std::vector<std::pair<uint64_t, uint64_t>> fence_ready_epoch;
    auto is_ready = [&](uint64_t tok) {
        for (const auto & p : fence_ready_epoch) {
            if (p.first == tok) {
                return sh.epoch >= p.second;
            }
        }
        return true;
    };

    size_t hits_early = 0, tot_early = 0;
    size_t hits_late  = 0, tot_late  = 0;
    std::vector<moe_cache_lru::fill> fills, cpu;
    std::vector<moe_cache_shadow::swap_req> reqs;

    for (int tok = 0; tok < 80; ++tok) {
        size_t enq_before = sh.n_enqueued;
        for (int32_t il = 0; il < n_layer; ++il) {
            int32_t ids[6];
            for (int k = 0; k < 6; ++k) {
                ids[k] = 32 + ((tok + k) % 10);
            }
            sh.on_decode_layer(il, true, ids, 6);
            sh.poll_and_commit(il, ids, 6, lru, is_ready);

            size_t n_hit = 0;
            bool ok = lru.plan(il, true, ids, 6, 1, 6, 0, true, true, 0, 1.5f,
                               [](size_t n_miss) { return n_miss; }, fills, cpu, n_hit);
            CHECK(ok);
            CHECK(fills.empty());

            if (tok < 5) {
                hits_early += n_hit;
                tot_early  += 6;
            } else if (tok >= 60) {
                hits_late  += n_hit;
                tot_late   += 6;
            }

            sh.select_candidates(il, cpu, lru, reqs);
            for (const auto & sw : reqs) {
                const uint64_t f = next_fence++;
                fence_ready_epoch.push_back({ f, sh.epoch + 1 });
                sh.record_enqueued(sw.il, sw.expert, sw.slot, f, 2048);
            }
            check_lru_invariants(lru, n_layer, sh);
        }
        CHECK(sh.n_enqueued - enq_before <= (size_t) cfg.budget);
    }

    const double early_hr = 100.0 * hits_early / tot_early;
    const double late_hr  = 100.0 * hits_late  / tot_late;
    std::printf("  topic-shift hit rate: early=%.1f%% -> late=%.1f%% (enq=%zu com=%zu rec=%zu)\n",
                early_hr, late_hr, sh.n_enqueued, sh.n_committed, sh.n_reclaimed);
    CHECK(early_hr < 10.0);
    CHECK(late_hr >= 95.0);
    CHECK(lru.n_pinned == 10);
    for (int32_t il = 0; il < n_layer; ++il) {
        for (int32_t e = 0; e < 5; ++e) {
            CHECK(lru.is_cached(maps[il][e]));
            CHECK(lru.pinned[maps[il][e]] == 1);
        }
    }
}

// Test 5 (F4): poll_and_commit MUST NEVER evict an unpinned expert selected in current layer ids
// (kills Mutant D: deleting lru.mark_selected(ids, n_ids) in poll_and_commit)
static void test_mark_selected_protection() {
    moe_cache_lru lru;
    lru.init(1, 32, 16, true);
    std::vector<std::vector<int32_t>> maps;
    init_maps(lru, 1, 32, maps);

    moe_cache_shadow sh;
    moe_cache_shadow::config cfg;
    cfg.enabled   = true;
    cfg.n_slots   = 2;
    cfg.min_score = 1.5f;
    cfg.gain      = 1.25f;
    sh.init(1, 32, 0, 4, cfg, lru);

    // Pin 13 experts (0..12), leave ONLY expert 13 UNPINNED (sole evictable victim)
    for (int32_t e = 0; e < 14; ++e) {
        int32_t s = -1;
        CHECK(lru.seed_slot(0, e, 1.0f, e < 13, s));
        sh.seed_score(0, e, 0.2f);
    }
    CHECK(lru.is_full());
    CHECK(lru.n_pinned == 13);

    sh.ewma[sh.make_key(0, 25)] = 5.0f;
    const int32_t s_dst = sh.free_slots.back();
    sh.free_slots.pop_back();
    sh.record_enqueued(0, 25, s_dst, 77, 1024);

    // Current layer selects expert 13 (the sole unpinned slot) -> MUST NOT evict it
    int32_t ids[2] = { 13, 25 };
    const size_t committed = sh.poll_and_commit(0, ids, 2, lru, [](uint64_t) { return true; });
    CHECK(committed == 0);
    CHECK(lru.is_cached(maps[0][13]));
    CHECK(!lru.is_cached(maps[0][25]));
    CHECK(sh.n_cancelled == 1);
    CHECK(sh.free_slots.size() == 2);
    check_lru_invariants(lru, 1, sh);
}

// Test 6 (F4): commit-time gain rejection when victim EWMA rose above candidate / gain
static void test_commit_gain_rejection() {
    moe_cache_lru lru;
    lru.init(1, 32, 16, true);
    std::vector<std::vector<int32_t>> maps;
    init_maps(lru, 1, 32, maps);

    moe_cache_shadow sh;
    moe_cache_shadow::config cfg;
    cfg.enabled   = true;
    cfg.n_slots   = 2;
    cfg.min_score = 1.5f;
    cfg.gain      = 1.5f;
    sh.init(1, 32, 0, 4, cfg, lru);

    for (int32_t e = 0; e < 14; ++e) {
        int32_t s = -1;
        CHECK(lru.seed_slot(0, e, 1.0f, e < 13, s));
        sh.seed_score(0, e, 0.2f);
    }

    // Candidate score 2.0 < victim score 2.0 * gain 1.5 (3.0) -> MUST cancel cleanly
    sh.ewma[sh.make_key(0, 25)] = 2.0f;
    sh.ewma[sh.make_key(0, 13)] = 2.0f;
    const int32_t s_dst = sh.free_slots.back();
    sh.free_slots.pop_back();
    sh.record_enqueued(0, 25, s_dst, 88, 1024);

    int32_t ids[1] = { 0 };
    const size_t committed = sh.poll_and_commit(0, ids, 1, lru, [](uint64_t) { return true; });
    CHECK(committed == 0);
    CHECK(lru.is_cached(maps[0][13]));
    CHECK(!lru.is_cached(maps[0][25]));
    CHECK(sh.n_cancelled == 1);
    CHECK(sh.free_slots.size() == 2);
    check_lru_invariants(lru, 1, sh);
}

// Test 7 (F2 + F5): small cache min_active_slots cap + commit_shadow_swap decays stale CRF
static void test_small_cache_cap_and_decayed_crf() {
    {
        moe_cache_lru lru;
        lru.init(1, 32, 10, true);
        std::vector<std::vector<int32_t>> maps;
        init_maps(lru, 1, 32, maps);

        moe_cache_shadow sh;
        moe_cache_shadow::config cfg;
        cfg.enabled = true;
        cfg.n_slots = 4;
        sh.init(1, 32, 0, 10, cfg, lru);

        CHECK(!sh.cfg.enabled);
        CHECK(!sh.active());
        CHECK(lru.n_reserved == 0);
        CHECK(lru.active_slots() == 10);
        check_lru_invariants(lru, 1, sh);
    }

    {
        moe_cache_lru lru;
        lru.init(1, 32, 12, true);
        std::vector<std::vector<int32_t>> maps;
        init_maps(lru, 1, 32, maps);

        moe_cache_shadow sh;
        moe_cache_shadow::config cfg;
        cfg.enabled = true;
        cfg.n_slots = 8;
        sh.init(1, 32, 0, 10, cfg, lru);

        CHECK(sh.cfg.enabled);
        CHECK(lru.n_reserved == 1);
        CHECK(lru.active_slots() == 11);
        CHECK(lru.active_slots() >= 10);
        check_lru_invariants(lru, 1, sh);
    }

    {
        moe_cache_lru lru;
        lru.init(1, 32, 16, true);
        std::vector<std::vector<int32_t>> maps;
        init_maps(lru, 1, 32, maps);

        moe_cache_shadow sh;
        moe_cache_shadow::config cfg;
        cfg.enabled = true;
        cfg.n_slots = 2;
        sh.init(1, 32, 0, 4, cfg, lru);

        for (int32_t e = 0; e < 14; ++e) {
            int32_t s = -1;
            CHECK(lru.seed_slot(0, e, 1.0f, e < 13, s));
        }
        const int32_t k25 = lru.make_key(0, 25);
        lru.crf[k25]      = 64.0f;
        lru.last_use[k25] = 0;
        lru.clock[0]      = 1024;

        const int32_t s_new = sh.free_slots.back();
        const int32_t s_vic = maps[0][13];
        CHECK(lru.commit_shadow_swap(0, 25, s_new, s_vic, 2.0f));
        CHECK(std::fabs(lru.crf[k25] - 2.0f) < 1e-4f);
        CHECK(lru.last_use[k25] == 1024);
    }
}

int main() {
    test_default_off();
    test_lifecycle_and_two_epoch_retirement();
    test_safety_edges_and_drain();
    test_topic_shift_adaptation();
    test_mark_selected_protection();
    test_commit_gain_rejection();
    test_small_cache_cap_and_decayed_crf();
    std::printf("test-moe-cache-shadow: ALL 7 TESTS PASSED (%d checks executed)\n", g_checks);
    return 0;
}
