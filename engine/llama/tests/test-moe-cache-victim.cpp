#include "../src/llama-moe-cache-lru.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

static void init_lru(
        moe_cache_lru & lru,
        int32_t n_layer,
        int32_t n_expert,
        int32_t n_slots,
        bool use_neg_slot,
        std::vector<std::vector<int32_t>> & slot_maps) {
    lru.init(n_layer, n_expert, n_slots, use_neg_slot);
    slot_maps.assign(n_layer, std::vector<int32_t>(n_expert, lru.empty));
    for (int32_t il = 0; il < n_layer; ++il) {
        lru.slot_map[il] = slot_maps[il].data();
    }
}

// Full cache invariants: slot_map <-> key_of consistency, n_filled, n_pinned, LRU list integrity.
static void check_invariants(const moe_cache_lru & lru, int32_t n_layer) {
    int32_t filled = 0, pinned = 0;
    for (int32_t s = 0; s < lru.n_slots; ++s) {
        if (lru.key_of[s] >= 0) {
            filled++;
            const int32_t il = lru.key_layer(lru.key_of[s]);
            const int32_t e  = lru.key_expert(lru.key_of[s]);
            CHECK(il >= 0 && il < n_layer);
            CHECK(lru.slot_map[il][e] == s);
        } else {
            CHECK(!lru.pinned[s]);
        }
        if (lru.pinned[s]) {
            pinned++;
        }
    }
    CHECK(filled == lru.n_filled);
    CHECK(pinned == lru.n_pinned);
    CHECK(lru.n_pinned <= lru.n_filled);
    // every cached entry of the slot maps points back at its slot; the others are not cached
    for (int32_t il = 0; il < n_layer; ++il) {
        for (int32_t e = 0; e < lru.n_expert; ++e) {
            const int32_t s = lru.slot_map[il][e];
            if (lru.is_cached(s)) {
                CHECK(lru.key_of[s] == lru.make_key(il, e));
            } else {
                CHECK(s == lru.empty || s == -1 || s >= lru.n_slots);
            }
        }
    }
    // doubly linked lists: every slot in exactly one list, prev/next mirror each other, list_of matches
    std::vector<int> visits(lru.n_slots, 0);
    for (int c = 0; c < moe_cache_lru::n_class; ++c) {
        int32_t last = -1;
        int32_t n = 0;
        for (int32_t s = lru.head[c]; s >= 0; s = lru.next[s]) {
            CHECK(s < lru.n_slots);
            CHECK(++visits[s] == 1);
            CHECK(lru.list_of[s] == c);
            CHECK(lru.prev[s] == last);
            last = s;
            CHECK(++n <= lru.n_slots);
        }
        CHECK(lru.tail[c] == last);
        CHECK((lru.head[c] < 0) == (lru.tail[c] < 0));
    }
    for (int32_t s = 0; s < lru.n_slots; ++s) {
        CHECK(visits[s] == 1);
    }
}

// Repro 1: adapt_swaps > 0 when n_pinned < n_slots, but every unpinned slot
// is already selected by layer il. Previously aborted at victim(il) ("no MoE cache victim").
static void test_adapt_swaps_no_unpinned_victim_does_not_abort() {
    moe_cache_lru lru;
    std::vector<std::vector<int32_t>> maps;
    init_lru(lru, /*n_layer=*/2, /*n_expert=*/8, /*n_slots=*/4, /*use_neg_slot=*/true, maps);

    // Pin 3 slots on layer 0 (experts 0, 1, 2) and place 1 unpinned expert (3) in slot 3.
    lru.replace_slot(0, 0, 0, 10.0f, /*pin=*/true);
    lru.replace_slot(1, 0, 1, 10.0f, /*pin=*/true);
    lru.replace_slot(2, 0, 2, 10.0f, /*pin=*/true);
    lru.replace_slot(3, 0, 3, 2.0f,  /*pin=*/false);
    CHECK(lru.n_pinned == 3);
    CHECK(lru.n_filled == 4);

    // Layer 0 selects unpinned expert 3 (already in slot 3 -> selected!) plus miss expert 4.
    // Every unpinned slot is selected, so try_victim(0, false) must return -1 without aborting.
    const std::vector<int32_t> ids = { 3, 4 };
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    size_t n_hit = 0;

    const bool ok = lru.plan(
        /*il=*/0, /*tick=*/true, ids.data(), ids.size(), /*n_tokens=*/1, /*n_used=*/2,
        /*n_zero=*/0, /*use_neg_slot=*/true, /*has_cpu=*/true, /*adapt_swaps=*/2, /*adapt_gain=*/1.0f,
        [](size_t n_miss) { return n_miss; },
        fills, cpu, n_hit);

    CHECK(ok);
    CHECK(n_hit == 1);
    CHECK(cpu.size() == 1 && cpu[0].expert == 4 && cpu[0].slot == -1);
    CHECK(fills.empty());
    CHECK(lru.n_pinned == 3);
    CHECK(lru.n_filled == 4);
    CHECK(maps[0][4] == -1 && maps[0][3] == 3);
    CHECK(lru.clock[0] == 1 && lru.clock[1] == 0);
    check_invariants(lru, 2);
}

// Repro 2: all slots pinned by moe-cache-seed (n_pinned == n_slots),
// use_neg_slot = true, and n_cpu returns 0 (mandatory misses > avail_unpinned = 0).
// Excess misses must cleanly offload to CPU (-1) without evicting pinned slots or aborting.
static void test_all_pinned_use_neg_slot_offloads_to_cpu() {
    moe_cache_lru lru;
    std::vector<std::vector<int32_t>> maps;
    init_lru(lru, /*n_layer=*/2, /*n_expert=*/8, /*n_slots=*/4, /*use_neg_slot=*/true, maps);

    for (int32_t s = 0; s < 4; ++s) {
        lru.replace_slot(s, 0, s, 10.0f, /*pin=*/true);
    }
    CHECK(lru.n_pinned == 4);

    const std::vector<int32_t> ids = { 0, 1 };
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    size_t n_hit = 0;

    const bool ok = lru.plan(
        /*il=*/1, /*tick=*/true, ids.data(), ids.size(), /*n_tokens=*/1, /*n_used=*/2,
        /*n_zero=*/0, /*use_neg_slot=*/true, /*has_cpu=*/true, /*adapt_swaps=*/0, /*adapt_gain=*/1.5f,
        [](size_t) -> size_t { return 0; },
        fills, cpu, n_hit);

    CHECK(ok);
    CHECK(n_hit == 0);
    CHECK(fills.empty());
    CHECK(cpu.size() == 2);
    CHECK(maps[1][0] == -1 && maps[1][1] == -1);
    CHECK(lru.n_pinned == 4);
    CHECK(lru.n_filled == 4);
    for (int32_t s = 0; s < 4; ++s) {
        CHECK(lru.pinned[s] && maps[0][s] == s);
    }
    CHECK(lru.clock[1] == 1 && lru.clock[0] == 0);
    check_invariants(lru, 2);
}

// Repro 3: all slots pinned (n_pinned == n_slots), use_neg_slot = false,
// n_zero = 1 overflows on 3 misses. Must gracefully unpin & evict 2 non-selected pinned slots
// instead of calling GGML_ABORT("no MoE cache victim").
static void test_all_pinned_zero_overflow_unpins_coldest_instead_of_abort() {
    moe_cache_lru lru;
    std::vector<std::vector<int32_t>> maps;
    init_lru(lru, /*n_layer=*/2, /*n_expert=*/8, /*n_slots=*/4, /*use_neg_slot=*/false, maps);

    for (int32_t s = 0; s < 4; ++s) {
        lru.replace_slot(s, 0, s, 10.0f, /*pin=*/true);
    }
    CHECK(lru.n_pinned == 4);

    // 1 token selecting 3 misses on layer 1, with only n_zero = 1 zero-slot available.
    const std::vector<int32_t> ids = { 0, 1, 2 };
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    size_t n_hit = 0;

    const bool ok = lru.plan(
        /*il=*/1, /*tick=*/true, ids.data(), ids.size(), /*n_tokens=*/1, /*n_used=*/3,
        /*n_zero=*/1, /*use_neg_slot=*/false, /*has_cpu=*/true, /*adapt_swaps=*/0, /*adapt_gain=*/1.5f,
        [](size_t n_miss) { return n_miss; },
        fills, cpu, n_hit);

    CHECK(ok);
    CHECK(cpu.size() == 1);
    CHECK(fills.size() == 2);
    CHECK(lru.n_pinned == 2);
    CHECK(lru.n_filled == 4);
    for (const auto & f : fills) {
        CHECK(maps[1][f.expert] == f.slot);
        CHECK(lru.key_of[f.slot] == lru.make_key(1, f.expert));
        CHECK(!lru.pinned[f.slot]);
    }
    // the evicted pinned experts of layer 0 are no longer cached
    int32_t evicted = 0;
    for (int32_t e = 0; e < 4; ++e) {
        if (!lru.is_cached(maps[0][e])) {
            evicted++;
        }
    }
    CHECK(evicted == 2);
    CHECK(lru.clock[1] == 1);
    check_invariants(lru, 2);
}

// Repro 4: uniq.size() > n_slots still cleanly returns false.
static void test_uniq_exceeds_slots_returns_false() {
    moe_cache_lru lru;
    std::vector<std::vector<int32_t>> maps;
    init_lru(lru, /*n_layer=*/1, /*n_expert=*/8, /*n_slots=*/2, /*use_neg_slot=*/true, maps);

    const std::vector<int32_t> ids = { 0, 1, 2 };
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    size_t n_hit = 0;

    const bool ok = lru.plan(
        /*il=*/0, /*tick=*/true, ids.data(), ids.size(), /*n_tokens=*/1, /*n_used=*/3,
        /*n_zero=*/0, /*use_neg_slot=*/true, /*has_cpu=*/true, /*adapt_swaps=*/0, /*adapt_gain=*/1.5f,
        [](size_t) -> size_t { return 0; },
        fills, cpu, n_hit);

    CHECK(!ok);
    CHECK(fills.empty());
    CHECK(cpu.empty());
    CHECK(lru.n_filled == 0 && lru.n_pinned == 0);
    CHECK(lru.clock[0] == 0);
    for (int32_t e = 0; e < 8; ++e) {
        CHECK(maps[0][e] == -1);
    }
    check_invariants(lru, 1);
}

// Review finding (CPU-disabled graph): has_cpu = false, use_neg_slot = true, all slots pinned.
// No expert may be marked -1 (nothing would compute it); non-selected pinned slots are unpinned instead.
static void test_no_cpu_overflow_never_emits_neg_slot() {
    moe_cache_lru lru;
    std::vector<std::vector<int32_t>> maps;
    init_lru(lru, /*n_layer=*/2, /*n_expert=*/8, /*n_slots=*/4, /*use_neg_slot=*/true, maps);
    for (int32_t s = 0; s < 4; ++s) {
        lru.replace_slot(s, 0, s, 10.0f, /*pin=*/true);
    }
    check_invariants(lru, 2);

    const std::vector<int32_t> ids = { 4, 5 };
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    size_t n_hit = 0;

    // n_cpu would offload everything if it were consulted: it must not be
    const bool ok = lru.plan(
        /*il=*/1, /*tick=*/true, ids.data(), ids.size(), /*n_tokens=*/1, /*n_used=*/2,
        /*n_zero=*/0, /*use_neg_slot=*/true, /*has_cpu=*/false, /*adapt_swaps=*/0, /*adapt_gain=*/1.5f,
        [](size_t n_miss) { return n_miss; },
        fills, cpu, n_hit);

    CHECK(ok);
    CHECK(n_hit == 0);
    CHECK(cpu.empty());
    CHECK(fills.size() == 2);
    for (int32_t e = 0; e < 8; ++e) {
        CHECK(maps[1][e] != -1 || (e != 4 && e != 5));
    }
    CHECK(lru.is_cached(maps[1][4]) && lru.is_cached(maps[1][5]));
    CHECK(maps[1][4] != maps[1][5]);
    for (const auto & f : fills) {
        CHECK(maps[1][f.expert] == f.slot);
        CHECK(lru.key_of[f.slot] == lru.make_key(1, f.expert));
        CHECK(!lru.pinned[f.slot]);
    }
    CHECK(lru.n_pinned == 2);
    CHECK(lru.n_filled == 4);
    int32_t evicted = 0;
    for (int32_t e = 0; e < 4; ++e) {
        if (!lru.is_cached(maps[0][e])) {
            CHECK(maps[0][e] == -1);
            evicted++;
        }
    }
    CHECK(evicted == 2);
    CHECK(lru.clock[1] == 1);
    check_invariants(lru, 2);
}

// has_cpu = false with an adaptive-swap request and every unpinned slot selected: no -1, no abort.
static void test_no_cpu_adapt_swaps_no_unpinned_victim() {
    moe_cache_lru lru;
    std::vector<std::vector<int32_t>> maps;
    init_lru(lru, /*n_layer=*/2, /*n_expert=*/8, /*n_slots=*/4, /*use_neg_slot=*/true, maps);
    lru.replace_slot(0, 0, 0, 10.0f, true);
    lru.replace_slot(1, 0, 1, 10.0f, true);
    lru.replace_slot(2, 0, 2, 10.0f, true);
    lru.replace_slot(3, 0, 3, 2.0f,  false);

    const std::vector<int32_t> ids = { 3, 4 };
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    size_t n_hit = 0;

    const bool ok = lru.plan(
        /*il=*/0, /*tick=*/true, ids.data(), ids.size(), /*n_tokens=*/1, /*n_used=*/2,
        /*n_zero=*/0, /*use_neg_slot=*/true, /*has_cpu=*/false, /*adapt_swaps=*/2, /*adapt_gain=*/1.0f,
        [](size_t n_miss) { return n_miss; },
        fills, cpu, n_hit);

    CHECK(ok);
    CHECK(n_hit == 1);
    CHECK(cpu.empty());
    CHECK(fills.size() == 1 && fills[0].expert == 4);
    CHECK(maps[0][4] == fills[0].slot && lru.is_cached(maps[0][4]));
    CHECK(maps[0][3] == 3); // the selected hit stays
    CHECK(lru.n_pinned == 2);
    CHECK(lru.n_filled == 4);
    CHECK(lru.clock[0] == 1);
    check_invariants(lru, 2);
}

// has_cpu = false and more distinct experts than slots: clean false, state untouched.
static void test_no_cpu_uniq_exceeds_slots_returns_false() {
    moe_cache_lru lru;
    std::vector<std::vector<int32_t>> maps;
    init_lru(lru, /*n_layer=*/1, /*n_expert=*/8, /*n_slots=*/2, /*use_neg_slot=*/true, maps);
    lru.replace_slot(0, 0, 0, 10.0f, true);
    const std::vector<int32_t> ids = { 1, 2, 3 };
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    size_t n_hit = 0;

    const bool ok = lru.plan(
        /*il=*/0, /*tick=*/true, ids.data(), ids.size(), /*n_tokens=*/1, /*n_used=*/3,
        /*n_zero=*/0, /*use_neg_slot=*/true, /*has_cpu=*/false, /*adapt_swaps=*/0, /*adapt_gain=*/1.5f,
        [](size_t n_miss) { return n_miss; },
        fills, cpu, n_hit);

    CHECK(!ok);
    CHECK(fills.empty() && cpu.empty());
    CHECK(lru.n_filled == 1 && lru.n_pinned == 1);
    CHECK(lru.clock[0] == 0);
    for (int32_t e = 1; e < 8; ++e) {
        CHECK(maps[0][e] == -1);
    }
    check_invariants(lru, 1);
}

static void test_pruned_sentinel_skipped() {
    moe_cache_lru lru;
    std::vector<std::vector<int32_t>> maps;
    init_lru(lru, /*n_layer=*/1, /*n_expert=*/8, /*n_slots=*/2, /*use_neg_slot=*/true, maps);
    // 2 active experts (0, 1) plus 2 pruned slots (-1): only active experts enter uniq/fills.
    const std::vector<int32_t> ids = { 0, 1, -1, -1 };
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    size_t n_hit = 0;

    const bool ok = lru.plan(
        /*il=*/0, /*tick=*/true, ids.data(), ids.size(), /*n_tokens=*/1, /*n_used=*/4,
        /*n_zero=*/0, /*use_neg_slot=*/true, /*has_cpu=*/true, /*adapt_swaps=*/0, /*adapt_gain=*/1.5f,
        [](size_t) { return (size_t) 0; },
        fills, cpu, n_hit);

    CHECK(ok);
    CHECK(n_hit == 0);
    CHECK(fills.size() == 2);
    CHECK(cpu.empty());
    CHECK(lru.n_filled == 2);
    CHECK(maps[0][0] >= 0 && maps[0][1] >= 0);
    for (int32_t e = 2; e < 8; ++e) {
        CHECK(maps[0][e] == -1);
    }
    check_invariants(lru, 1);
}

int main() {
    test_adapt_swaps_no_unpinned_victim_does_not_abort();
    test_all_pinned_use_neg_slot_offloads_to_cpu();
    test_all_pinned_zero_overflow_unpins_coldest_instead_of_abort();
    test_uniq_exceeds_slots_returns_false();
    test_no_cpu_overflow_never_emits_neg_slot();
    test_no_cpu_adapt_swaps_no_unpinned_victim();
    test_no_cpu_uniq_exceeds_slots_returns_false();
    test_pruned_sentinel_skipped();
    std::printf("test-moe-cache-victim: 8/8 PASS\n");
    return 0;
}
