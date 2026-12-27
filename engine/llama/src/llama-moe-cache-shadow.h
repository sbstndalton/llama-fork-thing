#pragma once

#include "llama-moe-cache-lru.h"

#include <algorithm>
#include <cstdint>
#include <vector>

// Decoupled asynchronous shadow-slot working-set predictor for llama_moe_cache.
//
// Motivation:
//   Synchronous per-layer adaptation stalls the main in-order GPU compute stream while H2D
//   transfers run on stream 0. Instead, this state machine reserves a small ring of K shadow
//   slots outside the active LRU lists, tracks per-(layer, expert) EWMA working-set scores,
//   dispatches rate-limited H2D copies into FREE shadow slots on a separate background copy
//   queue, and commits completed copies into active LRU on a later decode pass. Retired
//   victim slots wait >= 2 full decode epochs (multiple compute-stream syncs) before being
//   reclaimed as FREE, eliminating compute/DMA data races without stalling compute.
struct moe_cache_shadow {
    struct config {
        bool    enabled    = false;
        int32_t n_slots    = 8;     // shadow slots reserved per group (clamped <= group.n_slots/8)
        int32_t budget     = 4;     // max async uploads initiated per group per decode token
        float   decay      = 0.96f; // per-hit EWMA retention factor
        float   min_score  = 1.5f;  // minimum EWMA score before promoting a miss (filters 1-shots)
        float   gain       = 1.25f; // candidate EWMA must beat victim EWMA * gain
        float   epoch_decay = 0.85f; // periodic global decay applied every 16 epochs
    };

    struct swap_req {
        int32_t il;
        int32_t expert;
        int32_t slot;
    };

    struct inflight_item {
        int32_t  il;
        int32_t  expert;
        int32_t  slot;
        uint64_t fence;
    };

    struct retiring_item {
        int32_t  slot;
        uint64_t retire_epoch;
    };

    config cfg;
    int32_t n_layer     = 0;
    int32_t n_expert    = 0;
    int32_t first_layer = -1;
    uint64_t epoch      = 0;
    int32_t swaps_this_epoch = 0;

    std::vector<float> ewma; // [n_layer * n_expert]
    std::vector<int32_t> free_slots;
    std::vector<inflight_item> inflight;
    std::vector<retiring_item> retiring;

    // telemetry
    size_t n_enqueued     = 0;
    size_t n_committed    = 0;
    size_t n_cancelled    = 0;
    size_t n_reclaimed    = 0;
    size_t bytes_uploaded = 0;

    bool active() const {
        return cfg.enabled && total_shadow_slots() > 0;
    }

    size_t total_shadow_slots() const {
        return free_slots.size() + inflight.size() + retiring.size();
    }

    int32_t make_key(int32_t il, int32_t e) const {
        return il * n_expert + e;
    }

    void init(int32_t n_layer_, int32_t n_expert_, int32_t first_layer_, int32_t min_active_slots, const config & cfg_, moe_cache_lru & lru) {
        cfg         = cfg_;
        n_layer     = n_layer_;
        n_expert    = n_expert_;
        first_layer = first_layer_;
        epoch       = 0;
        swaps_this_epoch = 0;
        free_slots.clear();
        inflight.clear();
        retiring.clear();
        n_enqueued = n_committed = n_cancelled = n_reclaimed = bytes_uploaded = 0;

        if (!cfg.enabled || n_layer <= 0 || n_expert <= 0) {
            ewma.clear();
            return;
        }
        ewma.assign((size_t) n_layer * (size_t) n_expert, 0.0f);

        // Reserve up to cfg.n_slots from the tail of the empty slot range while guaranteeing
        // active_slots() never drops below min_active_slots (e.g. n_expert_used).
        const int32_t headroom    = std::max<int32_t>(0, lru.n_slots - std::max<int32_t>(0, min_active_slots));
        const int32_t max_reserve = std::min(std::max<int32_t>(0, lru.n_slots / 8), headroom);
        const int32_t want = std::min(cfg.n_slots, max_reserve);
        for (int32_t i = 0; i < want; ++i) {
            const int32_t s = lru.n_slots - 1 - i;
            if (lru.reserve_slot(s)) {
                free_slots.push_back(s);
            }
        }
        if (free_slots.empty()) {
            cfg.enabled = false;
            ewma.clear();
        }
    }

    void seed_score(int32_t il, int32_t e, float val) {
        if (!cfg.enabled || il < 0 || il >= n_layer || e < 0 || e >= n_expert) {
            return;
        }
        const int32_t k = make_key(il, e);
        if (val > ewma[k]) {
            ewma[k] = val;
        }
    }

    bool is_inflight(int32_t il, int32_t e) const {
        for (const auto & it : inflight) {
            if (it.il == il && it.expert == e) {
                return true;
            }
        }
        return false;
    }

    // Call once per decode layer lookup (before plan()). Updates epoch, reclaims safe retiring
    // slots, and updates EWMA scores for all distinct selected experts in this layer.
    void on_decode_layer(int32_t il, bool tick, const int32_t * ids, size_t n_ids) {
        if (!cfg.enabled) {
            return;
        }
        if (tick && il == first_layer) {
            epoch++;
            swaps_this_epoch = 0;
            if (epoch % 16 == 0) {
                const float factor = cfg.epoch_decay;
                for (float & v : ewma) {
                    v *= factor;
                }
            }
        }

        // Reclaim retiring slots once >= 2 full epochs have elapsed since removal from slot_map.
        for (size_t i = 0; i < retiring.size(); ) {
            if (epoch >= retiring[i].retire_epoch + 2) {
                free_slots.push_back(retiring[i].slot);
                retiring[i] = retiring.back();
                retiring.pop_back();
                n_reclaimed++;
            } else {
                ++i;
            }
        }

        // Update EWMA once per distinct expert in ids (avoid over-counting MTP batch duplicates).
        // ids is small (<= 8 * n_expert_used <= 128), so linear dedupe is faster than allocating.
        for (size_t i = 0; i < n_ids; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= n_expert) {
                continue;
            }
            bool dup = false;
            for (size_t j = 0; j < i; ++j) {
                if (ids[j] == e) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                const int32_t k = make_key(il, e);
                ewma[k] = ewma[k] * cfg.decay + 1.0f;
            }
        }
    }

    // Poll completed in-flight copies and atomically commit them into lru BEFORE lru.plan() runs.
    // Never evicts any expert selected in `ids` for `cur_il`.
    template <typename PollFn>
    size_t poll_and_commit(int32_t cur_il, const int32_t * ids, size_t n_ids, moe_cache_lru & lru, PollFn && poll_fn) {
        if (!cfg.enabled || inflight.empty()) {
            return 0;
        }
        lru.mark_selected(ids, n_ids);

        size_t committed_now = 0;
        for (size_t i = 0; i < inflight.size(); ) {
            const inflight_item item = inflight[i];
            if (!poll_fn(item.fence)) {
                ++i;
                continue;
            }
            // Remove from inflight (order does not matter once completed)
            inflight[i] = inflight.back();
            inflight.pop_back();

            // Cancel if already cached in the meantime
            if (item.il < 0 || item.il >= n_layer || lru.slot_map[item.il] == nullptr ||
                lru.is_cached(lru.slot_map[item.il][item.expert])) {
                free_slots.push_back(item.slot);
                n_cancelled++;
                continue;
            }

            const int32_t s_vic = lru.try_victim(cur_il, /*allow_pinned=*/false);
            if (s_vic < 0) {
                free_slots.push_back(item.slot);
                n_cancelled++;
                continue;
            }

            const int32_t new_key = make_key(item.il, item.expert);
            const float   new_sc  = ewma[new_key];
            if (lru.key_of[s_vic] >= 0) {
                const float vic_sc = ewma[lru.key_of[s_vic]];
                if (new_sc < vic_sc * cfg.gain) {
                    free_slots.push_back(item.slot);
                    n_cancelled++;
                    continue;
                }
            }

            const float init_crf = std::max(1.0f, new_sc);
            if (lru.commit_shadow_swap(item.il, item.expert, item.slot, s_vic, init_crf)) {
                retiring.push_back({ s_vic, epoch });
                n_committed++;
                committed_now++;
            } else {
                free_slots.push_back(item.slot);
                n_cancelled++;
            }
        }
        return committed_now;
    }

    // Select up to remaining per-epoch budget of CPU-offloaded misses for async background upload.
    void select_candidates(int32_t il, const std::vector<moe_cache_lru::fill> & cpu_misses,
                           const moe_cache_lru & lru, std::vector<swap_req> & out) {
        out.clear();
        if (!cfg.enabled || cpu_misses.empty() || free_slots.empty() || swaps_this_epoch >= cfg.budget) {
            return;
        }
        const int32_t s_vic = lru.try_victim(il, /*allow_pinned=*/false);
        if (s_vic < 0) {
            return;
        }
        const float vic_sc = lru.key_of[s_vic] >= 0 ? ewma[lru.key_of[s_vic]] : 0.0f;
        const float thresh = std::max(cfg.min_score, vic_sc * cfg.gain);

        // Sort distinct misses by EWMA descending
        struct cand { float sc; int32_t e; };
        std::vector<cand> cands;
        cands.reserve(cpu_misses.size());
        for (const auto & f : cpu_misses) {
            if (f.expert < 0 || f.expert >= n_expert) {
                continue;
            }
            const float sc = ewma[make_key(il, f.expert)];
            if (sc >= thresh && !is_inflight(il, f.expert)) {
                cands.push_back({ sc, f.expert });
            }
        }
        if (cands.empty()) {
            return;
        }
        std::sort(cands.begin(), cands.end(), [](const cand & a, const cand & b) {
            return a.sc != b.sc ? a.sc > b.sc : a.e < b.e;
        });

        for (const auto & c : cands) {
            if (swaps_this_epoch >= cfg.budget || free_slots.empty()) {
                break;
            }
            const int32_t s_dst = free_slots.back();
            free_slots.pop_back();
            out.push_back({ il, c.e, s_dst });
            swaps_this_epoch++;
        }
    }

    void record_enqueued(int32_t il, int32_t expert, int32_t slot, uint64_t fence, size_t bytes) {
        inflight.push_back({ il, expert, slot, fence });
        n_enqueued++;
        bytes_uploaded += bytes;
    }

    // Drain all in-flight and retiring slots back to free_slots after synchronizing the bg queue.
    template <typename SyncFn>
    void drain_all(SyncFn && sync_fn) {
        if (!cfg.enabled) {
            return;
        }
        sync_fn();
        for (const auto & it : inflight) {
            free_slots.push_back(it.slot);
            n_cancelled++;
        }
        inflight.clear();
        for (const auto & r : retiring) {
            free_slots.push_back(r.slot);
            n_reclaimed++;
        }
        retiring.clear();
    }
};
