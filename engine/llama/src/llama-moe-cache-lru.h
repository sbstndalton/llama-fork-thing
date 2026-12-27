#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    std::vector<uint8_t> pinned;  // [n_slots] 1 if resident-pinned (never evicted)
    int32_t n_filled = 0;         // slots that hold an expert
    int32_t n_pinned = 0;         // slots pinned at warm-seed
    std::vector<uint8_t> reserved; // [n_slots] 1 if reserved as async shadow/retiring slot (not in LRU lists)
    int32_t n_reserved = 0;        // number of shadow/retiring slots held outside active LRU

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    bool is_cached(int32_t s) const {
        return s >= 0 && s < n_slots;
    }

    bool is_full() const {
        return n_filled + n_reserved >= n_slots;
    }

    int32_t active_slots() const {
        return n_slots - n_reserved;
    }

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots, bool use_neg_slot = false) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = use_neg_slot ? -1 : n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        pinned.assign(n_slots, 0);
        n_filled = 0;
        n_pinned = 0;
        reserved.assign(n_slots, 0);
        n_reserved = 0;
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        seen_gen = 1;
    }

    // unlink slot s from its current class list
    void unlink(int32_t s) {
        const int from = list_of[s];
        GGML_ASSERT(from >= 0 && from < n_class);
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s]    = -1;
        next[s]    = -1;
        list_of[s] = -1;
    }

    // insert unlinked slot s at the most recently used end of list c
    void push_tail(int32_t s, int c) {
        GGML_ASSERT(c >= 0 && c < n_class);
        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c]    = s;
        list_of[s] = c;
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        unlink(s);
        push_tail(s, c);
    }

    // reserve an unused slot outside the active LRU lists (for async shadow-slot DMA)
    bool reserve_slot(int32_t s) {
        if (s < 0 || s >= n_slots || reserved[s] || key_of[s] >= 0) {
            return false;
        }
        unlink(s);
        reserved[s] = 1;
        n_reserved++;
        return true;
    }

    // atomically swap completed shadow slot s_new (holding new_il/new_e) into active LRU
    // and retire unpinned victim slot s_vic out of active LRU (caller holds s_vic until safe epoch)
    bool commit_shadow_swap(int32_t new_il, int32_t new_e, int32_t s_new, int32_t s_vic, float new_crf) {
        if (new_il < 0 || new_il >= (int32_t) slot_map.size() || slot_map[new_il] == nullptr) {
            return false;
        }
        if (new_e < 0 || new_e >= n_expert || is_cached(slot_map[new_il][new_e])) {
            return false;
        }
        if (s_new < 0 || s_new >= n_slots || !reserved[s_new] || key_of[s_new] >= 0) {
            return false;
        }
        if (s_vic < 0 || s_vic >= n_slots || reserved[s_vic] || pinned[s_vic]) {
            return false;
        }
        // retire s_vic out of active LRU
        if (key_of[s_vic] >= 0) {
            const int32_t old_key = key_of[s_vic];
            slot_map[key_layer(old_key)][key_expert(old_key)] = empty;
            key_of[s_vic] = -1;
        } else {
            n_filled++;
        }
        unlink(s_vic);
        reserved[s_vic] = 1;

        // activate s_new into active LRU
        const int32_t new_key = make_key(new_il, new_e);
        reserved[s_new]          = 0;
        key_of[s_new]            = new_key;
        slot_map[new_il][new_e]  = s_new;
        const float prev_crf     = last_use[new_key] >= 0 ? decayed_crf(new_il, new_key) : 0.0f;
        crf[new_key]             = std::max(prev_crf, std::max(1.0f, new_crf));
        last_use[new_key]        = clock[new_il];
        push_tail(s_new, class_of(new_key));
        return true;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // mark a set of expert ids as selected in the current layer so try_victim() skips them
    void mark_selected(const int32_t * ids, size_t n_ids) {
        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        for (size_t i = 0; i < n_ids; ++i) {
            if (ids[i] >= 0 && ids[i] < n_expert) {
                seen[ids[i]] = seen_gen;
            }
        }
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // warm-seed one expert into the next empty slot, optionally pinning it resident
    bool seed_slot(int32_t il, int32_t e, float init_crf, bool pin, int32_t & out_slot) {
        if (il < 0 || il >= (int32_t) slot_map.size() || slot_map[il] == nullptr) {
            return false;
        }
        if (e < 0 || e >= n_expert || is_cached(slot_map[il][e]) || is_full()) {
            return false;
        }
        const int32_t s = head[0];
        if (s < 0 || key_of[s] >= 0) {
            return false;
        }
        const int32_t key = make_key(il, e);
        key_of[s]       = key;
        slot_map[il][e] = s;
        crf[key]        = std::max(1.0f, init_crf);
        last_use[key]   = 0;
        n_filled++;
        if (pin) {
            pinned[s] = 1;
            n_pinned++;
        }
        move(s, class_of(key));
        out_slot = s;
        return true;
    }

    void clear_pins() {
        std::fill(pinned.begin(), pinned.end(), 0);
        n_pinned = 0;
    }

    // replace slot s with (new_il, new_e), evicting whatever was in s
    void replace_slot(int32_t s, int32_t new_il, int32_t new_e, float new_crf, bool pin) {
        GGML_ASSERT(s >= 0 && s < n_slots);
        if (key_of[s] >= 0) {
            const int32_t old_key = key_of[s];
            slot_map[key_layer(old_key)][key_expert(old_key)] = empty;
        } else {
            n_filled++;
        }
        if (pinned[s]) {
            pinned[s] = 0;
            n_pinned--;
        }
        const int32_t new_key = make_key(new_il, new_e);
        key_of[s]               = new_key;
        slot_map[new_il][new_e] = s;
        crf[new_key]            = std::max(1.0f, new_crf);
        last_use[new_key]       = clock[new_il];
        if (pin) {
            pinned[s] = 1;
            n_pinned++;
        }
        move(s, class_of(new_key));
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il, bool allow_pinned = false) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if ((allow_pinned || !pinned[s]) && !is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    // non-aborting victim search; returns -1 if no eligible slot exists
    int32_t try_victim(int32_t il, bool allow_pinned = false) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il, allow_pinned);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        return res;
    }

    int32_t victim(int32_t il) const {
        int32_t res = try_victim(il, /*allow_pinned=*/false);
        if (res < 0) {
            res = try_victim(il, /*allow_pinned=*/true);
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // has_cpu: the graph has a CPU branch, only then may an expert be left to the CPU (slot -1); otherwise it is never dropped
    // returns false, leaving the cache and slot map untouched, if the ids select more distinct experts than there are slots
    template <typename F>
    // tick (Unsloth #421): advance the clock of layer il, false for the later visits of a looped layer in the same ubatch
    bool plan(int32_t il, bool tick, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, bool use_neg_slot, bool has_cpu,
            int32_t adapt_swaps, float adapt_gain, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            if (ids[i] == -1) {
                continue; // pruned expert sentinel (-1)
            }
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) active_slots()) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (is_cached(slots[e])) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        size_t n_c = has_cpu ? std::min(n_cpu(misses.size()), misses.size()) : 0;
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            // Periodic adaptive promotion (XeMaya-style): even when cpu_share==1.0, promote up to adapt_swaps
            // hot misses whose CRF beats the coldest unpinned victim by adapt_gain.
            if (adapt_swaps > 0 && n_pinned < n_slots) {
                const int32_t v = try_victim(il, /*allow_pinned=*/false);
                if (v >= 0 && key_of[v] >= 0) {
                    const int32_t vk = key_of[v];
                    const float v_crf = decayed_crf(key_layer(vk), vk);
                    int32_t promoted = 0;
                    while (n_c > 0 && promoted < adapt_swaps) {
                        const int32_t hot_e = misses[n_c - 1];
                        if (crf[make_key(il, hot_e)] >= adapt_gain * v_crf) {
                            n_c--;
                            promoted++;
                        } else {
                            break;
                        }
                    }
                }
            }
            if (use_neg_slot) {
                for (size_t i = 0; i < n_c; ++i) {
                    const int32_t e = misses[i];
                    slots[e] = -1;
                    cpu.push_back({ e, -1 });
                }
                misses.erase(misses.begin(), misses.begin() + n_c);
            } else {
                GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
                token_zero.assign(n_tokens, 0);
                size_t n_keep = n_c;
                for (size_t i = 0; i < n_keep; ) {
                    const int32_t e = misses[i];
                    uint64_t used = 0;
                    for (int64_t it = 0; it < n_tokens; ++it) {
                        for (int32_t k = 0; k < n_used; ++k) {
                            if (ids[it*n_used + k] == e) {
                                used |= token_zero[it];
                            }
                        }
                    }
                    int32_t z = 0;
                    while (z < 64 && (used >> z & 1)) {
                        z++;
                    }
                    if (z >= n_zero) {
                        std::swap(misses[i], misses[--n_keep]);
                        continue;
                    }
                    for (int64_t it = 0; it < n_tokens; ++it) {
                        for (int32_t k = 0; k < n_used; ++k) {
                            if (ids[it*n_used + k] == e) {
                                token_zero[it] |= 1ull << z;
                            }
                        }
                    }
                    slots[e] = n_slots + z;
                    cpu.push_back({ e, n_slots + z });
                    i++;
                }
                misses.erase(misses.begin(), misses.begin() + n_keep);
            }
        }

        // Count evictable unpinned slots before filling. If misses exceed unpinned capacity:
        // - when CPU offload (use_neg_slot and a CPU branch in the graph) is enabled, send excess coldest misses to CPU so pinned slots stay intact;
        // - otherwise fall back to unpinning the coldest non-selected pinned slot (guaranteed to exist when uniq.size() <= n_slots).
        size_t avail_unpinned = 0;
        for (int32_t s = 0; s < n_slots; ++s) {
            if (!reserved[s] && !pinned[s] && !is_selected(il, key_of[s])) {
                avail_unpinned++;
            }
        }
        if (use_neg_slot && has_cpu && misses.size() > avail_unpinned) {
            const size_t n_excess = misses.size() - avail_unpinned;
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            for (size_t i = 0; i < n_excess; ++i) {
                const int32_t e = misses[i];
                slots[e] = -1;
                cpu.push_back({ e, -1 });
            }
            misses.erase(misses.begin(), misses.begin() + n_excess);
        }

        // Verify total non-selected capacity (unpinned + pinned) before mutating any cache slot.
        size_t avail_total = avail_unpinned;
        if (misses.size() > avail_unpinned) {
            for (int32_t s = 0; s < n_slots; ++s) {
                if (!reserved[s] && pinned[s] && !is_selected(il, key_of[s])) {
                    avail_total++;
                }
            }
        }
        if (misses.size() > avail_total) {
            for (const auto & c : cpu) {
                slots[c.expert] = empty;
            }
            fills.clear();
            cpu.clear();
            return false;
        }

        // fill the misses in expert order: try_victim() takes unused/unpinned slots first,
        // and only unpins a non-selected pinned slot if mandatory misses exceed unpinned capacity
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            int32_t s = try_victim(il, /*allow_pinned=*/false);
            if (s < 0) {
                s = try_victim(il, /*allow_pinned=*/true);
            }
            GGML_ASSERT(s >= 0);
            if (pinned[s]) {
                pinned[s] = 0;
                n_pinned--;
            }
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        if (tick) {
            clock[il] += n_tokens;
        }
        return true;
    }
};
