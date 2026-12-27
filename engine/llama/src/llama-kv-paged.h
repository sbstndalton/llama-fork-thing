#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

// Parse comma-separated uint32 list from an environment variable string.
// Single value applies to all devices; multiple values index by device id (0, 1, ...).
inline std::vector<uint32_t> llama_kv_paged_parse_u32_list(const char * raw) {
    std::vector<uint32_t> out;
    if (!raw || !*raw) {
        return out;
    }
    const char * p = raw;
    while (*p) {
        while (*p && (std::isspace((unsigned char) *p) || *p == ',' || *p == ';')) {
            ++p;
        }
        if (!*p) {
            break;
        }
        char * end = nullptr;
        long long v = std::strtoll(p, &end, 10);
        if (end == p) {
            while (*p && *p != ',' && *p != ';') {
                ++p;
            }
            continue;
        }
        out.push_back(v > 0 ? (uint32_t) std::min<long long>(v, INT32_MAX) : 0u);
        p = end;
    }
    return out;
}

inline std::vector<int> llama_kv_paged_parse_flag_list(const char * raw) {
    std::vector<int> out;
    auto vals = llama_kv_paged_parse_u32_list(raw);
    out.reserve(vals.size());
    for (uint32_t v : vals) {
        out.push_back(v != 0 ? 1 : 0);
    }
    return out;
}

// Extract trailing integer device index from names like "SYCL0", "SYCL1", "CUDA0", etc.
// Returns -1 if no trailing digits are present.
inline int llama_kv_paged_dev_index(const char * dev_name) {
    if (!dev_name || !*dev_name) {
        return -1;
    }
    const size_t len = std::strlen(dev_name);
    size_t i = len;
    while (i > 0 && std::isdigit((unsigned char) dev_name[i - 1])) {
        --i;
    }
    if (i == len) {
        return -1;
    }
    return std::atoi(dev_name + i);
}


// Safety guards shared by llama_kv_cache, attention graph dispatch, and unit tests:
// - Tiered paged KV and paged sparse FA are only validated for the NemoChonk architecture with
//   single KV head (n_head_kv == 1). Fail closed for every other architecture (including qwen4exp)
//   so models cannot allocate permuted hot slots or dispatch an incompatible sparse FA kernel.
// - K-shift is unsupported when tiered page groups are active (hot VRAM has hot_cells + 1 rows and
//   cold RAM pages are not shifted).
static inline bool llama_kv_tiered_arch_supported(const char * arch_name) {
    return arch_name != nullptr && std::strcmp(arch_name, "nemochonk") == 0;
}

static inline bool llama_kv_paged_sparse_fa_kv_heads_ok(uint32_t n_head_kv) {
    return n_head_kv == 1;
}

static inline bool llama_kv_tiered_layer_eligible(
        bool is_indexer, bool offload, bool kv_host_layer, bool v_trans, bool is_mla,
        uint32_t n_stream, bool swa_none, uint32_t split_hot_cells, uint32_t indexer_top_k,
        const char * arch_name, uint32_t n_head_kv) {
    return !is_indexer && offload && !kv_host_layer && !v_trans && !is_mla &&
           n_stream == 1 && swa_none && split_hot_cells == 0 && indexer_top_k > 0 &&
           llama_kv_tiered_arch_supported(arch_name) &&
           llama_kv_paged_sparse_fa_kv_heads_ok(n_head_kv);
}

static inline bool llama_kv_tiered_can_shift(bool has_tier_groups) {
    return !has_tier_groups;
}

struct llama_kv_paged_config {
    std::vector<uint32_t> hot_cells_per_dev; // LLAMA_KV_TIERED_HOT_CELLS (0 = off)
    uint32_t              page_cells    = 256; // LLAMA_KV_TIERED_PAGE_CELLS
    uint32_t              promote_hits  = 4;   // LLAMA_KV_TIERED_PROMOTE_HITS (0 = fetch only)
    std::vector<int>      idx_host_dev;        // LLAMA_IDX_KV_HOST (0 = VRAM, 1 = System RAM)

    bool has_tiered_hot_cells() const {
        for (uint32_t v : hot_cells_per_dev) {
            if (v > 0) {
                return true;
            }
        }
        return false;
    }

    static llama_kv_paged_config from_env() {
        llama_kv_paged_config cfg;
        cfg.hot_cells_per_dev = llama_kv_paged_parse_u32_list(std::getenv("LLAMA_KV_TIERED_HOT_CELLS"));
        if (const char * e = std::getenv("LLAMA_KV_TIERED_PAGE_CELLS")) {
            long long v = std::atoll(e);
            if (v >= 64 && v <= 4096 && (v & (v - 1)) == 0) {
                cfg.page_cells = (uint32_t) v;
            }
        }
        if (const char * e = std::getenv("LLAMA_KV_TIERED_PROMOTE_HITS")) {
            long long v = std::atoll(e);
            cfg.promote_hits = v > 0 ? (uint32_t) v : 0u;
        }
        cfg.idx_host_dev = llama_kv_paged_parse_flag_list(std::getenv("LLAMA_IDX_KV_HOST"));
        return cfg;
    }

    uint32_t hot_cells_for_dev(int dev_id, uint32_t kv_size) const {
        if (hot_cells_per_dev.empty()) {
            return 0;
        }
        uint32_t raw = 0;
        if (hot_cells_per_dev.size() == 1) {
            raw = hot_cells_per_dev[0];
        } else if (dev_id >= 0 && (size_t) dev_id < hot_cells_per_dev.size()) {
            raw = hot_cells_per_dev[(size_t) dev_id];
        } else {
            raw = hot_cells_per_dev.back();
        }
        if (raw == 0 || raw >= kv_size) {
            return 0;
        }
        // Align down to page_cells, requiring at least 16 pages (4096 cells at page_cells=256)
        // so short contexts <= indexer top_k (2048) always stay 100% resident in hot VRAM.
        const uint32_t min_cells = std::max<uint32_t>(page_cells * 16u, 4096u);
        uint32_t aligned = (raw / page_cells) * page_cells;
        if (aligned < min_cells && min_cells < kv_size) {
            aligned = ((min_cells + page_cells - 1) / page_cells) * page_cells;
        }
        return (aligned > 0 && aligned < kv_size) ? aligned : 0u;
    }

    bool idx_host_for_dev(int dev_id) const {
        if (idx_host_dev.empty()) {
            return false;
        }
        if (idx_host_dev.size() == 1) {
            return idx_host_dev[0] != 0;
        }
        if (dev_id >= 0 && (size_t) dev_id < idx_host_dev.size()) {
            return idx_host_dev[(size_t) dev_id] != 0;
        }
        return idx_host_dev.back() != 0;
    }
};

// Pure-logic LRU Hot-VRAM / Cold-RAM KV page table.
// Separates page-table policy from device DMA so every state transition
// (identity fast-path, LRU eviction, dirty flush, cold reload, hit promotion)
// is directly unit-testable without a GPU.
struct llama_kv_page_table {
    struct page_action {
        enum kind_t {
            EVICT_FLUSH_D2H = 0, // copy VRAM slot -> Cold RAM page before reusing slot
            RELOAD_H2D      = 1, // copy Cold RAM page -> VRAM slot before partial-page write
            PROMOTE_H2D     = 2, // copy Cold RAM page -> VRAM slot on repeated cold hits
        };
        kind_t  kind;
        int32_t page;
        int32_t slot;
    };

    uint32_t kv_size     = 0;
    uint32_t hot_cells   = 0;
    uint32_t page_cells  = 256;
    uint32_t n_pages     = 0;
    uint32_t n_hot_pages = 0;

    std::vector<int32_t>  page_to_slot;   // [n_pages]: -1 = cold in RAM, >= 0 = VRAM slot
    std::vector<int32_t>  slot_to_page;   // [n_hot_pages]: -1 = free slot, >= 0 = logical page
    std::vector<uint8_t>  slot_dirty;     // [n_hot_pages]: 1 = VRAM newer than Cold RAM
    std::vector<uint8_t>  page_in_cold;   // [n_pages]: 1 = valid backup exists in Cold RAM
    std::vector<uint64_t> slot_last_use;  // [n_hot_pages]: LRU clock
    std::vector<uint32_t> page_cold_hits; // [n_pages]: cold access hits for promotion

    uint64_t clock          = 0;
    uint64_t version        = 1;
    bool     identity_valid = true;

    // Telemetry counters
    uint64_t n_evictions  = 0;
    uint64_t n_flushes    = 0;
    uint64_t n_reloads    = 0;
    uint64_t n_promotions = 0;

    void init(uint32_t kv_size_, uint32_t hot_cells_, uint32_t page_cells_) {
        kv_size     = kv_size_;
        page_cells  = page_cells_ > 0 ? page_cells_ : 256u;
        hot_cells   = (hot_cells_ / page_cells) * page_cells;
        n_pages     = (kv_size + page_cells - 1) / page_cells;
        n_hot_pages = hot_cells / page_cells;

        page_to_slot.assign(n_pages, -1);
        slot_to_page.assign(n_hot_pages, -1);
        slot_dirty.assign(n_hot_pages, 0);
        page_in_cold.assign(n_pages, 0);
        slot_last_use.assign(n_hot_pages, 0);
        page_cold_hits.assign(n_pages, 0);

        clock          = 0;
        version        = 1;
        identity_valid = true;
        n_evictions = n_flushes = n_reloads = n_promotions = 0;
    }

    void clear() {
        std::fill(page_to_slot.begin(), page_to_slot.end(), -1);
        std::fill(slot_to_page.begin(), slot_to_page.end(), -1);
        std::fill(slot_dirty.begin(), slot_dirty.end(), 0);
        std::fill(page_in_cold.begin(), page_in_cold.end(), 0);
        std::fill(slot_last_use.begin(), slot_last_use.end(), 0);
        std::fill(page_cold_hits.begin(), page_cold_hits.end(), 0);
        clock          = 0;
        identity_valid = true;
        ++version;
    }

    bool is_identity_for_prefix(uint32_t n_kv) const {
        if (!identity_valid || n_kv > hot_cells) {
            return false;
        }
        const uint32_t need_pages = (n_kv + page_cells - 1) / page_cells;
        for (uint32_t p = 0; p < need_pages; ++p) {
            if (page_to_slot[p] != (int32_t) p) {
                return false;
            }
        }
        return true;
    }

    int32_t pick_slot_for_page(int32_t page, const std::unordered_set<int32_t> & pinned) const {
        // 1. Preserve identity slot when page < n_hot_pages and its home slot is free.
        if (page >= 0 && (uint32_t) page < n_hot_pages && slot_to_page[page] == -1) {
            return page;
        }
        // 2. Any other free slot.
        for (uint32_t s = 0; s < n_hot_pages; ++s) {
            if (slot_to_page[s] == -1) {
                return (int32_t) s;
            }
        }
        // 3. Evict LRU slot whose current page is not pinned by this batch.
        int32_t  best_s   = -1;
        uint64_t best_use = std::numeric_limits<uint64_t>::max();
        for (uint32_t s = 0; s < n_hot_pages; ++s) {
            const int32_t cur_p = slot_to_page[s];
            if (pinned.find(cur_p) != pinned.end()) {
                continue;
            }
            if (slot_last_use[s] < best_use) {
                best_use = slot_last_use[s];
                best_s   = (int32_t) s;
            }
        }
        return best_s;
    }

    // Map logical cells to physical VRAM row indices, emitting any required
    // EVICT_FLUSH_D2H / RELOAD_H2D actions in execution order.
    bool prepare_write(
            const int64_t * logical_cells,
            size_t n,
            std::vector<page_action> & actions,
            std::vector<int64_t> & physical_cells_out) {
        actions.clear();
        physical_cells_out.resize(n);
        if (n == 0 || n_hot_pages == 0) {
            return true;
        }

        std::unordered_set<int32_t> pinned;
        pinned.reserve(8);
        for (size_t i = 0; i < n; ++i) {
            const int64_t c = logical_cells[i];
            if (c >= 0 && (uint64_t) c < kv_size) {
                pinned.insert((int32_t) ((uint64_t) c / page_cells));
            }
        }

        bool changed = false;
        for (size_t i = 0; i < n; ++i) {
            const int64_t c = logical_cells[i];
            if (c < 0 || (uint64_t) c >= kv_size) {
                physical_cells_out[i] = (int64_t) hot_cells;
                continue;
            }
            const int32_t  p   = (int32_t) ((uint64_t) c / page_cells);
            const uint32_t off = (uint32_t) ((uint64_t) c % page_cells);

            int32_t s = page_to_slot[p];
            if (s < 0) {
                s = pick_slot_for_page(p, pinned);
                if (s < 0) {
                    return false;
                }
                const int32_t old_p = slot_to_page[s];
                if (old_p >= 0) {
                    if (slot_dirty[s]) {
                        actions.push_back({ page_action::EVICT_FLUSH_D2H, old_p, s });
                        page_in_cold[old_p] = 1;
                        slot_dirty[s]       = 0;
                        ++n_flushes;
                    }
                    page_to_slot[old_p] = -1;
                    ++n_evictions;
                }
                if (page_in_cold[p]) {
                    actions.push_back({ page_action::RELOAD_H2D, p, s });
                    ++n_reloads;
                }
                page_to_slot[p]   = s;
                slot_to_page[s]   = p;
                page_cold_hits[p] = 0;
                changed           = true;
                if (s != p || (uint32_t) p >= n_hot_pages) {
                    identity_valid = false;
                }
            }
            slot_dirty[s]    = 1;
            slot_last_use[s] = ++clock;
            physical_cells_out[i] = (int64_t) s * page_cells + off;
        }

        if (changed) {
            ++version;
        }
        return true;
    }

    // Track indexer-selected page accesses; promote cold pages whose hit count
    // reaches promote_threshold into LRU hot VRAM slots.
    void record_accesses_and_promote(
            const int32_t * pages,
            size_t n,
            uint32_t promote_threshold,
            uint32_t max_promotions_per_step,
            std::vector<page_action> & actions) {
        actions.clear();
        if (n == 0 || n_hot_pages == 0) {
            return;
        }
        std::unordered_set<int32_t> pinned;
        pinned.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (pages[i] >= 0 && (uint32_t) pages[i] < n_pages) {
                pinned.insert(pages[i]);
            }
        }
        bool changed = false;
        uint32_t promoted = 0;
        for (size_t i = 0; i < n; ++i) {
            const int32_t p = pages[i];
            if (p < 0 || (uint32_t) p >= n_pages) {
                continue;
            }
            const int32_t s = page_to_slot[p];
            if (s >= 0) {
                slot_last_use[s] = ++clock;
                continue;
            }
            if (!page_in_cold[p]) {
                continue;
            }
            ++page_cold_hits[p];
            if (promote_threshold > 0 && page_cold_hits[p] >= promote_threshold &&
                promoted < max_promotions_per_step) {
                const int32_t dst_s = pick_slot_for_page(p, pinned);
                if (dst_s < 0) {
                    continue;
                }
                const int32_t old_p = slot_to_page[dst_s];
                if (old_p >= 0) {
                    if (slot_dirty[dst_s]) {
                        actions.push_back({ page_action::EVICT_FLUSH_D2H, old_p, dst_s });
                        page_in_cold[old_p] = 1;
                        slot_dirty[dst_s]   = 0;
                        ++n_flushes;
                    }
                    page_to_slot[old_p] = -1;
                    ++n_evictions;
                }
                actions.push_back({ page_action::PROMOTE_H2D, p, dst_s });
                page_to_slot[p]      = dst_s;
                slot_to_page[dst_s]  = p;
                slot_dirty[dst_s]    = 0;
                slot_last_use[dst_s] = ++clock;
                page_cold_hits[p]    = 0;
                if (dst_s != p || (uint32_t) p >= n_hot_pages) {
                    identity_valid = false;
                }
                ++n_promotions;
                ++promoted;
                changed = true;
            }
        }
        if (changed) {
            ++version;
        }
    }

    void flush_all_dirty(std::vector<page_action> & actions) {
        actions.clear();
        for (uint32_t s = 0; s < n_hot_pages; ++s) {
            const int32_t p = slot_to_page[s];
            if (p >= 0 && slot_dirty[s]) {
                actions.push_back({ page_action::EVICT_FLUSH_D2H, p, (int32_t) s });
                page_in_cold[p] = 1;
                slot_dirty[s]   = 0;
                ++n_flushes;
            }
        }
    }

    void ensure_identity_prefix(uint32_t n_kv, std::vector<page_action> & actions) {
        actions.clear();
        if (is_identity_for_prefix(n_kv) || n_kv > hot_cells) {
            return;
        }
        flush_all_dirty(actions);
        std::fill(page_to_slot.begin(), page_to_slot.end(), -1);
        std::fill(slot_to_page.begin(), slot_to_page.end(), -1);
        const uint32_t need_pages = (n_kv + page_cells - 1) / page_cells;
        for (uint32_t p = 0; p < need_pages; ++p) {
            if (page_in_cold[p]) {
                actions.push_back({ page_action::RELOAD_H2D, (int32_t) p, (int32_t) p });
                ++n_reloads;
            }
            page_to_slot[p]  = (int32_t) p;
            slot_to_page[p]  = (int32_t) p;
            slot_dirty[p]    = 0;
            slot_last_use[p] = ++clock;
        }
        identity_valid = true;
        ++version;
    }

    // Load the most-recent up-to-n_hot_pages cold pages ending at end_cell into hot slots
    // so restored long-context checkpoints match live-prefill hot-VRAM locality.
    void warm_tail_pages(uint32_t end_cell, std::vector<page_action> & actions) {
        actions.clear();
        if (n_hot_pages == 0 || end_cell == 0) {
            return;
        }
        const uint32_t end_page = std::min((end_cell + page_cells - 1) / page_cells, n_pages);
        const uint32_t start_page = end_page > n_hot_pages ? (end_page - n_hot_pages) : 0;
        std::fill(page_to_slot.begin(), page_to_slot.end(), -1);
        std::fill(slot_to_page.begin(), slot_to_page.end(), -1);
        std::fill(slot_dirty.begin(), slot_dirty.end(), 0);
        uint32_t slot = 0;
        for (uint32_t p = start_page; p < end_page && slot < n_hot_pages; ++p) {
            if (page_in_cold[p]) {
                actions.push_back({ page_action::RELOAD_H2D, (int32_t) p, (int32_t) slot });
                ++n_reloads;
                page_to_slot[p]    = (int32_t) slot;
                slot_to_page[slot] = (int32_t) p;
                slot_dirty[slot]   = 0;
                slot_last_use[slot] = ++clock;
                ++slot;
            }
        }
        identity_valid = (start_page == 0);
        ++version;
    }

    // Map a logical KV cell to its resident hot VRAM cell index, or -1 if cold/unmapped.
    int32_t logical_to_hot_cell(uint32_t cell) const {
        if (page_cells == 0) {
            return -1;
        }
        const uint32_t p = cell / page_cells;
        if (p >= n_pages) {
            return -1;
        }
        const int32_t slot = page_to_slot[p];
        if (slot < 0 || (uint32_t) slot >= n_hot_pages) {
            return -1;
        }
        return slot * (int32_t) page_cells + (int32_t) (cell % page_cells);
    }
};
