// SPDX-License-Identifier: MIT
#include "kv_prefix_index.h"

#include <cstring>
#include <unordered_set>

#if defined(__x86_64__) || defined(_M_X64)
#include <cpuid.h>
#include <nmmintrin.h>
#endif

namespace ggml_ssd::kv {

namespace {

uint32_t crc32c_sw(const uint8_t * data, size_t len) noexcept {
    static const uint32_t * table = []() -> const uint32_t * {
        static uint32_t t[256];
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0x82f63b78u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xffu] ^ (crc >> 8);
    }
    return ~crc;
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("sse4.2")))
uint32_t crc32c_hw(const uint8_t * data, size_t len) noexcept {
    uint64_t crc = 0xffffffffULL;
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v = 0;
        std::memcpy(&v, data + i, 8);
        crc = _mm_crc32_u64(crc, v);
        i += 8;
    }
    uint32_t crc32 = static_cast<uint32_t>(crc);
    while (i < len) {
        crc32 = _mm_crc32_u8(crc32, data[i]);
        ++i;
    }
    return ~crc32;
}

bool cpu_has_sse42() noexcept {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
    return (ecx & (1u << 20)) != 0;
}
#endif

} // namespace

uint32_t compute_crc32c(const uint8_t * data, size_t len) noexcept {
    if (!data || len == 0) return 0;
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_hw = cpu_has_sse42();
    if (has_hw) {
        return crc32c_hw(data, len);
    }
#endif
    return crc32c_sw(data, len);
}

PrefixKey advance_salted_prefix_key(
    const PrefixKey & parent_key,
    const Sha256Digest & salt,
    const int32_t * tokens,
    size_t n_tokens,
    size_t start_index) noexcept {
    Sha256 h;
    static constexpr uint8_t kDomain[8] = {'M', 'F', 'K', 'V', 'P', 'R', 'F', '2'};
    h.update(kDomain, sizeof(kDomain));
    h.update(parent_key.data(), parent_key.size());
    h.update(salt.data(), salt.size());
    const uint64_t start_le = static_cast<uint64_t>(start_index);
    const uint64_t count_le = static_cast<uint64_t>(n_tokens);
    h.update(&start_le, sizeof(start_le));
    h.update(&count_le, sizeof(count_le));
    if (tokens && n_tokens > 0) {
        h.update(tokens, n_tokens * sizeof(int32_t));
    }
    return h.final();
}

PrefixKey compute_salted_prefix_key(
    const Sha256Digest & salt,
    const int32_t * tokens,
    size_t n_tokens,
    uint32_t block_tokens) noexcept {
    const size_t step = (block_tokens == 0) ? 256u : static_cast<size_t>(block_tokens);
    PrefixKey cur{};
    if (!tokens || n_tokens == 0) {
        return advance_salted_prefix_key(cur, salt, nullptr, 0, 0);
    }
    size_t pos = 0;
    while (pos < n_tokens) {
        const size_t chunk = std::min(step, n_tokens - pos);
        cur = advance_salted_prefix_key(cur, salt, tokens + pos, chunk, pos);
        pos += chunk;
    }
    return cur;
}

ChunkKey derive_chunk_key(const PrefixKey & prefix_key, uint64_t chunk_index) noexcept {
    Sha256 h;
    static constexpr uint8_t kDomain[8] = {'M', 'F', 'K', 'V', 'C', 'H', 'K', '2'};
    h.update(kDomain, sizeof(kDomain));
    h.update(prefix_key.data(), prefix_key.size());
    h.update(&chunk_index, sizeof(chunk_index));
    return h.final();
}

ChunkKey derive_chunk_key_content(const PrefixKey & prefix_key, uint64_t chunk_index, const Sha256Digest & content_sha256) noexcept {
    Sha256 h;
    static constexpr uint8_t kDomain[8] = {'M', 'F', 'K', 'V', 'C', 'O', 'W', '4'};
    h.update(kDomain, sizeof(kDomain));
    h.update(prefix_key.data(), prefix_key.size());
    h.update(&chunk_index, sizeof(chunk_index));
    h.update(content_sha256.data(), content_sha256.size());
    return h.final();
}

KvPrefixStore::KvPrefixStore(MFlashKvSlab & slab, const PrefixStoreConfig & cfg)
    : slab_(slab), cfg_(cfg) {
    if (cfg_.pages_per_chunk == 0) cfg_.pages_per_chunk = 1;
    max_chunks_ = slab_.total_blocks() / cfg_.pages_per_chunk;
    reset_locked();
}

void KvPrefixStore::reset_locked() {
    lru_.clear();
    entries_.clear();
    free_chunk_starts_.clear();
    free_chunk_starts_.reserve(max_chunks_);
    for (uint64_t i = max_chunks_; i > 0; --i) {
        free_chunk_starts_.push_back((i - 1) * cfg_.pages_per_chunk);
    }
}

void KvPrefixStore::touch_lru_locked(ChunkEntry & entry) {
    lru_.splice(lru_.begin(), lru_, entry.lru_it);
    entry.lru_it = lru_.begin();
}

uint64_t KvPrefixStore::active_chunks() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return entries_.size();
}

uint64_t KvPrefixStore::evictions() const {
    std::lock_guard<std::mutex> lk(mtx_);
    return evictions_;
}

bool KvPrefixStore::contains(const ChunkKey & chunk_key) const {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = entries_.find(chunk_key);
    return it != entries_.end() && !it->second.pending_remove;
}

bool KvPrefixStore::contains_with_crc(const ChunkKey & chunk_key, const CacheSignature & expected_sig, uint32_t crc32c) {
    std::lock_guard<std::mutex> lk(mtx_);
    auto it = entries_.find(chunk_key);
    if (it == entries_.end() || it->second.saving || it->second.pending_remove) return false;
    if (it->second.sig != expected_sig || it->second.crc32c != crc32c) return false;
    touch_lru_locked(it->second);
    return true;
}

void KvPrefixStore::remove_chunks(const std::vector<ChunkKey> & keys) {
    std::vector<uint64_t> freed_blocks;
    uint64_t gen = 0;
    freed_blocks.reserve(keys.size());
    {
        std::lock_guard<std::mutex> lk(mtx_);
        gen = generation_;
        for (const auto & k : keys) {
            auto it = entries_.find(k);
            if (it == entries_.end()) continue;
            if (it->second.pin_count == 0 && !it->second.saving) {
                const uint64_t sb = it->second.start_block;
                lru_.erase(it->second.lru_it);
                entries_.erase(it);
                freed_blocks.push_back(sb);
            } else {
                // MED 1: entry is currently pinned by a reader or an in-place writer;
                // defer removal & zeroing until finish_save/finish_load drops the last pin.
                it->second.pending_remove = true;
            }
        }
    }
    // F4/HIGH 3: punch/zero freed slab bytes outside mtx_ BEFORE returning slots to free_chunk_starts_
    for (const uint64_t sb : freed_blocks) {
        if (slab_.is_open()) {
            (void) slab_.punch_hole(sb, cfg_.pages_per_chunk);
        }
    }
    if (!freed_blocks.empty()) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (generation_ == gen) {
            for (const uint64_t sb : freed_blocks) {
                free_chunk_starts_.push_back(sb);
            }
        }
    }
}

void KvPrefixStore::clear_all(const CacheSignature & sig) {
    std::lock_guard<std::mutex> lk(mtx_);
    ++generation_;
    cfg_.sig = sig;
    reset_locked();
}

void KvPrefixStore::purge_slab() {
    if (slab_.is_open()) {
        (void) slab_.purge_and_retruncate();
    }
}

std::vector<ChunkKey> KvPrefixStore::all_chunk_keys() const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<ChunkKey> out;
    out.reserve(entries_.size());
    for (const auto & kv : entries_) {
        out.push_back(kv.first);
    }
    return out;
}

size_t KvPrefixStore::punch_unreferenced_slots() {
    if (!slab_.is_open() || max_chunks_ == 0 || cfg_.pages_per_chunk == 0) return 0;
    std::vector<bool> used(static_cast<size_t>(max_chunks_), false);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        for (const auto & kv : entries_) {
            const uint64_t idx = kv.second.start_block / cfg_.pages_per_chunk;
            if (idx < max_chunks_) used[static_cast<size_t>(idx)] = true;
        }
    }
    // Coalesce contiguous free chunk runs so punching a sparse multi-GiB slab takes 1-2 fallocate syscalls.
    size_t punched_slots = 0;
    uint64_t i = 0;
    while (i < max_chunks_) {
        if (used[static_cast<size_t>(i)]) {
            ++i;
            continue;
        }
        const uint64_t run_start = i;
        while (i < max_chunks_ && !used[static_cast<size_t>(i)]) {
            ++i;
        }
        const uint64_t run_slots = i - run_start;
        (void) slab_.punch_hole(run_start * cfg_.pages_per_chunk, run_slots * cfg_.pages_per_chunk);
        punched_slots += static_cast<size_t>(run_slots);
    }
    return punched_slots;
}

std::vector<PersistedChunkEntry> KvPrefixStore::export_chunks_lru_order() const {
    std::lock_guard<std::mutex> lk(mtx_);
    std::vector<PersistedChunkEntry> out;
    out.reserve(lru_.size());
    for (const auto & key : lru_) {
        auto it = entries_.find(key);
        if (it != entries_.end()) {
            out.push_back(PersistedChunkEntry{it->second.chunk_key, it->second.start_block, it->second.crc32c});
        }
    }
    return out;
}

bool KvPrefixStore::import_chunks(const std::vector<PersistedChunkEntry> & items, const CacheSignature & sig) {
    std::lock_guard<std::mutex> lk(mtx_);
    ++generation_;
    cfg_.sig = sig;
    reset_locked();
    if (items.empty()) return true;
    if (items.size() > max_chunks_) {
        return false;
    }

    std::unordered_set<uint64_t> used_slots;
    used_slots.reserve(items.size());
    std::unordered_set<ChunkKey, Sha256DigestHash> used_keys;
    used_keys.reserve(items.size());

    for (const auto & it : items) {
        if ((it.start_block % cfg_.pages_per_chunk) != 0) {
            reset_locked();
            return false;
        }
        const uint64_t slot_idx = it.start_block / cfg_.pages_per_chunk;
        if (slot_idx >= max_chunks_) {
            reset_locked();
            return false;
        }
        if (!used_slots.insert(slot_idx).second || !used_keys.insert(it.chunk_key).second) {
            reset_locked();
            return false;
        }
    }

    // Rebuild free list without used slots
    free_chunk_starts_.clear();
    free_chunk_starts_.reserve(max_chunks_ - items.size());
    for (uint64_t slot = max_chunks_; slot > 0; --slot) {
        const uint64_t idx = slot - 1;
        if (used_slots.find(idx) == used_slots.end()) {
            free_chunk_starts_.push_back(idx * cfg_.pages_per_chunk);
        }
    }

    // Preserve MRU -> LRU order
    for (const auto & it : items) {
        lru_.push_back(it.chunk_key);
        auto lru_it = std::prev(lru_.end());
        entries_.emplace(it.chunk_key, ChunkEntry{it.chunk_key, it.start_block, sig, it.crc32c, lru_it, 0, false, false});
    }
    return true;
}

PrefixIoOp KvPrefixStore::save_chunk_async(const ChunkKey & chunk_key, const uint8_t * aligned_src, size_t bytes) {
    PrefixIoOp op;
    op.chunk_key = chunk_key;
    if (!aligned_src || bytes != chunk_bytes() ||
        (reinterpret_cast<uintptr_t>(aligned_src) & (kBlockBytes - 1)) != 0) {
        op.immediate_err = IoCode::AlignError;
        return op;
    }

    uint64_t start_block = 0;
    bool allocated_new_slot = false;
    uint64_t gen = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        gen = generation_;
        auto existing = entries_.find(chunk_key);
        if (existing != entries_.end()) {
            // MED 1: refuse concurrent overwrite while a reader or another writer holds this chunk,
            // or while it is already pending removal. Pin it so reclaim skips it until finish_save!
            if (existing->second.pin_count > 0 || existing->second.saving || existing->second.pending_remove) {
                op.immediate_err = IoCode::IoError;
                return op;
            }
            existing->second.saving = true;
            ++existing->second.pin_count;
            start_block = existing->second.start_block;
            touch_lru_locked(existing->second);
        } else {
            if (free_chunk_starts_.empty()) {
                // Find oldest UNPINNED & NOT-SAVING LRU victim so concurrent reads/writes are never clobbered
                auto vit_lru = lru_.end();
                for (auto rit = lru_.rbegin(); rit != lru_.rend(); ++rit) {
                    auto eit = entries_.find(*rit);
                    if (eit != entries_.end() && eit->second.pin_count == 0 && !eit->second.saving) {
                        vit_lru = std::prev(rit.base());
                        break;
                    }
                }
                if (vit_lru == lru_.end()) {
                    op.immediate_err = IoCode::IoError;
                    return op;
                }
                const ChunkKey victim_key = *vit_lru;
                lru_.erase(vit_lru);
                auto vit = entries_.find(victim_key);
                start_block = vit->second.start_block;
                entries_.erase(vit);
                ++evictions_;
            } else {
                start_block = free_chunk_starts_.back();
                free_chunk_starts_.pop_back();
            }
            allocated_new_slot = true;
        }
    }

    op.start_block = start_block;
    op.num_blocks = cfg_.pages_per_chunk;
    op.crc32c = compute_crc32c(aligned_src, bytes);
    op.allocated_new_slot = allocated_new_slot;
    op.generation = gen;
    op.requests.resize(cfg_.pages_per_chunk);
    op.statuses.resize(cfg_.pages_per_chunk);

    for (uint32_t j = 0; j < cfg_.pages_per_chunk; ++j) {
        op.requests[j] = {
            start_block + j,
            const_cast<uint8_t *>(aligned_src + static_cast<size_t>(j) * kBlockBytes),
            0,
            0,
        };
    }

    IoBatch batch{
        op.requests.data(),
        cfg_.pages_per_chunk,
        IoOp::Write,
        IoPriority::LowWrite,
        op.statuses.data(),
    };
    op.handle = slab_.submit_batch(batch);
    if (!op.handle.valid()) {
        // F12 + MED 1: immediately unwind pin/slot when submit_batch fails (e.g. closed slab)
        bool should_punch = false;
        uint64_t punch_sb = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (generation_ == gen) {
                if (allocated_new_slot) {
                    if (entries_.find(chunk_key) == entries_.end()) {
                        free_chunk_starts_.push_back(start_block);
                    }
                } else {
                    auto it = entries_.find(chunk_key);
                    if (it != entries_.end()) {
                        it->second.saving = false;
                        if (it->second.pin_count > 0) --it->second.pin_count;
                        if (it->second.pending_remove && it->second.pin_count == 0) {
                            punch_sb = it->second.start_block;
                            lru_.erase(it->second.lru_it);
                            entries_.erase(it);
                            should_punch = true;
                        }
                    }
                }
            }
        }
        if (should_punch) {
            if (slab_.is_open()) (void) slab_.punch_hole(punch_sb, cfg_.pages_per_chunk);
            std::lock_guard<std::mutex> lk(mtx_);
            if (generation_ == gen) free_chunk_starts_.push_back(punch_sb);
        }
        op.immediate_err = IoCode::IoError;
    }
    return op;
}

IoCode KvPrefixStore::finish_save(PrefixIoOp & op) {
    if (op.immediate_err != IoCode::Pending) return op.immediate_err;
    const int rc = slab_.finish_batch(op.handle);
    if (rc != 0) {
        // LOW 4: zero/punch blocks on failed writes so partial plaintext never lingers on disk!
        if (slab_.is_open()) {
            (void) slab_.punch_hole(op.start_block, cfg_.pages_per_chunk);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        if (generation_ == op.generation) {
            if (op.allocated_new_slot) {
                if (entries_.find(op.chunk_key) == entries_.end()) {
                    free_chunk_starts_.push_back(op.start_block);
                }
            } else {
                auto it = entries_.find(op.chunk_key);
                if (it != entries_.end()) {
                    it->second.saving = false;
                    if (it->second.pin_count > 0) --it->second.pin_count;
                    it->second.pending_remove = true;
                    if (it->second.pin_count == 0) {
                        const uint64_t sb = it->second.start_block;
                        lru_.erase(it->second.lru_it);
                        entries_.erase(it);
                        free_chunk_starts_.push_back(sb);
                    }
                }
            }
        }
        for (const auto & st : op.statuses) {
            if (st.code != IoCode::Success) return st.code;
        }
        return IoCode::IoError;
    }

    // MED 1: re-check liveness before committing; if reclaimed/purged while in flight, punch & drop!
    bool need_reclaim = false;
    uint64_t reclaim_sb = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (generation_ != op.generation) {
            // clear_all / purge_all ran while this write was in flight — do NOT re-insert!
            return IoCode::NotCompleted;
        }
        if (!op.allocated_new_slot) {
            auto it = entries_.find(op.chunk_key);
            if (it == entries_.end()) {
                return IoCode::NotCompleted;
            }
            it->second.saving = false;
            if (it->second.pin_count > 0) --it->second.pin_count;
            if (it->second.pending_remove) {
                if (it->second.pin_count == 0) {
                    reclaim_sb = it->second.start_block;
                    lru_.erase(it->second.lru_it);
                    entries_.erase(it);
                    need_reclaim = true;
                }
            } else {
                it->second.sig = cfg_.sig;
                it->second.crc32c = op.crc32c;
                touch_lru_locked(it->second);
                return IoCode::Success;
            }
        } else {
            auto it = entries_.find(op.chunk_key);
            if (it != entries_.end()) {
                // Duplicate concurrent new-slot write for same key: keep existing, reclaim duplicate slot
                reclaim_sb = op.start_block;
                need_reclaim = true;
            } else {
                lru_.push_front(op.chunk_key);
                entries_.emplace(op.chunk_key, ChunkEntry{op.chunk_key, op.start_block, cfg_.sig, op.crc32c, lru_.begin(), 0, false, false});
                return IoCode::Success;
            }
        }
    }
    if (need_reclaim) {
        if (slab_.is_open()) {
            (void) slab_.punch_hole(reclaim_sb, cfg_.pages_per_chunk);
        }
        std::lock_guard<std::mutex> lk(mtx_);
        if (generation_ == op.generation) {
            free_chunk_starts_.push_back(reclaim_sb);
        }
    }
    return IoCode::NotCompleted;
}

PrefixIoOp KvPrefixStore::load_chunk_async(
    const ChunkKey & chunk_key, const CacheSignature & expected_sig, uint8_t * aligned_dst, size_t bytes) {
    PrefixIoOp op;
    op.chunk_key = chunk_key;
    if (!aligned_dst || bytes != chunk_bytes() ||
        (reinterpret_cast<uintptr_t>(aligned_dst) & (kBlockBytes - 1)) != 0) {
        op.immediate_err = IoCode::AlignError;
        return op;
    }

    uint64_t start_block = 0;
    uint32_t expected_crc = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = entries_.find(chunk_key);
        if (it == entries_.end() || it->second.pending_remove) {
            op.immediate_err = IoCode::NotCompleted;
            return op;
        }
        // LOW 1: busy chunk returns IoCode::Busy so restore skips/retries instead of dropping manifest or tripping breaker!
        if (it->second.saving) {
            op.immediate_err = IoCode::Busy;
            return op;
        }
        if (it->second.sig != expected_sig) {
            op.immediate_err = IoCode::SigMismatch;
            return op;
        }
        touch_lru_locked(it->second);
        ++it->second.pin_count;
        start_block = it->second.start_block;
        expected_crc = it->second.crc32c;
    }

    op.start_block = start_block;
    op.num_blocks = cfg_.pages_per_chunk;
    op.expected_crc32c = expected_crc;
    op.read_buf = aligned_dst;
    op.requests.resize(cfg_.pages_per_chunk);
    op.statuses.resize(cfg_.pages_per_chunk);

    for (uint32_t j = 0; j < cfg_.pages_per_chunk; ++j) {
        op.requests[j] = {
            start_block + j,
            aligned_dst + static_cast<size_t>(j) * kBlockBytes,
            0,
            0,
        };
    }

    IoBatch batch{
        op.requests.data(),
        cfg_.pages_per_chunk,
        IoOp::Read,
        IoPriority::HighRead,
        op.statuses.data(),
    };
    op.handle = slab_.submit_batch(batch);
    if (!op.handle.valid()) {
        bool should_punch = false;
        uint64_t punch_sb = 0;
        uint64_t gen = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            gen = generation_;
            auto it = entries_.find(chunk_key);
            if (it != entries_.end() && it->second.pin_count > 0) {
                --it->second.pin_count;
                if (it->second.pin_count == 0 && !it->second.saving && it->second.pending_remove) {
                    punch_sb = it->second.start_block;
                    lru_.erase(it->second.lru_it);
                    entries_.erase(it);
                    should_punch = true;
                }
            }
        }
        if (should_punch) {
            if (slab_.is_open()) (void) slab_.punch_hole(punch_sb, cfg_.pages_per_chunk);
            std::lock_guard<std::mutex> lk(mtx_);
            if (generation_ == gen) free_chunk_starts_.push_back(punch_sb);
        }
        op.immediate_err = IoCode::IoError;
    }
    return op;
}

IoCode KvPrefixStore::finish_load(PrefixIoOp & op) {
    if (op.immediate_err != IoCode::Pending) return op.immediate_err;
    const int rc = slab_.finish_batch(op.handle);
    {
        bool should_punch = false;
        uint64_t punch_sb = 0;
        uint64_t gen = 0;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            gen = generation_;
            auto it = entries_.find(op.chunk_key);
            if (it != entries_.end() && it->second.pin_count > 0) {
                --it->second.pin_count;
                if (it->second.pin_count == 0 && !it->second.saving && it->second.pending_remove) {
                    punch_sb = it->second.start_block;
                    lru_.erase(it->second.lru_it);
                    entries_.erase(it);
                    should_punch = true;
                }
            }
        }
        if (should_punch) {
            if (slab_.is_open()) (void) slab_.punch_hole(punch_sb, cfg_.pages_per_chunk);
            std::lock_guard<std::mutex> lk(mtx_);
            if (generation_ == gen) free_chunk_starts_.push_back(punch_sb);
        }
    }
    if (rc != 0) {
        for (const auto & st : op.statuses) {
            if (st.code != IoCode::Success) return st.code;
        }
        return IoCode::IoError;
    }
    const uint32_t actual_crc = compute_crc32c(op.read_buf, chunk_bytes());
    if (actual_crc != op.expected_crc32c) {
        return IoCode::CorruptData;
    }
    return IoCode::Success;
}

} // namespace ggml_ssd::kv
