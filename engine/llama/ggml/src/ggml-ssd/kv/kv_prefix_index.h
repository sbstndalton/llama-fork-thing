// SPDX-License-Identifier: MIT
#pragma once
#include "mflashkv_slab.h"

#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ggml_ssd::kv {

using PrefixKey = Sha256Digest;
using ChunkKey  = Sha256Digest;

struct PrefixStoreConfig {
    uint32_t block_tokens = 256;
    uint32_t pages_per_chunk = 4; // 16 KiB per chunk (4 x 4 KiB blocks)
    CacheSignature sig{};
};

struct PersistedChunkEntry {
    ChunkKey chunk_key{};
    uint64_t start_block = 0;
    uint32_t crc32c = 0;
};

struct PrefixIoOp {
    WaveHandle handle{};
    ChunkKey chunk_key{};
    uint64_t start_block = 0;
    uint32_t num_blocks = 0;
    uint32_t crc32c = 0;
    uint32_t expected_crc32c = 0;
    const uint8_t * read_buf = nullptr;
    IoCode immediate_err = IoCode::Pending;
    bool allocated_new_slot = false;
    uint64_t generation = 0;
    std::vector<IoRequest> requests;
    std::vector<IoStatus> statuses;
};

// Salted 256-bit SHA-256 chain over token blocks (T2-S23 F4 & F6).
// Advances chain_state by hashing (prev_state || salt || token_block_le || block_end_index_le).
PrefixKey advance_salted_prefix_key(
    const PrefixKey & parent_key,
    const Sha256Digest & salt,
    const int32_t * tokens,
    size_t n_tokens,
    size_t start_index) noexcept;

PrefixKey compute_salted_prefix_key(
    const Sha256Digest & salt,
    const int32_t * tokens,
    size_t n_tokens,
    uint32_t block_tokens) noexcept;

ChunkKey derive_chunk_key(const PrefixKey & prefix_key, uint64_t chunk_index) noexcept;
// MED 1 (copy-on-write): derive content-addressed chunk key so re-saving with different bytes
// allocates a new slot instead of overwriting an existing live chunk in place (while identical chunks still dedupe!).
ChunkKey derive_chunk_key_content(const PrefixKey & prefix_key, uint64_t chunk_index, const Sha256Digest & content_sha256) noexcept;

uint32_t compute_crc32c(const uint8_t * data, size_t len) noexcept;

class KvPrefixStore {
public:
    explicit KvPrefixStore(MFlashKvSlab & slab, const PrefixStoreConfig & cfg);

    size_t chunk_bytes() const noexcept {
        return static_cast<size_t>(cfg_.pages_per_chunk) * kBlockBytes;
    }
    uint64_t capacity_chunks() const noexcept { return max_chunks_; }
    uint64_t active_chunks() const;
    uint64_t evictions() const;

    PrefixIoOp save_chunk_async(const ChunkKey & chunk_key, const uint8_t * aligned_src, size_t bytes);
    IoCode finish_save(PrefixIoOp & op);

    PrefixIoOp load_chunk_async(const ChunkKey & chunk_key, const CacheSignature & expected_sig, uint8_t * aligned_dst, size_t bytes);
    IoCode finish_load(PrefixIoOp & op);

    bool contains(const ChunkKey & chunk_key) const;
    // F5 dedupe: returns true if chunk_key is live with matching sig and exact CRC32C (touches LRU).
    bool contains_with_crc(const ChunkKey & chunk_key, const CacheSignature & expected_sig, uint32_t crc32c);

    // F12/F4: remove chunks, punch/zero freed slab bytes on disk, and recycle slab slots.
    // Skips chunks currently pinned by an in-flight read (HIGH 4 concurrency safety).
    void remove_chunks(const std::vector<ChunkKey> & keys);
    // F4 purge: clear all entries and reset free list.
    void clear_all(const CacheSignature & sig);
    // HIGH 2: truncate/zero entire underlying slab file (used on catalog reset / purge).
    void purge_slab();
    // HIGH 2: return all currently cataloged chunk keys (for startup orphan scan).
    std::vector<ChunkKey> all_chunk_keys() const;
    // HIGH 2: punch/zero every slab chunk slot not currently referenced by entries_ (startup orphan scan).
    size_t punch_unreferenced_slots();

    // Catalog persistence helpers (ordered MRU -> LRU)
    std::vector<PersistedChunkEntry> export_chunks_lru_order() const;
    bool import_chunks(const std::vector<PersistedChunkEntry> & items, const CacheSignature & sig);

private:
    struct ChunkEntry {
        ChunkKey chunk_key{};
        uint64_t start_block = 0;
        CacheSignature sig{};
        uint32_t crc32c = 0;
        std::list<ChunkKey>::iterator lru_it;
        uint32_t pin_count = 0;
        bool saving = false;         // MED 1: pinned during in-place chunk rewrite
        bool pending_remove = false; // MED 1: deferred reclaim once pin_count drops to 0
    };

    void touch_lru_locked(ChunkEntry & entry);
    void reset_locked();

    MFlashKvSlab & slab_;
    PrefixStoreConfig cfg_;
    uint64_t max_chunks_ = 0;
    uint64_t evictions_ = 0;

    mutable std::mutex mtx_;
    uint64_t generation_ = 1;
    std::list<ChunkKey> lru_; // front = MRU, back = LRU
    std::unordered_map<ChunkKey, ChunkEntry, Sha256DigestHash> entries_;
    std::vector<uint64_t> free_chunk_starts_;
};

} // namespace ggml_ssd::kv
