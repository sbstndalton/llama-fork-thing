// SPDX-License-Identifier: MIT
#pragma once
#include "kv_prefix_index.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ggml_ssd::kv {

struct CheckpointBridgeConfig {
    uint32_t block_tokens = 256;
    uint32_t max_checkpoints = 256;
    size_t max_payload_bytes = 2048ULL * 1024ULL * 1024ULL; // 2 GiB default (F2, F10)
    // F4: TTL in seconds (0 = no expiration)
    int64_t ttl_sec = 3600;
    // F5 / MED 1: Persistent global QLC write-rate budget (0 = unlimited)
    uint64_t max_write_bytes_per_hour = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    uint64_t max_write_bytes_per_day  = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    // Optional path to shared global crash-safe budget file (e.g. <ssd-kv-dir>/mflashkv.budget).
    // Locked via flock(LOCK_EX) and fsync'd on every charge across all models.
    std::string budget_path;
    // F9: Circuit breaker trips after N consecutive I/O failures (0 = disabled)
    uint32_t max_consecutive_errors = 3;
    // F4/F6: Per-slab 256-bit salt (generated/loaded in cache dir at mode 0600)
    Sha256Digest salt{};
    CacheSignature sig{};
    // Injectable clock for deterministic TTL / write-budget unit tests (defaults to system wall clock)
    std::function<int64_t()> now_unix_s;
};

struct PrefixMatch {
    PrefixKey prefix_key{};
    size_t matched_tokens = 0;
    size_t payload_bytes = 0;
};

struct WriteBudgetState {
    int64_t hour_window_start_s = 0;
    uint64_t hour_bytes_written = 0;
    int64_t day_window_start_s = 0;
    uint64_t day_bytes_written = 0;
};

struct CheckpointStats {
    uint64_t saves_ok = 0;
    uint64_t saves_deduped = 0;
    uint64_t saves_budget_skipped = 0;
    uint64_t bytes_written_total = 0;
    uint64_t restores_ok = 0;
    uint64_t sig_mismatches = 0;
    uint64_t corrupt_or_evicted = 0;
    uint64_t expired_evicted = 0;
    uint64_t erased_no_persist = 0;
    uint64_t active_checkpoints = 0;
    uint32_t consecutive_errors = 0;
    bool circuit_open = false;
    WriteBudgetState budget{};
};

// Load or generate a 256-bit random salt in <dir>/mflashkv.salt (mode 0600, O_NOFOLLOW).
bool load_or_create_salt(const std::string & dir_path, Sha256Digest & out_salt);
// LOW-1: Rotate <dir>/mflashkv.salt atomically (0600, O_NOFOLLOW) when migrating/wiping an old catalog version.
bool rotate_salt(const std::string & dir_path, Sha256Digest & out_salt);

// HIGH 2: Sweep expired entries in an unloaded/dormant model subdir on disk (non-blocking flock).
// Reclaims/punches expired chunks and rewrites catalog, or wipes slab+catalog if all expired.
// Returns number of expired manifests reclaimed (or 1 if an expired/corrupt slab was wiped).
size_t sweep_dormant_subdir_on_disk(
    const std::string & sub_dir, int64_t ttl_sec, int64_t now_s, const std::string & budget_path = "");

class MFlashKvCheckpointBridge {
public:
    explicit MFlashKvCheckpointBridge(KvPrefixStore & store, const CheckpointBridgeConfig & cfg);

    IoCode save_checkpoint(
        const int32_t * tokens,
        size_t n_tokens,
        const uint8_t * state_data,
        size_t state_bytes,
        PrefixKey * out_key = nullptr);

    std::optional<PrefixMatch> find_longest_prefix(
        const int32_t * tokens,
        size_t n_tokens,
        const CacheSignature & expected_sig);

    IoCode restore_checkpoint(
        const PrefixKey & prefix_key,
        const CacheSignature & expected_sig,
        std::vector<uint8_t> & out_state);

    // Charges catalog rewrite bytes to the global crash-safe budget as well (MED 1).
    bool save_catalog(const std::string & path);
    bool load_catalog(const std::string & path, const CacheSignature & expected_sig);

    // HIGH 3 (F4): actively sweep expired manifests and punch/zero their unreferenced slab chunks.
    size_t sweep_expired();

    // HIGH 3 (F4): erase any saved checkpoints whose prefix matches a prefix of tokens[0..n_tokens)
    // and punch/zero their unreferenced slab chunks.
    size_t erase_matching_prefixes(
        const int32_t * tokens,
        size_t n_tokens,
        const CacheSignature & expected_sig);

    // F4: purge all checkpoints + delete catalog (caller may also call slab.purge_and_retruncate()).
    void purge_all(const std::string & catalog_path);

    bool contains_live(const PrefixKey & prefix_key) const;
    CheckpointStats stats() const;
    const Sha256Digest & salt() const noexcept { return cfg_.salt; }

private:
    struct CheckpointManifest {
        PrefixKey prefix_key{};
        CacheSignature sig{};
        size_t n_tokens = 0;
        size_t payload_bytes = 0;
        uint32_t payload_crc32c = 0;
        int64_t created_unix_s = 0;
        uint64_t generation = 0;
        std::vector<ChunkKey> chunk_keys;
        // MED-1 (catalog v6): Coarse block-aligned salted prefix keys (1 per block_tokens=256) persisted on disk.
        // Used for fail-safe over-erase of reloaded entries after process restart (never per-token!).
        std::vector<PrefixKey> block_keys;
        // MED-1: Per-token SipHash-2-4 rolling chain keyed with an ephemeral per-process random 128-bit key.
        // Kept IN MEMORY ONLY (never written to disk); empty for manifests reloaded from catalog v6.
        std::vector<uint64_t> tok_chain;
        std::list<PrefixKey>::iterator lru_it;
    };

    struct InProgressSave {
        PrefixKey prefix_key{};
        size_t n_tokens = 0;
        std::vector<uint64_t> tok_chain;
        std::vector<ChunkKey> chunk_keys; // LOW-A: protected from concurrent orphan reclaim before reuse check
        uint64_t start_gen = 0;
        bool cancelled = false;
    };

    void init_chain_key();
    std::vector<uint64_t> compute_ephemeral_tok_chain(const int32_t * tokens, size_t n_tokens) const;
    uint64_t compute_ephemeral_tok_chain_final(const int32_t * tokens, size_t n_tokens) const noexcept;
    std::vector<PrefixKey> compute_block_aligned_keys(const int32_t * tokens, size_t n_tokens) const;

    int64_t current_time_s() const noexcept;
    bool is_expired_locked(const CheckpointManifest & m, int64_t now_s) const noexcept;
    static void roll_budget_windows(WriteBudgetState & st, int64_t now_s) noexcept;
    void roll_budget_windows_locked(int64_t now_s) noexcept;
    bool budget_allows_locked(uint64_t bytes, int64_t now_s) noexcept;
    // LOW 2: atomic flock-protected check-and-charge + fsync on cfg_.budget_path (global across models)
    bool try_reserve_global_budget(
        uint64_t bytes, int64_t now_s, int64_t * out_hour_start = nullptr, int64_t * out_day_start = nullptr);
    void refund_global_budget(
        uint64_t bytes, int64_t now_s, int64_t charged_hour_start = 0, int64_t charged_day_start = 0);
    void charge_budget(uint64_t written_bytes, int64_t now_s);

    void touch_lru_locked(CheckpointManifest & m);
    void register_length_locked(size_t n_tokens);
    void unregister_length_locked(size_t n_tokens);
    void erase_manifest_locked(std::unordered_map<PrefixKey, CheckpointManifest, Sha256DigestHash>::iterator it);
    void reclaim_orphan_chunks(const std::vector<ChunkKey> & candidate_chunks);
    bool all_chunks_live(const std::vector<ChunkKey> & chunk_keys) const;

    KvPrefixStore & store_;
    CheckpointBridgeConfig cfg_;

    uint64_t chain_k0_ = 0;
    uint64_t chain_k1_ = 0;

    mutable std::mutex mtx_;
    uint64_t bridge_gen_ = 1;
    uint64_t next_manifest_gen_ = 1;
    std::list<PrefixKey> lru_;
    std::unordered_map<PrefixKey, CheckpointManifest, Sha256DigestHash> manifests_;
    // HIGH 1: tracks all live checkpoint token lengths (including unaligned partial tails)
    std::map<size_t, uint32_t> stored_lengths_;
    // MED 1: in-flight saves tracked so concurrent erase/purge cancels commit before manifest insertion
    std::list<InProgressSave> in_progress_saves_;
    CheckpointStats stats_{};
};

} // namespace ggml_ssd::kv
