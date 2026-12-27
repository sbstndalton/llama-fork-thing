// SPDX-License-Identifier: MIT
#pragma once
#include "kv_checkpoint_bridge.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace ggml_ssd::kv {

struct SeqStateCallbacks {
    std::function<size_t(int32_t id_slot)> get_state_size;
    std::function<size_t(int32_t id_slot, uint8_t * dst, size_t max_bytes)> get_state_data;
    std::function<size_t(int32_t id_slot, const uint8_t * src, size_t n_bytes)> set_state_data;
    // F7: rollback hook invoked when set_state_data fails so slot KV/recurrent state is cleared cleanly
    std::function<void(int32_t id_slot)> rollback_slot;
};

struct SeqCacheConfig {
    size_t min_checkpoint_tokens = 256;
    size_t max_state_bytes = 2048ULL * 1024ULL * 1024ULL; // 2 GiB default (F10)
    CacheSignature sig{};
};

struct SeqRestoreResult {
    bool hit = false;
    size_t reused_tokens = 0;
    size_t restored_bytes = 0;
    IoCode code = IoCode::NotCompleted;
};

// Serialized context checkpoint view (for hybrid recurrent / SWA models whose recurrent state
// cannot be rewound from the final KV state alone).
struct SerializedCheckpointView {
    int64_t n_tokens = 0;
    int32_t pos_min = 0;
    int32_t pos_max = 0;
    const uint8_t * data_tgt = nullptr;
    size_t data_tgt_bytes = 0;
    const uint8_t * data_dft = nullptr;
    size_t data_dft_bytes = 0;
    const uint8_t * data_spec = nullptr;
    size_t data_spec_bytes = 0;
};

inline constexpr uint32_t kBundleMagic = 0x42564B4Du; // "MKVB" (v1: main + drft)
inline constexpr uint32_t kBundleMagicV2 = 0x32564B4Du; // "MKV2" (v2: main + drft + optional checkpoints)
inline constexpr uint32_t kMaxBundleCheckpoints = 64u;

// Cold-spill bundle framing for target + optional draft state + optional recurrent/SWA checkpoints (F10):
//   v2 header: [magic(4)="MKV2", n_ckpts(4), main_bytes(8), drft_bytes(8), main..., drft..., ckpt[0..n_ckpts-1]...]
//   each ckpt: [n_tokens(8), pos_min(4), pos_max(4), tgt_len(8), dft_len(8), spec_len(8), tgt..., dft..., spec...]
bool pack_state_bundle(
    const uint8_t * main_data, size_t main_bytes,
    const uint8_t * drft_data, size_t drft_bytes,
    std::vector<uint8_t> & out_bundle,
    const std::vector<SerializedCheckpointView> * checkpoints = nullptr);

bool unpack_state_bundle(
    const uint8_t * bundle, size_t bundle_bytes,
    const uint8_t *& out_main, size_t & out_main_bytes,
    const uint8_t *& out_drft, size_t & out_drft_bytes,
    std::vector<SerializedCheckpointView> * out_checkpoints = nullptr);

class MFlashKvSeqCache {
public:
    explicit MFlashKvSeqCache(MFlashKvCheckpointBridge & bridge, const SeqCacheConfig & cfg);

    IoCode save_slot_prefix(
        int32_t id_slot,
        const int32_t * tokens,
        size_t n_tokens,
        const SeqStateCallbacks & cbs,
        PrefixKey * out_key = nullptr);

    // Cold-spill direct save from already-serialized bytes (used by prompt_cache eviction off main loop)
    IoCode save_preserialized(
        const int32_t * tokens,
        size_t n_tokens,
        const uint8_t * state_data,
        size_t state_bytes,
        PrefixKey * out_key = nullptr);

    SeqRestoreResult try_restore_slot_prefix(
        int32_t id_slot,
        const int32_t * tokens,
        size_t n_tokens,
        const SeqStateCallbacks & cbs);

    SeqRestoreResult try_restore_raw(
        const int32_t * tokens,
        size_t n_tokens,
        size_t min_reused_tokens,
        std::vector<uint8_t> & out_state);

private:
    MFlashKvCheckpointBridge & bridge_;
    SeqCacheConfig cfg_;
};

} // namespace ggml_ssd::kv
