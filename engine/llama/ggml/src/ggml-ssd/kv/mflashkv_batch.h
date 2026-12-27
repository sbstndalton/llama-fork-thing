// SPDX-License-Identifier: MIT
#pragma once
#include "sha256_util.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ggml_ssd::kv {

inline constexpr uint32_t kBlockBytes = 4096;
inline constexpr uint32_t kMaxWaveDepth = 256;
inline constexpr uint32_t kMaxCoalesceBlocks = 64; // 256 KiB extents
inline constexpr uint32_t kStateFormatVersion = 2; // bumped for v2 cold-spill bundle + full signature

enum class IoOp : uint32_t {
    Read = 0,
    Write = 1,
};

enum class IoPriority : uint32_t {
    HighRead = 1,
    LowWrite = 3,
};

enum class IoCode : uint32_t {
    Pending = 0,
    Success = 1,
    IoError = 2,
    AlignError = 3,
    SigMismatch = 4,
    CorruptData = 5,
    NotCompleted = 6,
    BudgetExceeded = 7,
    Expired = 8,
    CircuitOpen = 9,
    Busy = 10,
};

struct alignas(64) IoStatus {
    IoCode code = IoCode::NotCompleted;
    int32_t sys_errno = 0;
    uint32_t reserved[14]{};
};

struct IoRequest {
    uint64_t block_id = 0;
    uint8_t * address = nullptr;
    uint32_t flags = 0;
    uint32_t reserved = 0;
};

struct IoBatch {
    const IoRequest * items = nullptr;
    uint32_t count = 0;
    IoOp op = IoOp::Read;
    IoPriority priority = IoPriority::HighRead;
    IoStatus * results = nullptr;
};

// Full model + context + state-format identity (T2-S23 F1 & F13).
// Every parameter that affects serialized llama_state_seq layout or KV semantics is bound here.
struct CacheSignature {
    Sha256Digest model_sha256{}; // SHA-256 of target GGUF weight file(s)
    Sha256Digest draft_sha256{}; // SHA-256 of draft GGUF (zero if none / embedded MTP uses model_sha256)
    uint32_t kv_type_k = 0;
    uint32_t kv_type_v = 0;
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t n_ctx = 0;
    uint32_t n_seq_max = 1;
    uint32_t n_swa = 0;
    uint32_t rope_scaling_type = 0;
    uint32_t rope_freq_base_bits = 0;    // bit-cast float for exact equality
    uint32_t rope_freq_scale_bits = 0;
    uint32_t yarn_ext_factor_bits = 0;
    uint32_t yarn_attn_factor_bits = 0;
    uint32_t yarn_beta_fast_bits = 0;
    uint32_t yarn_beta_slow_bits = 0;
    uint32_t flags = 0;                  // bit 0: kv_unified, bit 1: swa_full, bit 2: flash_attn, bit 3: has_draft
    uint32_t state_format_version = kStateFormatVersion;

    static uint32_t float_bits(float v) noexcept {
        uint32_t u = 0;
        std::memcpy(&u, &v, sizeof(u));
        return u;
    }

    static uint32_t pack_flags(bool kv_unified, bool swa_full, bool flash_attn, bool has_draft) noexcept {
        return (kv_unified ? 1u : 0u) |
               (swa_full   ? 2u : 0u) |
               (flash_attn ? 4u : 0u) |
               (has_draft  ? 8u : 0u);
    }

    bool operator==(const CacheSignature & o) const noexcept {
        return model_sha256 == o.model_sha256 &&
               draft_sha256 == o.draft_sha256 &&
               kv_type_k == o.kv_type_k &&
               kv_type_v == o.kv_type_v &&
               n_layer == o.n_layer &&
               n_embd == o.n_embd &&
               n_head == o.n_head &&
               n_head_kv == o.n_head_kv &&
               n_ctx == o.n_ctx &&
               n_seq_max == o.n_seq_max &&
               n_swa == o.n_swa &&
               rope_scaling_type == o.rope_scaling_type &&
               rope_freq_base_bits == o.rope_freq_base_bits &&
               rope_freq_scale_bits == o.rope_freq_scale_bits &&
               yarn_ext_factor_bits == o.yarn_ext_factor_bits &&
               yarn_attn_factor_bits == o.yarn_attn_factor_bits &&
               yarn_beta_fast_bits == o.yarn_beta_fast_bits &&
               yarn_beta_slow_bits == o.yarn_beta_slow_bits &&
               flags == o.flags &&
               state_format_version == o.state_format_version;
    }

    bool operator!=(const CacheSignature & o) const noexcept {
        return !(*this == o);
    }
};

struct SlabStats {
    uint64_t reads_blocks = 0;
    uint64_t writes_blocks = 0;
    uint64_t coalesced_ops = 0;
    uint64_t raw_ops = 0;
    uint64_t high_prio_dispatched = 0;
    uint64_t low_prio_dispatched = 0;
    uint64_t direct_io_fallbacks = 0;
    uint64_t uring_fallbacks = 0;
    bool using_io_uring = false;
    bool using_direct_io = false;
};

static_assert(sizeof(IoRequest) == 24);
static_assert(sizeof(IoStatus) == 64 && alignof(IoStatus) == 64);
static_assert(std::is_trivially_copyable_v<IoBatch>);

} // namespace ggml_ssd::kv
