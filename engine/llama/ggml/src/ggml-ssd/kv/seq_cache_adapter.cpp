// SPDX-License-Identifier: MIT
#include "seq_cache_adapter.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace ggml_ssd::kv {

namespace {

bool checked_add(size_t a, size_t b, size_t & out) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}

} // namespace

bool pack_state_bundle(
    const uint8_t * main_data, size_t main_bytes,
    const uint8_t * drft_data, size_t drft_bytes,
    std::vector<uint8_t> & out_bundle,
    const std::vector<SerializedCheckpointView> * checkpoints) {
    out_bundle.clear();
    if (main_bytes == 0 || !main_data) return false;
    if (drft_bytes > 0 && !drft_data) return false;

    const size_t n_ckpts = checkpoints ? checkpoints->size() : 0;
    if (n_ckpts > kMaxBundleCheckpoints) return false;

    size_t total = 24; // magic(4) + n_ckpts(4) + mlen(8) + dlen(8)
    if (!checked_add(total, main_bytes, total)) return false;
    if (!checked_add(total, drft_bytes, total)) return false;

    if (checkpoints) {
        for (const auto & ck : *checkpoints) {
            if (ck.data_tgt_bytes == 0 || !ck.data_tgt) return false;
            if (ck.data_dft_bytes > 0 && !ck.data_dft) return false;
            if (ck.data_spec_bytes > 0 && !ck.data_spec) return false;
            if (!checked_add(total, 40, total)) return false; // n_tokens(8)+pos_min(4)+pos_max(4)+3*len(8)
            if (!checked_add(total, ck.data_tgt_bytes, total)) return false;
            if (!checked_add(total, ck.data_dft_bytes, total)) return false;
            if (!checked_add(total, ck.data_spec_bytes, total)) return false;
        }
    }

    try {
        out_bundle.resize(total);
    } catch (const std::bad_alloc &) {
        out_bundle.clear();
        return false;
    }

    size_t off = 0;
    auto put = [&](const void * src, size_t n) {
        if (n > 0) {
            std::memcpy(out_bundle.data() + off, src, n);
            off += n;
        }
    };

    const uint32_t magic = kBundleMagicV2;
    const uint32_t nck = static_cast<uint32_t>(n_ckpts);
    const uint64_t mlen = static_cast<uint64_t>(main_bytes);
    const uint64_t dlen = static_cast<uint64_t>(drft_bytes);
    put(&magic, 4);
    put(&nck,   4);
    put(&mlen,  8);
    put(&dlen,  8);
    put(main_data, main_bytes);
    put(drft_data, drft_bytes);

    if (checkpoints) {
        for (const auto & ck : *checkpoints) {
            const int64_t nt = ck.n_tokens;
            const int32_t pmin = ck.pos_min;
            const int32_t pmax = ck.pos_max;
            const uint64_t tlen = static_cast<uint64_t>(ck.data_tgt_bytes);
            const uint64_t flen = static_cast<uint64_t>(ck.data_dft_bytes);
            const uint64_t slen = static_cast<uint64_t>(ck.data_spec_bytes);
            put(&nt,   8);
            put(&pmin, 4);
            put(&pmax, 4);
            put(&tlen, 8);
            put(&flen, 8);
            put(&slen, 8);
            put(ck.data_tgt,  ck.data_tgt_bytes);
            put(ck.data_dft,  ck.data_dft_bytes);
            put(ck.data_spec, ck.data_spec_bytes);
        }
    }
    return off == total;
}

bool unpack_state_bundle(
    const uint8_t * bundle, size_t bundle_bytes,
    const uint8_t *& out_main, size_t & out_main_bytes,
    const uint8_t *& out_drft, size_t & out_drft_bytes,
    std::vector<SerializedCheckpointView> * out_checkpoints) {
    out_main = nullptr;
    out_main_bytes = 0;
    out_drft = nullptr;
    out_drft_bytes = 0;
    if (out_checkpoints) out_checkpoints->clear();
    if (!bundle || bundle_bytes < 20) return false;

    uint32_t magic = 0;
    std::memcpy(&magic, bundle, 4);

    if (magic == kBundleMagic) {
        uint64_t mlen = 0;
        uint64_t dlen = 0;
        std::memcpy(&mlen, bundle + 4, 8);
        std::memcpy(&dlen, bundle + 12, 8);
        if (mlen == 0 || mlen > bundle_bytes - 20 || dlen > bundle_bytes - 20 - mlen) return false;
        if (20 + mlen + dlen != bundle_bytes) return false;
        out_main = bundle + 20;
        out_main_bytes = static_cast<size_t>(mlen);
        out_drft = (dlen > 0) ? (bundle + 20 + mlen) : nullptr;
        out_drft_bytes = static_cast<size_t>(dlen);
        return true;
    }

    if (magic != kBundleMagicV2 || bundle_bytes < 24) return false;
    uint32_t nck = 0;
    uint64_t mlen = 0;
    uint64_t dlen = 0;
    std::memcpy(&nck,  bundle + 4,  4);
    std::memcpy(&mlen, bundle + 8,  8);
    std::memcpy(&dlen, bundle + 16, 8);
    if (nck > kMaxBundleCheckpoints || mlen == 0) return false;
    if (mlen > bundle_bytes - 24 || dlen > bundle_bytes - 24 - mlen) return false;

    size_t off = 24;
    const uint8_t * main_ptr = bundle + off;
    off += static_cast<size_t>(mlen);
    const uint8_t * drft_ptr = (dlen > 0) ? (bundle + off) : nullptr;
    off += static_cast<size_t>(dlen);

    std::vector<SerializedCheckpointView> parsed_ckpts;
    parsed_ckpts.reserve(nck);
    for (uint32_t i = 0; i < nck; ++i) {
        if (bundle_bytes - off < 40) return false;
        SerializedCheckpointView ck{};
        uint64_t tlen = 0, flen = 0, slen = 0;
        std::memcpy(&ck.n_tokens, bundle + off + 0,  8);
        std::memcpy(&ck.pos_min,  bundle + off + 8,  4);
        std::memcpy(&ck.pos_max,  bundle + off + 12, 4);
        std::memcpy(&tlen,        bundle + off + 16, 8);
        std::memcpy(&flen,        bundle + off + 24, 8);
        std::memcpy(&slen,        bundle + off + 32, 8);
        off += 40;

        if (tlen == 0 || tlen > bundle_bytes - off) return false;
        ck.data_tgt = bundle + off;
        ck.data_tgt_bytes = static_cast<size_t>(tlen);
        off += static_cast<size_t>(tlen);

        if (flen > bundle_bytes - off) return false;
        ck.data_dft = (flen > 0) ? (bundle + off) : nullptr;
        ck.data_dft_bytes = static_cast<size_t>(flen);
        off += static_cast<size_t>(flen);

        if (slen > bundle_bytes - off) return false;
        ck.data_spec = (slen > 0) ? (bundle + off) : nullptr;
        ck.data_spec_bytes = static_cast<size_t>(slen);
        off += static_cast<size_t>(slen);

        parsed_ckpts.push_back(ck);
    }

    if (off != bundle_bytes) return false;

    out_main = main_ptr;
    out_main_bytes = static_cast<size_t>(mlen);
    out_drft = drft_ptr;
    out_drft_bytes = static_cast<size_t>(dlen);
    if (out_checkpoints) {
        *out_checkpoints = std::move(parsed_ckpts);
    }
    return true;
}

MFlashKvSeqCache::MFlashKvSeqCache(MFlashKvCheckpointBridge & bridge, const SeqCacheConfig & cfg)
    : bridge_(bridge), cfg_(cfg) {}

IoCode MFlashKvSeqCache::save_preserialized(
    const int32_t * tokens,
    size_t n_tokens,
    const uint8_t * state_data,
    size_t state_bytes,
    PrefixKey * out_key) {
    if (out_key) *out_key = {};
    if (n_tokens < cfg_.min_checkpoint_tokens) {
        return IoCode::Success;
    }
    if (!tokens || !state_data || state_bytes == 0 || state_bytes > cfg_.max_state_bytes) {
        return IoCode::AlignError;
    }
    return bridge_.save_checkpoint(tokens, n_tokens, state_data, state_bytes, out_key);
}

IoCode MFlashKvSeqCache::save_slot_prefix(
    int32_t id_slot,
    const int32_t * tokens,
    size_t n_tokens,
    const SeqStateCallbacks & cbs,
    PrefixKey * out_key) {
    if (out_key) *out_key = {};
    if (n_tokens < cfg_.min_checkpoint_tokens) {
        return IoCode::Success;
    }
    if (!tokens || !cbs.get_state_size || !cbs.get_state_data) {
        return IoCode::AlignError;
    }

    const size_t sz = cbs.get_state_size(id_slot);
    if (sz == 0 || sz > cfg_.max_state_bytes) {
        return IoCode::AlignError;
    }

    std::vector<uint8_t> buf;
    try {
        buf.resize(sz);
    } catch (const std::bad_alloc &) {
        return IoCode::IoError;
    }
    const size_t got = cbs.get_state_data(id_slot, buf.data(), sz);
    if (got != sz) {
        return IoCode::IoError;
    }
    return bridge_.save_checkpoint(tokens, n_tokens, buf.data(), sz, out_key);
}

SeqRestoreResult MFlashKvSeqCache::try_restore_raw(
    const int32_t * tokens,
    size_t n_tokens,
    size_t min_reused_tokens,
    std::vector<uint8_t> & out_state) {
    out_state.clear();
    const size_t min_toks = std::max(cfg_.min_checkpoint_tokens, min_reused_tokens);
    if (!tokens || n_tokens < min_toks) {
        return {false, 0, 0, IoCode::NotCompleted};
    }

    const auto match = bridge_.find_longest_prefix(tokens, n_tokens, cfg_.sig);
    if (!match.has_value() || match->matched_tokens < min_toks ||
        match->payload_bytes == 0 || match->payload_bytes > cfg_.max_state_bytes) {
        return {false, 0, 0, IoCode::NotCompleted};
    }

    const IoCode rc = bridge_.restore_checkpoint(match->prefix_key, cfg_.sig, out_state);
    if (rc != IoCode::Success || out_state.empty()) {
        out_state.clear();
        return {false, 0, 0, rc};
    }
    return {true, match->matched_tokens, out_state.size(), IoCode::Success};
}

SeqRestoreResult MFlashKvSeqCache::try_restore_slot_prefix(
    int32_t id_slot,
    const int32_t * tokens,
    size_t n_tokens,
    const SeqStateCallbacks & cbs) {
    if (!tokens || n_tokens < cfg_.min_checkpoint_tokens || !cbs.set_state_data) {
        return {false, 0, 0, IoCode::NotCompleted};
    }

    std::vector<uint8_t> state_buf;
    const auto raw = try_restore_raw(tokens, n_tokens, cfg_.min_checkpoint_tokens, state_buf);
    if (!raw.hit) {
        return raw;
    }

    const size_t applied = cbs.set_state_data(id_slot, state_buf.data(), state_buf.size());
    if (applied != state_buf.size()) {
        // F7: roll back slot memory so a partial/failed restore never leaves stale prompt.tokens
        if (cbs.rollback_slot) {
            cbs.rollback_slot(id_slot);
        }
        return {false, 0, 0, IoCode::IoError};
    }
    return {true, raw.reused_tokens, state_buf.size(), IoCode::Success};
}

} // namespace ggml_ssd::kv
