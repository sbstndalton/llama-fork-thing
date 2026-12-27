// SPDX-License-Identifier: MIT
#include "kv_checkpoint_bridge.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <random>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace ggml_ssd::kv {

namespace {

inline constexpr size_t kWaveChunks = 32;
inline constexpr uint32_t kCatalogMagic = 0x564B464Du; // "MFKV"
inline constexpr uint32_t kCatalogVersion = 6u;        // v6: chunk_blocks + coarse block-aligned prefix keys only (zero per-token tags on disk)
inline constexpr uint32_t kBudgetMagic = 0x4744424Du;  // "MBDG"
inline constexpr uint32_t kBudgetVersion = 1u;
inline constexpr size_t kBudgetFileBytes = 44;         // magic(4)+ver(4)+4*8+crc32c(4)
inline constexpr size_t kMaxCatalogBytes = 256ULL * 1024ULL * 1024ULL;
inline constexpr int64_t kHourSec = 3600;
inline constexpr int64_t kDaySec  = 86400;

struct AlignedChunkBuf {
    uint8_t * ptr = nullptr;

    explicit AlignedChunkBuf(size_t bytes) {
        void * raw = nullptr;
        if (bytes > 0 && ::posix_memalign(&raw, kBlockBytes, bytes) == 0) {
            ptr = static_cast<uint8_t *>(raw);
        }
    }

    ~AlignedChunkBuf() {
        if (ptr) ::free(ptr);
    }

    AlignedChunkBuf(const AlignedChunkBuf &) = delete;
    AlignedChunkBuf & operator=(const AlignedChunkBuf &) = delete;
};

template <typename T>
void append_le(std::vector<uint8_t> & buf, const T & val) {
    const uint8_t * p = reinterpret_cast<const uint8_t *>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

void append_bytes(std::vector<uint8_t> & buf, const uint8_t * data, size_t n) {
    buf.insert(buf.end(), data, data + n);
}

template <typename T>
bool read_le(const std::vector<uint8_t> & buf, size_t & offset, size_t limit, T & out) {
    if (offset > limit || limit - offset < sizeof(T)) {
        return false;
    }
    std::memcpy(&out, buf.data() + offset, sizeof(T));
    offset += sizeof(T);
    return true;
}

bool read_bytes(const std::vector<uint8_t> & buf, size_t & offset, size_t limit, uint8_t * out, size_t n) {
    if (offset > limit || limit - offset < n) {
        return false;
    }
    std::memcpy(out, buf.data() + offset, n);
    offset += n;
    return true;
}

void append_signature(std::vector<uint8_t> & buf, const CacheSignature & s) {
    append_bytes(buf, s.model_sha256.data(), s.model_sha256.size());
    append_bytes(buf, s.draft_sha256.data(), s.draft_sha256.size());
    append_le<uint32_t>(buf, s.kv_type_k);
    append_le<uint32_t>(buf, s.kv_type_v);
    append_le<uint32_t>(buf, s.n_layer);
    append_le<uint32_t>(buf, s.n_embd);
    append_le<uint32_t>(buf, s.n_head);
    append_le<uint32_t>(buf, s.n_head_kv);
    append_le<uint32_t>(buf, s.n_ctx);
    append_le<uint32_t>(buf, s.n_seq_max);
    append_le<uint32_t>(buf, s.n_swa);
    append_le<uint32_t>(buf, s.rope_scaling_type);
    append_le<uint32_t>(buf, s.rope_freq_base_bits);
    append_le<uint32_t>(buf, s.rope_freq_scale_bits);
    append_le<uint32_t>(buf, s.yarn_ext_factor_bits);
    append_le<uint32_t>(buf, s.yarn_attn_factor_bits);
    append_le<uint32_t>(buf, s.yarn_beta_fast_bits);
    append_le<uint32_t>(buf, s.yarn_beta_slow_bits);
    append_le<uint32_t>(buf, s.flags);
    append_le<uint32_t>(buf, s.state_format_version);
}

bool read_signature(const std::vector<uint8_t> & buf, size_t & offset, size_t limit, CacheSignature & s) {
    return read_bytes(buf, offset, limit, s.model_sha256.data(), s.model_sha256.size()) &&
           read_bytes(buf, offset, limit, s.draft_sha256.data(), s.draft_sha256.size()) &&
           read_le<uint32_t>(buf, offset, limit, s.kv_type_k) &&
           read_le<uint32_t>(buf, offset, limit, s.kv_type_v) &&
           read_le<uint32_t>(buf, offset, limit, s.n_layer) &&
           read_le<uint32_t>(buf, offset, limit, s.n_embd) &&
           read_le<uint32_t>(buf, offset, limit, s.n_head) &&
           read_le<uint32_t>(buf, offset, limit, s.n_head_kv) &&
           read_le<uint32_t>(buf, offset, limit, s.n_ctx) &&
           read_le<uint32_t>(buf, offset, limit, s.n_seq_max) &&
           read_le<uint32_t>(buf, offset, limit, s.n_swa) &&
           read_le<uint32_t>(buf, offset, limit, s.rope_scaling_type) &&
           read_le<uint32_t>(buf, offset, limit, s.rope_freq_base_bits) &&
           read_le<uint32_t>(buf, offset, limit, s.rope_freq_scale_bits) &&
           read_le<uint32_t>(buf, offset, limit, s.yarn_ext_factor_bits) &&
           read_le<uint32_t>(buf, offset, limit, s.yarn_attn_factor_bits) &&
           read_le<uint32_t>(buf, offset, limit, s.yarn_beta_fast_bits) &&
           read_le<uint32_t>(buf, offset, limit, s.yarn_beta_slow_bits) &&
           read_le<uint32_t>(buf, offset, limit, s.flags) &&
           read_le<uint32_t>(buf, offset, limit, s.state_format_version);
}

bool write_all_fd(int fd, const uint8_t * data, size_t n) {
    size_t done = 0;
    while (done < n) {
        ssize_t w = ::write(fd, data + done, n - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    return true;
}

bool read_all_fd(int fd, uint8_t * data, size_t n) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::read(fd, data + done, n - done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

void fill_random_bytes(uint8_t * dst, size_t n) {
    int fd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        const bool ok = read_all_fd(fd, dst, n);
        ::close(fd);
        if (ok) return;
    }
    std::random_device rd;
    for (size_t i = 0; i < n; ++i) {
        dst[i] = static_cast<uint8_t>(rd() & 0xffu);
    }
}

} // namespace

bool load_or_create_salt(const std::string & dir_path, Sha256Digest & out_salt) {
    int dfd = -1;
    if (open_dir_secure(dir_path, /*create_if_missing=*/true, dfd) != 0) {
        return false;
    }
    // Try existing salt (O_NOFOLLOW + S_ISREG)
    int fd = ::openat(dfd, "mflashkv.salt", O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd >= 0) {
        struct stat st{};
        bool ok = (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == 32 &&
                   read_all_fd(fd, out_salt.data(), out_salt.size()));
        if ((st.st_mode & 0777) != 0600) {
            (void) ::fchmod(fd, 0600);
        }
        ::close(fd);
        ::close(dfd);
        if (ok) return true;
        // Recreate if corrupted
        if (open_dir_secure(dir_path, false, dfd) != 0) return false;
        (void) ::unlinkat(dfd, "mflashkv.salt", 0);
    }

    fill_random_bytes(out_salt.data(), out_salt.size());
    (void) ::unlinkat(dfd, "mflashkv.salt.tmp", 0);
    int tfd = ::openat(dfd, "mflashkv.salt.tmp", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (tfd < 0) {
        ::close(dfd);
        return false;
    }
    bool ok = write_all_fd(tfd, out_salt.data(), out_salt.size()) && (::fsync(tfd) == 0);
    if (::close(tfd) != 0) ok = false;
    if (ok) {
        ok = (::renameat(dfd, "mflashkv.salt.tmp", dfd, "mflashkv.salt") == 0);
        if (ok) (void) ::fsync(dfd);
    }
    if (!ok) {
        (void) ::unlinkat(dfd, "mflashkv.salt.tmp", 0);
    }
    ::close(dfd);
    return ok;
}

bool rotate_salt(const std::string & dir_path, Sha256Digest & out_salt) {
    int dfd = -1;
    if (open_dir_secure(dir_path, /*create_if_missing=*/false, dfd) != 0) {
        return false;
    }
    fill_random_bytes(out_salt.data(), out_salt.size());
    (void) ::unlinkat(dfd, "mflashkv.salt.tmp", 0);
    int tfd = ::openat(dfd, "mflashkv.salt.tmp", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (tfd < 0) {
        ::close(dfd);
        return false;
    }
    bool ok = write_all_fd(tfd, out_salt.data(), out_salt.size()) && (::fsync(tfd) == 0);
    if (::close(tfd) != 0) ok = false;
    if (ok) {
        ok = (::renameat(dfd, "mflashkv.salt.tmp", dfd, "mflashkv.salt") == 0);
        if (ok) (void) ::fsync(dfd);
    }
    if (!ok) {
        (void) ::unlinkat(dfd, "mflashkv.salt.tmp", 0);
    }
    ::close(dfd);
    return ok;
}

MFlashKvCheckpointBridge::MFlashKvCheckpointBridge(
    KvPrefixStore & store, const CheckpointBridgeConfig & cfg)
    : store_(store), cfg_(cfg) {
    if (cfg_.block_tokens == 0) cfg_.block_tokens = 256;
    if (cfg_.max_checkpoints == 0) cfg_.max_checkpoints = 1;
    if (cfg_.max_payload_bytes == 0) cfg_.max_payload_bytes = 2048ULL * 1024ULL * 1024ULL;
    // Ensure a non-zero default salt even when caller didn't load from disk (e.g. unit tests)
    bool all_zero = true;
    for (uint8_t b : cfg_.salt) {
        if (b != 0) { all_zero = false; break; }
    }
    if (all_zero) {
        static constexpr char kFallbackTag[] = "mflashkv-default-test-salt-v2";
        cfg_.salt = Sha256::hash(kFallbackTag, sizeof(kFallbackTag) - 1);
    }
    init_chain_key();
    if (!cfg_.budget_path.empty()) {
        (void) try_reserve_global_budget(0, current_time_s());
    }
}

int64_t MFlashKvCheckpointBridge::current_time_s() const noexcept {
    if (cfg_.now_unix_s) return cfg_.now_unix_s();
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

bool MFlashKvCheckpointBridge::is_expired_locked(const CheckpointManifest & m, int64_t now_s) const noexcept {
    if (cfg_.ttl_sec <= 0) return false;
    return (now_s - m.created_unix_s) > cfg_.ttl_sec;
}

void MFlashKvCheckpointBridge::roll_budget_windows(WriteBudgetState & b, int64_t now_s) noexcept {
    if (b.hour_window_start_s == 0 || (now_s - b.hour_window_start_s) >= kHourSec || now_s < b.hour_window_start_s) {
        b.hour_window_start_s = now_s;
        b.hour_bytes_written = 0;
    }
    if (b.day_window_start_s == 0 || (now_s - b.day_window_start_s) >= kDaySec || now_s < b.day_window_start_s) {
        b.day_window_start_s = now_s;
        b.day_bytes_written = 0;
    }
}

void MFlashKvCheckpointBridge::roll_budget_windows_locked(int64_t now_s) noexcept {
    roll_budget_windows(stats_.budget, now_s);
}

bool MFlashKvCheckpointBridge::budget_allows_locked(uint64_t bytes, int64_t now_s) noexcept {
    roll_budget_windows_locked(now_s);
    const auto & b = stats_.budget;
    if (cfg_.max_write_bytes_per_hour > 0 && b.hour_bytes_written + bytes > cfg_.max_write_bytes_per_hour) {
        return false;
    }
    if (cfg_.max_write_bytes_per_day > 0 && b.day_bytes_written + bytes > cfg_.max_write_bytes_per_day) {
        return false;
    }
    return true;
}

namespace {

bool read_budget_fd(int fd, WriteBudgetState & out) {
    uint8_t raw[kBudgetFileBytes];
    ssize_t r = ::pread(fd, raw, sizeof(raw), 0);
    if (r != static_cast<ssize_t>(sizeof(raw))) return false;
    uint32_t magic = 0, ver = 0, crc = 0;
    std::memcpy(&magic, raw + 0, 4);
    std::memcpy(&ver,   raw + 4, 4);
    std::memcpy(&crc,   raw + 40, 4);
    if (magic != kBudgetMagic || ver != kBudgetVersion) return false;
    if (compute_crc32c(raw, 40) != crc) return false;
    std::memcpy(&out.hour_window_start_s, raw + 8,  8);
    std::memcpy(&out.hour_bytes_written,  raw + 16, 8);
    std::memcpy(&out.day_window_start_s,  raw + 24, 8);
    std::memcpy(&out.day_bytes_written,   raw + 32, 8);
    return true;
}

bool write_budget_fd(int fd, const WriteBudgetState & st) {
    uint8_t raw[kBudgetFileBytes];
    const uint32_t magic = kBudgetMagic;
    const uint32_t ver   = kBudgetVersion;
    std::memcpy(raw + 0,  &magic, 4);
    std::memcpy(raw + 4,  &ver,   4);
    std::memcpy(raw + 8,  &st.hour_window_start_s, 8);
    std::memcpy(raw + 16, &st.hour_bytes_written,  8);
    std::memcpy(raw + 24, &st.day_window_start_s,  8);
    std::memcpy(raw + 32, &st.day_bytes_written,   8);
    const uint32_t crc = compute_crc32c(raw, 40);
    std::memcpy(raw + 40, &crc, 4);
    if (::pwrite(fd, raw, sizeof(raw), 0) != static_cast<ssize_t>(sizeof(raw))) return false;
    return ::fsync(fd) == 0;
}

int open_global_budget_locked_fd(const std::string & budget_path) {
    if (budget_path.empty()) return -1;
    std::string dir_path, base_name;
    if (!split_parent_basename(budget_path, dir_path, base_name)) return -1;
    int dfd = -1;
    if (open_dir_secure(dir_path, /*create_if_missing=*/true, dfd) != 0) return -1;
    int fd = ::openat(dfd, base_name.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    ::close(dfd);
    if (fd < 0) return -1;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        ::close(fd);
        return -1;
    }
    if (::flock(fd, LOCK_EX) != 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

} // namespace

namespace {

inline uint64_t rotl64(uint64_t x, int b) noexcept {
    return (x << b) | (x >> (64 - b));
}

inline void sipround(uint64_t & v0, uint64_t & v1, uint64_t & v2, uint64_t & v3) noexcept {
    v0 += v1; v1 = rotl64(v1, 13); v1 ^= v0; v0 = rotl64(v0, 32);
    v2 += v3; v3 = rotl64(v3, 16); v3 ^= v2;
    v0 += v3; v3 = rotl64(v3, 21); v3 ^= v0;
    v2 += v1; v1 = rotl64(v1, 17); v1 ^= v2; v2 = rotl64(v2, 32);
}

// Standard keyed SipHash-2-4 step over one 64-bit word (prev_state, pos<<32 | tok_u32)
inline uint64_t siphash24_step(uint64_t k0, uint64_t k1, uint64_t prev, int32_t tok, uint64_t pos) noexcept {
    uint64_t v0 = 0x736f6d6570736575ULL ^ k0;
    uint64_t v1 = 0x646f72616e646f6dULL ^ k1;
    uint64_t v2 = 0x6c7967656e657261ULL ^ k0;
    uint64_t v3 = 0x7465646279746573ULL ^ k1;

    const uint64_t m0 = prev;
    v3 ^= m0;
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    v0 ^= m0;

    const uint64_t m1 = (pos << 32) | static_cast<uint32_t>(tok);
    v3 ^= m1;
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    v0 ^= m1;

    const uint64_t b = 16ULL << 56;
    v3 ^= b;
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    v0 ^= b;

    v2 ^= 0xffULL;
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    sipround(v0, v1, v2, v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

void record_global_budget_bytes_standalone(const std::string & budget_path, uint64_t bytes, int64_t now_s) {
    if (budget_path.empty() || bytes == 0) return;
    int fd = open_global_budget_locked_fd(budget_path);
    if (fd < 0) return;
    WriteBudgetState disk{};
    if (!read_budget_fd(fd, disk)) {
        disk = WriteBudgetState{};
    }
    if (disk.hour_window_start_s == 0 || (now_s - disk.hour_window_start_s) >= kHourSec || now_s < disk.hour_window_start_s) {
        disk.hour_window_start_s = now_s;
        disk.hour_bytes_written = 0;
    }
    if (disk.day_window_start_s == 0 || (now_s - disk.day_window_start_s) >= kDaySec || now_s < disk.day_window_start_s) {
        disk.day_window_start_s = now_s;
        disk.day_bytes_written = 0;
    }
    disk.hour_bytes_written += bytes;
    disk.day_bytes_written  += bytes;
    (void) write_budget_fd(fd, disk);
    ::flock(fd, LOCK_UN);
    ::close(fd);
}

// LOW-B + LOW-3: Apply budget refund using the clock at refund time without EVER moving windows backwards,
// and skip subtracting from a window whose start timestamp has already rolled past the charge-time window!
void apply_budget_refund_no_backtrack(
    WriteBudgetState & st, uint64_t bytes, int64_t now_s, int64_t charged_hour_start, int64_t charged_day_start) noexcept {
    if (st.hour_window_start_s > 0) {
        if (now_s >= st.hour_window_start_s + kHourSec) {
            st.hour_window_start_s = now_s;
            st.hour_bytes_written = 0;
        } else if (now_s >= st.hour_window_start_s &&
                   (charged_hour_start == 0 || st.hour_window_start_s == charged_hour_start)) {
            st.hour_bytes_written = (st.hour_bytes_written >= bytes) ? (st.hour_bytes_written - bytes) : 0;
        }
    }
    if (st.day_window_start_s > 0) {
        if (now_s >= st.day_window_start_s + kDaySec) {
            st.day_window_start_s = now_s;
            st.day_bytes_written = 0;
        } else if (now_s >= st.day_window_start_s &&
                   (charged_day_start == 0 || st.day_window_start_s == charged_day_start)) {
            st.day_bytes_written = (st.day_bytes_written >= bytes) ? (st.day_bytes_written - bytes) : 0;
        }
    }
}

} // namespace

void MFlashKvCheckpointBridge::init_chain_key() {
    // MED-1: Ephemeral per-process random 128-bit key kept strictly in memory (never derived from salt, never persisted).
    uint8_t raw[16]{};
    fill_random_bytes(raw, sizeof(raw));
    std::memcpy(&chain_k0_, raw, 8);
    std::memcpy(&chain_k1_, raw + 8, 8);
}

std::vector<uint64_t> MFlashKvCheckpointBridge::compute_ephemeral_tok_chain(
    const int32_t * tokens, size_t n_tokens) const {
    std::vector<uint64_t> out;
    if (!tokens || n_tokens == 0) return out;
    out.resize(n_tokens);
    uint64_t st = chain_k0_ ^ chain_k1_;
    for (size_t i = 0; i < n_tokens; ++i) {
        st = siphash24_step(chain_k0_, chain_k1_, st, tokens[i], static_cast<uint64_t>(i));
        out[i] = st;
    }
    return out;
}

uint64_t MFlashKvCheckpointBridge::compute_ephemeral_tok_chain_final(
    const int32_t * tokens, size_t n_tokens) const noexcept {
    if (!tokens || n_tokens == 0) return 0;
    uint64_t st = chain_k0_ ^ chain_k1_;
    for (size_t i = 0; i < n_tokens; ++i) {
        st = siphash24_step(chain_k0_, chain_k1_, st, tokens[i], static_cast<uint64_t>(i));
    }
    return st;
}

std::vector<PrefixKey> MFlashKvCheckpointBridge::compute_block_aligned_keys(
    const int32_t * tokens, size_t n_tokens) const {
    std::vector<PrefixKey> out;
    const size_t step = static_cast<size_t>(cfg_.block_tokens);
    if (!tokens || n_tokens < step || step == 0) return out;
    const size_t n_blocks = n_tokens / step;
    out.reserve(n_blocks);
    PrefixKey chain{};
    for (size_t b = 0; b < n_blocks; ++b) {
        chain = advance_salted_prefix_key(chain, cfg_.salt, tokens + b * step, step, b * step);
        out.push_back(chain);
    }
    return out;
}

// LOW 2: Atomic check-and-charge under one flock(LOCK_EX) + fsync so concurrent processes cannot bypass limits.
bool MFlashKvCheckpointBridge::try_reserve_global_budget(uint64_t bytes, int64_t now_s, int64_t * out_hour_start, int64_t * out_day_start) {
    if (bytes == 0) {
        if (!cfg_.budget_path.empty()) {
            int fd = open_global_budget_locked_fd(cfg_.budget_path);
            if (fd >= 0) {
                WriteBudgetState disk{};
                if (read_budget_fd(fd, disk)) {
                    roll_budget_windows(disk, now_s);
                    std::lock_guard<std::mutex> lk(mtx_);
                    stats_.budget = disk;
                }
                ::flock(fd, LOCK_UN);
                ::close(fd);
            }
        }
        return true;
    }
    const bool limited = (cfg_.max_write_bytes_per_hour > 0 || cfg_.max_write_bytes_per_day > 0);
    if (!cfg_.budget_path.empty()) {
        int fd = open_global_budget_locked_fd(cfg_.budget_path);
        if (fd >= 0) {
            WriteBudgetState disk{};
            bool have_disk = read_budget_fd(fd, disk);
            if (!have_disk) {
                std::lock_guard<std::mutex> lk(mtx_);
                roll_budget_windows_locked(now_s);
                disk = stats_.budget;
            } else {
                roll_budget_windows(disk, now_s);
            }
            if (limited) {
                if (cfg_.max_write_bytes_per_hour > 0 && disk.hour_bytes_written + bytes > cfg_.max_write_bytes_per_hour) {
                    ::flock(fd, LOCK_UN);
                    ::close(fd);
                    std::lock_guard<std::mutex> lk(mtx_);
                    stats_.budget = disk;
                    return false;
                }
                if (cfg_.max_write_bytes_per_day > 0 && disk.day_bytes_written + bytes > cfg_.max_write_bytes_per_day) {
                    ::flock(fd, LOCK_UN);
                    ::close(fd);
                    std::lock_guard<std::mutex> lk(mtx_);
                    stats_.budget = disk;
                    return false;
                }
            }
            disk.hour_bytes_written += bytes;
            disk.day_bytes_written  += bytes;
            (void) write_budget_fd(fd, disk);
            ::flock(fd, LOCK_UN);
            ::close(fd);
            if (out_hour_start) *out_hour_start = disk.hour_window_start_s;
            if (out_day_start)  *out_day_start  = disk.day_window_start_s;
            std::lock_guard<std::mutex> lk(mtx_);
            stats_.budget = disk;
            stats_.bytes_written_total += bytes;
            return true;
        }
    }
    std::lock_guard<std::mutex> lk(mtx_);
    if (limited && !budget_allows_locked(bytes, now_s)) {
        return false;
    }
    roll_budget_windows_locked(now_s);
    stats_.budget.hour_bytes_written += bytes;
    stats_.budget.day_bytes_written  += bytes;
    stats_.bytes_written_total       += bytes;
    if (out_hour_start) *out_hour_start = stats_.budget.hour_window_start_s;
    if (out_day_start)  *out_day_start  = stats_.budget.day_window_start_s;
    return true;
}

void MFlashKvCheckpointBridge::refund_global_budget(
    uint64_t bytes, int64_t now_s, int64_t charged_hour_start, int64_t charged_day_start) {
    if (bytes == 0) return;
    if (!cfg_.budget_path.empty()) {
        int fd = open_global_budget_locked_fd(cfg_.budget_path);
        if (fd >= 0) {
            WriteBudgetState disk{};
            if (read_budget_fd(fd, disk)) {
                apply_budget_refund_no_backtrack(disk, bytes, now_s, charged_hour_start, charged_day_start);
                (void) write_budget_fd(fd, disk);
                std::lock_guard<std::mutex> lk(mtx_);
                stats_.budget = disk;
                stats_.bytes_written_total = (stats_.bytes_written_total >= bytes) ? (stats_.bytes_written_total - bytes) : 0;
            }
            ::flock(fd, LOCK_UN);
            ::close(fd);
            return;
        }
    }
    std::lock_guard<std::mutex> lk(mtx_);
    apply_budget_refund_no_backtrack(stats_.budget, bytes, now_s, charged_hour_start, charged_day_start);
    stats_.bytes_written_total = (stats_.bytes_written_total >= bytes) ? (stats_.bytes_written_total - bytes) : 0;
}

void MFlashKvCheckpointBridge::charge_budget(uint64_t written_bytes, int64_t now_s) {
    if (written_bytes == 0) return;
    WriteBudgetState updated{};
    {
        std::lock_guard<std::mutex> lk(mtx_);
        roll_budget_windows_locked(now_s);
        stats_.budget.hour_bytes_written += written_bytes;
        stats_.budget.day_bytes_written  += written_bytes;
        stats_.bytes_written_total       += written_bytes;
        updated = stats_.budget;
    }
    // MED 1: persist + fsync to global budget file across models so crashes never lose accounting
    if (!cfg_.budget_path.empty()) {
        int fd = open_global_budget_locked_fd(cfg_.budget_path);
        if (fd >= 0) {
            WriteBudgetState disk{};
            if (read_budget_fd(fd, disk)) {
                roll_budget_windows(disk, now_s);
                disk.hour_bytes_written += written_bytes;
                disk.day_bytes_written  += written_bytes;
                updated = disk;
            } else {
                roll_budget_windows(updated, now_s);
            }
            (void) write_budget_fd(fd, updated);
            ::flock(fd, LOCK_UN);
            ::close(fd);

            std::lock_guard<std::mutex> lk(mtx_);
            stats_.budget = updated;
        }
    }
}

void MFlashKvCheckpointBridge::register_length_locked(size_t n_tokens) {
    if (n_tokens > 0) {
        ++stored_lengths_[n_tokens];
    }
}

void MFlashKvCheckpointBridge::unregister_length_locked(size_t n_tokens) {
    auto it = stored_lengths_.find(n_tokens);
    if (it != stored_lengths_.end()) {
        if (it->second <= 1) {
            stored_lengths_.erase(it);
        } else {
            --it->second;
        }
    }
}

void MFlashKvCheckpointBridge::erase_manifest_locked(
    std::unordered_map<PrefixKey, CheckpointManifest, Sha256DigestHash>::iterator it) {
    unregister_length_locked(it->second.n_tokens);
    lru_.erase(it->second.lru_it);
    manifests_.erase(it);
}

void MFlashKvCheckpointBridge::reclaim_orphan_chunks(const std::vector<ChunkKey> & candidate_chunks) {
    if (candidate_chunks.empty()) return;
    std::vector<ChunkKey> to_remove;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        std::unordered_set<ChunkKey, Sha256DigestHash> live_refs;
        for (const auto & kv : manifests_) {
            for (const auto & ck : kv.second.chunk_keys) {
                live_refs.insert(ck);
            }
        }
        // LOW-A: count chunks referenced by active in-flight saves as live so concurrent sweeps/evictions cannot reclaim them!
        for (const auto & s : in_progress_saves_) {
            if (!s.cancelled) {
                for (const auto & ck : s.chunk_keys) {
                    live_refs.insert(ck);
                }
            }
        }
        std::unordered_set<ChunkKey, Sha256DigestHash> seen;
        for (const auto & ck : candidate_chunks) {
            if (live_refs.find(ck) == live_refs.end() && seen.insert(ck).second) {
                to_remove.push_back(ck);
            }
        }
    }
    if (!to_remove.empty()) {
        // Calls slab_.punch_hole() outside mtx_ so freed/expired bytes are wiped/reclaimed on disk (HIGH 3)
        store_.remove_chunks(to_remove);
    }
}

void MFlashKvCheckpointBridge::touch_lru_locked(CheckpointManifest & m) {
    lru_.splice(lru_.begin(), lru_, m.lru_it);
    m.lru_it = lru_.begin();
}

bool MFlashKvCheckpointBridge::all_chunks_live(const std::vector<ChunkKey> & chunk_keys) const {
    for (const auto & ck : chunk_keys) {
        if (!store_.contains(ck)) return false;
    }
    return true;
}

IoCode MFlashKvCheckpointBridge::save_checkpoint(
    const int32_t * tokens,
    size_t n_tokens,
    const uint8_t * state_data,
    size_t state_bytes,
    PrefixKey * out_key) {
    if ((n_tokens > 0 && !tokens) || (state_bytes > 0 && !state_data) || state_bytes == 0) {
        return IoCode::AlignError;
    }
    // F2: enforce max_payload_bytes inside the bridge itself
    if (state_bytes > cfg_.max_payload_bytes) {
        return IoCode::AlignError;
    }

    const size_t cbytes = store_.chunk_bytes();
    if (cbytes == 0 || store_.capacity_chunks() == 0) {
        return IoCode::IoError;
    }
    const size_t num_chunks = (state_bytes + cbytes - 1) / cbytes;
    if (num_chunks > store_.capacity_chunks()) {
        return IoCode::AlignError;
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (stats_.circuit_open) {
            return IoCode::CircuitOpen;
        }
    }

    const int64_t now_s = current_time_s();
    const PrefixKey prefix_key = compute_salted_prefix_key(cfg_.salt, tokens, n_tokens, cfg_.block_tokens);
    const uint32_t payload_crc = compute_crc32c(state_data, state_bytes);

    // F5 dedupe: if an identical live manifest already exists, refresh LRU & timestamp with 0 disk writes
    {
        std::vector<ChunkKey> existing_chunks;
        bool match_meta = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = manifests_.find(prefix_key);
            if (it != manifests_.end() &&
                it->second.sig == cfg_.sig &&
                it->second.n_tokens == n_tokens &&
                it->second.payload_bytes == state_bytes &&
                it->second.payload_crc32c == payload_crc &&
                it->second.chunk_keys.size() == num_chunks) {
                match_meta = true;
                existing_chunks = it->second.chunk_keys;
            }
        }
        if (match_meta && all_chunks_live(existing_chunks)) {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = manifests_.find(prefix_key);
            if (it != manifests_.end()) {
                it->second.created_unix_s = now_s;
                touch_lru_locked(it->second);
            }
            ++stats_.saves_deduped;
            if (out_key) *out_key = prefix_key;
            return IoCode::Success;
        }
    }

    // MED 1 + LOW 1 (copy-on-write + SHA-256 content-addressed dedupe): derive chunk keys using full 256-bit
    // SHA-256 of the padded chunk contents (not 32-bit CRC32C).
    std::vector<ChunkKey> chunk_keys;
    chunk_keys.reserve(num_chunks);
    std::vector<uint32_t> chunk_crcs;
    chunk_crcs.reserve(num_chunks);
    for (size_t i = 0; i < num_chunks; ++i) {
        const size_t offset = i * cbytes;
        const size_t copy_bytes = std::min(cbytes, state_bytes - offset);
        uint32_t ck_crc = 0;
        Sha256Digest ck_sha{};
        if (copy_bytes == cbytes) {
            ck_crc = compute_crc32c(state_data + offset, cbytes);
            ck_sha = Sha256::hash(state_data + offset, cbytes);
        } else {
            std::vector<uint8_t> tmp(cbytes, 0);
            std::memcpy(tmp.data(), state_data + offset, copy_bytes);
            ck_crc = compute_crc32c(tmp.data(), cbytes);
            ck_sha = Sha256::hash(tmp.data(), cbytes);
        }
        chunk_keys.push_back(derive_chunk_key_content(prefix_key, i, ck_sha));
        chunk_crcs.push_back(ck_crc);
    }

    auto tok_chain = compute_ephemeral_tok_chain(tokens, n_tokens);
    auto block_keys = compute_block_aligned_keys(tokens, n_tokens);

    // LOW-A: Register in-flight save AND its chunk_keys BEFORE checking store_.contains_with_crc()
    // so concurrent orphan sweeps cannot reclaim chunks we decide to reuse!
    std::list<InProgressSave>::iterator save_reg_it;
    uint64_t start_gen = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        start_gen = bridge_gen_;
        in_progress_saves_.push_back(InProgressSave{prefix_key, n_tokens, tok_chain, chunk_keys, start_gen, false});
        save_reg_it = std::prev(in_progress_saves_.end());
    }
    struct SaveRegGuard {
        std::mutex & m;
        std::list<InProgressSave> & list;
        std::list<InProgressSave>::iterator it;
        bool active = true;
        void release() {
            if (active) {
                std::lock_guard<std::mutex> lk(m);
                list.erase(it);
                active = false;
            }
        }
        ~SaveRegGuard() { release(); }
    } save_guard{mtx_, in_progress_saves_, save_reg_it, true};

    std::vector<bool> need_write(num_chunks, true);
    uint64_t planned_write_bytes = 0;
    for (size_t i = 0; i < num_chunks; ++i) {
        if (store_.contains_with_crc(chunk_keys[i], cfg_.sig, chunk_crcs[i])) {
            need_write[i] = false;
        } else {
            planned_write_bytes += cbytes;
        }
    }

    // MED 1: Reserve the WHOLE planned write size atomically up front under flock!
    // If it does not fit, skip the spill completely with 0 disk writes and 0 rollback waste.
    int64_t charged_hour_start = 0;
    int64_t charged_day_start  = 0;
    if (planned_write_bytes > 0) {
        if (!try_reserve_global_budget(planned_write_bytes, now_s, &charged_hour_start, &charged_day_start)) {
            save_guard.release();
            std::lock_guard<std::mutex> lk(mtx_);
            ++stats_.saves_budget_skipped;
            return IoCode::BudgetExceeded;
        }
    }

    const size_t max_wave = std::min(kWaveChunks, num_chunks);
    AlignedChunkBuf wave_buf(max_wave * cbytes);
    if (!wave_buf.ptr) {
        save_guard.release();
        // LOW 2 + LOW-B: refund reserved budget with current clock at refund time
        refund_global_budget(planned_write_bytes, current_time_s(), charged_hour_start, charged_day_start);
        return IoCode::IoError;
    }

    std::vector<PrefixIoOp> ops;
    ops.reserve(max_wave);
    std::vector<ChunkKey> newly_written;
    newly_written.reserve(num_chunks);
    uint64_t bytes_written_now = 0;

    for (size_t base = 0; base < num_chunks; base += kWaveChunks) {
        // LOW 2: abort immediately if opted-out/purged mid-save and refund unwritten reserved budget
        bool aborted_early = false;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            aborted_early = (save_reg_it->cancelled || bridge_gen_ != start_gen);
        }
        if (aborted_early) {
            save_guard.release();
            if (!newly_written.empty()) {
                reclaim_orphan_chunks(newly_written);
            }
            if (planned_write_bytes > bytes_written_now) {
                refund_global_budget(planned_write_bytes - bytes_written_now, current_time_s(), charged_hour_start, charged_day_start);
            }
            return IoCode::NotCompleted;
        }
        const size_t wave_len = std::min(kWaveChunks, num_chunks - base);

        ops.clear();
        size_t buf_slot = 0;
        for (size_t j = 0; j < wave_len; ++j) {
            const size_t idx = base + j;
            if (!need_write[idx]) continue;
            const size_t offset = idx * cbytes;
            const size_t copy_bytes = std::min(cbytes, state_bytes - offset);
            uint8_t * slot_buf = wave_buf.ptr + buf_slot * cbytes;
            ++buf_slot;
            std::memcpy(slot_buf, state_data + offset, copy_bytes);
            if (copy_bytes < cbytes) {
                std::memset(slot_buf + copy_bytes, 0, cbytes - copy_bytes);
            }
            ops.push_back(store_.save_chunk_async(chunk_keys[idx], slot_buf, cbytes));
        }

        IoCode first_err = IoCode::Success;
        for (auto & op : ops) {
            const IoCode rc = store_.finish_save(op);
            if (rc == IoCode::Success) {
                newly_written.push_back(op.chunk_key);
                bytes_written_now += cbytes;
            } else if (first_err == IoCode::Success) {
                first_err = rc;
            }
        }
        if (first_err != IoCode::Success) {
            // Unregister in-flight save BEFORE reclaiming newly written orphan chunks!
            save_guard.release();
            if (!newly_written.empty()) {
                reclaim_orphan_chunks(newly_written);
            }
            if (planned_write_bytes > bytes_written_now) {
                refund_global_budget(planned_write_bytes - bytes_written_now, current_time_s(), charged_hour_start, charged_day_start);
            }
            std::lock_guard<std::mutex> lk(mtx_);
            if (first_err != IoCode::NotCompleted) {
                ++stats_.consecutive_errors;
                if (cfg_.max_consecutive_errors > 0 && stats_.consecutive_errors >= cfg_.max_consecutive_errors) {
                    stats_.circuit_open = true;
                }
            }
            return first_err;
        }
    }

    std::vector<ChunkKey> evicted_chunks;
    bool cancelled_concurrently = false;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        cancelled_concurrently = (save_reg_it->cancelled || bridge_gen_ != start_gen);
        in_progress_saves_.erase(save_reg_it);
        save_guard.active = false;
        if (!cancelled_concurrently) {
            stats_.consecutive_errors = 0;

            auto it = manifests_.find(prefix_key);
            if (it != manifests_.end()) {
                // HIGH 2: re-save with smaller bundle MUST reclaim and zero old tail chunks!
                std::unordered_set<ChunkKey, Sha256DigestHash> new_set(chunk_keys.begin(), chunk_keys.end());
                for (const auto & old_ck : it->second.chunk_keys) {
                    if (new_set.find(old_ck) == new_set.end()) {
                        evicted_chunks.push_back(old_ck);
                    }
                }
                unregister_length_locked(it->second.n_tokens);
                it->second.sig = cfg_.sig;
                it->second.n_tokens = n_tokens;
                it->second.payload_bytes = state_bytes;
                it->second.payload_crc32c = payload_crc;
                it->second.created_unix_s = now_s;
                it->second.generation = next_manifest_gen_++;
                it->second.chunk_keys = std::move(chunk_keys);
                it->second.block_keys = std::move(block_keys);
                it->second.tok_chain = std::move(tok_chain);
                register_length_locked(n_tokens);
                touch_lru_locked(it->second);
            } else {
                while (manifests_.size() >= cfg_.max_checkpoints && !lru_.empty()) {
                    const PrefixKey victim = lru_.back();
                    auto vit = manifests_.find(victim);
                    if (vit != manifests_.end()) {
                        evicted_chunks.insert(evicted_chunks.end(), vit->second.chunk_keys.begin(), vit->second.chunk_keys.end());
                        erase_manifest_locked(vit);
                    } else {
                        lru_.pop_back();
                    }
                }
                lru_.push_front(prefix_key);
                manifests_.emplace(
                    prefix_key,
                    CheckpointManifest{
                        prefix_key,
                        cfg_.sig,
                        n_tokens,
                        state_bytes,
                        payload_crc,
                        now_s,
                        next_manifest_gen_++,
                        std::move(chunk_keys),
                        std::move(block_keys),
                        std::move(tok_chain),
                        lru_.begin(),
                    });
                register_length_locked(n_tokens);
            }
            if (bytes_written_now == 0) {
                ++stats_.saves_deduped;
            } else {
                ++stats_.saves_ok;
            }
        }
    }
    if (cancelled_concurrently) {
        if (!newly_written.empty()) {
            reclaim_orphan_chunks(newly_written);
        }
        if (planned_write_bytes > bytes_written_now) {
            refund_global_budget(planned_write_bytes - bytes_written_now, current_time_s(), charged_hour_start, charged_day_start);
        }
        return IoCode::NotCompleted;
    }
    if (!evicted_chunks.empty()) {
        reclaim_orphan_chunks(evicted_chunks);
    }

    if (out_key) *out_key = prefix_key;
    return IoCode::Success;
}

std::optional<PrefixMatch> MFlashKvCheckpointBridge::find_longest_prefix(
    const int32_t * tokens, size_t n_tokens, const CacheSignature & expected_sig) {
    if (!tokens || n_tokens == 0) return std::nullopt;

    struct Candidate {
        PrefixKey key{};
        size_t tokens = 0;
        size_t payload_bytes = 0;
        uint64_t generation = 0;
        std::vector<ChunkKey> chunk_keys;
    };
    std::vector<Candidate> candidates;
    std::vector<PrefixKey> expired_keys;
    std::vector<ChunkKey> expired_chunks;
    const size_t step = static_cast<size_t>(cfg_.block_tokens);
    const int64_t now_s = current_time_s();

    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (manifests_.empty() || stored_lengths_.empty()) {
            return std::nullopt;
        }

        // HIGH 1: walk full block_tokens chains AND test every stored unaligned partial-tail length L <= n_tokens!
        // Because stored_lengths_ is sorted ascending, a single O(n_tokens/step + |stored_lengths_|) pass finds
        // every matching aligned or unaligned saved prefix (e.g., saved 1000 tokens matched by 1500-token query).
        PrefixKey block_chain{};
        size_t block_start = 0;
        auto len_it = stored_lengths_.begin();

        auto probe_candidate = [&](const PrefixKey & cand_key, size_t cand_len) {
            auto it = manifests_.find(cand_key);
            if (it != manifests_.end() && it->second.sig == expected_sig && it->second.n_tokens == cand_len) {
                if (is_expired_locked(it->second, now_s)) {
                    expired_keys.push_back(cand_key);
                } else {
                    candidates.push_back(Candidate{cand_key, cand_len, it->second.payload_bytes, it->second.generation, it->second.chunk_keys});
                }
            }
        };

        while (len_it != stored_lengths_.end() && len_it->first <= n_tokens) {
            const size_t target_len = len_it->first;
            // Advance full block_tokens steps while target_len >= block_start + step
            while (block_start + step <= target_len) {
                block_chain = advance_salted_prefix_key(block_chain, cfg_.salt, tokens + block_start, step, block_start);
                block_start += step;
            }
            if (target_len == block_start) {
                probe_candidate(block_chain, target_len);
            } else {
                // Partial tail inside [block_start, target_len) — does NOT mutate block_chain for longer lengths!
                const PrefixKey tail_key = advance_salted_prefix_key(
                    block_chain, cfg_.salt, tokens + block_start, target_len - block_start, block_start);
                probe_candidate(tail_key, target_len);
            }
            ++len_it;
        }

        for (const auto & ek : expired_keys) {
            auto it = manifests_.find(ek);
            if (it != manifests_.end()) {
                expired_chunks.insert(expired_chunks.end(), it->second.chunk_keys.begin(), it->second.chunk_keys.end());
                erase_manifest_locked(it);
                ++stats_.expired_evicted;
            }
        }
    }

    if (!expired_chunks.empty()) {
        reclaim_orphan_chunks(expired_chunks);
    }

    std::vector<ChunkKey> missing_chunks;
    for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
        if (all_chunks_live(it->chunk_keys)) {
            if (!missing_chunks.empty()) {
                reclaim_orphan_chunks(missing_chunks);
            }
            return PrefixMatch{it->key, it->tokens, it->payload_bytes};
        }
        // HIGH 2: drop broken manifest with missing chunks and reclaim/zero its remaining chunks
        std::lock_guard<std::mutex> lk(mtx_);
        auto mit = manifests_.find(it->key);
        // MED 1: Only drop if the live manifest is STILL the same generation & chunk set we observed!
        if (mit != manifests_.end() && mit->second.generation == it->generation && mit->second.chunk_keys == it->chunk_keys) {
            missing_chunks.insert(missing_chunks.end(), mit->second.chunk_keys.begin(), mit->second.chunk_keys.end());
            erase_manifest_locked(mit);
            ++stats_.corrupt_or_evicted;
        }
    }
    if (!missing_chunks.empty()) {
        reclaim_orphan_chunks(missing_chunks);
    }
    return std::nullopt;
}

IoCode MFlashKvCheckpointBridge::restore_checkpoint(
    const PrefixKey & prefix_key, const CacheSignature & expected_sig, std::vector<uint8_t> & out_state) {
    out_state.clear();

    const int64_t now_s = current_time_s();
    size_t payload_bytes = 0;
    uint32_t payload_crc = 0;
    uint64_t snap_gen = 0;
    std::vector<ChunkKey> chunk_keys;

    {
        std::unique_lock<std::mutex> lk(mtx_);
        auto it = manifests_.find(prefix_key);
        if (it == manifests_.end()) {
            return IoCode::NotCompleted;
        }
        if (it->second.sig != expected_sig) {
            ++stats_.sig_mismatches;
            return IoCode::SigMismatch;
        }
        if (is_expired_locked(it->second, now_s)) {
            std::vector<ChunkKey> exp_chunks = std::move(it->second.chunk_keys);
            erase_manifest_locked(it);
            ++stats_.expired_evicted;
            lk.unlock();
            reclaim_orphan_chunks(exp_chunks);
            return IoCode::Expired;
        }
        payload_bytes = it->second.payload_bytes;
        payload_crc = it->second.payload_crc32c;
        snap_gen = it->second.generation;
        chunk_keys = it->second.chunk_keys;
    }

    const size_t cbytes = store_.chunk_bytes();
    // F2: strict payload_bytes and chunk-count validation before allocating or copying
    if (cbytes == 0 || payload_bytes == 0 || payload_bytes > cfg_.max_payload_bytes) {
        return IoCode::CorruptData;
    }
    // MED 1: Guard against CoW re-save race! Drop ONLY if the live manifest still matches our snap_gen & chunk_keys;
    // otherwise a newer CoW entry replaced it while we unlocked, so preserve the live entry and return a miss!
    auto drop_and_reclaim_manifest = [&]() -> bool {
        bool dropped_live = false;
        std::vector<ChunkKey> to_reclaim = chunk_keys;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            auto it = manifests_.find(prefix_key);
            if (it != manifests_.end() && it->second.generation == snap_gen && it->second.chunk_keys == chunk_keys) {
                erase_manifest_locked(it);
                ++stats_.corrupt_or_evicted;
                dropped_live = true;
            }
        }
        // Only unreferenced old snapshot chunks are reclaimed (reclaim_orphan_chunks preserves any live chunk)
        reclaim_orphan_chunks(to_reclaim);
        return dropped_live;
    };

    const size_t expected_chunks = (payload_bytes + cbytes - 1) / cbytes;
    if (chunk_keys.size() != expected_chunks) {
        const bool dropped = drop_and_reclaim_manifest();
        return dropped ? IoCode::CorruptData : IoCode::NotCompleted;
    }

    if (!all_chunks_live(chunk_keys)) {
        (void) drop_and_reclaim_manifest();
        return IoCode::NotCompleted;
    }

    // F2: catch bad_alloc cleanly
    try {
        out_state.resize(payload_bytes);
    } catch (const std::bad_alloc &) {
        out_state.clear();
        return IoCode::IoError;
    }

    const size_t num_chunks = chunk_keys.size();
    const size_t max_wave = std::min(kWaveChunks, num_chunks);
    AlignedChunkBuf wave_buf(max_wave * cbytes);
    if (!wave_buf.ptr) {
        out_state.clear();
        return IoCode::IoError;
    }
    std::vector<PrefixIoOp> ops;
    ops.reserve(max_wave);

    for (size_t base = 0; base < num_chunks; base += kWaveChunks) {
        const size_t wave_len = std::min(kWaveChunks, num_chunks - base);
        ops.clear();

        for (size_t j = 0; j < wave_len; ++j) {
            const size_t idx = base + j;
            uint8_t * slot_buf = wave_buf.ptr + j * cbytes;
            PrefixIoOp op = store_.load_chunk_async(chunk_keys[idx], expected_sig, slot_buf, cbytes);
            // LOW 1: brief bounded retry if chunk is transiently Busy
            for (int retry = 0; retry < 4 && op.immediate_err == IoCode::Busy; ++retry) {
                ::usleep(200);
                op = store_.load_chunk_async(chunk_keys[idx], expected_sig, slot_buf, cbytes);
            }
            ops.push_back(std::move(op));
        }

        IoCode first_err = IoCode::Success;
        for (size_t j = 0; j < wave_len; ++j) {
            const IoCode rc = store_.finish_load(ops[j]);
            if (rc != IoCode::Success) {
                if (first_err == IoCode::Success) first_err = rc;
                continue;
            }
            const size_t idx = base + j;
            const size_t offset = idx * cbytes;
            if (offset >= payload_bytes) {
                if (first_err == IoCode::Success) first_err = IoCode::CorruptData;
                continue;
            }
            const size_t copy_bytes = std::min(cbytes, payload_bytes - offset);
            std::memcpy(out_state.data() + offset, wave_buf.ptr + j * cbytes, copy_bytes);
        }
        if (first_err != IoCode::Success) {
            out_state.clear();
            if (first_err == IoCode::SigMismatch) {
                std::lock_guard<std::mutex> lk(mtx_);
                ++stats_.sig_mismatches;
            } else if (first_err == IoCode::Busy) {
                // LOW 1: busy chunk is skipped cleanly — NOT dropped, NOT counted as corrupt or breaker error!
            } else {
                if (!drop_and_reclaim_manifest()) {
                    return IoCode::NotCompleted;
                }
            }
            return first_err;
        }
    }

    if (compute_crc32c(out_state.data(), out_state.size()) != payload_crc) {
        out_state.clear();
        const bool dropped = drop_and_reclaim_manifest();
        return dropped ? IoCode::CorruptData : IoCode::NotCompleted;
    }

    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = manifests_.find(prefix_key);
        if (it != manifests_.end()) {
            touch_lru_locked(it->second);
        }
        ++stats_.restores_ok;
    }
    return IoCode::Success;
}

bool MFlashKvCheckpointBridge::save_catalog(const std::string & path) {
    if (path.empty()) return false;
    std::string dir_path, base_name;
    if (!split_parent_basename(path, dir_path, base_name)) return false;

    int dfd = -1;
    if (open_dir_secure(dir_path, /*create_if_missing=*/true, dfd) != 0) {
        return false;
    }

    CacheSignature sig_copy{};
    WriteBudgetState budget_copy{};
    std::vector<CheckpointManifest> snap;
    const int64_t now_s = current_time_s();
    {
        std::lock_guard<std::mutex> lk(mtx_);
        sig_copy = cfg_.sig;
        budget_copy = stats_.budget;
        snap.reserve(lru_.size());
        for (const auto & key : lru_) {
            auto it = manifests_.find(key);
            if (it != manifests_.end() && !is_expired_locked(it->second, now_s)) {
                snap.push_back(it->second);
            }
        }
    }

    const std::vector<PersistedChunkEntry> chunks = store_.export_chunks_lru_order();
    std::unordered_set<ChunkKey, Sha256DigestHash> live_chunks;
    live_chunks.reserve(chunks.size());
    for (const auto & ch : chunks) {
        live_chunks.insert(ch.chunk_key);
    }

    std::vector<CheckpointManifest> live_manifests;
    live_manifests.reserve(snap.size());
    for (auto & m : snap) {
        if (m.chunk_keys.empty()) continue;
        bool all_ok = true;
        for (const auto & ck : m.chunk_keys) {
            if (live_chunks.find(ck) == live_chunks.end()) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            live_manifests.push_back(std::move(m));
        }
    }

    std::vector<uint8_t> out;
    out.reserve(256 + chunks.size() * 44 + live_manifests.size() * 128);

    const uint32_t chunk_blocks = static_cast<uint32_t>(store_.chunk_bytes() / kBlockBytes);
    append_le<uint32_t>(out, kCatalogMagic);
    append_le<uint32_t>(out, kCatalogVersion);
    append_le<uint32_t>(out, chunk_blocks);
    append_signature(out, sig_copy);
    append_le<int64_t>(out, budget_copy.hour_window_start_s);
    append_le<uint64_t>(out, budget_copy.hour_bytes_written);
    append_le<int64_t>(out, budget_copy.day_window_start_s);
    append_le<uint64_t>(out, budget_copy.day_bytes_written);
    append_le<uint32_t>(out, static_cast<uint32_t>(chunks.size()));
    append_le<uint32_t>(out, static_cast<uint32_t>(live_manifests.size()));

    for (const auto & ch : chunks) {
        append_bytes(out, ch.chunk_key.data(), ch.chunk_key.size());
        append_le<uint64_t>(out, ch.start_block);
        append_le<uint32_t>(out, ch.crc32c);
    }

    for (const auto & m : live_manifests) {
        append_bytes(out, m.prefix_key.data(), m.prefix_key.size());
        append_le<uint64_t>(out, static_cast<uint64_t>(m.n_tokens));
        append_le<uint64_t>(out, static_cast<uint64_t>(m.payload_bytes));
        append_le<uint32_t>(out, m.payload_crc32c);
        append_le<int64_t>(out, m.created_unix_s);
        append_le<uint32_t>(out, static_cast<uint32_t>(m.chunk_keys.size()));
        for (const auto & ck : m.chunk_keys) {
            append_bytes(out, ck.data(), ck.size());
        }
        append_le<uint32_t>(out, static_cast<uint32_t>(m.block_keys.size()));
        for (const auto & bk : m.block_keys) {
            append_bytes(out, bk.data(), bk.size());
        }
    }

    const uint32_t footer_crc = compute_crc32c(out.data(), out.size());
    append_le<uint32_t>(out, footer_crc);

    // F3: never follow symlink at tmp_name (O_CREAT|O_EXCL|O_NOFOLLOW, mode 0600) + dir fsync (F12)
    const std::string tmp_name = base_name + ".tmp";
    // Remove stale .tmp if it is a regular file or symlink in our 0700 dir before O_EXCL create
    (void) ::unlinkat(dfd, tmp_name.c_str(), 0);
    int tfd = ::openat(dfd, tmp_name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (tfd < 0) {
        ::close(dfd);
        return false;
    }

    bool ok = write_all_fd(tfd, out.data(), out.size());
    if (ok && ::fsync(tfd) != 0) ok = false;
    if (::close(tfd) != 0) ok = false;

    // MED 1: charge catalog rewrite bytes to the global crash-safe write budget (even on failure)
    charge_budget(out.size(), now_s);

    if (ok) {
        // Refuse to overwrite a non-regular symlink destination? renameat atomically replaces the dir entry
        // without following the target symlink, so the victim file is never truncated or overwritten!
        ok = (::renameat(dfd, tmp_name.c_str(), dfd, base_name.c_str()) == 0);
        if (ok) (void) ::fsync(dfd);
    }
    if (!ok) {
        (void) ::unlinkat(dfd, tmp_name.c_str(), 0);
    }
    ::close(dfd);
    return ok;
}

bool MFlashKvCheckpointBridge::load_catalog(const std::string & path, const CacheSignature & expected_sig) {
    auto reset_all = [&]() {
        (void) store_.import_chunks({}, expected_sig);
        // HIGH 2: zero/punch entire slab on catalog reset (missing/corrupt/mismatched catalog)
        store_.purge_slab();
        std::lock_guard<std::mutex> lk(mtx_);
        ++bridge_gen_;
        for (auto & s : in_progress_saves_) s.cancelled = true;
        lru_.clear();
        manifests_.clear();
        stored_lengths_.clear();
        cfg_.sig = expected_sig;
    };

    if (path.empty()) {
        reset_all();
        return false;
    }
    std::string dir_path, base_name;
    if (!split_parent_basename(path, dir_path, base_name)) {
        reset_all();
        return false;
    }

    int dfd = -1;
    if (open_dir_secure(dir_path, /*create_if_missing=*/false, dfd) != 0) {
        reset_all();
        return false;
    }
    // F12: clean up any leftover .tmp from a prior crash
    const std::string tmp_name = base_name + ".tmp";
    (void) ::unlinkat(dfd, tmp_name.c_str(), 0);

    // F3: O_NOFOLLOW + S_ISREG check on catalog open
    int fd = ::openat(dfd, base_name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    ::close(dfd);
    if (fd < 0) {
        reset_all();
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        static_cast<size_t>(st.st_size) > kMaxCatalogBytes) {
        ::close(fd);
        reset_all();
        return false;
    }
    if ((st.st_mode & 0777) != 0600) {
        (void) ::fchmod(fd, 0600);
    }

    std::vector<uint8_t> buf;
    try {
        buf.resize(static_cast<size_t>(st.st_size));
    } catch (const std::bad_alloc &) {
        ::close(fd);
        reset_all();
        return false;
    }
    const bool read_ok = read_all_fd(fd, buf.data(), buf.size());
    ::close(fd);
    if (!read_ok) {
        reset_all();
        return false;
    }

    // LOW 6: Validate CRC and read magic + version FIRST (before v4 header length check)
    // so older v2/v3 catalogs cleanly migrate via reset_all() instead of misreading shifted offsets!
    if (buf.size() < 4 + 4 + 4) {
        reset_all();
        return false;
    }
    const size_t payload_end = buf.size() - 4;
    uint32_t expected_crc = 0;
    size_t crc_off = payload_end;
    if (!read_le<uint32_t>(buf, crc_off, buf.size(), expected_crc) ||
        compute_crc32c(buf.data(), payload_end) != expected_crc) {
        reset_all();
        return false;
    }

    size_t off = 0;
    uint32_t magic = 0;
    uint32_t version = 0;
    if (!read_le<uint32_t>(buf, off, payload_end, magic) ||
        !read_le<uint32_t>(buf, off, payload_end, version) ||
        magic != kCatalogMagic || version != kCatalogVersion) {
        reset_all();
        // LOW-1: Immediately unlink stale/older-version catalog (e.g. v5 with tags) & rotate mflashkv.salt!
        int udfd = -1;
        if (open_dir_secure(dir_path, /*create_if_missing=*/false, udfd) == 0) {
            (void) ::unlinkat(udfd, base_name.c_str(), 0);
            (void) ::unlinkat(udfd, (base_name + ".tmp").c_str(), 0);
            (void) ::fsync(udfd);
            ::close(udfd);
        }
        Sha256Digest new_salt{};
        if (rotate_salt(dir_path, new_salt)) {
            std::lock_guard<std::mutex> lk(mtx_);
            cfg_.salt = new_salt;
        }
        return false;
    }

    constexpr size_t kSigBytes = 32 + 32 + 18 * 4; // 136 bytes
    constexpr size_t kHeaderMinBytes = 4 + 4 + 4 + kSigBytes + 32 + 4 + 4;
    if (buf.size() < kHeaderMinBytes + 4) {
        reset_all();
        return false;
    }

    uint32_t file_chunk_blocks = 0;
    CacheSignature file_sig{};
    WriteBudgetState file_budget{};
    uint32_t n_chunks = 0;
    uint32_t n_manifests = 0;

    if (!read_le<uint32_t>(buf, off, payload_end, file_chunk_blocks) ||
        !read_signature(buf, off, payload_end, file_sig) ||
        !read_le<int64_t>(buf, off, payload_end, file_budget.hour_window_start_s) ||
        !read_le<uint64_t>(buf, off, payload_end, file_budget.hour_bytes_written) ||
        !read_le<int64_t>(buf, off, payload_end, file_budget.day_window_start_s) ||
        !read_le<uint64_t>(buf, off, payload_end, file_budget.day_bytes_written) ||
        !read_le<uint32_t>(buf, off, payload_end, n_chunks) ||
        !read_le<uint32_t>(buf, off, payload_end, n_manifests)) {
        reset_all();
        return false;
    }

    // Preserve persistent QLC write budget across model/signature changes (F5)
    {
        std::lock_guard<std::mutex> lk(mtx_);
        stats_.budget = file_budget;
        roll_budget_windows_locked(current_time_s());
    }

    const uint32_t expected_chunk_blocks = static_cast<uint32_t>(store_.chunk_bytes() / kBlockBytes);
    if (file_chunk_blocks != expected_chunk_blocks || file_sig != expected_sig) {
        reset_all();
        return false;
    }

    constexpr size_t kChunkRecordBytes = 32 + sizeof(uint64_t) + sizeof(uint32_t);
    if (static_cast<size_t>(n_chunks) > (payload_end - off) / kChunkRecordBytes) {
        reset_all();
        return false;
    }

    std::vector<PersistedChunkEntry> chunks;
    chunks.reserve(n_chunks);
    for (uint32_t i = 0; i < n_chunks; ++i) {
        PersistedChunkEntry e{};
        if (!read_bytes(buf, off, payload_end, e.chunk_key.data(), e.chunk_key.size()) ||
            !read_le<uint64_t>(buf, off, payload_end, e.start_block) ||
            !read_le<uint32_t>(buf, off, payload_end, e.crc32c)) {
            reset_all();
            return false;
        }
        chunks.push_back(e);
    }

    struct RawManifest {
        PrefixKey prefix_key{};
        uint64_t n_tokens = 0;
        uint64_t payload_bytes = 0;
        uint32_t payload_crc32c = 0;
        int64_t created_unix_s = 0;
        std::vector<ChunkKey> chunk_keys;
        std::vector<PrefixKey> block_keys;
    };

    constexpr size_t kManifestFixedBytes = 32 + 8 + 8 + 4 + 8 + 4 + 4;
    if (static_cast<size_t>(n_manifests) > (payload_end - off) / kManifestFixedBytes) {
        reset_all();
        return false;
    }

    const size_t cbytes = store_.chunk_bytes();
    if (cbytes == 0) {
        reset_all();
        return false;
    }

    std::vector<RawManifest> parsed_manifests;
    parsed_manifests.reserve(n_manifests);
    std::unordered_set<PrefixKey, Sha256DigestHash> seen_keys;
    seen_keys.reserve(n_manifests);

    for (uint32_t i = 0; i < n_manifests; ++i) {
        RawManifest rm{};
        uint32_t n_ck = 0;
        if (!read_bytes(buf, off, payload_end, rm.prefix_key.data(), rm.prefix_key.size()) ||
            !read_le<uint64_t>(buf, off, payload_end, rm.n_tokens) ||
            !read_le<uint64_t>(buf, off, payload_end, rm.payload_bytes) ||
            !read_le<uint32_t>(buf, off, payload_end, rm.payload_crc32c) ||
            !read_le<int64_t>(buf, off, payload_end, rm.created_unix_s) ||
            !read_le<uint32_t>(buf, off, payload_end, n_ck)) {
            reset_all();
            return false;
        }
        // F2: strictly validate payload_bytes and exact n_ck == ceil(payload_bytes / cbytes)
        if (rm.payload_bytes == 0 || rm.payload_bytes > cfg_.max_payload_bytes) {
            reset_all();
            return false;
        }
        const uint64_t expected_ck = (rm.payload_bytes + cbytes - 1) / cbytes;
        if (n_ck == 0 || static_cast<uint64_t>(n_ck) != expected_ck ||
            static_cast<size_t>(n_ck) > (payload_end - off) / 32) {
            reset_all();
            return false;
        }
        if (!seen_keys.insert(rm.prefix_key).second) {
            reset_all();
            return false;
        }
        rm.chunk_keys.reserve(n_ck);
        for (uint32_t j = 0; j < n_ck; ++j) {
            ChunkKey ck{};
            if (!read_bytes(buf, off, payload_end, ck.data(), ck.size())) {
                reset_all();
                return false;
            }
            rm.chunk_keys.push_back(ck);
        }
        uint32_t n_bk = 0;
        const uint64_t expected_bk = rm.n_tokens / cfg_.block_tokens;
        if (!read_le<uint32_t>(buf, off, payload_end, n_bk) ||
            static_cast<uint64_t>(n_bk) != expected_bk ||
            static_cast<size_t>(n_bk) > (payload_end - off) / 32) {
            reset_all();
            return false;
        }
        rm.block_keys.resize(n_bk);
        for (uint32_t j = 0; j < n_bk; ++j) {
            if (!read_bytes(buf, off, payload_end, rm.block_keys[j].data(), rm.block_keys[j].size())) {
                reset_all();
                return false;
            }
        }
        parsed_manifests.push_back(std::move(rm));
    }

    if (off != payload_end) {
        reset_all();
        return false;
    }

    if (!store_.import_chunks(chunks, expected_sig)) {
        reset_all();
        return false;
    }

    for (const auto & rm : parsed_manifests) {
        if (!all_chunks_live(rm.chunk_keys)) {
            reset_all();
            return false;
        }
    }

    const int64_t now_s = current_time_s();
    std::vector<ChunkKey> expired_chunks;
    bool any_expired = false;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        lru_.clear();
        manifests_.clear();
        stored_lengths_.clear();
        cfg_.sig = expected_sig;
        const size_t limit = cfg_.max_checkpoints;
        for (auto & rm : parsed_manifests) {
            if (cfg_.ttl_sec > 0 && (now_s - rm.created_unix_s) > cfg_.ttl_sec) {
                ++stats_.expired_evicted;
                any_expired = true;
                expired_chunks.insert(expired_chunks.end(), rm.chunk_keys.begin(), rm.chunk_keys.end());
                continue;
            }
            if (manifests_.size() >= limit) {
                expired_chunks.insert(expired_chunks.end(), rm.chunk_keys.begin(), rm.chunk_keys.end());
                continue;
            }
            lru_.push_back(rm.prefix_key);
            auto it_lru = std::prev(lru_.end());
            const size_t ntok = static_cast<size_t>(rm.n_tokens);
            manifests_.emplace(
                rm.prefix_key,
                CheckpointManifest{
                    rm.prefix_key,
                    expected_sig,
                    ntok,
                    static_cast<size_t>(rm.payload_bytes),
                    rm.payload_crc32c,
                    rm.created_unix_s,
                    next_manifest_gen_++,
                    std::move(rm.chunk_keys),
                    std::move(rm.block_keys),
                    {}, // tok_chain stays empty for manifests reloaded from disk (MED-1)
                    it_lru,
                });
            register_length_locked(ntok);
        }
    }
    // HIGH 2 + HIGH 3 (F4): Startup orphan scan!
    // 1. Reclaim & punch/zero any cataloged chunks not referenced by any live manifest (including expired entries).
    const std::vector<ChunkKey> all_cat_chunks = store_.all_chunk_keys();
    std::vector<ChunkKey> startup_orphans = expired_chunks;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        std::unordered_set<ChunkKey, Sha256DigestHash> live_refs;
        for (const auto & kv : manifests_) {
            for (const auto & ck : kv.second.chunk_keys) {
                live_refs.insert(ck);
            }
        }
        for (const auto & ck : all_cat_chunks) {
            if (live_refs.find(ck) == live_refs.end()) {
                startup_orphans.push_back(ck);
            }
        }
    }
    bool cleaned_orphans = false;
    if (!startup_orphans.empty()) {
        reclaim_orphan_chunks(startup_orphans);
        cleaned_orphans = true;
    }
    // 2. Punch/zero every uncataloged slab slot (reclaims crash-leftover plaintext outside catalog).
    (void) store_.punch_unreferenced_slots();

    if (any_expired || cleaned_orphans) {
        (void) save_catalog(path);
    }
    return true;
}

size_t MFlashKvCheckpointBridge::sweep_expired() {
    const int64_t now_s = current_time_s();
    if (cfg_.ttl_sec <= 0) return 0;

    std::vector<ChunkKey> expired_chunks;
    size_t n_expired = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        std::vector<PrefixKey> to_erase;
        for (const auto & kv : manifests_) {
            if (is_expired_locked(kv.second, now_s)) {
                to_erase.push_back(kv.first);
            }
        }
        for (const auto & pk : to_erase) {
            auto it = manifests_.find(pk);
            if (it != manifests_.end()) {
                expired_chunks.insert(expired_chunks.end(), it->second.chunk_keys.begin(), it->second.chunk_keys.end());
                erase_manifest_locked(it);
                ++stats_.expired_evicted;
                ++n_expired;
            }
        }
    }
    if (!expired_chunks.empty()) {
        reclaim_orphan_chunks(expired_chunks);
    }
    return n_expired;
}

size_t MFlashKvCheckpointBridge::erase_matching_prefixes(
    const int32_t * tokens, size_t n_tokens, const CacheSignature & expected_sig) {
    if (!tokens || n_tokens == 0) return 0;

    // MED 2-3: Narrow, exact opt-out scope!
    // Covers ONLY saved state that CONTAINS the entire opt-out prompt (m.n_tokens >= n_tokens and starts with tokens[0..n_tokens)).
    // Shorter entries (e.g. a shared system-prompt warmup) do NOT contain the private content and are NEVER erased.
    const PrefixKey exact_key = compute_salted_prefix_key(cfg_.salt, tokens, n_tokens, cfg_.block_tokens);
    const uint64_t optout_chain_final = compute_ephemeral_tok_chain_final(tokens, n_tokens);
    const size_t step = static_cast<size_t>(cfg_.block_tokens);
    const bool has_full_block = (step > 0 && n_tokens >= step);
    const size_t optout_blk_idx = has_full_block ? ((n_tokens / step) - 1) : 0;
    const PrefixKey optout_blk_key = has_full_block
        ? compute_salted_prefix_key(cfg_.salt, tokens, (optout_blk_idx + 1) * step, cfg_.block_tokens)
        : PrefixKey{};

    std::vector<ChunkKey> freed_chunks;
    size_t n_erased = 0;
    {
        std::lock_guard<std::mutex> lk(mtx_);

        std::vector<PrefixKey> to_erase;
        std::unordered_set<PrefixKey, Sha256DigestHash> to_erase_set;

        // 1. Exact full-prompt match (m.n_tokens == n_tokens)
        auto exact_it = manifests_.find(exact_key);
        if (exact_it != manifests_.end() && exact_it->second.sig == expected_sig && exact_it->second.n_tokens == n_tokens) {
            if (to_erase_set.insert(exact_key).second) {
                to_erase.push_back(exact_key);
            }
        }

        // 2. Longer saved entries (m.n_tokens > n_tokens):
        //    - In-memory entries (!m.tok_chain.empty()): exact match via ephemeral per-process chain.
        //    - Reloaded-from-disk entries (m.tok_chain.empty()): fail-safe over-erase of every entry sharing
        //      the opt-out prompt's longest block-aligned prefix (or all longer entries if n_tokens < block_tokens).
        for (const auto & kv : manifests_) {
            const auto & m = kv.second;
            if (m.sig != expected_sig || m.n_tokens <= n_tokens) continue;
            bool match = false;
            if (!m.tok_chain.empty()) {
                match = (m.tok_chain.size() >= n_tokens && m.tok_chain[n_tokens - 1] == optout_chain_final);
            } else if (has_full_block) {
                match = (m.block_keys.size() > optout_blk_idx && m.block_keys[optout_blk_idx] == optout_blk_key);
            } else {
                // Opt-out prompt shorter than one full block on a reloaded manifest: fail safe by erasing
                match = true;
            }
            if (match && to_erase_set.insert(kv.first).second) {
                to_erase.push_back(kv.first);
            }
        }

        // 3. Cancel any matching in-progress save (equal or longer) so it cannot resurrect!
        for (auto & s : in_progress_saves_) {
            if (s.n_tokens == n_tokens && s.prefix_key == exact_key) {
                s.cancelled = true;
            } else if (s.n_tokens > n_tokens && s.tok_chain.size() >= n_tokens &&
                       s.tok_chain[n_tokens - 1] == optout_chain_final) {
                s.cancelled = true;
            }
        }

        for (const auto & pk : to_erase) {
            auto it = manifests_.find(pk);
            if (it != manifests_.end()) {
                freed_chunks.insert(freed_chunks.end(), it->second.chunk_keys.begin(), it->second.chunk_keys.end());
                erase_manifest_locked(it);
                ++stats_.erased_no_persist;
                ++n_erased;
            }
        }
    }
    if (!freed_chunks.empty()) {
        reclaim_orphan_chunks(freed_chunks);
    }
    return n_erased;
}

void MFlashKvCheckpointBridge::purge_all(const std::string & catalog_path) {
    {
        std::lock_guard<std::mutex> lk(mtx_);
        ++bridge_gen_;
        for (auto & s : in_progress_saves_) s.cancelled = true;
        lru_.clear();
        manifests_.clear();
        stored_lengths_.clear();
        store_.clear_all(cfg_.sig);
    }
    if (!catalog_path.empty()) {
        std::string dir_path, base_name;
        if (split_parent_basename(catalog_path, dir_path, base_name)) {
            int dfd = -1;
            if (open_dir_secure(dir_path, false, dfd) == 0) {
                (void) ::unlinkat(dfd, base_name.c_str(), 0);
                (void) ::unlinkat(dfd, (base_name + ".tmp").c_str(), 0);
                (void) ::fsync(dfd);
                ::close(dfd);
            }
        }
    }
}

bool MFlashKvCheckpointBridge::contains_live(const PrefixKey & prefix_key) const {
    std::vector<ChunkKey> chunk_keys;
    {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = manifests_.find(prefix_key);
        if (it == manifests_.end()) return false;
        if (is_expired_locked(it->second, current_time_s())) return false;
        chunk_keys = it->second.chunk_keys;
    }
    return all_chunks_live(chunk_keys);
}

CheckpointStats MFlashKvCheckpointBridge::stats() const {
    std::lock_guard<std::mutex> lk(mtx_);
    CheckpointStats s = stats_;
    s.active_checkpoints = manifests_.size();
    return s;
}

// HIGH 2: Sweep expired manifests in an unloaded/dormant model subdir on disk without needing that model loaded.
size_t sweep_dormant_subdir_on_disk(const std::string & sub_dir, int64_t ttl_sec, int64_t now_s, const std::string & budget_path) {
    if (sub_dir.empty() || ttl_sec < 0) return 0;
    int dfd = -1;
    if (open_dir_secure(sub_dir, /*create_if_missing=*/false, dfd) != 0) {
        return 0;
    }
    struct FdClose {
        int fd = -1;
        ~FdClose() { if (fd >= 0) ::close(fd); }
    };
    FdClose dfd_guard{dfd};

    // Acquire non-blocking exclusive flock on mflashkv.slab.lock so we never touch an active sibling process slab!
    int lfd = ::openat(dfd, "mflashkv.slab.lock", O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (lfd < 0) return 0;
    struct LockGuard {
        int fd = -1;
        ~LockGuard() {
            if (fd >= 0) {
                ::flock(fd, LOCK_UN);
                ::close(fd);
            }
        }
    } lock_guard{lfd};
    if (::flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        return 0; // Another process holds this subdir slab
    }

    auto wipe_slab_and_cat = [&]() -> size_t {
        size_t wiped = 0;
        int sfd = ::openat(dfd, "mflashkv.slab", O_RDWR | O_NOFOLLOW | O_CLOEXEC);
        if (sfd >= 0) {
            if (::ftruncate(sfd, 0) != 0) {}
            (void) ::fdatasync(sfd);
            ::close(sfd);
            if (::unlinkat(dfd, "mflashkv.slab", 0) == 0) wiped = 1;
        }
        if (::unlinkat(dfd, "mflashkv.catalog", 0) == 0) wiped = 1;
        (void) ::unlinkat(dfd, "mflashkv.catalog.tmp", 0);
        Sha256Digest fresh_salt{};
        (void) rotate_salt(sub_dir, fresh_salt);
        (void) ::fsync(dfd);
        return wiped;
    };

    int cfd = ::openat(dfd, "mflashkv.catalog", O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (cfd < 0) {
        // No catalog: if slab exists and is older than ttl_sec, wipe orphaned slab bytes
        struct stat sst{};
        if (ttl_sec > 0 && ::fstatat(dfd, "mflashkv.slab", &sst, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(sst.st_mode)) {
            if (now_s - static_cast<int64_t>(sst.st_mtime) > ttl_sec) {
                return wipe_slab_and_cat();
            }
        }
        return 0;
    }
    FdClose cfd_guard{cfd};

    struct stat cst{};
    if (::fstat(cfd, &cst) != 0 || !S_ISREG(cst.st_mode) || cst.st_size <= 0 ||
        static_cast<size_t>(cst.st_size) > kMaxCatalogBytes) {
        return wipe_slab_and_cat();
    }
    std::vector<uint8_t> buf;
    try {
        buf.resize(static_cast<size_t>(cst.st_size));
    } catch (const std::bad_alloc &) {
        return 0;
    }
    if (!read_all_fd(cfd, buf.data(), buf.size())) return 0;

    try {
        // LOW 6: Validate CRC and read magic + version FIRST before v4 header size check!
        if (buf.size() < 4 + 4 + 4) return wipe_slab_and_cat();
        const size_t payload_end = buf.size() - 4;
        uint32_t exp_crc = 0;
        size_t crc_off = payload_end;
        if (!read_le<uint32_t>(buf, crc_off, buf.size(), exp_crc) ||
            compute_crc32c(buf.data(), payload_end) != exp_crc) {
            return wipe_slab_and_cat();
        }

        size_t off = 0;
        uint32_t magic = 0, version = 0;
        if (!read_le<uint32_t>(buf, off, payload_end, magic) ||
            !read_le<uint32_t>(buf, off, payload_end, version) ||
            magic != kCatalogMagic || version != kCatalogVersion) {
            return wipe_slab_and_cat();
        }

        constexpr size_t kSigBytes = 32 + 32 + 18 * 4;
        constexpr size_t kHeaderMinBytes = 4 + 4 + 4 + kSigBytes + 32 + 4 + 4;
        if (buf.size() < kHeaderMinBytes + 4) return wipe_slab_and_cat();

        uint32_t chunk_blocks = 0, n_chunks = 0, n_manifests = 0;
        CacheSignature file_sig{};
        WriteBudgetState file_budget{};
        if (!read_le<uint32_t>(buf, off, payload_end, chunk_blocks) ||
            !read_signature(buf, off, payload_end, file_sig) ||
            !read_le<int64_t>(buf, off, payload_end, file_budget.hour_window_start_s) ||
            !read_le<uint64_t>(buf, off, payload_end, file_budget.hour_bytes_written) ||
            !read_le<int64_t>(buf, off, payload_end, file_budget.day_window_start_s) ||
            !read_le<uint64_t>(buf, off, payload_end, file_budget.day_bytes_written) ||
            !read_le<uint32_t>(buf, off, payload_end, n_chunks) ||
            !read_le<uint32_t>(buf, off, payload_end, n_manifests) ||
            chunk_blocks == 0) {
            return wipe_slab_and_cat();
        }

        constexpr size_t kChunkRecordBytes = 32 + sizeof(uint64_t) + sizeof(uint32_t);
        if (static_cast<size_t>(n_chunks) > (payload_end - off) / kChunkRecordBytes) return wipe_slab_and_cat();
        std::vector<PersistedChunkEntry> chunks;
        chunks.reserve(n_chunks);
        for (uint32_t i = 0; i < n_chunks; ++i) {
            PersistedChunkEntry e{};
            if (!read_bytes(buf, off, payload_end, e.chunk_key.data(), e.chunk_key.size()) ||
                !read_le<uint64_t>(buf, off, payload_end, e.start_block) ||
                !read_le<uint32_t>(buf, off, payload_end, e.crc32c)) {
                return wipe_slab_and_cat();
            }
            chunks.push_back(e);
        }

        struct DormantManifest {
            PrefixKey prefix_key{};
            uint64_t n_tokens = 0;
            uint64_t payload_bytes = 0;
            uint32_t payload_crc32c = 0;
            int64_t created_unix_s = 0;
            std::vector<ChunkKey> chunk_keys;
            std::vector<PrefixKey> block_keys;
        };
        std::vector<DormantManifest> live_manifests;
        size_t n_expired = 0;
        for (uint32_t i = 0; i < n_manifests; ++i) {
            DormantManifest m{};
            uint32_t n_ck = 0, n_tc = 0;
            if (!read_bytes(buf, off, payload_end, m.prefix_key.data(), m.prefix_key.size()) ||
                !read_le<uint64_t>(buf, off, payload_end, m.n_tokens) ||
                !read_le<uint64_t>(buf, off, payload_end, m.payload_bytes) ||
                !read_le<uint32_t>(buf, off, payload_end, m.payload_crc32c) ||
                !read_le<int64_t>(buf, off, payload_end, m.created_unix_s) ||
                !read_le<uint32_t>(buf, off, payload_end, n_ck) ||
                static_cast<size_t>(n_ck) > (payload_end - off) / 32) {
                return wipe_slab_and_cat();
            }
            m.chunk_keys.resize(n_ck);
            for (uint32_t j = 0; j < n_ck; ++j) {
                if (!read_bytes(buf, off, payload_end, m.chunk_keys[j].data(), m.chunk_keys[j].size())) {
                    return wipe_slab_and_cat();
                }
            }
            if (!read_le<uint32_t>(buf, off, payload_end, n_tc) ||
                static_cast<size_t>(n_tc) > (payload_end - off) / 32) {
                return wipe_slab_and_cat();
            }
            m.block_keys.resize(n_tc);
            for (uint32_t j = 0; j < n_tc; ++j) {
                if (!read_bytes(buf, off, payload_end, m.block_keys[j].data(), m.block_keys[j].size())) {
                    return wipe_slab_and_cat();
                }
            }
            if (ttl_sec > 0 && (now_s - m.created_unix_s) > ttl_sec) {
                ++n_expired;
            } else {
                live_manifests.push_back(std::move(m));
            }
        }

        // LOW 5: validate start_block alignment & scan slab even when 0 manifests and 0 chunks exist!
        if (chunk_blocks == 0) {
            return wipe_slab_and_cat();
        }
        for (const auto & ch : chunks) {
            if ((ch.start_block % chunk_blocks) != 0) {
                return wipe_slab_and_cat();
            }
        }

        if (live_manifests.empty() && (n_expired > 0 || !chunks.empty())) {
            (void) wipe_slab_and_cat();
            return std::max<size_t>(1, n_expired);
        }

        std::unordered_set<ChunkKey, Sha256DigestHash> live_ck;
        for (const auto & m : live_manifests) {
            for (const auto & ck : m.chunk_keys) live_ck.insert(ck);
        }
        std::vector<PersistedChunkEntry> live_chunks;
        std::unordered_set<uint64_t> live_chunk_slots;
        size_t n_cat_orphans = 0;
        for (const auto & ch : chunks) {
            if (live_ck.find(ch.chunk_key) != live_ck.end()) {
                live_chunks.push_back(ch);
                live_chunk_slots.insert(ch.start_block / chunk_blocks);
            } else {
                ++n_cat_orphans;
            }
        }

        // LOW 5: ALWAYS scan dormant slab (even with 0 manifests and 0 chunks!) for unreferenced leftover slots,
        // validate live slot bounds, and charge fallback zero-writes to global budget when hole-punching fails.
        uint64_t zero_bytes_written = 0;
        int sfd = ::openat(dfd, "mflashkv.slab", O_RDWR | O_NOFOLLOW | O_CLOEXEC);
        if (sfd >= 0) {
            struct stat sst{};
            if (::fstat(sfd, &sst) == 0 && S_ISREG(sst.st_mode) && sst.st_size > 0) {
                const uint64_t total_blocks = static_cast<uint64_t>(sst.st_size) / kBlockBytes;
                const uint64_t max_slots = total_blocks / chunk_blocks;
                for (uint64_t ls : live_chunk_slots) {
                    if (ls >= max_slots) {
                        ::close(sfd);
                        return wipe_slab_and_cat();
                    }
                }
                uint64_t s = 0;
                while (s < max_slots) {
                    if (live_chunk_slots.find(s) != live_chunk_slots.end()) {
                        ++s;
                        continue;
                    }
                    const uint64_t run_start = s;
                    while (s < max_slots && live_chunk_slots.find(s) == live_chunk_slots.end()) {
                        ++s;
                    }
                    const off_t boff = static_cast<off_t>(run_start * chunk_blocks * kBlockBytes);
                    const off_t blen = static_cast<off_t>((s - run_start) * chunk_blocks * kBlockBytes);
#ifdef __linux__
                    if (::fallocate(sfd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, boff, blen) == 0) {
                        continue;
                    }
#endif
                    const size_t zcap = std::min<size_t>(static_cast<size_t>(blen), 64ULL * kBlockBytes);
                    std::vector<uint8_t> zeros(zcap, 0);
                    off_t done = 0;
                    while (done < blen) {
                        const size_t step = std::min<size_t>(zcap, static_cast<size_t>(blen - done));
                        ssize_t nw = ::pwrite(sfd, zeros.data(), step, boff + done);
                        if (nw <= 0) break;
                        done += nw;
                        zero_bytes_written += static_cast<uint64_t>(nw);
                    }
                }
                (void) ::fdatasync(sfd);
            }
            ::close(sfd);
        }
        if (zero_bytes_written > 0 && !budget_path.empty()) {
            record_global_budget_bytes_standalone(budget_path, zero_bytes_written, now_s);
        }

        if (n_expired == 0 && n_cat_orphans == 0) return 0;

        // Rewrite catalog atomically with remaining live chunks & manifests
        std::vector<uint8_t> out;
        out.reserve(buf.size());
        append_le<uint32_t>(out, kCatalogMagic);
        append_le<uint32_t>(out, kCatalogVersion);
        append_le<uint32_t>(out, chunk_blocks);
        append_signature(out, file_sig);
        append_le<int64_t>(out, file_budget.hour_window_start_s);
        append_le<uint64_t>(out, file_budget.hour_bytes_written);
        append_le<int64_t>(out, file_budget.day_window_start_s);
        append_le<uint64_t>(out, file_budget.day_bytes_written);
        append_le<uint32_t>(out, static_cast<uint32_t>(live_chunks.size()));
        append_le<uint32_t>(out, static_cast<uint32_t>(live_manifests.size()));
        for (const auto & ch : live_chunks) {
            append_bytes(out, ch.chunk_key.data(), ch.chunk_key.size());
            append_le<uint64_t>(out, ch.start_block);
            append_le<uint32_t>(out, ch.crc32c);
        }
        for (const auto & m : live_manifests) {
            append_bytes(out, m.prefix_key.data(), m.prefix_key.size());
            append_le<uint64_t>(out, m.n_tokens);
            append_le<uint64_t>(out, m.payload_bytes);
            append_le<uint32_t>(out, m.payload_crc32c);
            append_le<int64_t>(out, m.created_unix_s);
            append_le<uint32_t>(out, static_cast<uint32_t>(m.chunk_keys.size()));
            for (const auto & ck : m.chunk_keys) append_bytes(out, ck.data(), ck.size());
            append_le<uint32_t>(out, static_cast<uint32_t>(m.block_keys.size()));
            for (const auto & bk : m.block_keys) append_bytes(out, bk.data(), bk.size());
        }
        const uint32_t fcrc = compute_crc32c(out.data(), out.size());
        append_le<uint32_t>(out, fcrc);

        (void) ::unlinkat(dfd, "mflashkv.catalog.tmp", 0);
        int tfd = ::openat(dfd, "mflashkv.catalog.tmp", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (tfd >= 0) {
            bool ok = write_all_fd(tfd, out.data(), out.size()) && (::fsync(tfd) == 0);
            if (::close(tfd) != 0) ok = false;
            if (ok && ::renameat(dfd, "mflashkv.catalog.tmp", dfd, "mflashkv.catalog") == 0) {
                (void) ::fsync(dfd);
            } else {
                (void) ::unlinkat(dfd, "mflashkv.catalog.tmp", 0);
            }
        }
        return n_expired + n_cat_orphans;
    } catch (const std::bad_alloc &) {
        return 0;
    }
}

} // namespace ggml_ssd::kv
