#pragma once

#include "common.h"
#include "llama.h"
#include "../../src/llama-ext.h"
#include "log.h"
#include "server-common.h"
#include "server-slot-sched.h"
#include "seq_cache_adapter.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <shared_mutex>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <unordered_set>
#include <vector>

// Opt-in MFlashKV 4 KiB NVMe cold-spill KV prefix cache tier for llama-server.
// Completely dormant (0 threads, 0 FDs, 0 allocations) unless --ssd-kv-dir is provided.
// Hardened against all T2-S23 findings (F1-F14) and PR #46 T2 findings (HIGH 1-4, MED 1-4, LOW 1-4).
class server_ssd_kv_tier {
public:
    static_assert(std::is_same_v<llama_token, int32_t>, "llama_token must be int32_t");

    using CheckpointList = std::list<std::shared_ptr<const common_prompt_checkpoint>>;

    struct Config {
        std::string dir;
        int32_t max_mib = 4096;
        int32_t max_entry_mib = 2048;
        int32_t min_tokens = 256;
        bool direct_io = true;
        int32_t ttl_sec = 3600;
        int32_t budget_gib_hour = 8;
        int32_t budget_gib_day = 32;
        bool spill_on_shutdown = false;
        int32_t shutdown_max_mib = 1024;
        bool purge_on_start = false;
        // MED 3: optional cap on queued + in-flight spill bytes (0 = derived from max_entry_mib)
        size_t max_queue_bytes = 0;
        uint64_t min_free_margin_bytes = 64ULL * 1024ULL * 1024ULL;
        int64_t catalog_flush_interval_s = 30;
        int64_t sweep_interval_s = 60;
        std::function<int64_t()> now_unix_s;
    };

    // Case-insensitive check for HTTP header "X-No-Prompt-Persist: 1|true|yes".
    static bool has_no_persist_header(const std::map<std::string, std::string> & headers) {
        for (const auto & kv : headers) {
            std::string k = kv.first;
            for (char & c : k) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (k == "x-no-prompt-persist") {
                std::string v = kv.second;
                for (char & c : v) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                if (v == "1" || v == "true" || v == "yes") {
                    return true;
                }
            }
        }
        return false;
    }

    // Enumerate all shards of a split GGUF ("...-00001-of-00003.gguf") or return {file_path} if single-file (MED 2).
    static std::vector<std::string> enumerate_gguf_parts(const std::string & file_path) {
        std::vector<std::string> parts;
        if (file_path.empty()) return parts;
        // Match suffix "-NNNNN-of-MMMMM.gguf" (20 chars before end)
        static constexpr size_t kSuffixLen = 20;
        if (file_path.size() > kSuffixLen &&
            file_path.compare(file_path.size() - 5, 5, ".gguf") == 0 &&
            file_path.compare(file_path.size() - 14, 4, "-of-") == 0 &&
            file_path[file_path.size() - 20] == '-') {
            const std::string idx_str = file_path.substr(file_path.size() - 19, 5);
            const std::string cnt_str = file_path.substr(file_path.size() - 10, 5);
            auto all_digits = [](const std::string & s) {
                for (char c : s) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
                return !s.empty();
            };
            if (all_digits(idx_str) && all_digits(cnt_str)) {
                const int total = std::stoi(cnt_str);
                if (total >= 1 && total <= 1024) {
                    const std::string prefix = file_path.substr(0, file_path.size() - kSuffixLen);
                    bool all_exist = true;
                    for (int i = 1; i <= total; ++i) {
                        char buf[32];
                        std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", i, total);
                        const std::string p = prefix + buf;
                        struct stat st{};
                        if (::stat(p.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
                            all_exist = false;
                            break;
                        }
                        parts.push_back(p);
                    }
                    if (all_exist && parts.size() == static_cast<size_t>(total)) {
                        return parts;
                    }
                    parts.clear();
                }
            }
        }
        parts.push_back(file_path);
        return parts;
    }

    // Compute full cryptographic SHA-256 of a single file (cached in <cache_dir>/sha256-*.bin by path+size+mtime+ino).
    static bool compute_file_sha256_cached(
        const std::string & file_path,
        const std::string & cache_dir,
        ggml_ssd::kv::Sha256Digest & out_digest) {
        out_digest = {};
        if (file_path.empty()) return false;

        struct stat st{};
        if (::stat(file_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0) {
            return false;
        }
        const uint64_t fsize = static_cast<uint64_t>(st.st_size);
        const uint64_t fino  = static_cast<uint64_t>(st.st_ino);
#if defined(__APPLE__)
        const int64_t fmtime = static_cast<int64_t>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
        const int64_t fmtime = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
#endif

        ggml_ssd::kv::Sha256 kh;
        kh.update(file_path.data(), file_path.size());
        kh.update(&fsize, sizeof(fsize));
        kh.update(&fmtime, sizeof(fmtime));
        kh.update(&fino, sizeof(fino));
        const auto cache_key = kh.final();

        char key_hex[17];
        for (int i = 0; i < 8; ++i) {
            std::snprintf(key_hex + i * 2, 3, "%02x", cache_key[i]);
        }
        const std::string cache_name = std::string("sha256-") + key_hex + ".bin";

        int dfd = -1;
        if (!cache_dir.empty() && ggml_ssd::kv::open_dir_secure(cache_dir, true, dfd) == 0) {
            int cfd = ::openat(dfd, cache_name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
            if (cfd >= 0) {
                struct stat cst{};
                uint8_t rec[64];
                if (::fstat(cfd, &cst) == 0 && S_ISREG(cst.st_mode) && cst.st_size == 64 &&
                    ::read(cfd, rec, 64) == 64 &&
                    std::memcmp(rec, cache_key.data(), 32) == 0) {
                    std::memcpy(out_digest.data(), rec + 32, 32);
                    ::close(cfd);
                    ::close(dfd);
                    return true;
                }
                ::close(cfd);
            }
        }

        int fd = ::open(file_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            if (dfd >= 0) ::close(dfd);
            return false;
        }
        std::vector<uint8_t> buf;
        try {
            buf.resize(1024 * 1024);
        } catch (const std::bad_alloc &) {
            ::close(fd);
            if (dfd >= 0) ::close(dfd);
            return false;
        }
        ggml_ssd::kv::Sha256 hasher;
        while (true) {
            const ssize_t r = ::read(fd, buf.data(), buf.size());
            if (r < 0) {
                if (errno == EINTR) continue;
                ::close(fd);
                if (dfd >= 0) ::close(dfd);
                return false;
            }
            if (r == 0) break;
            hasher.update(buf.data(), static_cast<size_t>(r));
        }
        ::close(fd);
        out_digest = hasher.final();

        if (dfd >= 0) {
            const std::string tmp = cache_name + ".tmp";
            (void) ::unlinkat(dfd, tmp.c_str(), 0);
            int tfd = ::openat(dfd, tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (tfd >= 0) {
                uint8_t rec[64];
                std::memcpy(rec, cache_key.data(), 32);
                std::memcpy(rec + 32, out_digest.data(), 32);
                if (::write(tfd, rec, 64) == 64 && ::fsync(tfd) == 0) {
                    ::close(tfd);
                    (void) ::renameat(dfd, tmp.c_str(), dfd, cache_name.c_str());
                    (void) ::fsync(dfd);
                } else {
                    ::close(tfd);
                    (void) ::unlinkat(dfd, tmp.c_str(), 0);
                }
            }
            ::close(dfd);
        }
        return true;
    }

    // MED 2: Full cryptographic identity over ALL split GGUF parts + kv_overrides +
    // control_vectors + static lora_adapters + engine build id!
    static bool compute_model_identity_sha256_cached(
        const std::string & model_path,
        const std::string & cache_dir,
        const std::vector<llama_model_kv_override> & kv_overrides,
        const std::vector<common_control_vector_load_info> & control_vectors,
        const std::vector<common_adapter_lora_info> & lora_adapters,
        const std::string & engine_build_id,
        ggml_ssd::kv::Sha256Digest & out_digest,
        int32_t control_vector_layer_start = -1,
        int32_t control_vector_layer_end = -1) {
        out_digest = {};
        const auto parts = enumerate_gguf_parts(model_path);
        if (parts.empty()) return false;

        ggml_ssd::kv::Sha256 id;
        static constexpr char kTag[] = "mflashkv-model-id-v2";
        id.update(kTag, sizeof(kTag) - 1);

        const uint32_t n_parts = static_cast<uint32_t>(parts.size());
        id.update(&n_parts, sizeof(n_parts));
        for (const auto & part : parts) {
            ggml_ssd::kv::Sha256Digest pd{};
            if (!compute_file_sha256_cached(part, cache_dir, pd)) {
                return false;
            }
            id.update(pd.data(), pd.size());
        }

        // Fold kv_overrides (key, tag, raw value)
        const uint32_t n_kvo = static_cast<uint32_t>(kv_overrides.size());
        id.update(&n_kvo, sizeof(n_kvo));
        for (const auto & ov : kv_overrides) {
            if (ov.key[0] == '\0') break;
            const size_t klen = std::strlen(ov.key);
            const uint32_t kl32 = static_cast<uint32_t>(klen);
            const int32_t tag = static_cast<int32_t>(ov.tag);
            id.update(&kl32, sizeof(kl32));
            id.update(ov.key, klen);
            id.update(&tag, sizeof(tag));
            switch (ov.tag) {
                case LLAMA_KV_OVERRIDE_TYPE_INT:
                    id.update(&ov.val_i64, sizeof(ov.val_i64));
                    break;
                case LLAMA_KV_OVERRIDE_TYPE_FLOAT:
                    id.update(&ov.val_f64, sizeof(ov.val_f64));
                    break;
                case LLAMA_KV_OVERRIDE_TYPE_BOOL:
                    id.update(&ov.val_bool, sizeof(ov.val_bool));
                    break;
                case LLAMA_KV_OVERRIDE_TYPE_STR: {
                    const size_t vlen = std::strlen(ov.val_str);
                    const uint32_t vl32 = static_cast<uint32_t>(vlen);
                    id.update(&vl32, sizeof(vl32));
                    id.update(ov.val_str, vlen);
                    break;
                }
            }
        }

        // Fold control_vectors (layer range + strength + full file SHA-256, LOW 1)
        id.update(&control_vector_layer_start, sizeof(control_vector_layer_start));
        id.update(&control_vector_layer_end, sizeof(control_vector_layer_end));
        const uint32_t n_cv = static_cast<uint32_t>(control_vectors.size());
        id.update(&n_cv, sizeof(n_cv));
        for (const auto & cv : control_vectors) {
            const uint32_t sbits = ggml_ssd::kv::CacheSignature::float_bits(cv.strength);
            id.update(&sbits, sizeof(sbits));
            ggml_ssd::kv::Sha256Digest cd{};
            if (!compute_file_sha256_cached(cv.fname, cache_dir, cd)) {
                return false;
            }
            id.update(cd.data(), cd.size());
        }

        // Fold static lora_adapters (scale + task_name + full file SHA-256)
        const uint32_t n_la = static_cast<uint32_t>(lora_adapters.size());
        id.update(&n_la, sizeof(n_la));
        for (const auto & la : lora_adapters) {
            const uint32_t sbits = ggml_ssd::kv::CacheSignature::float_bits(la.scale);
            id.update(&sbits, sizeof(sbits));
            const uint32_t tlen = static_cast<uint32_t>(la.task_name.size());
            id.update(&tlen, sizeof(tlen));
            if (tlen > 0) id.update(la.task_name.data(), tlen);
            ggml_ssd::kv::Sha256Digest ld{};
            if (!compute_file_sha256_cached(la.path, cache_dir, ld)) {
                return false;
            }
            id.update(ld.data(), ld.size());
        }

        // Fold engine build identity (build number / commit / format version)
        const uint32_t blen = static_cast<uint32_t>(engine_build_id.size());
        id.update(&blen, sizeof(blen));
        if (blen > 0) id.update(engine_build_id.data(), blen);
        const uint32_t fmt_ver = ggml_ssd::kv::kStateFormatVersion;
        id.update(&fmt_ver, sizeof(fmt_ver));

        out_digest = id.final();
        return true;
    }

    // Build full CacheSignature from common_params + live contexts (shared by prod & tests, MED 2/4).
    static bool build_cache_signature(
        const common_params & params_base,
        const llama_model * model_tgt,
        const llama_context * ctx_tgt,
        const llama_context * ctx_dft,
        const std::string & engine_build_id,
        ggml_ssd::kv::CacheSignature & out_sig) {
        out_sig = {};
        if (!model_tgt || !ctx_tgt) return false;
        if (!compute_model_identity_sha256_cached(
                params_base.model.path,
                params_base.ssd_kv_dir,
                params_base.kv_overrides,
                params_base.control_vectors,
                params_base.lora_adapters,
                engine_build_id,
                out_sig.model_sha256,
                params_base.control_vector_layer_start,
                params_base.control_vector_layer_end)) {
            return false;
        }
        // only when there is one, so that the entries of all other setups stay valid
        if (const uint64_t state_id = llama_model_state_id(model_tgt)) {
            ggml_ssd::kv::Sha256 id;
            id.update(out_sig.model_sha256.data(), out_sig.model_sha256.size());
            id.update(&state_id, sizeof(state_id));
            out_sig.model_sha256 = id.final();
        }
        if (ctx_dft != nullptr) {
            if (!params_base.speculative.draft.mparams.path.empty()) {
                if (!compute_model_identity_sha256_cached(
                        params_base.speculative.draft.mparams.path,
                        params_base.ssd_kv_dir,
                        {}, {}, {},
                        engine_build_id,
                        out_sig.draft_sha256)) {
                    return false;
                }
            } else {
                out_sig.draft_sha256 = out_sig.model_sha256;
            }
        }
        out_sig.kv_type_k = static_cast<uint32_t>(params_base.cache_type_k);
        out_sig.kv_type_v = static_cast<uint32_t>(params_base.cache_type_v);
        out_sig.n_layer   = static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_layer(model_tgt)));
        out_sig.n_embd    = static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_embd(model_tgt)));
        out_sig.n_head    = static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_head(model_tgt)));
        out_sig.n_head_kv = static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_head_kv(model_tgt)));
        out_sig.n_ctx     = llama_n_ctx(ctx_tgt);
        out_sig.n_seq_max = llama_n_seq_max(ctx_tgt);
        out_sig.n_swa     = static_cast<uint32_t>(std::max<int32_t>(0, llama_model_n_swa(model_tgt)));
        out_sig.rope_scaling_type     = static_cast<uint32_t>(params_base.rope_scaling_type);
        out_sig.rope_freq_base_bits   = ggml_ssd::kv::CacheSignature::float_bits(params_base.rope_freq_base);
        out_sig.rope_freq_scale_bits  = ggml_ssd::kv::CacheSignature::float_bits(params_base.rope_freq_scale);
        out_sig.yarn_ext_factor_bits  = ggml_ssd::kv::CacheSignature::float_bits(params_base.yarn_ext_factor);
        out_sig.yarn_attn_factor_bits = ggml_ssd::kv::CacheSignature::float_bits(params_base.yarn_attn_factor);
        out_sig.yarn_beta_fast_bits   = ggml_ssd::kv::CacheSignature::float_bits(params_base.yarn_beta_fast);
        out_sig.yarn_beta_slow_bits   = ggml_ssd::kv::CacheSignature::float_bits(params_base.yarn_beta_slow);
        out_sig.flags = ggml_ssd::kv::CacheSignature::pack_flags(
            params_base.kv_unified,
            params_base.swa_full,
            params_base.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED,
            ctx_dft != nullptr);
        return true;
    }

    // Wire real server_prompt_cache eviction + memory accounting (shared by server-context.cpp and tests, MED 3/4).
    static void wire_prompt_cache(server_prompt_cache & cache, server_ssd_kv_tier & tier) {
        server_ssd_kv_tier * tier_ptr = &tier;
        cache.external_bytes = [tier_ptr]() -> size_t {
            return tier_ptr->memory_bytes();
        };
        cache.on_evict = [tier_ptr](server_prompt_cache_state && evicted) {
            if (!evicted.prompt.allow_ssd_spill || evicted.prompt.tokens.has_mtmd ||
                    !evicted.prompt.lora.empty() || evicted.prompt.loop_depth != 1 ||
                    std::fabs(evicted.prompt.loop_cd_omega) > 1e-6f) {
                return;
            }
            llama_tokens toks = evicted.prompt.tokens.get_tokens();
            if (tier_ptr->is_tokens_tainted(toks)) {
                return;
            }
            tier_ptr->enqueue_cold_spill(
                std::move(toks),
                std::move(evicted.data.main),
                std::move(evicted.data.drft),
                std::move(evicted.prompt.checkpoints));
        };
    }

    // MED 2-3: Narrow, exact opt-out scope!
    // True ONLY when `entry` CONTAINS the ENTIRE `optout` prompt (entry.size() >= optout.size() and starts with optout).
    // Shorter entries (e.g., a shared system-prompt warmup) do NOT contain the private content and are NOT matched.
    static bool tokens_contains_full_prefix(const llama_tokens & entry, const llama_tokens & optout) noexcept {
        if (optout.empty() || entry.size() < optout.size()) return false;
        return std::memcmp(entry.data(), optout.data(), optout.size() * sizeof(llama_token)) == 0;
    }

    // HIGH 2 + MED 2 + MED 6 + LOW 4: Wipe all model subdirs under base_dir on disk (except skip_sub_dirs).
    // Any failed subdir open or locked subdir causes return false (never reports success without purging).
    static bool purge_all_subdirs_on_disk_except(
        const std::string & base_dir,
        const std::set<std::string> & skip_sub_dirs,
        size_t * out_subdirs_purged = nullptr) {
        if (out_subdirs_purged) *out_subdirs_purged = 0;
        if (base_dir.empty()) return false;
        int base_dfd = -1;
        if (ggml_ssd::kv::open_dir_secure(base_dir, /*create_if_missing=*/false, base_dfd) != 0) {
            return false;
        }
        ::close(base_dfd);

        std::error_code ec;
        std::set<std::filesystem::path> skip_canons;
        for (const auto & s : skip_sub_dirs) {
            if (!s.empty()) {
                skip_canons.insert(std::filesystem::weakly_canonical(s, ec));
                ec.clear();
            }
        }

        bool all_ok = true;
        size_t purged_count = 0;
        auto it = std::filesystem::directory_iterator(base_dir, ec);
        if (ec) return false;
        for (; it != std::filesystem::directory_iterator(); it.increment(ec)) {
            if (ec) {
                all_ok = false;
                break;
            }
            const auto & ent = *it;
            if (!ent.is_directory(ec) || ent.is_symlink(ec)) {
                ec.clear();
                continue;
            }
            const std::filesystem::path sub_p = ent.path();
            if (!skip_canons.empty()) {
                const auto sub_canon = std::filesystem::weakly_canonical(sub_p, ec);
                ec.clear();
                if (skip_canons.find(sub_canon) != skip_canons.end()) continue;
            }
            // LOW 3: Check for MFlashKV marker files BEFORE open_dir_secure so unrelated subdirs
            // (such as filesystem lost+found owned by root) do not fail every purge with HTTP 500!
            struct stat tst{};
            const bool has_marker =
                (::lstat((sub_p / "mflashkv.slab").c_str(), &tst) == 0) ||
                (::lstat((sub_p / "mflashkv.catalog").c_str(), &tst) == 0) ||
                (::lstat((sub_p / "mflashkv.salt").c_str(), &tst) == 0) ||
                (::lstat((sub_p / "mflashkv.slab.lock").c_str(), &tst) == 0) ||
                (::lstat((sub_p / "mflashkv.catalog.tmp").c_str(), &tst) == 0);
            if (!has_marker) {
                continue;
            }
            int dfd = -1;
            if (ggml_ssd::kv::open_dir_secure(sub_p.string(), /*create_if_missing=*/false, dfd) != 0) {
                // LOW 4: failed open of an MFlashKV subdir MUST cause purge to report failure!
                all_ok = false;
                continue;
            }
            int lfd = ::openat(dfd, "mflashkv.slab.lock", O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (lfd < 0) {
                ::close(dfd);
                all_ok = false;
                continue;
            }
            if (::flock(lfd, LOCK_EX | LOCK_NB) != 0) {
                // Another live process holds this subdir lock; cannot claim full purge succeeded!
                ::close(lfd);
                ::close(dfd);
                all_ok = false;
                continue;
            }
            int sfd = ::openat(dfd, "mflashkv.slab", O_RDWR | O_NOFOLLOW | O_CLOEXEC);
            if (sfd >= 0) {
                if (::ftruncate(sfd, 0) != 0) all_ok = false;
                (void) ::fdatasync(sfd);
                ::close(sfd);
                (void) ::unlinkat(dfd, "mflashkv.slab", 0);
            }
            (void) ::unlinkat(dfd, "mflashkv.catalog", 0);
            (void) ::unlinkat(dfd, "mflashkv.catalog.tmp", 0);
            (void) ::unlinkat(dfd, "mflashkv.salt", 0);
            (void) ::fsync(dfd);
            ::flock(lfd, LOCK_UN);
            ::close(lfd);
            ::close(dfd);
            ++purged_count;
        }
        if (out_subdirs_purged) *out_subdirs_purged = purged_count;
        return all_ok;
    }

    static bool purge_all_subdirs_on_disk(
        const std::string & base_dir,
        const std::string & skip_sub_dir = "",
        size_t * out_subdirs_purged = nullptr) {
        std::set<std::string> skips;
        if (!skip_sub_dir.empty()) skips.insert(skip_sub_dir);
        return purge_all_subdirs_on_disk_except(base_dir, skips, out_subdirs_purged);
    }

    // HIGH 2: Sweep expired manifests across ALL dormant sibling model subdirs under base_dir.
    static size_t sweep_other_subdirs_on_disk(
        const std::string & base_dir,
        const std::string & skip_sub_dir,
        int64_t ttl_sec,
        int64_t now_s) {
        if (base_dir.empty() || ttl_sec < 0) return 0;
        std::error_code ec;
        std::filesystem::path skip_canon;
        if (!skip_sub_dir.empty()) {
            skip_canon = std::filesystem::weakly_canonical(skip_sub_dir, ec);
            ec.clear();
        }
        size_t total = 0;
        for (const auto & ent : std::filesystem::directory_iterator(base_dir, ec)) {
            if (ec) break;
            if (!ent.is_directory(ec) || ent.is_symlink(ec)) {
                ec.clear();
                continue;
            }
            const std::filesystem::path sub_p = ent.path();
            if (!skip_sub_dir.empty()) {
                const auto sub_canon = std::filesystem::weakly_canonical(sub_p, ec);
                ec.clear();
                if (sub_canon == skip_canon) continue;
            }
            const std::string budget_path = (std::filesystem::path(base_dir) / "mflashkv.budget").string();
            total += ggml_ssd::kv::sweep_dormant_subdir_on_disk(sub_p.string(), ttl_sec, now_s, budget_path);
        }
        return total;
    }

    static std::string digest_prefix_hex(const ggml_ssd::kv::Sha256Digest & d) {
        char out[17];
        for (int i = 0; i < 8; ++i) {
            std::snprintf(out + i * 2, 3, "%02x", d[i]);
        }
        return std::string(out, 16);
    }

    static size_t estimate_bundle_bytes(size_t main_bytes, size_t drft_bytes, const CheckpointList * checkpoints) noexcept {
        size_t total = 24 + main_bytes + drft_bytes;
        if (checkpoints) {
            for (const auto & ck : *checkpoints) {
                if (ck && !ck->data_tgt.empty()) {
                    total += 40 + ck->data_tgt.size() + ck->data_dft.size() + ck->data_spec.size();
                }
            }
        }
        return total;
    }

    bool init(const Config & cfg, const ggml_ssd::kv::CacheSignature & sig) {
        if (cfg.dir.empty()) {
            return false;
        }
        cfg_ = cfg;
        sig_ = sig;

        // LOW 2: open_dir_secure only chmods newly created dirs; refuses existing dirs with wrong mode/owner!
        int base_dfd = -1;
        const int brc = ggml_ssd::kv::open_dir_secure(cfg.dir, /*create_if_missing=*/true, base_dfd);
        if (brc != 0) {
            SRV_WRN("MFlashKV: refused unsafe cache dir '%s' (rc=%d); tier disabled\n", cfg.dir.c_str(), brc);
            return false;
        }
        ::close(base_dfd);

        // F8: isolate each model signature into its own 0700 subdirectory + exclusive flock
        const std::string model_sub = digest_prefix_hex(sig.model_sha256);
        sub_dir_ = (std::filesystem::path(cfg.dir) / model_sub).string();
        int sub_dfd = -1;
        const int src = ggml_ssd::kv::open_dir_secure(sub_dir_, /*create_if_missing=*/true, sub_dfd);
        if (src != 0) {
            SRV_WRN("MFlashKV: refused unsafe model subdir '%s' (rc=%d); tier disabled\n", sub_dir_.c_str(), src);
            return false;
        }
        ::close(sub_dfd);

        // F4/F6: load or create per-slab 256-bit random salt (0600, O_NOFOLLOW)
        ggml_ssd::kv::Sha256Digest salt{};
        if (!ggml_ssd::kv::load_or_create_salt(sub_dir_, salt)) {
            SRV_WRN("MFlashKV: failed to initialize salt in '%s'; tier disabled\n", sub_dir_.c_str());
            return false;
        }

        const uint64_t clamped_mib = static_cast<uint64_t>(std::clamp(cfg.max_mib, 16, 512 * 1024));
        const uint64_t total_blocks = (clamped_mib * 1024ULL * 1024ULL) / ggml_ssd::kv::kBlockBytes;
        max_entry_bytes_ = std::min<uint64_t>(
            static_cast<uint64_t>(std::max(16, cfg.max_entry_mib)) * 1024ULL * 1024ULL,
            clamped_mib * 1024ULL * 1024ULL);
        max_queue_bytes_ = cfg.max_queue_bytes > 0 ? cfg.max_queue_bytes : static_cast<size_t>(max_entry_bytes_);

        slab_path_   = (std::filesystem::path(sub_dir_) / "mflashkv.slab").string();
        cat_path_    = (std::filesystem::path(sub_dir_) / "mflashkv.catalog").string();
        budget_path_ = (std::filesystem::path(cfg.dir) / "mflashkv.budget").string(); // MED 1: global across models
        min_tokens_  = static_cast<size_t>(std::max(16, cfg.min_tokens));

        ggml_ssd::kv::SlabConfig scfg{};
        scfg.path = slab_path_;
        scfg.total_blocks = total_blocks;
        scfg.direct_io = cfg.direct_io;
        scfg.allow_buffered_fallback = true;
        scfg.prefer_io_uring = true;
        scfg.min_free_margin_bytes = cfg.min_free_margin_bytes;
        scfg.require_exclusive_lock = true;

        const int rc = slab_.open(scfg);
        if (rc != 0) {
            SRV_WRN("MFlashKV: slab open failed (%s, rc=%d); SSD KV tier disabled\n", slab_path_.c_str(), rc);
            return false;
        }

        ggml_ssd::kv::PrefixStoreConfig pcfg{};
        pcfg.block_tokens = 256;
        pcfg.pages_per_chunk = 4; // 16 KiB chunks
        pcfg.sig = sig_;
        store_ = std::make_unique<ggml_ssd::kv::KvPrefixStore>(slab_, pcfg);

        ggml_ssd::kv::CheckpointBridgeConfig bcfg{};
        bcfg.block_tokens = 256;
        bcfg.max_checkpoints = 512;
        bcfg.max_payload_bytes = max_entry_bytes_;
        bcfg.ttl_sec = cfg.ttl_sec;
        bcfg.max_write_bytes_per_hour = cfg.budget_gib_hour > 0
            ? static_cast<uint64_t>(cfg.budget_gib_hour) * 1024ULL * 1024ULL * 1024ULL : 0ULL;
        bcfg.max_write_bytes_per_day = cfg.budget_gib_day > 0
            ? static_cast<uint64_t>(cfg.budget_gib_day) * 1024ULL * 1024ULL * 1024ULL : 0ULL;
        bcfg.budget_path = budget_path_;
        bcfg.max_consecutive_errors = 3;
        bcfg.salt = salt;
        bcfg.sig = sig_;
        bcfg.now_unix_s = cfg.now_unix_s;
        bridge_ = std::make_unique<ggml_ssd::kv::MFlashKvCheckpointBridge>(*store_, bcfg);

        ggml_ssd::kv::SeqCacheConfig qcfg{};
        qcfg.min_checkpoint_tokens = min_tokens_;
        qcfg.max_state_bytes = max_entry_bytes_;
        qcfg.sig = sig_;
        seq_cache_ = std::make_unique<ggml_ssd::kv::MFlashKvSeqCache>(*bridge_, qcfg);

        bool warm = false;
        if (cfg.purge_on_start) {
            bridge_->purge_all(cat_path_);
            (void) slab_.purge_and_retruncate();
            (void) purge_all_subdirs_on_disk(cfg_.dir, sub_dir_);
            SRV_INF("%s", "MFlashKV: purged prior disk state on startup (--ssd-kv-purge-on-start)\n");
        } else {
            warm = bridge_->load_catalog(cat_path_, sig_);
            if (cfg_.ttl_sec > 0) {
                (void) sweep_other_subdirs_on_disk(cfg_.dir, sub_dir_, cfg_.ttl_sec, current_unix_s());
            }
        }
        last_catalog_flush_s_ = now_steady_s();
        active_.store(true, std::memory_order_release);

        spill_stop_ = false;
        spill_worker_ = std::thread(&server_ssd_kv_tier::spill_loop, this);

        const auto st = slab_.stats();
        const auto bst = bridge_->stats();
        SRV_INF(
            "MFlashKV cold-spill tier initialized: dir=%s max_mib=%llu max_entry_mib=%d ttl=%ds budget=%d/%d GiB(h/d) io_uring=%d direct_io=%d warm=%d checkpoints=%llu\n",
            sub_dir_.c_str(),
            static_cast<unsigned long long>(clamped_mib),
            cfg.max_entry_mib,
            cfg.ttl_sec,
            cfg.budget_gib_hour,
            cfg.budget_gib_day,
            st.using_io_uring ? 1 : 0,
            st.using_direct_io ? 1 : 0,
            warm ? 1 : 0,
            static_cast<unsigned long long>(bst.active_checkpoints));
        return true;
    }

    bool is_active() const noexcept {
        return active_.load(std::memory_order_acquire) && seq_cache_ && bridge_ && store_;
    }

    bool spill_on_shutdown_enabled() const noexcept {
        return is_active() && cfg_.spill_on_shutdown;
    }

    size_t shutdown_max_bytes() const noexcept {
        return static_cast<size_t>(std::max(0, cfg_.shutdown_max_mib)) * 1024ULL * 1024ULL;
    }

    // MED 3: live RAM held by queued spill items + active packing buffer (counted against --cache-ram)
    size_t memory_bytes() const noexcept {
        return queued_bytes_.load(std::memory_order_relaxed) +
               inflight_pack_bytes_.load(std::memory_order_relaxed);
    }

    uint64_t count_saves() const noexcept { return saves_.load(); }
    uint64_t count_hits() const noexcept { return hits_.load(); }
    uint64_t count_misses() const noexcept { return misses_.load(); }
    uint64_t count_tokens_reused() const noexcept { return tokens_reused_.load(); }
    uint64_t count_dropped() const noexcept { return spills_dropped_.load(); }
    uint64_t count_erased_no_persist() const noexcept { return no_persist_erases_.load(); }
    std::string sub_dir() const { return sub_dir_; }

    // HIGH 4: fast pure-RAM prefix check (zero disk I/O, never blocks on background writes)
    // so server-context.cpp checks SSD before copying slot state into RAM prompt_cache!
    bool has_better_prefix(const server_tokens & task_tokens, size_t cur_lcp) {
        if (!active_.load(std::memory_order_acquire) || task_tokens.has_mtmd || task_tokens.size() < min_tokens_) {
            return false;
        }
        std::shared_lock<std::shared_mutex> lc(lifecycle_mtx_);
        if (!active_.load(std::memory_order_acquire) || !bridge_) return false;
        const llama_tokens & toks = task_tokens.get_tokens();
        const size_t min_needed = std::max(min_tokens_, cur_lcp + 1);
        if (toks.size() < min_needed) return false;
        const auto match = bridge_->find_longest_prefix(toks.data(), toks.size(), sig_);
        return match.has_value() && match->matched_tokens >= min_needed &&
               match->payload_bytes > 0 && match->payload_bytes <= max_entry_bytes_;
    }

    // MED 4 + LOW 3: Record ONLY the opt-out prompt full-length salted hash in an LRU-capped set (1024).
    // Duplicate inserts refresh LRU without evicting any existing entry.
    void record_tainted_prefix(const llama_tokens & tokens) {
        if (tokens.empty() || !bridge_) return;
        const auto salt = bridge_->salt();
        constexpr uint32_t kBlockTok = 256;
        const auto exact_key = ggml_ssd::kv::compute_salted_prefix_key(salt, tokens.data(), tokens.size(), kBlockTok);
        std::lock_guard<std::mutex> lk(taint_mtx_);
        auto & bucket = tainted_by_len_[tokens.size()];
        auto existing = bucket.find(exact_key);
        if (existing != bucket.end()) {
            // LOW 3: duplicate insert refreshes MRU without evicting!
            taint_lru_.splice(taint_lru_.begin(), taint_lru_, existing->second);
            return;
        }
        if (taint_lru_.size() >= kMaxTaintedPrefixes) {
            const auto oldest = taint_lru_.back();
            taint_lru_.pop_back();
            auto bit = tainted_by_len_.find(oldest.first);
            if (bit != tainted_by_len_.end()) {
                bit->second.erase(oldest.second);
                if (bit->second.empty()) tainted_by_len_.erase(bit);
            }
        }
        taint_lru_.emplace_front(tokens.size(), exact_key);
        bucket.emplace(exact_key, taint_lru_.begin());
    }

    size_t tainted_prefix_count() const {
        std::lock_guard<std::mutex> lk(taint_mtx_);
        return taint_lru_.size();
    }

    // MED 2-3 + MED 4: Incremental single rolling pass (like find_longest_prefix; zero rehash from 0 per length!).
    // Returns true ONLY when `tokens` starts with the ENTIRE full prompt of a tainted opt-out (tlen <= tokens.size()).
    // Shorter prompts (e.g. a shared system-prompt warmup) are NEVER tainted.
    bool is_tokens_tainted(const llama_tokens & tokens) const {
        if (tokens.empty() || !bridge_) return false;
        const auto salt = bridge_->salt();
        constexpr size_t kStep = 256;
        std::lock_guard<std::mutex> lk(taint_mtx_);
        if (tainted_by_len_.empty()) return false;

        ggml_ssd::kv::PrefixKey block_chain{};
        size_t block_start = 0;
        for (auto it = tainted_by_len_.begin(); it != tainted_by_len_.end() && it->first <= tokens.size(); ++it) {
            const size_t tlen = it->first;
            while (block_start + kStep <= tlen) {
                block_chain = ggml_ssd::kv::advance_salted_prefix_key(
                    block_chain, salt, tokens.data() + block_start, kStep, block_start);
                block_start += kStep;
            }
            const ggml_ssd::kv::PrefixKey cand = (tlen == block_start)
                ? block_chain
                : ggml_ssd::kv::advance_salted_prefix_key(
                      block_chain, salt, tokens.data() + block_start, tlen - block_start, block_start);
            if (it->second.find(cand) != it->second.end()) {
                return true;
            }
        }
        return false;
    }

    // MED 2-3 + LOW 5: Narrow, exact no_persist opt-out!
    // Covers ONLY state that CONTAINS the entire opt-out prompt (entry.size() >= optout.size() and starts with optout).
    // Shorter shared warmups are NOT tainted and NOT erased.
    size_t apply_no_persist_optout(
        const llama_tokens & optout_tokens,
        server_prompt_cache * prompt_cache,
        const std::function<void(const std::function<void(server_prompt &)> &)> & for_each_slot_prompt = nullptr) {
        if (optout_tokens.empty()) return 0;
        if (active_.load(std::memory_order_acquire)) {
            record_tainted_prefix(optout_tokens);
        }
        size_t tainted_ram = 0;
        if (prompt_cache) {
            for (auto & st : prompt_cache->states) {
                if (!st.prompt.tokens.has_mtmd &&
                    tokens_contains_full_prefix(st.prompt.tokens.get_tokens(), optout_tokens)) {
                    if (st.prompt.allow_ssd_spill) {
                        st.prompt.allow_ssd_spill = false;
                        ++tainted_ram;
                    }
                }
            }
        }
        if (for_each_slot_prompt) {
            for_each_slot_prompt([&](server_prompt & sp) {
                if (!sp.tokens.has_mtmd &&
                    tokens_contains_full_prefix(sp.tokens.get_tokens(), optout_tokens)) {
                    if (sp.allow_ssd_spill) {
                        sp.allow_ssd_spill = false;
                        ++tainted_ram;
                    }
                }
            });
        }
        const size_t disk_erased = cancel_and_erase_prefix(optout_tokens);
        return tainted_ram + disk_erased;
    }

    // Non-blocking enqueue from RAM prompt_cache eviction (0 ms main-loop stall, F5 / HIGH 1).
    bool enqueue_cold_spill(
        llama_tokens && tokens,
        common_state_data && main_state,
        common_state_data && drft_state,
        CheckpointList && checkpoints = {}) {
        if (!active_.load(std::memory_order_acquire) || tokens.size() < min_tokens_ || main_state.empty()) {
            return false;
        }
        if (is_tokens_tainted(tokens)) {
            return false;
        }
        // MED 3: size-check BEFORE enqueueing or packing
        const size_t item_bytes = estimate_bundle_bytes(main_state.size(), drft_state.size(), &checkpoints);
        if (item_bytes > max_entry_bytes_) {
            ++spills_dropped_;
            SRV_WRN("MFlashKV: skipping cold spill (%.2f MiB exceeds max_entry_mib %.2f MiB); RAM eviction kept\n",
                    item_bytes / (1024.0 * 1024.0), max_entry_bytes_ / (1024.0 * 1024.0));
            return false;
        }
        std::lock_guard<std::mutex> lk(spill_mtx_);
        const size_t cur_q_bytes = queued_bytes_.load(std::memory_order_relaxed) +
                                   inflight_pack_bytes_.load(std::memory_order_relaxed);
        if (spill_stop_ || spill_q_.size() >= kMaxSpillQueue ||
            (max_queue_bytes_ > 0 && cur_q_bytes + item_bytes > max_queue_bytes_)) {
            ++spills_dropped_;
            SRV_WRN("MFlashKV: cold-spill queue full (items=%zu/%zu, queued=%.2f MiB, item=%.2f MiB, cap=%.2f MiB); skipping SSD spill while keeping RAM eviction\n",
                    spill_q_.size(), kMaxSpillQueue, cur_q_bytes / (1024.0 * 1024.0),
                    item_bytes / (1024.0 * 1024.0), max_queue_bytes_ / (1024.0 * 1024.0));
            return false;
        }
        queued_bytes_.fetch_add(item_bytes, std::memory_order_relaxed);
        spill_q_.push_back(SpillItem{
            std::move(tokens),
            std::move(main_state),
            std::move(drft_state),
            std::move(checkpoints),
            item_bytes,
        });
        spill_cv_.notify_one();
        return true;
    }

    // HIGH 3 (F4): a no_persist request cancels queued spills with matching prefix and erases saved ones!
    size_t cancel_and_erase_prefix(const llama_tokens & tokens) {
        if (!active_.load(std::memory_order_acquire) || tokens.empty()) {
            return 0;
        }
        size_t cancelled_or_erased = 0;

        // 1. MED 2-3: Remove ONLY queued items that CONTAIN the entire opt-out prompt (equal or longer)!
        {
            std::unique_lock<std::mutex> lk(spill_mtx_);
            for (auto it = spill_q_.begin(); it != spill_q_.end();) {
                if (tokens_contains_full_prefix(it->tokens, tokens)) {
                    sub_clamped(queued_bytes_, it->est_bytes);
                    it = spill_q_.erase(it);
                    ++cancelled_or_erased;
                } else {
                    ++it;
                }
            }
            if (spill_busy_ && tokens_contains_full_prefix(inflight_tokens_, tokens)) {
                spill_drain_cv_.wait(lk, [&] { return !spill_busy_; });
            }
        }

        // 2. Erase any matching saved prefixes on disk (punches/zeros freed slab chunks)
        std::shared_lock<std::shared_mutex> lc(lifecycle_mtx_);
        if (!active_.load(std::memory_order_acquire) || !bridge_) return cancelled_or_erased;
        const size_t erased = bridge_->erase_matching_prefixes(tokens.data(), tokens.size(), sig_);
        if (erased > 0) {
            cancelled_or_erased += erased;
            no_persist_erases_.fetch_add(erased, std::memory_order_relaxed);
            flush_catalog_now_locked_shared();
        }
        return cancelled_or_erased;
    }

    // Synchronous bounded spill helper (used by spill worker and opt-in shutdown spill).
    // HIGH 4: uses shared_lock on lifecycle_mtx_ so concurrent main-thread restores NEVER block on disk writes!
    // MED 3: checks size BEFORE packing and accounts packing buffer in inflight_pack_bytes_.
    // LOW 3: catches std::bad_alloc cleanly.
    bool save_bundle_sync(
        const llama_tokens & tokens,
        const uint8_t * main_data, size_t main_bytes,
        const uint8_t * drft_data, size_t drft_bytes,
        const CheckpointList * checkpoints = nullptr) {
        if (!active_.load(std::memory_order_acquire) || tokens.size() < min_tokens_ || !main_data || main_bytes == 0) {
            return false;
        }
        if (is_tokens_tainted(tokens)) {
            return false;
        }
        // MED 3: size-check BEFORE packing!
        const size_t est_bytes = estimate_bundle_bytes(main_bytes, drft_bytes, checkpoints);
        if (est_bytes > max_entry_bytes_) {
            ++spills_dropped_;
            return false;
        }

        std::shared_lock<std::shared_mutex> lc(lifecycle_mtx_);
        if (!active_.load(std::memory_order_acquire) || !seq_cache_) return false;

        std::vector<uint8_t> bundle;
        struct PackGuard {
            std::atomic<size_t> & counter;
            size_t bytes = 0;
            ~PackGuard() {
                if (bytes > 0) sub_clamped(counter, bytes);
            }
        } pack_guard{inflight_pack_bytes_, 0};

        try {
            std::vector<ggml_ssd::kv::SerializedCheckpointView> ck_views;
            if (checkpoints && !checkpoints->empty()) {
                ck_views.reserve(std::min<size_t>(checkpoints->size(), ggml_ssd::kv::kMaxBundleCheckpoints));
                for (const auto & ck : *checkpoints) {
                    if (!ck || ck->data_tgt.empty()) continue;
                    if (ck_views.size() >= ggml_ssd::kv::kMaxBundleCheckpoints) break;
                    ggml_ssd::kv::SerializedCheckpointView v{};
                    v.n_tokens = ck->n_tokens;
                    v.pos_min = static_cast<int32_t>(ck->pos_min);
                    v.pos_max = static_cast<int32_t>(ck->pos_max);
                    v.data_tgt = ck->data_tgt.data();
                    v.data_tgt_bytes = ck->data_tgt.size();
                    v.data_dft = ck->data_dft.empty() ? nullptr : ck->data_dft.data();
                    v.data_dft_bytes = ck->data_dft.size();
                    v.data_spec = ck->data_spec.empty() ? nullptr : ck->data_spec.data();
                    v.data_spec_bytes = ck->data_spec.size();
                    ck_views.push_back(v);
                }
            }

            if (!ggml_ssd::kv::pack_state_bundle(
                    main_data, main_bytes,
                    drft_data, drft_bytes,
                    bundle,
                    ck_views.empty() ? nullptr : &ck_views)) {
                return false;
            }
            pack_guard.bytes = bundle.size();
            inflight_pack_bytes_.fetch_add(pack_guard.bytes, std::memory_order_relaxed);
            if (bundle.size() > max_entry_bytes_) {
                ++spills_dropped_;
                return false;
            }
        } catch (const std::bad_alloc &) {
            ++spills_dropped_;
            SRV_WRN("%s", "MFlashKV: OOM while packing cold-spill bundle; entry dropped cleanly\n");
            return false;
        }

        // Disk I/O executes completely WITHOUT holding any tier-level write lock (HIGH 4)!
        const auto rc = seq_cache_->save_preserialized(tokens.data(), tokens.size(), bundle.data(), bundle.size(), nullptr);
        if (rc == ggml_ssd::kv::IoCode::Success) {
            ++saves_;
            catalog_dirty_.store(true, std::memory_order_relaxed);
            // HIGH 2: flush catalog after EVERY save so crashes never orphan plaintext chunks on disk
            maybe_flush_catalog(true);
            return true;
        }
        if (rc == ggml_ssd::kv::IoCode::BudgetExceeded) {
            if (!budget_warned_.exchange(true)) {
                SRV_WRN("%s", "MFlashKV: QLC write budget reached; cold spills paused until next window\n");
            }
        } else if (rc == ggml_ssd::kv::IoCode::CircuitOpen) {
            if (!circuit_warned_.exchange(true)) {
                SRV_WRN("%s", "MFlashKV: circuit breaker opened after consecutive I/O failures; saves disabled\n");
            }
        } else {
            SRV_WRN("MFlashKV: cold-spill save failed (%zu tokens, %zu bytes, code=%u)\n",
                    tokens.size(), bundle.size(), static_cast<unsigned>(rc));
        }
        return false;
    }

    // Capture a live slot (target + optional draft + checkpoints) and spill synchronously (opt-in shutdown only, F14).
    bool spill_slot_sync(
        int32_t slot_id,
        const server_tokens & tokens,
        const CheckpointList & checkpoints,
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
        size_t & remaining_budget_bytes) {
        if (!is_active() || !ctx_tgt || tokens.has_mtmd || tokens.size() < min_tokens_) {
            return false;
        }
        const size_t sz_main = llama_state_seq_get_size_ext(ctx_tgt, slot_id, 0);
        const size_t sz_drft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, slot_id, 0) : 0;
        const size_t total = estimate_bundle_bytes(sz_main, sz_drft, &checkpoints);
        if (sz_main == 0 || total > remaining_budget_bytes || total > max_entry_bytes_) {
            return false;
        }
        std::vector<uint8_t> main_buf;
        std::vector<uint8_t> drft_buf;
        try {
            main_buf.resize(sz_main);
            if (sz_drft > 0) drft_buf.resize(sz_drft);
        } catch (const std::bad_alloc &) {
            return false;
        }
        if (llama_state_seq_get_data_ext(ctx_tgt, main_buf.data(), sz_main, slot_id, 0) != sz_main) {
            return false;
        }
        if (sz_drft > 0 && llama_state_seq_get_data_ext(ctx_dft, drft_buf.data(), sz_drft, slot_id, 0) != sz_drft) {
            return false;
        }
        const bool ok = save_bundle_sync(tokens.get_tokens(), main_buf.data(), sz_main, drft_buf.data(), sz_drft, &checkpoints);
        if (ok) {
            remaining_budget_bytes = (remaining_budget_bytes >= total) ? (remaining_budget_bytes - total) : 0;
        }
        return ok;
    }

    // Restore on RAM cache miss into ctx_tgt + optional ctx_dft + checkpoints, with F7 rollback on failure!
    // HIGH 4: acquires shared_lock only; never blocks on background spill disk writes!
    bool try_restore_slot(
        int32_t slot_id,
        const server_tokens & task_tokens,
        size_t cur_lcp,
        llama_context * ctx_tgt,
        llama_context * ctx_dft,
        int32_t max_checkpoints,
        llama_tokens & out_restored_prefix,
        CheckpointList & out_checkpoints,
        bool * out_slot_cleared = nullptr) {
        out_restored_prefix.clear();
        out_checkpoints.clear();
        if (out_slot_cleared) *out_slot_cleared = false;
        if (!active_.load(std::memory_order_acquire) || !ctx_tgt || task_tokens.has_mtmd || task_tokens.size() < min_tokens_) {
            return false;
        }
        const llama_tokens & toks = task_tokens.get_tokens();
        std::vector<uint8_t> bundle;
        ggml_ssd::kv::SeqRestoreResult res{};
        {
            std::shared_lock<std::shared_mutex> lc(lifecycle_mtx_);
            if (!active_.load(std::memory_order_acquire) || !seq_cache_) return false;
            res = seq_cache_->try_restore_raw(toks.data(), toks.size(), std::max(min_tokens_, cur_lcp + 1), bundle);
        }
        if (!res.hit || res.reused_tokens <= cur_lcp || res.reused_tokens > toks.size()) {
            ++misses_;
            return false;
        }

        const uint8_t * main_ptr = nullptr;
        size_t main_bytes = 0;
        const uint8_t * drft_ptr = nullptr;
        size_t drft_bytes = 0;
        std::vector<ggml_ssd::kv::SerializedCheckpointView> ck_views;
        if (!ggml_ssd::kv::unpack_state_bundle(
                bundle.data(), bundle.size(),
                main_ptr, main_bytes,
                drft_ptr, drft_bytes,
                &ck_views)) {
            ++misses_;
            return false;
        }

        auto rollback = [&]() {
            if (out_slot_cleared) *out_slot_cleared = true;
            if (auto * mem = llama_get_memory(ctx_tgt)) {
                (void) llama_memory_seq_rm(mem, slot_id, -1, -1);
            }
            if (ctx_dft) {
                if (auto * dmem = llama_get_memory(ctx_dft)) {
                    (void) llama_memory_seq_rm(dmem, slot_id, -1, -1);
                }
            }
        };

        const size_t n_main = llama_state_seq_set_data_ext(ctx_tgt, main_ptr, main_bytes, slot_id, 0);
        if (n_main != main_bytes) {
            rollback();
            ++misses_;
            SRV_WRN("MFlashKV: target restore failed on slot %d (got %zu/%zu); rolled back cleanly\n", slot_id, n_main, main_bytes);
            return false;
        }

        if (ctx_dft) {
            if (drft_bytes > 0) {
                const size_t n_drft = llama_state_seq_set_data_ext(ctx_dft, drft_ptr, drft_bytes, slot_id, 0);
                if (n_drft != drft_bytes) {
                    rollback();
                    ++misses_;
                    SRV_WRN("MFlashKV: draft restore failed on slot %d (got %zu/%zu); rolled back cleanly\n", slot_id, n_drft, drft_bytes);
                    return false;
                }
            } else if (auto * dmem = llama_get_memory(ctx_dft)) {
                (void) llama_memory_seq_rm(dmem, slot_id, -1, -1);
            }
        }

        if (max_checkpoints > 0 && !ck_views.empty()) {
            try {
                for (const auto & v : ck_views) {
                    auto ck = std::make_shared<common_prompt_checkpoint>();
                    ck->id_task  = -1;
                    ck->n_tokens = v.n_tokens;
                    ck->pos_min  = static_cast<llama_pos>(v.pos_min);
                    ck->pos_max  = static_cast<llama_pos>(v.pos_max);
                    ck->data_tgt.assign(v.data_tgt, v.data_tgt + v.data_tgt_bytes);
                    if (v.data_dft && v.data_dft_bytes > 0) {
                        ck->data_dft.assign(v.data_dft, v.data_dft + v.data_dft_bytes);
                    }
                    if (v.data_spec && v.data_spec_bytes > 0) {
                        ck->data_spec.assign(v.data_spec, v.data_spec + v.data_spec_bytes);
                    }
                    out_checkpoints.push_back(std::move(ck));
                    if (out_checkpoints.size() > static_cast<size_t>(max_checkpoints)) {
                        out_checkpoints.pop_front();
                    }
                }
            } catch (const std::bad_alloc &) {
                out_checkpoints.clear();
            }
        }

        out_restored_prefix.assign(toks.begin(), toks.begin() + static_cast<ptrdiff_t>(res.reused_tokens));
        ++hits_;
        tokens_reused_ += res.reused_tokens;
        return true;
    }

    // Drain async spill queue without closing (useful in tests and before opt-in shutdown flush).
    void drain_spills() {
        std::unique_lock<std::mutex> lk(spill_mtx_);
        spill_drain_cv_.wait(lk, [&] { return spill_q_.empty() && !spill_busy_; });
    }

    // HIGH 2 + HIGH 3 (F4): actively sweep expired TTL entries in this model AND all dormant model subdirs under --ssd-kv-dir.
    size_t sweep_expired_now() {
        size_t n = 0;
        std::string base_dir;
        std::string own_sub;
        int64_t ttl_s = 0;
        {
            std::shared_lock<std::shared_mutex> lc(lifecycle_mtx_);
            if (!active_.load(std::memory_order_acquire) || !bridge_) return 0;
            n = bridge_->sweep_expired();
            if (n > 0) {
                flush_catalog_now_locked_shared();
            }
            base_dir = cfg_.dir;
            own_sub = sub_dir_;
            ttl_s = cfg_.ttl_sec;
        }
        if (ttl_s > 0 && !base_dir.empty()) {
            n += sweep_other_subdirs_on_disk(base_dir, own_sub, ttl_s, current_unix_s());
        }
        return n;
    }

    // HIGH 2 + MED 6: purge this model's disk state (and, when include_other_subdirs=true, all dormant sibling subdirs).
    bool purge_all(size_t * out_subdirs_purged = nullptr, bool include_other_subdirs = true) {
        if (out_subdirs_purged) *out_subdirs_purged = 0;
        if (!active_.load(std::memory_order_acquire)) return false;
        // Clear pending queue first so queued spills are not written right after wipe!
        {
            std::unique_lock<std::mutex> lk(spill_mtx_);
            spill_q_.clear();
            queued_bytes_.store(0, std::memory_order_relaxed);
            spill_drain_cv_.wait(lk, [&] { return !spill_busy_; });
        }
        bool ok = true;
        std::string base_dir;
        std::string own_sub;
        {
            std::unique_lock<std::shared_mutex> ul(lifecycle_mtx_);
            if (!active_.load(std::memory_order_acquire)) return false;
            if (bridge_) bridge_->purge_all(cat_path_);
            if (slab_.purge_and_retruncate() != 0) ok = false;
            catalog_dirty_.store(false, std::memory_order_relaxed);
            base_dir = cfg_.dir;
            own_sub = sub_dir_;
        }
        {
            std::lock_guard<std::mutex> tlk(taint_mtx_);
            tainted_by_len_.clear();
            taint_lru_.clear();
        }
        size_t other_purged = 0;
        if (include_other_subdirs && !base_dir.empty()) {
            if (!purge_all_subdirs_on_disk(base_dir, own_sub, &other_purged)) {
                ok = false;
            }
        }
        if (out_subdirs_purged) *out_subdirs_purged = 1 + other_purged;
        return ok;
    }

    void shutdown() {
        if (!active_.load(std::memory_order_acquire) && !spill_worker_.joinable()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(spill_mtx_);
            spill_stop_ = true;
            // LOW 4: when shutdown spill is OFF, drop remaining queued items immediately instead of stalling shutdown!
            if (!cfg_.spill_on_shutdown) {
                if (!spill_q_.empty()) {
                    spills_dropped_.fetch_add(spill_q_.size(), std::memory_order_relaxed);
                    spill_q_.clear();
                    queued_bytes_.store(0, std::memory_order_relaxed);
                }
            }
        }
        spill_cv_.notify_all();
        if (spill_worker_.joinable()) {
            spill_worker_.join();
        }
        ggml_ssd::kv::CheckpointStats bst{};
        {
            std::unique_lock<std::shared_mutex> ul(lifecycle_mtx_);
            if (bridge_ && !cat_path_.empty() && catalog_dirty_.load(std::memory_order_relaxed)) {
                std::lock_guard<std::mutex> clk(cat_mtx_);
                (void) bridge_->save_catalog(cat_path_);
                catalog_dirty_.store(false, std::memory_order_relaxed);
            }
            if (bridge_) bst = bridge_->stats();
            active_.store(false, std::memory_order_release);
            seq_cache_.reset();
            bridge_.reset();
            store_.reset();
            slab_.close();
        }
        SRV_INF("MFlashKV cold-spill tier closed (saves=%llu deduped=%llu budget_skipped=%llu dropped=%llu hits=%llu misses=%llu tokens_reused=%llu written=%.2f MiB)\n",
                static_cast<unsigned long long>(saves_.load()),
                static_cast<unsigned long long>(bst.saves_deduped),
                static_cast<unsigned long long>(bst.saves_budget_skipped),
                static_cast<unsigned long long>(spills_dropped_.load()),
                static_cast<unsigned long long>(hits_.load()),
                static_cast<unsigned long long>(misses_.load()),
                static_cast<unsigned long long>(tokens_reused_.load()),
                bst.bytes_written_total / (1024.0 * 1024.0));
    }

    ~server_ssd_kv_tier() {
        shutdown();
    }

private:
    static constexpr size_t kMaxSpillQueue = 4;

    struct SpillItem {
        llama_tokens tokens;
        common_state_data main_state;
        common_state_data drft_state;
        CheckpointList checkpoints;
        size_t est_bytes = 0;
    };

    static void sub_clamped(std::atomic<size_t> & counter, size_t delta) noexcept {
        size_t cur = counter.load(std::memory_order_relaxed);
        while (true) {
            const size_t next = (cur >= delta) ? (cur - delta) : 0;
            if (counter.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
                return;
            }
        }
    }

    static int64_t now_steady_s() noexcept {
        using namespace std::chrono;
        return duration_cast<seconds>(steady_clock::now().time_since_epoch()).count();
    }

    int64_t current_unix_s() const noexcept {
        if (cfg_.now_unix_s) return cfg_.now_unix_s();
        using namespace std::chrono;
        return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
    }

    void flush_catalog_now_locked_shared() {
        std::lock_guard<std::mutex> clk(cat_mtx_);
        if (!bridge_ || cat_path_.empty()) return;
        if (bridge_->save_catalog(cat_path_)) {
            catalog_dirty_.store(false, std::memory_order_relaxed);
            last_catalog_flush_s_ = now_steady_s();
        }
    }

    void maybe_flush_catalog(bool force) {
        std::lock_guard<std::mutex> clk(cat_mtx_);
        if (!bridge_ || cat_path_.empty()) return;
        const int64_t now = now_steady_s();
        if (force || (catalog_dirty_.load(std::memory_order_relaxed) && (now - last_catalog_flush_s_) >= cfg_.catalog_flush_interval_s)) {
            if (bridge_->save_catalog(cat_path_)) {
                catalog_dirty_.store(false, std::memory_order_relaxed);
                last_catalog_flush_s_ = now;
            }
        }
    }

    void spill_loop() {
        const auto sweep_wait = std::chrono::seconds(std::max<int64_t>(1, cfg_.sweep_interval_s));
        while (true) {
            SpillItem item;
            bool have_item = false;
            {
                std::unique_lock<std::mutex> lk(spill_mtx_);
                spill_cv_.wait_for(lk, sweep_wait, [&] { return spill_stop_ || !spill_q_.empty(); });
                if (!spill_q_.empty()) {
                    item = std::move(spill_q_.front());
                    spill_q_.pop_front();
                    inflight_tokens_ = item.tokens;
                    spill_busy_ = true;
                    have_item = true;
                } else if (spill_stop_) {
                    break;
                }
            }
            if (!have_item) {
                // HIGH 3 (F4) + LOW 5: periodic TTL/orphan sweep even when idle, catching bad_alloc cleanly!
                try {
                    (void) sweep_expired_now();
                } catch (const std::bad_alloc &) {
                    SRV_WRN("%s", "MFlashKV: OOM during idle TTL/orphan sweep; skipped cleanly\n");
                }
                continue;
            }
            // LOW 3: catch bad_alloc so writer thread never terminates the server
            try {
                (void) save_bundle_sync(
                    item.tokens,
                    item.main_state.data(), item.main_state.size(),
                    item.drft_state.data(), item.drft_state.size(),
                    item.checkpoints.empty() ? nullptr : &item.checkpoints);
            } catch (const std::bad_alloc &) {
                ++spills_dropped_;
                SRV_WRN("%s", "MFlashKV: OOM in background cold-spill writer; entry dropped cleanly\n");
            }
            sub_clamped(queued_bytes_, item.est_bytes);
            {
                std::lock_guard<std::mutex> lk(spill_mtx_);
                inflight_tokens_.clear();
                spill_busy_ = false;
            }
            spill_drain_cv_.notify_all();
        }
    }

    Config cfg_{};
    ggml_ssd::kv::MFlashKvSlab slab_;
    std::unique_ptr<ggml_ssd::kv::KvPrefixStore> store_;
    std::unique_ptr<ggml_ssd::kv::MFlashKvCheckpointBridge> bridge_;
    std::unique_ptr<ggml_ssd::kv::MFlashKvSeqCache> seq_cache_;
    ggml_ssd::kv::CacheSignature sig_{};
    std::string sub_dir_;
    std::string slab_path_;
    std::string cat_path_;
    std::string budget_path_;
    size_t min_tokens_ = 256;
    uint64_t max_entry_bytes_ = 2048ULL * 1024ULL * 1024ULL;
    size_t max_queue_bytes_ = 0;
    std::atomic<bool> active_{false};

    // HIGH 4: shared_mutex allows concurrent reads and writes without blocking on disk I/O;
    // unique_lock is taken ONLY during shutdown() and purge_all().
    std::shared_mutex lifecycle_mtx_;

    std::mutex spill_mtx_;
    std::condition_variable spill_cv_;
    std::condition_variable spill_drain_cv_;
    std::deque<SpillItem> spill_q_;
    llama_tokens inflight_tokens_;
    bool spill_stop_ = false;
    bool spill_busy_ = false;
    std::thread spill_worker_;

    std::mutex cat_mtx_;
    std::atomic<bool> catalog_dirty_{false};
    int64_t last_catalog_flush_s_ = 0;

    std::atomic<size_t> queued_bytes_{0};
    std::atomic<size_t> inflight_pack_bytes_{0};

    std::atomic<uint64_t> saves_{0};
    std::atomic<uint64_t> spills_dropped_{0};
    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
    std::atomic<uint64_t> tokens_reused_{0};
    std::atomic<uint64_t> no_persist_erases_{0};
    static constexpr size_t kMaxTaintedPrefixes = 1024;
    using TaintLruList = std::list<std::pair<size_t, ggml_ssd::kv::PrefixKey>>;
    mutable std::mutex taint_mtx_;
    TaintLruList taint_lru_; // front = MRU, back = LRU
    std::map<size_t, std::unordered_map<ggml_ssd::kv::PrefixKey, TaintLruList::iterator, ggml_ssd::kv::Sha256DigestHash>> tainted_by_len_;

    std::atomic<bool> budget_warned_{false};
    std::atomic<bool> circuit_warned_{false};
};
