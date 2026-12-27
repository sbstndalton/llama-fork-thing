// SPDX-License-Identifier: MIT
// Comprehensive MIT unit test & T2-S23 regression suite for MFlashKV cold-spill tier.
// Covers all 14 T2-S23 findings (F1-F14) and probes p1-p8 under plain Release and ASan+UBSan.

#include "kv_checkpoint_bridge.h"
#include "kv_prefix_index.h"
#include "mflashkv_slab.h"
#include "seq_cache_adapter.h"
#include "sha256_util.h"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <atomic>
#include <thread>
#include <vector>

using namespace ggml_ssd::kv;

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
    } \
} while (0)

static std::string make_temp_dir(const char * tag) {
    std::string tmpl = std::string("/tmp/mflashkv_") + tag + "_XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char * res = ::mkdtemp(buf.data());
    CHECK(res != nullptr);
    return res ? std::string(res) : std::string();
}

static void remove_tree(const std::string & p) {
    if (p.empty()) return;
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
}

static CacheSignature make_base_sig() {
    CacheSignature s{};
    s.model_sha256 = Sha256::hash("model-weights-v1", 16);
    s.draft_sha256 = Sha256::hash("draft-weights-v1", 16);
    s.kv_type_k = 1;
    s.kv_type_v = 1;
    s.n_layer = 48;
    s.n_embd = 4096;
    s.n_head = 32;
    s.n_head_kv = 8;
    s.n_ctx = 32768;
    s.n_seq_max = 1;
    s.n_swa = 0;
    s.rope_scaling_type = 0;
    s.rope_freq_base_bits = CacheSignature::float_bits(1000000.0f);
    s.rope_freq_scale_bits = CacheSignature::float_bits(1.0f);
    s.yarn_ext_factor_bits = CacheSignature::float_bits(-1.0f);
    s.yarn_attn_factor_bits = CacheSignature::float_bits(1.0f);
    s.yarn_beta_fast_bits = CacheSignature::float_bits(32.0f);
    s.yarn_beta_slow_bits = CacheSignature::float_bits(1.0f);
    s.flags = CacheSignature::pack_flags(false, false, true, true);
    s.state_format_version = kStateFormatVersion;
    return s;
}

static std::string to_hex(const Sha256Digest & d) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : d) {
        out.push_back(hex[b >> 4]);
        out.push_back(hex[b & 0xf]);
    }
    return out;
}

static std::vector<int32_t> make_tokens(size_t n, int32_t seed = 100) {
    std::vector<int32_t> t(n);
    for (size_t i = 0; i < n; ++i) t[i] = seed + static_cast<int32_t>(i * 7 + 3);
    return t;
}

static std::vector<uint8_t> make_payload(size_t n, uint8_t seed = 0x5a) {
    std::vector<uint8_t> b(n);
    for (size_t i = 0; i < n; ++i) b[i] = static_cast<uint8_t>((i * 131 + seed) & 0xffu);
    return b;
}

// 1. NIST FIPS-180-4 SHA-256 vectors + CRC32C check
static void test_sha256_and_crc32c() {
    CHECK(to_hex(Sha256::hash("", 0)) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(to_hex(Sha256::hash("abc", 3)) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const char * msg2 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(to_hex(Sha256::hash(msg2, std::strlen(msg2))) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    const uint8_t check_str[9] = {'1','2','3','4','5','6','7','8','9'};
    CHECK(compute_crc32c(check_str, 9) == 0xe3069283u);
}

// 2. F1: every signature field is bound and invalidates catalog/restore when mutated
static void test_f1_signature_field_sensitivity() {
    const std::string dir = make_temp_dir("f1");
    const std::string slab_path = dir + "/mflashkv.slab";
    const std::string cat_path  = dir + "/mflashkv.catalog";

    const CacheSignature base = make_base_sig();
    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 128;
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;

    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);

    PrefixStoreConfig pcfg{};
    pcfg.pages_per_chunk = 4;
    pcfg.sig = base;
    KvPrefixStore store(slab, pcfg);

    CheckpointBridgeConfig bcfg{};
    bcfg.sig = base;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    MFlashKvCheckpointBridge bridge(store, bcfg);

    auto toks = make_tokens(256);
    auto payload = make_payload(20000);
    PrefixKey key{};
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), payload.data(), payload.size(), &key) == IoCode::Success);
    CHECK(bridge.save_catalog(cat_path));

    // Matching signature loads cleanly and restores bit-identically
    {
        KvPrefixStore store_ok(slab, pcfg);
        MFlashKvCheckpointBridge b_ok(store_ok, bcfg);
        CHECK(b_ok.load_catalog(cat_path, base) == true);
        std::vector<uint8_t> restored;
        CHECK(b_ok.restore_checkpoint(key, base, restored) == IoCode::Success);
        CHECK(restored == payload);
    }

    // Mutate each field one by one: load_catalog must reject every single one AND zero slab on reset (HIGH 2)!
    auto check_mutated = [&](auto mutator) {
        CacheSignature m = base;
        mutator(m);
        CHECK(m != base);
        std::vector<uint8_t> out;
        CHECK(bridge.restore_checkpoint(key, m, out) == IoCode::SigMismatch);
        KvPrefixStore store2(slab, PrefixStoreConfig{256, 4, m});
        CheckpointBridgeConfig bcfg2 = bcfg;
        bcfg2.sig = m;
        MFlashKvCheckpointBridge b2(store2, bcfg2);
        CHECK(b2.load_catalog(cat_path, m) == false);
    };

    check_mutated([](CacheSignature & s) { s.model_sha256[0] ^= 1u; });
    // After the first mismatch reset_all, slab bytes on disk MUST be zeroed (HIGH 2)!
    {
        std::vector<uint8_t> raw(128 * kBlockBytes, 0xFF);
        int fd = ::open(slab_path.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        const ssize_t nr = ::pread(fd, raw.data(), raw.size(), 0);
        ::close(fd);
        CHECK(nr == static_cast<ssize_t>(raw.size()));
        bool all_zero = true;
        for (uint8_t b : raw) if (b != 0) { all_zero = false; break; }
        CHECK(all_zero);
    }
    check_mutated([](CacheSignature & s) { s.draft_sha256[0] ^= 1u; });
    check_mutated([](CacheSignature & s) { s.kv_type_k += 1; });
    check_mutated([](CacheSignature & s) { s.kv_type_v += 1; });
    check_mutated([](CacheSignature & s) { s.n_layer += 1; });
    check_mutated([](CacheSignature & s) { s.n_embd += 64; });
    check_mutated([](CacheSignature & s) { s.n_head += 1; });
    check_mutated([](CacheSignature & s) { s.n_head_kv += 1; });
    check_mutated([](CacheSignature & s) { s.n_ctx += 1024; });
    check_mutated([](CacheSignature & s) { s.n_seq_max += 1; });
    check_mutated([](CacheSignature & s) { s.n_swa += 128; });
    check_mutated([](CacheSignature & s) { s.rope_scaling_type += 1; });
    check_mutated([](CacheSignature & s) { s.rope_freq_base_bits = CacheSignature::float_bits(500000.0f); });
    check_mutated([](CacheSignature & s) { s.rope_freq_scale_bits = CacheSignature::float_bits(2.0f); });
    check_mutated([](CacheSignature & s) { s.yarn_ext_factor_bits = CacheSignature::float_bits(1.0f); });
    check_mutated([](CacheSignature & s) { s.yarn_attn_factor_bits = CacheSignature::float_bits(1.5f); });
    check_mutated([](CacheSignature & s) { s.yarn_beta_fast_bits = CacheSignature::float_bits(64.0f); });
    check_mutated([](CacheSignature & s) { s.yarn_beta_slow_bits = CacheSignature::float_bits(2.0f); });
    check_mutated([](CacheSignature & s) { s.flags ^= 1u; }); // kv_unified
    check_mutated([](CacheSignature & s) { s.flags ^= 2u; }); // swa_full
    check_mutated([](CacheSignature & s) { s.flags ^= 4u; }); // flash_attn
    check_mutated([](CacheSignature & s) { s.flags ^= 8u; }); // has_draft
    check_mutated([](CacheSignature & s) { s.state_format_version += 1; });

    slab.close();
    remove_tree(dir);
}

// 3. F2 (probe p1): forged payload_bytes with valid footer CRC must be rejected (no heap overflow!)
static void test_f2_probe_p1_forged_payload_bytes() {
    const std::string dir = make_temp_dir("f2");
    const std::string slab_path = dir + "/mflashkv.slab";
    const std::string cat_path  = dir + "/mflashkv.catalog";

    const CacheSignature sig = make_base_sig();
    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 128;
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;

    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);

    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig});
    CheckpointBridgeConfig bcfg{};
    bcfg.sig = sig;
    bcfg.max_payload_bytes = 128 * 1024;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    MFlashKvCheckpointBridge bridge(store, bcfg);

    // Payload exceeding max_payload_bytes rejected at bridge level
    auto too_big = make_payload(128 * 1024 + 1);
    auto toks = make_tokens(256);
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), too_big.data(), too_big.size()) == IoCode::AlignError);

    // Save valid 5-chunk (64 KiB + 123 B) checkpoint so payload_bytes is distinct from chunk-rounded bytes_written
    const uint64_t orig_sz = 64 * 1024 + 123;
    auto payload = make_payload(static_cast<size_t>(orig_sz));
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), payload.data(), payload.size()) == IoCode::Success);
    CHECK(bridge.save_catalog(cat_path));

    // Forge payload_bytes in catalog and re-seal footer CRC32C (exact probe p1)
    int fd = ::open(cat_path.c_str(), O_RDWR);
    CHECK(fd >= 0);
    struct stat st{};
    CHECK(::fstat(fd, &st) == 0);
    std::vector<uint8_t> raw(static_cast<size_t>(st.st_size));
    CHECK(::pread(fd, raw.data(), raw.size(), 0) == static_cast<ssize_t>(raw.size()));

    size_t match_off = 0;
    bool patched = false;
    for (size_t off = 160; off + 8 <= raw.size() - 4; ++off) {
        uint64_t v = 0;
        std::memcpy(&v, raw.data() + off, 8);
        if (v == orig_sz) {
            match_off = off;
            patched = true;
            break;
        }
    }
    CHECK(patched);

    // Case A: forged smaller payload_bytes (100 < 5 chunks) -> rejected with zero ASan error!
    {
        const uint64_t forged_small = 100;
        std::memcpy(raw.data() + match_off, &forged_small, 8);
        const uint32_t new_crc = compute_crc32c(raw.data(), raw.size() - 4);
        std::memcpy(raw.data() + raw.size() - 4, &new_crc, 4);
        CHECK(::pwrite(fd, raw.data(), raw.size(), 0) == static_cast<ssize_t>(raw.size()));

        KvPrefixStore store2(slab, PrefixStoreConfig{256, 4, sig});
        MFlashKvCheckpointBridge bridge2(store2, bcfg);
        CHECK(bridge2.load_catalog(cat_path, sig) == false);
        CHECK(bridge2.stats().active_checkpoints == 0);
    }

    // Case B: forged huge payload_bytes (1 PiB) -> rejected without bad_alloc/OOM!
    {
        const uint64_t forged_huge = 1ULL << 50;
        std::memcpy(raw.data() + match_off, &forged_huge, 8);
        const uint32_t new_crc = compute_crc32c(raw.data(), raw.size() - 4);
        std::memcpy(raw.data() + raw.size() - 4, &new_crc, 4);
        CHECK(::pwrite(fd, raw.data(), raw.size(), 0) == static_cast<ssize_t>(raw.size()));

        KvPrefixStore store3(slab, PrefixStoreConfig{256, 4, sig});
        MFlashKvCheckpointBridge bridge3(store3, bcfg);
        CHECK(bridge3.load_catalog(cat_path, sig) == false);
        CHECK(bridge3.stats().active_checkpoints == 0);
    }
    ::close(fd);

    slab.close();
    remove_tree(dir);
}

// 4. F3 (probe p2): symlinks never followed; directory 0700; slab/catalog/salt 0600
static void test_f3_probe_p2_symlinks_and_perms() {
    const std::string dir = make_temp_dir("f3");
    const std::string victim_dir = make_temp_dir("f3v");
    const std::string victim_path = victim_dir + "/victim.bin";

    // Create 1 MiB victim file
    {
        int vfd = ::open(victim_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        CHECK(vfd >= 0);
        CHECK(::ftruncate(vfd, 1024 * 1024) == 0);
        const char * marker = "DO_NOT_TOUCH_VICTIM";
        CHECK(::pwrite(vfd, marker, std::strlen(marker), 0) == static_cast<ssize_t>(std::strlen(marker)));
        ::close(vfd);
    }

    // Plant symlink at mflashkv.slab -> victim
    const std::string slab_path = dir + "/mflashkv.slab";
    CHECK(::symlink(victim_path.c_str(), slab_path.c_str()) == 0);

    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 16; // 64 KiB (smaller than 1 MiB victim)
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;

    MFlashKvSlab slab;
    CHECK(slab.open(scfg) < 0); // Must refuse symlink!

    // Victim must remain 1 MiB untouched!
    struct stat vst{};
    CHECK(::stat(victim_path.c_str(), &vst) == 0 && vst.st_size == 1024 * 1024);

    // Remove slab symlink and open cleanly
    CHECK(::unlink(slab_path.c_str()) == 0);
    CHECK(slab.open(scfg) == 0);

    // Plant symlink at catalog.tmp -> victim; save_catalog must unlink symlink & NOT touch victim
    const std::string cat_path = dir + "/mflashkv.catalog";
    const std::string tmp_path = cat_path + ".tmp";
    CHECK(::symlink(victim_path.c_str(), tmp_path.c_str()) == 0);

    const CacheSignature sig = make_base_sig();
    Sha256Digest salt{};
    CHECK(load_or_create_salt(dir, salt));
    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig});
    CheckpointBridgeConfig bcfg{};
    bcfg.sig = sig;
    bcfg.salt = salt;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    MFlashKvCheckpointBridge bridge(store, bcfg);
    CHECK(bridge.save_catalog(cat_path));

    // Victim still 1 MiB and untouched!
    CHECK(::stat(victim_path.c_str(), &vst) == 0 && vst.st_size == 1024 * 1024);

    // Verify modes: dir=0700, slab=0600, catalog=0600, salt=0600
    struct stat st{};
    CHECK(::stat(dir.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
    CHECK(::stat(slab_path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    CHECK(::stat(cat_path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    CHECK(::stat((dir + "/mflashkv.salt").c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);

    // Symlinked catalog rejected on load
    CHECK(::unlink(cat_path.c_str()) == 0);
    CHECK(::symlink(victim_path.c_str(), cat_path.c_str()) == 0);
    CHECK(bridge.load_catalog(cat_path, sig) == false);

    slab.close();
    remove_tree(dir);
    remove_tree(victim_dir);
}

// 5. F4 + F6: TTL expiration, purge_all, and salted 256-bit prefix keys
static void test_f4_f6_ttl_purge_and_salt() {
    const std::string dir = make_temp_dir("f4");
    const std::string slab_path = dir + "/mflashkv.slab";
    const std::string cat_path  = dir + "/mflashkv.catalog";

    int64_t fake_now = 1000000;
    const CacheSignature sig = make_base_sig();

    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 128;
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;

    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);

    Sha256Digest salt1 = Sha256::hash("salt-alpha", 10);
    Sha256Digest salt2 = Sha256::hash("salt-beta", 9);

    auto toks = make_tokens(512);
    CHECK(compute_salted_prefix_key(salt1, toks.data(), toks.size(), 256) !=
          compute_salted_prefix_key(salt2, toks.data(), toks.size(), 256));

    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig});
    CheckpointBridgeConfig bcfg{};
    bcfg.sig = sig;
    bcfg.salt = salt1;
    bcfg.ttl_sec = 60;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    bcfg.now_unix_s = [&]() { return fake_now; };
    MFlashKvCheckpointBridge bridge(store, bcfg);

    auto payload = make_payload(24000);
    PrefixKey key{};
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), payload.data(), payload.size(), &key) == IoCode::Success);
    CHECK(bridge.save_catalog(cat_path));

    // Still live at t+59
    fake_now += 59;
    CHECK(bridge.find_longest_prefix(toks.data(), toks.size(), sig).has_value());

    // Expired at t+61
    fake_now += 2;
    CHECK(!bridge.find_longest_prefix(toks.data(), toks.size(), sig).has_value());
    CHECK(bridge.stats().expired_evicted >= 1);

    // Reloading catalog when expired drops the entry immediately
    KvPrefixStore store2(slab, PrefixStoreConfig{256, 4, sig});
    MFlashKvCheckpointBridge bridge2(store2, bcfg);
    CHECK(bridge2.load_catalog(cat_path, sig) == true);
    CHECK(bridge2.stats().active_checkpoints == 0);

    // Re-save live and test purge_all
    CHECK(bridge2.save_checkpoint(toks.data(), toks.size(), payload.data(), payload.size(), &key) == IoCode::Success);
    CHECK(bridge2.save_catalog(cat_path));
    bridge2.purge_all(cat_path);
    CHECK(slab.purge_and_retruncate() == 0);
    CHECK(bridge2.stats().active_checkpoints == 0);
    CHECK(!std::filesystem::exists(cat_path));

    slab.close();
    remove_tree(dir);
}

// 6. F5 (probe p3): dedupe writes 0 bytes on repeat + persistent hourly/daily QLC write budget
static void test_f5_probe_p3_dedupe_and_budget() {
    const std::string dir = make_temp_dir("f5");
    const std::string slab_path = dir + "/mflashkv.slab";
    const std::string cat_path  = dir + "/mflashkv.catalog";

    int64_t fake_now = 2000000;
    const CacheSignature sig = make_base_sig();

    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 256;
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;

    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);

    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig}); // 16 KiB chunks
    CheckpointBridgeConfig bcfg{};
    bcfg.sig = sig;
    bcfg.max_write_bytes_per_hour = 64 * 1024; // 64 KiB/h
    bcfg.max_write_bytes_per_day  = 128 * 1024; // 128 KiB/day
    bcfg.now_unix_s = [&]() { return fake_now; };
    MFlashKvCheckpointBridge bridge(store, bcfg);

    // Exact probe p3: saving identical 64 KiB state 4 times must write ONLY ONCE
    auto t1 = make_tokens(256, 1);
    auto p1 = make_payload(64 * 1024, 1);
    for (int i = 0; i < 4; ++i) {
        CHECK(bridge.save_checkpoint(t1.data(), t1.size(), p1.data(), p1.size()) == IoCode::Success);
    }
    auto st = bridge.stats();
    CHECK(st.saves_ok == 1);
    CHECK(st.saves_deduped == 3);
    CHECK(st.bytes_written_total == 64 * 1024);

    // Hourly budget now full (64/64 KiB): second distinct save must be skipped!
    auto t2 = make_tokens(256, 2000);
    auto p2 = make_payload(64 * 1024, 2);
    CHECK(bridge.save_checkpoint(t2.data(), t2.size(), p2.data(), p2.size()) == IoCode::BudgetExceeded);
    CHECK(bridge.stats().saves_budget_skipped == 1);

    // Budget persists across catalog save & reload!
    CHECK(bridge.save_catalog(cat_path));
    KvPrefixStore store2(slab, PrefixStoreConfig{256, 4, sig});
    MFlashKvCheckpointBridge bridge2(store2, bcfg);
    CHECK(bridge2.load_catalog(cat_path, sig) == true);
    CHECK(bridge2.save_checkpoint(t2.data(), t2.size(), p2.data(), p2.size()) == IoCode::BudgetExceeded);

    // Advance 3601s: hourly window resets, daily still has 64 KiB left -> succeeds!
    fake_now += 3601;
    CHECK(bridge2.save_checkpoint(t2.data(), t2.size(), p2.data(), p2.size()) == IoCode::Success);

    // Advance another 3601s: hourly resets again, but daily is now 128/128 KiB -> blocked!
    fake_now += 3601;
    auto t3 = make_tokens(256, 4000);
    auto p3 = make_payload(64 * 1024, 3);
    CHECK(bridge2.save_checkpoint(t3.data(), t3.size(), p3.data(), p3.size()) == IoCode::BudgetExceeded);

    // Advance 86401s: daily window resets -> succeeds!
    fake_now += 86401;
    CHECK(bridge2.save_checkpoint(t3.data(), t3.size(), p3.data(), p3.size()) == IoCode::Success);

    slab.close();
    remove_tree(dir);
}

// 7. F7 + F10: state bundle framing (target + draft) + rollback callback on failed restore
static void test_f7_f10_bundle_and_rollback() {
    auto main_d = make_payload(12345, 0x11);
    auto drft_d = make_payload(4321,  0x22);
    std::vector<uint8_t> bundle;
    CHECK(pack_state_bundle(main_d.data(), main_d.size(), drft_d.data(), drft_d.size(), bundle));

    const uint8_t * om = nullptr; size_t oml = 0;
    const uint8_t * od = nullptr; size_t odl = 0;
    CHECK(unpack_state_bundle(bundle.data(), bundle.size(), om, oml, od, odl));
    CHECK(oml == main_d.size() && std::memcmp(om, main_d.data(), oml) == 0);
    CHECK(odl == drft_d.size() && std::memcmp(od, drft_d.data(), odl) == 0);

    // Corrupt magic rejected
    bundle[0] ^= 0xffu;
    CHECK(!unpack_state_bundle(bundle.data(), bundle.size(), om, oml, od, odl));
    bundle[0] ^= 0xffu;

    // Bundle v2 with recurrent/SWA checkpoints roundtrip + truncation rejection
    auto ck_tgt = make_payload(1024, 0x33);
    auto ck_dft = make_payload(256,  0x44);
    auto ck_spc = make_payload(64,   0x55);
    std::vector<SerializedCheckpointView> cks_in;
    cks_in.push_back(SerializedCheckpointView{
        250, 0, 249,
        ck_tgt.data(), ck_tgt.size(),
        ck_dft.data(), ck_dft.size(),
        ck_spc.data(), ck_spc.size(),
    });
    std::vector<uint8_t> bundle2;
    CHECK(pack_state_bundle(main_d.data(), main_d.size(), drft_d.data(), drft_d.size(), bundle2, &cks_in));
    std::vector<SerializedCheckpointView> cks_out;
    CHECK(unpack_state_bundle(bundle2.data(), bundle2.size(), om, oml, od, odl, &cks_out));
    CHECK(cks_out.size() == 1);
    CHECK(cks_out[0].n_tokens == 250 && cks_out[0].pos_min == 0 && cks_out[0].pos_max == 249);
    CHECK(cks_out[0].data_tgt_bytes == ck_tgt.size() && std::memcmp(cks_out[0].data_tgt, ck_tgt.data(), ck_tgt.size()) == 0);
    CHECK(cks_out[0].data_dft_bytes == ck_dft.size() && std::memcmp(cks_out[0].data_dft, ck_dft.data(), ck_dft.size()) == 0);
    CHECK(cks_out[0].data_spec_bytes == ck_spc.size() && std::memcmp(cks_out[0].data_spec, ck_spc.data(), ck_spc.size()) == 0);
    // Truncated bundle rejected
    CHECK(!unpack_state_bundle(bundle2.data(), bundle2.size() - 1, om, oml, od, odl, &cks_out));

    // Test rollback_slot called on short set_state_data
    const std::string dir = make_temp_dir("f7");
    const CacheSignature sig = make_base_sig();
    SlabConfig scfg{};
    scfg.path = dir + "/mflashkv.slab";
    scfg.total_blocks = 128;
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;
    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);
    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig});
    CheckpointBridgeConfig bcfg{};
    bcfg.sig = sig;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    MFlashKvCheckpointBridge bridge(store, bcfg);
    MFlashKvSeqCache adapter(bridge, SeqCacheConfig{256, 1024 * 1024, sig});

    auto toks = make_tokens(256);
    CHECK(adapter.save_preserialized(toks.data(), toks.size(), bundle.data(), bundle.size()) == IoCode::Success);

    bool rolled_back = false;
    SeqStateCallbacks cbs{};
    cbs.set_state_data = [](int32_t, const uint8_t *, size_t n) { return n / 2; }; // simulate failure!
    cbs.rollback_slot  = [&](int32_t) { rolled_back = true; };

    auto res = adapter.try_restore_slot_prefix(0, toks.data(), toks.size(), cbs);
    CHECK(!res.hit && res.code == IoCode::IoError);
    CHECK(rolled_back == true);

    slab.close();
    remove_tree(dir);
}

// 8. F8 (probe p5): exclusive flock prevents two instances clobbering one slab
static void test_f8_probe_p5_flock_exclusion() {
    const std::string dir = make_temp_dir("f8");
    SlabConfig scfg{};
    scfg.path = dir + "/mflashkv.slab";
    scfg.total_blocks = 64;
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;
    scfg.require_exclusive_lock = true;

    MFlashKvSlab s1, s2;
    CHECK(s1.open(scfg) == 0);
    CHECK(s2.open(scfg) == -EBUSY); // Second instance cleanly rejected!
    s1.close();
    CHECK(s2.open(scfg) == 0);      // Succeeds once first releases lock
    s2.close();
    remove_tree(dir);
}

// 9. F9 + F12: circuit breaker on repeated I/O errors + closed-slab slot recovery + stale .tmp cleanup
static void test_f9_f12_circuit_breaker_and_cleanup() {
    const std::string dir = make_temp_dir("f9");
    const std::string slab_path = dir + "/mflashkv.slab";
    const std::string cat_path  = dir + "/mflashkv.catalog";
    const std::string tmp_path  = cat_path + ".tmp";

    // Plant stale .tmp file
    {
        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT, 0600);
        CHECK(fd >= 0);
        ::close(fd);
    }

    const CacheSignature sig = make_base_sig();
    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 64;
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;

    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);
    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig});
    CheckpointBridgeConfig bcfg{};
    bcfg.sig = sig;
    bcfg.max_consecutive_errors = 3;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    MFlashKvCheckpointBridge bridge(store, bcfg);

    // load_catalog cleans stale .tmp even when catalog doesn't exist
    CHECK(bridge.load_catalog(cat_path, sig) == false);
    CHECK(!std::filesystem::exists(tmp_path));

    // Close slab to force I/O failures and verify F12 slot recovery + F9 circuit breaker
    slab.close();
    auto toks = make_tokens(256);
    auto payload = make_payload(16384);
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), payload.data(), payload.size()) == IoCode::IoError);
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), payload.data(), payload.size()) == IoCode::IoError);
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), payload.data(), payload.size()) == IoCode::IoError);
    CHECK(bridge.stats().circuit_open == true);
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), payload.data(), payload.size()) == IoCode::CircuitOpen);
    CHECK(store.active_chunks() == 0);

    // F9 (probe p8): direct_io=true + prefer_io_uring=true succeeds natively OR via buffered/preadv fallback
    {
        const std::string dio_dir = make_temp_dir("f9dio");
        SlabConfig dcfg{};
        dcfg.path = dio_dir + "/mflashkv.slab";
        dcfg.total_blocks = 128;
        dcfg.direct_io = true;
        dcfg.allow_buffered_fallback = true;
        dcfg.prefer_io_uring = true;
        dcfg.min_free_margin_bytes = 0;

        MFlashKvSlab dslab;
        CHECK(dslab.open(dcfg) == 0);
        KvPrefixStore dstore(dslab, PrefixStoreConfig{256, 4, sig});
        CheckpointBridgeConfig dbcfg{};
        dbcfg.sig = sig;
        dbcfg.max_write_bytes_per_hour = 0;
        dbcfg.max_write_bytes_per_day = 0;
        MFlashKvCheckpointBridge dbridge(dstore, dbcfg);

        auto dtoks = make_tokens(256, 777);
        auto dpay = make_payload(64 * 1024, 0x99);
        PrefixKey dkey{};
        CHECK(dbridge.save_checkpoint(dtoks.data(), dtoks.size(), dpay.data(), dpay.size(), &dkey) == IoCode::Success);
        std::vector<uint8_t> drestored;
        CHECK(dbridge.restore_checkpoint(dkey, sig, drestored) == IoCode::Success);
        CHECK(drestored == dpay);
        dslab.close();
        remove_tree(dio_dir);
    }

    remove_tree(dir);
}

// 10. HIGH 1: unaligned extended-prompt prefix lookup (save 1000, query 1500 -> hits 1000; save 1300 -> hits 1300)
static void test_high1_unaligned_extended_prefix() {
    const std::string dir = make_temp_dir("h1");
    const std::string slab_path = dir + "/mflashkv.slab";
    const std::string cat_path  = dir + "/mflashkv.catalog";
    const CacheSignature sig = make_base_sig();

    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 256;
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;
    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);

    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig});
    CheckpointBridgeConfig bcfg{};
    bcfg.block_tokens = 256;
    bcfg.sig = sig;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    MFlashKvCheckpointBridge bridge(store, bcfg);

    auto full_1500 = make_tokens(1500, 4000);
    auto pay_1000  = make_payload(32 * 1024 + 77, 0x5A);
    auto pay_1300  = make_payload(40 * 1024 + 33, 0x6B);

    // Save 1000 tokens (3*256 + 232 unaligned tail), then query 1500-token extension -> MUST hit 1000!
    CHECK(bridge.save_checkpoint(full_1500.data(), 1000, pay_1000.data(), pay_1000.size()) == IoCode::Success);
    auto m1 = bridge.find_longest_prefix(full_1500.data(), 1500, sig);
    CHECK(m1.has_value());
    if (m1.has_value()) {
        CHECK(m1->matched_tokens == 1000);
        std::vector<uint8_t> got;
        CHECK(bridge.restore_checkpoint(m1->prefix_key, sig, got) == IoCode::Success);
        CHECK(got == pay_1000);
    }

    // Also save 1300 tokens (5*256 + 20 unaligned tail), query 1500 -> MUST prefer longest match (1300)!
    CHECK(bridge.save_checkpoint(full_1500.data(), 1300, pay_1300.data(), pay_1300.size()) == IoCode::Success);
    auto m2 = bridge.find_longest_prefix(full_1500.data(), 1500, sig);
    CHECK(m2.has_value() && m2->matched_tokens == 1300);

    // Persist and reload catalog -> unaligned lookup MUST still hit 1300!
    CHECK(bridge.save_catalog(cat_path));
    KvPrefixStore store2(slab, PrefixStoreConfig{256, 4, sig});
    MFlashKvCheckpointBridge bridge2(store2, bcfg);
    CHECK(bridge2.load_catalog(cat_path, sig));
    auto m3 = bridge2.find_longest_prefix(full_1500.data(), 1500, sig);
    CHECK(m3.has_value() && m3->matched_tokens == 1300);

    // Diverging token inside the tail (index 1050) -> falls back cleanly to 1000!
    auto div_1500 = full_1500;
    div_1500[1050] ^= 0x1234;
    auto m4 = bridge2.find_longest_prefix(div_1500.data(), 1500, sig);
    CHECK(m4.has_value() && m4->matched_tokens == 1000);

    slab.close();
    remove_tree(dir);
}

// 11. HIGH 3 (F4): TTL sweep & no_persist prefix erasure actually punch/zero slab bytes on disk!
static void test_high3_ttl_and_erase_wipe_slab_bytes() {
    const std::string dir = make_temp_dir("h3");
    const std::string slab_path = dir + "/mflashkv.slab";
    const CacheSignature sig = make_base_sig();

    int64_t fake_now = 50000;
    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 128;
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;
    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);

    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig});
    CheckpointBridgeConfig bcfg{};
    bcfg.sig = sig;
    bcfg.ttl_sec = 300;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    bcfg.now_unix_s = [&]() { return fake_now; };
    MFlashKvCheckpointBridge bridge(store, bcfg);

    auto t1 = make_tokens(300, 111);
    std::vector<uint8_t> secret_pay(32 * 1024, 0xA5);
    CHECK(bridge.save_checkpoint(t1.data(), t1.size(), secret_pay.data(), secret_pay.size()) == IoCode::Success);
    CHECK(store.active_chunks() == 2);
    auto exported = store.export_chunks_lru_order();
    CHECK(exported.size() == 2);
    const uint64_t blk0 = exported[0].start_block;

    auto read_slab_block = [&](uint64_t blk) {
        std::vector<uint8_t> b(kBlockBytes, 0xFF);
        int rfd = ::open(slab_path.c_str(), O_RDONLY);
        if (rfd >= 0) {
            const ssize_t rr = ::pread(rfd, b.data(), b.size(), static_cast<off_t>(blk * kBlockBytes)); CHECK(rr == static_cast<ssize_t>(b.size()));
            ::close(rfd);
        }
        return b;
    };
    auto before_blk = read_slab_block(blk0);
    CHECK(before_blk[0] == 0xA5 && before_blk[100] == 0xA5);

    fake_now += 400;
    CHECK(bridge.sweep_expired() == 1);
    CHECK(store.active_chunks() == 0);
    auto after_blk = read_slab_block(blk0);
    bool all_zero = true;
    for (uint8_t v : after_blk) if (v != 0) { all_zero = false; break; }
    CHECK(all_zero);

    auto t2 = make_tokens(400, 222);
    std::vector<uint8_t> secret2(32 * 1024, 0x5C);
    CHECK(bridge.save_checkpoint(t2.data(), 400, secret2.data(), secret2.size()) == IoCode::Success);
    CHECK(store.active_chunks() == 2);
    auto exp2 = store.export_chunks_lru_order();
    const uint64_t blk1 = exp2[0].start_block;
    CHECK(read_slab_block(blk1)[0] == 0x5C);

    // MED 2-3: opting out with exact 300-token prefix erases longer 400-token saved entry & zeros slab bytes!
    CHECK(bridge.erase_matching_prefixes(t2.data(), 300, sig) == 1);
    CHECK(store.active_chunks() == 0);
    CHECK(!bridge.find_longest_prefix(t2.data(), 400, sig).has_value());
    auto wiped_blk = read_slab_block(blk1);
    bool wiped_zero = true;
    for (uint8_t v : wiped_blk) if (v != 0) { wiped_zero = false; break; }
    CHECK(wiped_zero);

    slab.close();
    remove_tree(dir);
}

// 12. MED 1: global crash-safe budget shared across models, charges failed writes & catalog rewrites
static void test_med1_global_crash_safe_budget() {
    const std::string root = make_temp_dir("m1");
    const std::string dirA = root + "/modelA";
    const std::string dirB = root + "/modelB";
    const std::string budget_file = root + "/mflashkv.budget";
    std::filesystem::create_directories(dirA); ::chmod(dirA.c_str(), 0700);
    std::filesystem::create_directories(dirB); ::chmod(dirB.c_str(), 0700);

    int64_t fake_now = 100000;
    CacheSignature sigA = make_base_sig(); sigA.model_sha256[0] = 0xAA;
    CacheSignature sigB = make_base_sig(); sigB.model_sha256[0] = 0xBB;

    SlabConfig sA{}; sA.path = dirA + "/mflashkv.slab"; sA.total_blocks = 128; sA.direct_io = false; sA.min_free_margin_bytes = 0;
    SlabConfig sB{}; sB.path = dirB + "/mflashkv.slab"; sB.total_blocks = 128; sB.direct_io = false; sB.min_free_margin_bytes = 0;
    MFlashKvSlab slabA, slabB;
    CHECK(slabA.open(sA) == 0);
    CHECK(slabB.open(sB) == 0);

    KvPrefixStore storeA(slabA, PrefixStoreConfig{256, 4, sigA});
    KvPrefixStore storeB(slabB, PrefixStoreConfig{256, 4, sigB});

    CheckpointBridgeConfig bcfgA{};
    bcfgA.sig = sigA;
    bcfgA.max_write_bytes_per_hour = 104 * 1024;
    bcfgA.max_write_bytes_per_day  = 208 * 1024;
    bcfgA.budget_path = budget_file;
    bcfgA.now_unix_s = [&]() { return fake_now; };

    CheckpointBridgeConfig bcfgB = bcfgA;
    bcfgB.sig = sigB;

    // Model A writes 64 KiB (NO save_catalog — simulates crash before catalog flush!)
    {
        MFlashKvCheckpointBridge bridgeA(storeA, bcfgA);
        auto tA = make_tokens(256, 10);
        auto pA = make_payload(64 * 1024, 0x11);
        CHECK(bridgeA.save_checkpoint(tA.data(), tA.size(), pA.data(), pA.size()) == IoCode::Success);
    }

    // Model B starts fresh after crash: inherits Model A's 64 KiB -> 64 KiB exceeds 96 KiB global cap!
    {
        MFlashKvCheckpointBridge bridgeB(storeB, bcfgB);
        auto tB = make_tokens(256, 20);
        auto pB = make_payload(64 * 1024, 0x22);
        CHECK(bridgeB.save_checkpoint(tB.data(), tB.size(), pB.data(), pB.size()) == IoCode::BudgetExceeded);

        auto pB_small = make_payload(16 * 1024, 0x23);
        CHECK(bridgeB.save_checkpoint(tB.data(), tB.size(), pB_small.data(), pB_small.size()) == IoCode::Success);
        const uint64_t before_cat = bridgeB.stats().budget.hour_bytes_written;
        CHECK(bridgeB.save_catalog(dirB + "/mflashkv.catalog"));
        CHECK(bridgeB.stats().budget.hour_bytes_written > before_cat);

        // R5 LOW 2: Failed write on closed slab (0 bytes actually written) refunds its reserved global budget!
        slabB.close();
        const uint64_t before_fail = bridgeB.stats().budget.hour_bytes_written;
        auto tB2 = make_tokens(256, 30);
        auto pB2 = make_payload(16 * 1024, 0x24);
        CHECK(bridgeB.save_checkpoint(tB2.data(), tB2.size(), pB2.data(), pB2.size()) == IoCode::IoError);
        CHECK(bridgeB.stats().budget.hour_bytes_written == before_fail);
    }

    slabA.close();
    remove_tree(root);
}

// 13. LOW 2: open_dir_secure refuses pre-existing dir with wrong mode (0755) WITHOUT chmodding it!
static void test_low2_refuse_existing_dir_wrong_mode() {
    const std::string dir = "/tmp/test_mflashkv_low2_" + std::to_string(static_cast<long>(::getpid()));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    CHECK(::mkdir(dir.c_str(), 0755) == 0);
    CHECK(::chmod(dir.c_str(), 0755) == 0);

    int dfd = -1;
    CHECK(open_dir_secure(dir, /*create_if_missing=*/true, dfd) == -EACCES);
    CHECK(dfd < 0);

    struct stat st{};
    CHECK(::stat(dir.c_str(), &st) == 0);
    CHECK((st.st_mode & 0777) == 0755);
    remove_tree(dir);
}

// 14. HIGH 2: No orphaned plaintext bytes:
//   (a) re-save with smaller bundle reclaims & zeros old tail chunks
//   (b) corrupt chunk restore reclaims & zeros ALL chunks of manifest
//   (c) startup orphan scan zeros unreferenced crash-leftover slab blocks
//   (d) sweep_dormant_subdir_on_disk expires and wipes dormant model subdirs
static void test_r3_high2_orphan_plaintext_reclaim() {
    const std::string dir = make_temp_dir("r3_high2");
    const std::string slab_path = dir + "/mflashkv.slab";
    const std::string cat_path  = dir + "/mflashkv.catalog";

    auto count_pattern_in_slab = [&](const std::string & spath, uint8_t pat) -> size_t {
        int fd = ::open(spath.c_str(), O_RDONLY);
        if (fd < 0) return 0;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return 0; }
        std::vector<uint8_t> buf(static_cast<size_t>(st.st_size));
        if (::pread(fd, buf.data(), buf.size(), 0) < 0) {}
        ::close(fd);
        size_t hits = 0;
        for (size_t i = 0; i + 64 <= buf.size(); i += 64) {
            bool all = true;
            for (size_t j = 0; j < 64; ++j) if (buf[i + j] != pat) { all = false; break; }
            if (all) ++hits;
        }
        return hits;
    };

    const CacheSignature sig = make_base_sig();
    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 128; // 32 chunks of 16 KiB
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;

    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);
    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig});
    int64_t fake_now = 5000000;
    CheckpointBridgeConfig bcfg{};
    bcfg.sig = sig;
    bcfg.ttl_sec = 60;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    bcfg.now_unix_s = [&]() { return fake_now; };
    CHECK(load_or_create_salt(dir, bcfg.salt));
    MFlashKvCheckpointBridge bridge(store, bcfg);

    // (a) Re-save with smaller bundle: 4 chunks (64 KiB, tail filled with 0xA7) -> re-save 1 chunk (16 KiB, 0xB3)
    auto toks = make_tokens(256, 100);
    std::vector<uint8_t> big(64 * 1024, 0xA7);
    PrefixKey key{};
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), big.data(), big.size(), &key) == IoCode::Success);
    CHECK(store.active_chunks() == 4);
    CHECK(count_pattern_in_slab(slab_path, 0xA7) > 0);

    std::vector<uint8_t> small_p(16 * 1024, 0xB3);
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), small_p.data(), small_p.size(), &key) == IoCode::Success);
    CHECK(store.active_chunks() == 1);
    CHECK(count_pattern_in_slab(slab_path, 0xA7) == 0); // old tail chunks MUST be reclaimed & zeroed!

    // (b) Corrupt chunk path: save 3-chunk manifest filled with 0xC9, corrupt 1 byte on disk -> restore reclaims & zeros ALL 3 chunks!
    auto toks_c = make_tokens(512, 200);
    std::vector<uint8_t> cpay(48 * 1024, 0xC9);
    PrefixKey ckey{};
    CHECK(bridge.save_checkpoint(toks_c.data(), toks_c.size(), cpay.data(), cpay.size(), &ckey) == IoCode::Success);
    CHECK(count_pattern_in_slab(slab_path, 0xC9) > 0);
    // Corrupt the first 0xC9 byte we find on disk
    {
        int fd = ::open(slab_path.c_str(), O_RDWR);
        CHECK(fd >= 0);
        std::vector<uint8_t> buf(128 * kBlockBytes);
        CHECK(::pread(fd, buf.data(), buf.size(), 0) == static_cast<ssize_t>(buf.size()));
        size_t pos = 0;
        for (; pos < buf.size(); ++pos) if (buf[pos] == 0xC9) break;
        CHECK(pos < buf.size());
        uint8_t flipped = 0xC9 ^ 0xFF;
        CHECK(::pwrite(fd, &flipped, 1, static_cast<off_t>(pos)) == 1);
        ::close(fd);
    }
    std::vector<uint8_t> out;
    CHECK(bridge.restore_checkpoint(ckey, sig, out) == IoCode::CorruptData);
    CHECK(count_pattern_in_slab(slab_path, 0xC9) == 0); // ALL chunks of corrupt manifest zeroed!
    CHECK(store.active_chunks() == 1); // only toks (small_p) remains

    // (c) Startup orphan scan: save catalog, write crash-leftover plaintext 0xD5 into an unreferenced slab slot, reload catalog -> 0xD5 zeroed!
    CHECK(bridge.save_catalog(cat_path));
    slab.close();
    {
        int fd = ::open(slab_path.c_str(), O_RDWR);
        CHECK(fd >= 0);
        // Write 0xD5 into the last chunk slot (slot 31) which is unreferenced by catalog
        std::vector<uint8_t> junk(4 * kBlockBytes, 0xD5);
        CHECK(::pwrite(fd, junk.data(), junk.size(), static_cast<off_t>(31 * 4 * kBlockBytes)) == static_cast<ssize_t>(junk.size()));
        ::close(fd);
    }
    CHECK(count_pattern_in_slab(slab_path, 0xD5) > 0);
    CHECK(slab.open(scfg) == 0);
    {
        KvPrefixStore store2(slab, PrefixStoreConfig{256, 4, sig});
        MFlashKvCheckpointBridge bridge2(store2, bcfg);
        CHECK(bridge2.load_catalog(cat_path, sig) == true);
        CHECK(count_pattern_in_slab(slab_path, 0xD5) == 0); // startup orphan scan zeroed unreferenced slot!
        std::vector<uint8_t> ok_out;
        CHECK(bridge2.restore_checkpoint(key, sig, ok_out) == IoCode::Success);
        CHECK(ok_out == small_p);
    }
    slab.close();

    // (d) Dormant subdir TTL sweep wipes expired dormant model subdir on disk!
    CHECK(std::filesystem::exists(slab_path));
    CHECK(sweep_dormant_subdir_on_disk(dir, 60, fake_now + 120) >= 1);
    CHECK(!std::filesystem::exists(slab_path));
    CHECK(!std::filesystem::exists(cat_path));

    remove_tree(dir);
}

// 15. MED 2-3: Narrow, exact full-prompt opt-out scope (shared 3000-token system prompt + short prompt case)
static void test_r3_high3_erase_longer_saved_prefixes() {
    const std::string dir = make_temp_dir("r4_med23_optout");
    const std::string slab_path = dir + "/mflashkv.slab";
    const std::string cat_path  = dir + "/mflashkv.catalog";

    const CacheSignature sig = make_base_sig();
    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 256;
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;

    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);
    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig});
    CheckpointBridgeConfig bcfg{};
    bcfg.sig = sig;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    CHECK(load_or_create_salt(dir, bcfg.salt));
    MFlashKvCheckpointBridge bridge(store, bcfg);

    // Case A: Shared 3000-token system prompt S + User A (S + 200 private A) + User B (S + 200 public B)
    auto sys3000 = make_tokens(3000, 100);
    auto convA = sys3000;
    auto convB = sys3000;
    for (int i = 0; i < 200; ++i) {
        convA.push_back(50000 + i);
        convB.push_back(80000 + i);
    }
    std::vector<uint8_t> payS(16 * 1024, 0x11);
    std::vector<uint8_t> payA(32 * 1024, 0xE3);
    std::vector<uint8_t> payB(16 * 1024, 0x55);
    PrefixKey kS{}, kA{}, kB{};
    CHECK(bridge.save_checkpoint(sys3000.data(), sys3000.size(), payS.data(), payS.size(), &kS) == IoCode::Success);
    CHECK(bridge.save_checkpoint(convA.data(), convA.size(), payA.data(), payA.size(), &kA) == IoCode::Success);
    CHECK(bridge.save_checkpoint(convB.data(), convB.size(), payB.data(), payB.size(), &kB) == IoCode::Success);

    // Case B: Short-prompt case (saved 400 tokens X starting with P[0..100), vs Y differing at token 99!)
    auto shortP = make_tokens(100, 777);
    auto shortX = shortP;
    auto shortY = shortP;
    shortY[99] ^= 1; // differs at the very last token of opt-out!
    for (int i = 0; i < 300; ++i) {
        shortX.push_back(30000 + i);
        shortY.push_back(30000 + i);
    }
    std::vector<uint8_t> payX(16 * 1024, 0x66);
    std::vector<uint8_t> payY(16 * 1024, 0x77);
    PrefixKey kX{}, kY{};
    CHECK(bridge.save_checkpoint(shortX.data(), shortX.size(), payX.data(), payX.size(), &kX) == IoCode::Success);
    CHECK(bridge.save_checkpoint(shortY.data(), shortY.size(), payY.data(), payY.size(), &kY) == IoCode::Success);
    CHECK(bridge.save_catalog(cat_path));

    // 1. In-memory (same process, ephemeral random key): exact unaligned 3020-tok opt-out erases ONLY convA!
    //    Shared sys3000 (shorter) AND User B's convB (3200) BOTH survive; 100-tok shortP erases ONLY shortX, shortY survives!
    CHECK(bridge.erase_matching_prefixes(convA.data(), 3020, sig) == 1);
    CHECK(!bridge.contains_live(kA));
    CHECK(bridge.contains_live(kS));
    CHECK(bridge.contains_live(kB));
    std::vector<uint8_t> out;
    CHECK(bridge.restore_checkpoint(kS, sig, out) == IoCode::Success && out == payS);
    CHECK(bridge.restore_checkpoint(kB, sig, out) == IoCode::Success && out == payB);

    CHECK(bridge.erase_matching_prefixes(shortP.data(), shortP.size(), sig) == 1);
    CHECK(!bridge.contains_live(kX));
    CHECK(bridge.contains_live(kY));
    CHECK(bridge.restore_checkpoint(kY, sig, out) == IoCode::Success && out == payY);

    // 2. Reload from catalog v6 (saved BEFORE in-memory erases; ZERO per-token tags on disk!):
    //    opt-out at 3020 tok shares block-aligned prefix 2816 with BOTH convA & convB -> fail-safe over-erases both,
    //    while shorter sys3000 AND unrelated shortX/shortY survive!
    KvPrefixStore store2(slab, PrefixStoreConfig{256, 4, sig});
    MFlashKvCheckpointBridge bridge2(store2, bcfg);
    CHECK(bridge2.load_catalog(cat_path, sig) == true);
    CHECK(bridge2.contains_live(kS) && bridge2.contains_live(kA) && bridge2.contains_live(kB));
    CHECK(bridge2.contains_live(kX) && bridge2.contains_live(kY));
    CHECK(bridge2.erase_matching_prefixes(convA.data(), 3020, sig) == 2);
    CHECK(!bridge2.contains_live(kA));
    CHECK(!bridge2.contains_live(kB));
    CHECK(bridge2.contains_live(kS));
    CHECK(bridge2.contains_live(kX) && bridge2.contains_live(kY));
    CHECK(bridge2.restore_checkpoint(kS, sig, out) == IoCode::Success && out == payS);

    // LOW 6: v2->v4 migration reads version FIRST and resets + zeroes slab cleanly!
    {
        std::vector<uint8_t> fake_v2(20, 0);
        const uint32_t m = 0x564B464Du, v = 2u;
        std::memcpy(fake_v2.data(), &m, 4);
        std::memcpy(fake_v2.data() + 4, &v, 4);
        const uint32_t crc = compute_crc32c(fake_v2.data(), 16);
        std::memcpy(fake_v2.data() + 16, &crc, 4);
        int cfd = ::open(cat_path.c_str(), O_WRONLY | O_TRUNC);
        CHECK(cfd >= 0);
        CHECK(::pwrite(cfd, fake_v2.data(), fake_v2.size(), 0) == static_cast<ssize_t>(fake_v2.size()));
        ::close(cfd);

        const Sha256Digest salt_before = bcfg.salt;
        KvPrefixStore store3(slab, PrefixStoreConfig{256, 4, sig});
        MFlashKvCheckpointBridge bridge3(store3, bcfg);
        CHECK(bridge3.load_catalog(cat_path, sig) == false);
        CHECK(bridge3.stats().active_checkpoints == 0);
        // LOW-1: Old catalog version MUST be unlinked immediately AND mflashkv.salt rotated!
        CHECK(!std::filesystem::exists(cat_path));
        CHECK(bridge3.salt() != salt_before);
        Sha256Digest salt_on_disk{};
        CHECK(load_or_create_salt(dir, salt_on_disk));
        CHECK(salt_on_disk == bridge3.salt());
        CHECK(salt_on_disk != salt_before);
    }

    slab.close();
    remove_tree(dir);
}

// 16. MED 1: Atomic upfront whole-save budget reservation (0 wasted writes on BudgetExceeded) + Copy-on-Write re-save!
static void test_r3_low2_atomic_per_wave_budget() {
    const std::string dir = make_temp_dir("r4_med1_budget_cow");
    const std::string slab_path = dir + "/mflashkv.slab";
    const std::string bpath = dir + "/mflashkv.budget";

    const CacheSignature sig = make_base_sig();
    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 512; // 128 chunks of 16 KiB = 2 MiB
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;

    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);
    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig});
    int64_t fake_now = 6000000;
    CheckpointBridgeConfig bcfg{};
    bcfg.sig = sig;
    bcfg.budget_path = bpath;
    bcfg.max_write_bytes_per_hour = 600 * 1024;
    bcfg.max_write_bytes_per_day  = 600 * 1024;
    bcfg.now_unix_s = [&]() { return fake_now; };
    CHECK(load_or_create_salt(dir, bcfg.salt));
    MFlashKvCheckpointBridge bridge(store, bcfg);

    // 48 chunks (768 KiB) > 600 KiB budget -> rejected UP FRONT with 0 bytes written and 0 bytes charged!
    auto toks = make_tokens(512, 77);
    std::vector<uint8_t> pay(48 * 16 * 1024, 0x7A);
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), pay.data(), pay.size()) == IoCode::BudgetExceeded);
    CHECK(bridge.stats().budget.hour_bytes_written == 0);
    CHECK(store.active_chunks() == 0);
    CHECK(bridge.stats().active_checkpoints == 0);

    // Copy-on-write: save 32 KiB good entry A (0x41), then re-save with 32 KiB new entry B (0x42):
    // must allocate NEW slots, swap manifest, and free/zero old 0x41 chunks (never overwrite in place!).
    std::vector<uint8_t> goodA(32 * 1024, 0x41);
    PrefixKey key{};
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), goodA.data(), goodA.size(), &key) == IoCode::Success);
    auto before_chunks = store.export_chunks_lru_order();
    CHECK(before_chunks.size() == 2);
    const uint64_t old_blk0 = before_chunks[0].start_block;

    std::vector<uint8_t> goodB(32 * 1024, 0x42);
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), goodB.data(), goodB.size(), &key) == IoCode::Success);
    auto after_chunks = store.export_chunks_lru_order();
    CHECK(after_chunks.size() == 2);
    // Old slot was NOT overwritten in place; new chunks got fresh keys & slots, and old slot was zeroed!
    CHECK(after_chunks[0].chunk_key != before_chunks[0].chunk_key);
    {
        std::vector<uint8_t> b(kBlockBytes, 0xFF);
        int fd = ::open(slab_path.c_str(), O_RDONLY);
        CHECK(fd >= 0);
        CHECK(::pread(fd, b.data(), b.size(), static_cast<off_t>(old_blk0 * kBlockBytes)) == static_cast<ssize_t>(b.size()));
        ::close(fd);
        bool all_zero = true;
        for (uint8_t x : b) if (x != 0) { all_zero = false; break; }
        CHECK(all_zero);
    }
    std::vector<uint8_t> out;
    CHECK(bridge.restore_checkpoint(key, sig, out) == IoCode::Success && out == goodB);

    // And if a subsequent re-save fails (e.g. BudgetExceeded on 48 chunks), goodB is STILL intact!
    CHECK(bridge.save_checkpoint(toks.data(), toks.size(), pay.data(), pay.size()) == IoCode::BudgetExceeded);
    out.clear();
    CHECK(bridge.restore_checkpoint(key, sig, out) == IoCode::Success && out == goodB);

    slab.close();
    remove_tree(dir);
}

// 17. MED 1 + LOW 1 + Tests: Concurrency stress test (writer + reader + sweeper/eraser + purge),
//     explicitly counting CorruptData, dropped entries, and concurrent purge!
static void test_r3_med1_concurrency_stress() {
    const std::string dir = make_temp_dir("r4_med1_conc");
    const std::string slab_path = dir + "/mflashkv.slab";
    const std::string cat_path  = dir + "/mflashkv.catalog";

    const CacheSignature sig = make_base_sig();
    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 256; // 64 chunks
    scfg.direct_io = false;
    scfg.min_free_margin_bytes = 0;

    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);
    KvPrefixStore store(slab, PrefixStoreConfig{256, 4, sig});
    std::atomic<int64_t> fake_now{7000000};
    CheckpointBridgeConfig bcfg{};
    bcfg.sig = sig;
    bcfg.ttl_sec = 5;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    bcfg.max_consecutive_errors = 0;
    bcfg.now_unix_s = [&]() { return fake_now.load(std::memory_order_relaxed); };
    CHECK(load_or_create_salt(dir, bcfg.salt));
    MFlashKvCheckpointBridge bridge(store, bcfg);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> corrupt_reads{0};
    std::atomic<uint64_t> corrupt_codes{0};
    std::atomic<uint64_t> saves_ok{0};
    std::atomic<uint64_t> saves_dropped{0};
    std::atomic<uint64_t> purges_done{0};
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < 4; ++i) prompts.push_back(make_tokens(256 + static_cast<size_t>(i) * 64, 500 + i * 1000));

    // Writer thread: repeatedly saves & CoW-rewrites same 4 prefixes with varying payload sizes
    std::thread writer([&]() {
        for (int iter = 0; iter < 80; ++iter) {
            const auto & t = prompts[static_cast<size_t>(iter % 4)];
            const size_t sz = (iter % 2 == 0) ? (32 * 1024) : (16 * 1024);
            std::vector<uint8_t> p(sz, static_cast<uint8_t>((iter % 200) + 1));
            const IoCode rc = bridge.save_checkpoint(t.data(), t.size(), p.data(), p.size());
            if (rc == IoCode::Success) saves_ok.fetch_add(1);
            else saves_dropped.fetch_add(1);
        }
        stop.store(true, std::memory_order_release);
    });

    // Reader thread: continuously looks up & restores (must NEVER get CorruptData or torn bytes!)
    std::thread reader([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            for (const auto & t : prompts) {
                auto m = bridge.find_longest_prefix(t.data(), t.size(), sig);
                if (m.has_value()) {
                    std::vector<uint8_t> out;
                    const IoCode rc = bridge.restore_checkpoint(m->prefix_key, sig, out);
                    if (rc == IoCode::CorruptData) {
                        corrupt_codes.fetch_add(1);
                    } else if (rc == IoCode::Success) {
                        if (out.empty()) {
                            corrupt_reads.fetch_add(1);
                        } else {
                            const uint8_t b0 = out[0];
                            for (uint8_t b : out) {
                                if (b != b0) { corrupt_reads.fetch_add(1); break; }
                            }
                        }
                    }
                }
            }
        }
    });

    // Sweeper/eraser/purger thread: advances clock, sweeps expired, erases prefix 0, and triggers mid-flight purge_all!
    std::thread sweeper([&]() {
        int step = 0;
        while (!stop.load(std::memory_order_acquire)) {
            ++step;
            if ((step % 4) == 0) fake_now.fetch_add(10, std::memory_order_relaxed);
            (void) bridge.sweep_expired();
            (void) bridge.erase_matching_prefixes(prompts[0].data(), prompts[0].size(), sig);
            if ((step % 60) == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(250));
                bridge.purge_all(cat_path);
                purges_done.fetch_add(1);
            } else {
                std::this_thread::yield();
            }
        }
    });

    writer.join();
    reader.join();
    sweeper.join();

    // Zero torn reads AND zero CorruptData under CoW + concurrent sweep/erase/purge!
    CHECK(corrupt_reads.load() == 0);
    CHECK(corrupt_codes.load() == 0);
    CHECK(saves_ok.load() + saves_dropped.load() == 80);
    CHECK(saves_ok.load() > 0);
    // Final purge leaves everything clean & consistent
    bridge.purge_all(cat_path);
    CHECK(bridge.stats().active_checkpoints == 0);
    CHECK(store.active_chunks() == 0);

    slab.close();
    remove_tree(dir);
}


// R5 MED 1 + MED 2 + LOW 2 + LOW 5 tests
static void test_r5_med1_restore_resave_race() {
    const std::string dir = make_temp_dir("r5_med1_race");
    const std::string slab_path = dir + "/mflashkv.slab";
    const CacheSignature sig = make_base_sig();

    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 512; // 2 MiB
    scfg.direct_io = false;
    scfg.prefer_io_uring = true;
    scfg.min_free_margin_bytes = 0;
    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);

    PrefixStoreConfig pcfg{};
    pcfg.pages_per_chunk = 4; // 16 KiB chunks
    pcfg.sig = sig;
    KvPrefixStore store(slab, pcfg);

    CheckpointBridgeConfig bcfg{};
    bcfg.max_checkpoints = 16;
    bcfg.max_write_bytes_per_hour = 0;
    bcfg.max_write_bytes_per_day = 0;
    bcfg.sig = sig;
    CHECK(load_or_create_salt(dir, bcfg.salt));
    MFlashKvCheckpointBridge bridge(store, bcfg);

    auto prompt = make_tokens(256, 777);
    std::vector<uint8_t> v0(64 * 1024, 0x11);
    PrefixKey pk{};
    CHECK(bridge.save_checkpoint(prompt.data(), prompt.size(), v0.data(), v0.size(), &pk) == IoCode::Success);

    // Interleave concurrent CoW re-saves of the SAME prefix_key with concurrent restores!
    // Under MED 1 generation guard, a stale restore whose old CoW chunk was reclaimed MUST NEVER drop the newer live manifest!
    std::atomic<bool> stop{false};
    std::atomic<int> corrupt_reads{0};
    std::atomic<int> restores_ok{0};
    std::atomic<int> saves_ok{0};

    std::thread writer([&]() {
        for (int iter = 1; iter <= 60; ++iter) {
            std::vector<uint8_t> payload(64 * 1024, static_cast<uint8_t>((iter % 200) + 1));
            if (bridge.save_checkpoint(prompt.data(), prompt.size(), payload.data(), payload.size()) == IoCode::Success) {
                saves_ok.fetch_add(1);
            }
        }
        stop.store(true, std::memory_order_release);
    });

    std::thread reader([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            std::vector<uint8_t> out;
            const IoCode rc = bridge.restore_checkpoint(pk, sig, out);
            if (rc == IoCode::Success) {
                restores_ok.fetch_add(1);
                if (out.size() != 64 * 1024) {
                    corrupt_reads.fetch_add(1);
                } else {
                    const uint8_t b0 = out[0];
                    for (uint8_t b : out) {
                        if (b != b0) { corrupt_reads.fetch_add(1); break; }
                    }
                }
            }
        }
    });

    writer.join();
    reader.join();

    CHECK(saves_ok.load() == 60);
    CHECK(corrupt_reads.load() == 0);
    // The final CoW manifest MUST still be live and restore exact final payload (60%200+1 = 61)!
    CHECK(bridge.contains_live(pk) == true);
    CHECK(bridge.stats().active_checkpoints == 1);
    CHECK(bridge.stats().corrupt_or_evicted == 0);
    std::vector<uint8_t> final_out;
    CHECK(bridge.restore_checkpoint(pk, sig, final_out) == IoCode::Success);
    CHECK(final_out.size() == 64 * 1024 && final_out[0] == 61 && final_out.back() == 61);

    slab.close();
    remove_tree(dir);
}

static void test_r6_med1_ephemeral_chain_and_low_checks() {
    const std::string dir = make_temp_dir("r6_med1_low_ab");
    const std::string slab_path = dir + "/mflashkv.slab";
    const std::string cat_path  = dir + "/mflashkv.catalog";
    const std::string bdg_path  = dir + "/mflashkv.budget";
    const CacheSignature sig = make_base_sig();
    int64_t fake_now = 5000000;

    SlabConfig scfg{};
    scfg.path = slab_path;
    scfg.total_blocks = 512; // 2 MiB
    scfg.direct_io = false;
    scfg.prefer_io_uring = false;
    scfg.min_free_margin_bytes = 0;
    MFlashKvSlab slab;
    CHECK(slab.open(scfg) == 0);

    PrefixStoreConfig pcfg{};
    pcfg.pages_per_chunk = 4; // 16 KiB
    pcfg.sig = sig;
    KvPrefixStore store(slab, pcfg);

    CheckpointBridgeConfig bcfg{};
    bcfg.max_checkpoints = 16;
    bcfg.ttl_sec = 3600;
    bcfg.max_write_bytes_per_hour = 64 * 1024;
    bcfg.max_write_bytes_per_day = 256 * 1024;
    bcfg.budget_path = bdg_path;
    bcfg.sig = sig;
    bcfg.now_unix_s = [&]() { return fake_now; };
    CHECK(load_or_create_salt(dir, bcfg.salt));

    {
        MFlashKvCheckpointBridge bridge(store, bcfg);

        // Save 3000-token shared sys prompt + User A 3200 + User B 3200 + unrelated User C 3200!
        auto sys3000 = make_tokens(3000, 100);
        auto convA = sys3000;
        for (int i = 0; i < 200; ++i) convA.push_back(40000 + i);
        auto convB = sys3000;
        for (int i = 0; i < 200; ++i) convB.push_back(80000 + i);
        auto convC = make_tokens(3200, 99999);
        auto optA = sys3000;
        for (int i = 0; i < 20; ++i) optA.push_back(40000 + i);

        auto p1 = make_payload(16 * 1024, 0x21);
        auto p2 = make_payload(16 * 1024, 0x22);
        auto p3 = make_payload(16 * 1024, 0x23);
        auto p4 = make_payload(16 * 1024, 0x24);
        CHECK(bridge.save_checkpoint(sys3000.data(), sys3000.size(), p1.data(), p1.size()) == IoCode::Success);
        CHECK(bridge.save_checkpoint(convA.data(),   convA.size(),   p2.data(), p2.size()) == IoCode::Success);
        CHECK(bridge.save_checkpoint(convB.data(),   convB.size(),   p3.data(), p3.size()) == IoCode::Success);
        CHECK(bridge.save_checkpoint(convC.data(),   convC.size(),   p4.data(), p4.size()) == IoCode::Success);
        CHECK(bridge.save_catalog(cat_path));

        // Verify catalog v6 stores ZERO per-token tags (only coarse 256-tok block_keys -> tiny < 3 KiB for 4x 3000+ tok prompts!)
        const auto cat_sz = std::filesystem::file_size(cat_path);
        CHECK(cat_sz < 3 * 1024);

        // 1. In-memory opt-out (ephemeral per-process chain): exact match erases ONLY convA; sys3000, convB, convC all survive!
        CHECK(bridge.erase_matching_prefixes(optA.data(), optA.size(), sig) == 1);
        auto inA = bridge.find_longest_prefix(convA.data(), convA.size(), sig);
        CHECK(inA.has_value() && inA->matched_tokens == 3000);
        auto inB = bridge.find_longest_prefix(convB.data(), convB.size(), sig);
        CHECK(inB.has_value() && inB->matched_tokens == 3200);
        auto inC = bridge.find_longest_prefix(convC.data(), convC.size(), sig);
        CHECK(inC.has_value() && inC->matched_tokens == 3200);

        // 2. Reloaded-from-disk opt-out (catalog v6, empty in-memory tok_chain):
        //    optA (3020 tok) has longest 256-block prefix = 2816 tok (shared by convA & convB, NOT convC).
        //    Fail-safe over-erase erases convA & convB (>=3020 sharing block 2816), while shorter sys3000 AND unrelated convC survive!
        KvPrefixStore store2(slab, pcfg);
        MFlashKvCheckpointBridge bridge2(store2, bcfg);
        CHECK(bridge2.load_catalog(cat_path, sig) == true);
        CHECK(bridge2.erase_matching_prefixes(optA.data(), optA.size(), sig) == 2);
        auto mA = bridge2.find_longest_prefix(convA.data(), convA.size(), sig);
        CHECK(mA.has_value() && mA->matched_tokens == 3000); // convA erased, shorter sys3000 survived!
        auto mC = bridge2.find_longest_prefix(convC.data(), convC.size(), sig);
        CHECK(mC.has_value() && mC->matched_tokens == 3200); // unrelated convC survived!
    }

    // LOW 2: Budget refund on I/O failure (close underlying slab so write fails on chunk 0 -> 0 bytes written -> full refund!)
    {
        const std::string dir_rf = make_temp_dir("r5_low2_refund");
        const std::string slab_rf = dir_rf + "/mflashkv.slab";
        const std::string bdg_rf  = dir_rf + "/mflashkv.budget";
        SlabConfig sc2 = scfg;
        sc2.path = slab_rf;
        sc2.total_blocks = 128; // 512 KiB
        MFlashKvSlab slab_rf_obj;
        CHECK(slab_rf_obj.open(sc2) == 0);
        KvPrefixStore store_rf(slab_rf_obj, PrefixStoreConfig{32, 4, sig});
        CheckpointBridgeConfig bc2 = bcfg;
        bc2.budget_path = bdg_rf;
        bc2.max_write_bytes_per_hour = 32 * 1024;
        bc2.max_write_bytes_per_day  = 64 * 1024;
        MFlashKvCheckpointBridge br_rf(store_rf, bc2);

        // Close slab fd so save_chunk_async fails with IoError -> reserved 32 KiB MUST be refunded!
        slab_rf_obj.close();
        auto t_fail = make_tokens(256, 9001);
        auto p_fail = make_payload(32 * 1024, 0x55);
        CHECK(br_rf.save_checkpoint(t_fail.data(), t_fail.size(), p_fail.data(), p_fail.size()) != IoCode::Success);
        CHECK(br_rf.stats().budget.hour_bytes_written == 0);
        CHECK(br_rf.stats().bytes_written_total == 0);
        remove_tree(dir_rf);
    }

    // LOW 5: Dormant sweep scans & zeroes/punches unreferenced slab even with 0 manifests and 0 chunks!
    {
        const std::string dir_dm = make_temp_dir("r5_low5_dormant_empty");
        const std::string slab_dm = dir_dm + "/mflashkv.slab";
        const std::string cat_dm  = dir_dm + "/mflashkv.catalog";
        const std::string bdg_dm  = dir_dm + "/mflashkv.budget";
        SlabConfig sc3 = scfg;
        sc3.path = slab_dm;
        sc3.total_blocks = 64; // 256 KiB
        MFlashKvSlab slab_dm_obj;
        CHECK(slab_dm_obj.open(sc3) == 0);
        KvPrefixStore store_dm(slab_dm_obj, PrefixStoreConfig{16, 4, sig});
        CheckpointBridgeConfig bc3 = bcfg;
        bc3.budget_path = bdg_dm;
        MFlashKvCheckpointBridge br_dm(store_dm, bc3);
        // Save an EMPTY catalog (0 manifests, 0 chunks)
        CHECK(br_dm.save_catalog(cat_dm));
        slab_dm_obj.close();

        // Inject leftover non-zero secret bytes directly into slot 0 of mflashkv.slab!
        int sfd = ::open(slab_dm.c_str(), O_RDWR);
        CHECK(sfd >= 0);
        std::vector<uint8_t> dirty(16 * 1024, 0xAB);
        CHECK(::pwrite(sfd, dirty.data(), dirty.size(), 0) == static_cast<ssize_t>(dirty.size()));
        ::close(sfd);

        // Run dormant sweep -> MUST scan & punch/zero slot 0 even with 0 manifests & 0 chunks!
        (void) sweep_dormant_subdir_on_disk(dir_dm, 3600, fake_now, bdg_dm);
        int rfd = ::open(slab_dm.c_str(), O_RDONLY);
        CHECK(rfd >= 0);
        std::vector<uint8_t> after(16 * 1024, 0xFF);
        CHECK(::pread(rfd, after.data(), after.size(), 0) == static_cast<ssize_t>(after.size()));
        ::close(rfd);
        bool all_zero = true;
        for (uint8_t b : after) { if (b != 0) { all_zero = false; break; } }
        CHECK(all_zero == true);
        remove_tree(dir_dm);
    }

    slab.close();
    remove_tree(dir);
}

int main() {
    test_sha256_and_crc32c();
    test_f1_signature_field_sensitivity();
    test_f2_probe_p1_forged_payload_bytes();
    test_f3_probe_p2_symlinks_and_perms();
    test_f4_f6_ttl_purge_and_salt();
    test_f5_probe_p3_dedupe_and_budget();
    test_f7_f10_bundle_and_rollback();
    test_f8_probe_p5_flock_exclusion();
    test_f9_f12_circuit_breaker_and_cleanup();
    test_high1_unaligned_extended_prefix();
    test_high3_ttl_and_erase_wipe_slab_bytes();
    test_med1_global_crash_safe_budget();
    test_low2_refuse_existing_dir_wrong_mode();
    test_r3_high2_orphan_plaintext_reclaim();
    test_r3_high3_erase_longer_saved_prefixes();
    test_r3_low2_atomic_per_wave_budget();
    test_r3_med1_concurrency_stress();
    test_r5_med1_restore_resave_race();
    test_r6_med1_ephemeral_chain_and_low_checks();

    std::printf("test-mflashkv-cold-spill: %d/%d checks passed\n", g_checks - g_failed, g_checks);
    return g_failed == 0 ? 0 : 1;
}
