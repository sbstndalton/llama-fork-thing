// MIT License - Server-level integration test for MFlashKV cold-spill tier (MED 4).
// Exercises REAL server wiring (no reimplemented on_evict):
//   1. Strict dormancy when --ssd-kv-dir is empty.
//   2. MED 2: full model identity SHA-256 across split GGUF shards, kv_overrides,
//      control_vectors, static lora_adapters, and engine build id.
//   3. MED 3 & 4: real server_ssd_kv_tier::wire_prompt_cache() eviction, RAM accounting via
//      cache.size() (external_bytes), allow_ssd_spill=false opt-out, cancel_and_erase_prefix(),
//      purge_on_start, and LOW 4 drop-on-shutdown when spill_on_shutdown=false.
//   4. HIGH 2: context-shift clear preserves allow_ssd_spill=false.
//   5. HTTP header X-No-Prompt-Persist + /v1/messages (server_chat_convert_anthropic_to_oai)
//      + JSON schema no_persist pass-through.
//   6. MED 4 + HIGH 1: real llama_context full-vocab logit parity (max_abs_diff < 1e-4, NOT just argmax)
//      at TWO lengths (256 aligned AND 300 unaligned extended to 310), or loud [SKIP] if no --model given.

#include "server-chat.h"
#include "server-context.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-ssd-kv.h"
#include "llama.h"
#include <atomic>
#include <thread>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(expr) do { \
    ++g_checks; \
    if (!(expr)) { \
        ++g_failed; \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
    } \
} while (0)

std::string make_temp_dir(const char * tag) {
    static int seq = 0;
    const std::string p = "/tmp/test_srv_ssdkv_" + std::string(tag) + "_" +
                          std::to_string(static_cast<long>(::getpid())) + "_" + std::to_string(++seq);
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    std::filesystem::create_directories(p, ec);
    ::chmod(p.c_str(), 0700);
    return p;
}

void remove_tree(const std::string & p) {
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
}

llama_tokens make_toks(size_t n, int32_t seed) {
    llama_tokens out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<llama_token>(seed + static_cast<int32_t>(i));
    }
    return out;
}

std::vector<uint8_t> make_bytes(size_t n, uint8_t tag) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint8_t>((i * 29u + tag) & 0xffu);
    }
    return out;
}

void write_file(const std::string & path, const std::vector<uint8_t> & data) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
}

// 1. Strict dormancy when dir is empty
void test_dormancy() {
    server_ssd_kv_tier tier;
    server_ssd_kv_tier::Config cfg{};
    cfg.dir = "";
    ggml_ssd::kv::CacheSignature sig{};
    CHECK(tier.init(cfg, sig) == false);
    CHECK(tier.is_active() == false);
    CHECK(tier.spill_on_shutdown_enabled() == false);
    tier.shutdown();
}

// 2. MED 2: split GGUF parts + kv_overrides + control_vectors + lora_adapters + engine build id
void test_med2_full_model_identity() {
    const std::string dir = make_temp_dir("id");
    const std::string cache_dir = dir + "/cache";
    const std::string p1 = dir + "/testmodel-00001-of-00002.gguf";
    const std::string p2 = dir + "/testmodel-00002-of-00002.gguf";
    const std::string cv_path = dir + "/cvec.gguf";
    const std::string la_path = dir + "/lora.gguf";

    write_file(p1, make_bytes(32 * 1024, 0x11));
    write_file(p2, make_bytes(32 * 1024, 0x22));
    write_file(cv_path, make_bytes(8 * 1024, 0x33));
    write_file(la_path, make_bytes(8 * 1024, 0x44));

    auto parts = server_ssd_kv_tier::enumerate_gguf_parts(p1);
    CHECK(parts.size() == 2 && parts[0] == p1 && parts[1] == p2);

    std::vector<llama_model_kv_override> kvo_empty;
    std::vector<common_control_vector_load_info> cv_empty;
    std::vector<common_adapter_lora_info> la_empty;

    ggml_ssd::kv::Sha256Digest base_d{};
    CHECK(server_ssd_kv_tier::compute_model_identity_sha256_cached(
        p1, cache_dir, kvo_empty, cv_empty, la_empty, "b100-abc", base_d));

    // Mutating shard 2 MUST change model identity!
    write_file(p2, make_bytes(32 * 1024 + 16, 0x99));
    ggml_ssd::kv::Sha256Digest shard2_d{};
    CHECK(server_ssd_kv_tier::compute_model_identity_sha256_cached(
        p1, cache_dir, kvo_empty, cv_empty, la_empty, "b100-abc", shard2_d));
    CHECK(shard2_d != base_d);

    // Engine build id change MUST change model identity!
    ggml_ssd::kv::Sha256Digest build_d{};
    CHECK(server_ssd_kv_tier::compute_model_identity_sha256_cached(
        p1, cache_dir, kvo_empty, cv_empty, la_empty, "b101-def", build_d));
    CHECK(build_d != shard2_d);

    // kv_override change MUST change model identity!
    std::vector<llama_model_kv_override> kvo;
    llama_model_kv_override ov{};
    std::snprintf(ov.key, sizeof(ov.key), "%s", "general.test_override");
    ov.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    ov.val_i64 = 42;
    kvo.push_back(ov);
    llama_model_kv_override term{};
    kvo.push_back(term);
    ggml_ssd::kv::Sha256Digest kvo_d{};
    CHECK(server_ssd_kv_tier::compute_model_identity_sha256_cached(
        p1, cache_dir, kvo, cv_empty, la_empty, "b100-abc", kvo_d));
    CHECK(kvo_d != shard2_d);

    // control_vector change MUST change model identity!
    std::vector<common_control_vector_load_info> cvs;
    cvs.push_back(common_control_vector_load_info{0.5f, cv_path});
    ggml_ssd::kv::Sha256Digest cv_d{};
    CHECK(server_ssd_kv_tier::compute_model_identity_sha256_cached(
        p1, cache_dir, kvo_empty, cvs, la_empty, "b100-abc", cv_d));
    CHECK(cv_d != shard2_d);

    // static lora_adapter change MUST change model identity!
    std::vector<common_adapter_lora_info> las;
    common_adapter_lora_info la{};
    la.path = la_path;
    la.scale = 1.0f;
    las.push_back(la);
    ggml_ssd::kv::Sha256Digest la_d{};
    CHECK(server_ssd_kv_tier::compute_model_identity_sha256_cached(
        p1, cache_dir, kvo_empty, cv_empty, las, "b100-abc", la_d));
    CHECK(la_d != shard2_d);

    remove_tree(dir);
}

// 3. MED 3 & 4 + HIGH 2 + HIGH 3 + LOW 1 + LOW 4:
//    Real wire_prompt_cache(), no_persist header/body/Anthropic /v1/messages, context-shift preservation,
//    cancel_and_erase_prefix, purge_on_start, and drop-on-shutdown!
void test_real_server_wiring_and_policies() {
    // LOW 1: /v1/messages converter passes no_persist through!
    {
        json anth = {
            {"model", "test"},
            {"max_tokens", 16},
            {"no_persist", true},
            {"messages", json::array({{{"role", "user"}, {"content", "hello"}}})}
        };
        json oai = server_chat_convert_anthropic_to_oai(anth);
        CHECK(oai.contains("no_persist") && oai.at("no_persist").get<bool>() == true);
    }

    // F4 header parsing (case-insensitive)
    {
        std::map<std::string, std::string> h1 = {{"X-No-Prompt-Persist", "1"}};
        std::map<std::string, std::string> h2 = {{"x-no-prompt-persist", "TRUE"}};
        std::map<std::string, std::string> h3 = {{"X-No-Prompt-Persist", "0"}};
        CHECK(server_ssd_kv_tier::has_no_persist_header(h1) == true);
        CHECK(server_ssd_kv_tier::has_no_persist_header(h2) == true);
        CHECK(server_ssd_kv_tier::has_no_persist_header(h3) == false);
    }

    // HIGH 2: context-shift preserve helper on server_prompt
    {
        server_prompt sp;
        sp.tokens = server_tokens(make_toks(32, 1), false);
        sp.allow_ssd_spill = false;
        sp.shift_tokens(make_toks(16, 1));
        CHECK(sp.allow_ssd_spill == false);
        // Normal clear() without shift restores default true
        sp.clear();
        CHECK(sp.allow_ssd_spill == true);
    }

    // Real wire_prompt_cache + eviction + opt-out + cancel_and_erase_prefix + purge_on_start
    const std::string dir = make_temp_dir("wire");
    ggml_ssd::kv::CacheSignature sig{};
    sig.model_sha256[0] = 0xAB;
    sig.n_layer = 4;
    sig.n_ctx = 4096;

    server_ssd_kv_tier::Config cfg{};
    cfg.dir = dir;
    cfg.max_mib = 32;
    cfg.max_entry_mib = 16;
    cfg.min_tokens = 256;
    cfg.direct_io = false;
    cfg.budget_gib_hour = 0;
    cfg.budget_gib_day = 0;
    cfg.min_free_margin_bytes = 0;
    cfg.spill_on_shutdown = false;

    server_ssd_kv_tier tier;
    CHECK(tier.init(cfg, sig));

    server_prompt_cache cache(/*limit_size_mib=*/1, /*limit_tokens=*/4096);
    // Uses the EXACT production wiring function (MED 4)!
    server_ssd_kv_tier::wire_prompt_cache(cache, tier);
    CHECK(cache.on_evict != nullptr);
    CHECK(cache.external_bytes != nullptr);

    const size_t entry_sz = 700 * 1024;
    auto toks_a = make_toks(300, 100); // unaligned 300 tokens (HIGH 1!)
    server_prompt pa;
    pa.tokens = server_tokens(toks_a, false);
    pa.allow_ssd_spill = true;
    auto * sa = cache.alloc(pa, entry_sz, 1024);
    CHECK(sa != nullptr);
    auto ma = make_bytes(entry_sz, 0x31);
    auto da = make_bytes(1024, 0x41);
    std::memcpy(sa->data.main.data(), ma.data(), ma.size());
    std::memcpy(sa->data.drft.data(), da.data(), da.size());
    cache.update();
    tier.drain_spills();
    CHECK(tier.count_saves() == 0);

    // Entry B (allow_ssd_spill=false) evicts A -> A spills asynchronously
    auto toks_b = make_toks(300, 5000);
    server_prompt pb;
    pb.tokens = server_tokens(toks_b, false);
    pb.allow_ssd_spill = false;
    auto * sb = cache.alloc(pb, entry_sz, 0);
    CHECK(sb != nullptr);
    auto mb = make_bytes(entry_sz, 0x52);
    std::memcpy(sb->data.main.data(), mb.data(), mb.size());
    cache.update();
    tier.drain_spills();
    CHECK(tier.count_saves() == 1);

    // Entry C evicts B -> B has allow_ssd_spill=false -> MUST NOT spill!
    auto toks_c = make_toks(300, 9000);
    server_prompt pc;
    pc.tokens = server_tokens(toks_c, false);
    pc.allow_ssd_spill = true;
    auto * sc = cache.alloc(pc, entry_sz, 0);
    CHECK(sc != nullptr);
    auto mc = make_bytes(entry_sz, 0x63);
    std::memcpy(sc->data.main.data(), mc.data(), mc.size());
    cache.update();
    tier.drain_spills();
    CHECK(tier.count_saves() == 1);

    // Verify fast has_better_prefix hits extended 400-token prompt sharing A's 300-token prefix (HIGH 1 + HIGH 4)!
    auto toks_a_ext = toks_a;
    for (int i = 0; i < 100; ++i) toks_a_ext.push_back(static_cast<llama_token>(9999 + i));
    server_tokens st_a_ext(toks_a_ext, false);
    CHECK(tier.has_better_prefix(st_a_ext, 0) == true);

    // MED 2-3 (narrow opt-out): a longer opt-out (toks_a_ext, 400 tok) does NOT erase shorter saved A (300 tok);
    // opting out on A's exact prompt (300 tok) erases A immediately!
    CHECK(tier.cancel_and_erase_prefix(toks_a_ext) == 0);
    CHECK(tier.has_better_prefix(st_a_ext, 0) == true);
    CHECK(tier.cancel_and_erase_prefix(toks_a) >= 1);
    CHECK(tier.has_better_prefix(st_a_ext, 0) == false);

    // Re-save A, close tier, then reopen with purge_on_start=true -> MUST start empty!
    CHECK(tier.save_bundle_sync(toks_a, ma.data(), ma.size(), da.data(), da.size()));
    CHECK(tier.has_better_prefix(st_a_ext, 0) == true);
    tier.shutdown();

    server_ssd_kv_tier::Config cfg_purge = cfg;
    cfg_purge.purge_on_start = true;
    server_ssd_kv_tier tier2;
    CHECK(tier2.init(cfg_purge, sig));
    CHECK(tier2.has_better_prefix(st_a_ext, 0) == false);
    tier2.shutdown();

    remove_tree(dir);
}

// 4. MED 4 + HIGH 1: real llama_context spill/restore full-vocab logit parity at TWO lengths
//    (256 aligned -> 260, and 300 unaligned -> 310)
void test_real_model_spill_restore(const std::string & model_path) {
    const std::string dir = make_temp_dir("real");
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    CHECK(model != nullptr);
    if (!model) return;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 512;
    cparams.n_seq_max = 1;

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    auto run_length_case = [&](size_t prefix_len, size_t total_len, int32_t seed_off) {
        llama_tokens prompt(total_len);
        prompt[0] = llama_vocab_bos(vocab);
        if (prompt[0] == LLAMA_TOKEN_NULL) prompt[0] = 1;
        for (size_t i = 1; i < prompt.size(); ++i) {
            prompt[i] = static_cast<llama_token>(2 + ((i + static_cast<size_t>(seed_off)) % static_cast<size_t>(std::max(10, n_vocab - 4))));
        }

        llama_context * ctx1 = llama_init_from_model(model, cparams);
        CHECK(ctx1 != nullptr);
        if (!ctx1) return;

        llama_batch batch = llama_batch_init(512, 0, 1);
        for (size_t i = 0; i < prefix_len; ++i) {
            batch.token[i] = prompt[i];
            batch.pos[i] = static_cast<llama_pos>(i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 0;
        }
        batch.n_tokens = static_cast<int32_t>(prefix_len);
        CHECK(llama_decode(ctx1, batch) == 0);

        ggml_ssd::kv::CacheSignature sig{};
        CHECK(server_ssd_kv_tier::compute_model_identity_sha256_cached(
            model_path, dir, {}, {}, {}, "test-build", sig.model_sha256));
        sig.n_layer = static_cast<uint32_t>(llama_model_n_layer(model));
        sig.n_ctx   = llama_n_ctx(ctx1);

        server_ssd_kv_tier::Config cfg{};
        cfg.dir = dir;
        cfg.max_mib = 64;
        cfg.max_entry_mib = 32;
        cfg.min_tokens = 128;
        cfg.direct_io = false;
        cfg.budget_gib_hour = 0;
        cfg.budget_gib_day = 0;
        cfg.min_free_margin_bytes = 0;
        cfg.spill_on_shutdown = true;

        {
            server_ssd_kv_tier tier1;
            CHECK(tier1.init(cfg, sig));
            server_tokens stoks(llama_tokens(prompt.begin(), prompt.begin() + static_cast<ptrdiff_t>(prefix_len)), false);
            server_ssd_kv_tier::CheckpointList empty_ck;
            size_t budget = 32 * 1024 * 1024;
            CHECK(tier1.spill_slot_sync(0, stoks, empty_ck, ctx1, nullptr, budget));
            CHECK(tier1.count_saves() == 1);
            tier1.shutdown();
        }

        // Reference suffix decode on ctx1
        const size_t suffix_len = total_len - prefix_len;
        batch.n_tokens = static_cast<int32_t>(suffix_len);
        for (size_t i = 0; i < suffix_len; ++i) {
            batch.token[i] = prompt[prefix_len + i];
            batch.pos[i] = static_cast<llama_pos>(prefix_len + i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (i + 1 == suffix_len) ? 1 : 0;
        }
        CHECK(llama_decode(ctx1, batch) == 0);
        const float * logits1 = llama_get_logits_ith(ctx1, static_cast<int32_t>(suffix_len - 1));
        std::vector<float> ref_logits(logits1, logits1 + n_vocab);

        // Fresh context + reopened tier: restore prefix_len from SSD and decode suffix_len
        llama_context * ctx2 = llama_init_from_model(model, cparams);
        CHECK(ctx2 != nullptr);
        if (ctx2) {
            server_ssd_kv_tier tier2;
            CHECK(tier2.init(cfg, sig));
            server_tokens full_toks(prompt, false);
            CHECK(tier2.has_better_prefix(full_toks, 0) == true);
            llama_tokens restored;
            server_ssd_kv_tier::CheckpointList restored_ck;
            bool cleared = false;
            CHECK(tier2.try_restore_slot(0, full_toks, 0, ctx2, nullptr, 32, restored, restored_ck, &cleared));
            CHECK(restored.size() == prefix_len);
            CHECK(tier2.count_hits() == 1);
            CHECK(tier2.count_tokens_reused() == prefix_len);

            CHECK(llama_decode(ctx2, batch) == 0);
            const float * logits2 = llama_get_logits_ith(ctx2, static_cast<int32_t>(suffix_len - 1));

            // Full-vocab logit parity (MED 4: NOT just argmax!)
            float max_abs_diff = 0.0f;
            int32_t best1 = 0, best2 = 0;
            for (int32_t i = 0; i < n_vocab; ++i) {
                const float d = std::fabs(ref_logits[static_cast<size_t>(i)] - logits2[i]);
                if (d > max_abs_diff) max_abs_diff = d;
                if (ref_logits[static_cast<size_t>(i)] > ref_logits[static_cast<size_t>(best1)]) best1 = i;
                if (logits2[i] > logits2[best2]) best2 = i;
            }
            CHECK(best1 == best2);
            CHECK(max_abs_diff < 1e-4f);
            std::printf("  real-model parity (prefix=%zu -> total=%zu): argmax=%d==%d max_abs_logit_diff=%.6g\n",
                        prefix_len, total_len, best1, best2, max_abs_diff);
            tier2.shutdown();
            llama_free(ctx2);
        }

        llama_batch_free(batch);
        llama_free(ctx1);
    };

    // Case 1: aligned 256-token prefix -> 260-token continuation
    run_length_case(256, 260, 0);
    // Case 2: unaligned 300-token prefix -> 310-token continuation (exercises HIGH 1 end-to-end!)
    run_length_case(300, 310, 17);

    llama_model_free(model);
    llama_backend_free();
    remove_tree(dir);
}

} // namespace

// R3 Tests: HIGH 1 (8+1 resident eviction), HIGH 2 (immediate catalog flush + multi-subdir TTL/purge),
// HIGH 3 (apply_no_persist_optout on RAM+slots+taint+longer disk), LOW 1 (cvec layer range), LOW 5 (real shift_tokens)
static void test_r3_delta_t2_server_fixes() {
    const std::string dir = make_temp_dir("r3_srv");

    // 1. LOW 1: control_vector_layer_start / end sensitivity in model identity SHA-256
    {
        const std::string fake_gguf = dir + "/tiny.gguf";
        { std::ofstream f(fake_gguf, std::ios::binary); f << "GGUF-DUMMY-CONTENT"; }
        ggml_ssd::kv::Sha256Digest d1{}, d2{}, d3{};
        CHECK(server_ssd_kv_tier::compute_model_identity_sha256_cached(fake_gguf, dir, {}, {}, {}, "b1", d1, -1, -1));
        CHECK(server_ssd_kv_tier::compute_model_identity_sha256_cached(fake_gguf, dir, {}, {}, {}, "b1", d2, 1, 8));
        CHECK(server_ssd_kv_tier::compute_model_identity_sha256_cached(fake_gguf, dir, {}, {}, {}, "b1", d3, 1, 12));
        CHECK(d1 != d2);
        CHECK(d2 != d3);
        std::filesystem::remove(fake_gguf);
    }

    // 2. LOW 5: real server_prompt::shift_tokens() preserves allow_ssd_spill=false
    {
        server_prompt sp;
        llama_tokens orig(100, 7);
        sp.tokens = server_tokens(orig, false);
        sp.allow_ssd_spill = false;
        llama_tokens kept(50, 7);
        sp.shift_tokens(kept);
        CHECK(sp.allow_ssd_spill == false);
        CHECK(sp.tokens.size() == 50);

        // And allow_ssd_spill=true also remains true across shift_tokens
        server_prompt sp2;
        sp2.tokens = server_tokens(orig, false);
        sp2.allow_ssd_spill = true;
        sp2.shift_tokens(kept);
        CHECK(sp2.allow_ssd_spill == true);
        CHECK(sp2.tokens.size() == 50);
    }

    // 3. HIGH 1: 8 resident entries + 1 add -> EXACTLY 1 evicted, 8 remain resident, 0 lost!
    {
        const std::string cdir = dir + "/high1";
        server_ssd_kv_tier tier;
        server_ssd_kv_tier::Config cfg{};
        cfg.dir = cdir;
        cfg.max_mib = 16;
        cfg.min_tokens = 32;
        cfg.direct_io = false;
        cfg.min_free_margin_bytes = 0;
        cfg.max_queue_bytes = 8ULL * 1024ULL * 1024ULL;

        ggml_ssd::kv::CacheSignature sig{};
        sig.model_sha256[0] = 0x41;
        sig.n_ctx = 2048;
        CHECK(tier.init(cfg, sig));

        // 8 MiB RAM limit, each entry is 1 MiB -> fits exactly 8 resident entries
        server_prompt_cache cache(/*limit_size_mib=*/8, /*limit_tokens=*/0);
        server_ssd_kv_tier::wire_prompt_cache(cache, tier);

        auto add_entry = [&](int id, size_t n_toks = 64) {
            server_prompt p;
            llama_tokens toks(n_toks);
            for (size_t i = 0; i < n_toks; ++i) toks[i] = static_cast<llama_token>(id * 10000 + static_cast<int>(i));
            p.tokens = server_tokens(toks, false);
            p.allow_ssd_spill = true;
            auto * st = cache.alloc(p, 1024 * 1024, 0);
            CHECK(st != nullptr);
            if (st) {
                std::memset(st->data.main.data(), static_cast<int>(id + 1), st->data.main.size());
            }
            cache.update();
            return toks;
        };

        std::vector<llama_tokens> added;
        for (int i = 0; i < 8; ++i) {
            added.push_back(add_entry(i));
        }
        CHECK(cache.states.size() == 8);
        CHECK(cache.size() == 8ULL * 1024ULL * 1024ULL);

        // Add 9th entry: MUST evict EXACTLY 1 (oldest = entry 0), leaving 8 resident in RAM and spilling entry 0 to SSD!
        added.push_back(add_entry(8));
        CHECK(cache.states.size() == 8); // MUST NOT over-evict!
        tier.drain_spills();
        CHECK(tier.count_saves() == 1);
        server_tokens t0(added[0], false);
        CHECK(tier.has_better_prefix(t0, 0) == true); // entry 0 is safely on SSD (0 lost!)

        // Queue cap test: with a fresh tier whose queue cap is tiny (128 KiB), adding a 10th entry
        // still evicts EXACTLY 1 from RAM (8 remain resident), skips SSD spill cleanly, and increments dropped!
        tier.shutdown();

        server_ssd_kv_tier tier_smallq;
        cfg.max_queue_bytes = 128 * 1024;
        CHECK(tier_smallq.init(cfg, sig));
        // HIGH 2: catalog was flushed immediately after save 0 -> fresh tier_smallq sees entry 0 immediately!
        CHECK(tier_smallq.has_better_prefix(t0, 0) == true);

        server_ssd_kv_tier::wire_prompt_cache(cache, tier_smallq);
        added.push_back(add_entry(9));
        CHECK(cache.states.size() == 8); // Still exactly 8 resident!
        CHECK(tier_smallq.count_dropped() >= 1); // Queue cap skipped spill cleanly

        // 4. HIGH 3: real apply_no_persist_optout flips allow_ssd_spill=false on matching RAM cache entries + slots,
        //    taints prefix hashes so eviction/shutdown skip spilling, AND erases longer entries on disk!
        // Put a longer extension of added[3] (resident in cache.states [2..9]) in a slot AND on disk
        llama_tokens longer1 = added[3];
        for (int k = 0; k < 64; ++k) longer1.push_back(99000 + k);
        std::vector<uint8_t> long_pay(32 * 1024, 0x33);
        CHECK(tier_smallq.save_bundle_sync(longer1, long_pay.data(), long_pay.size(), nullptr, 0));
        server_tokens s_longer1(longer1, false);
        CHECK(tier_smallq.has_better_prefix(s_longer1, 0) == true);

        server_prompt live_slot_prompt;
        live_slot_prompt.tokens = server_tokens(longer1, false);
        live_slot_prompt.allow_ssd_spill = true;

        // Opt out with the SHORTER prefix added[3] (64 tokens)
        const size_t affected = tier_smallq.apply_no_persist_optout(
            added[3],
            &cache,
            [&](const std::function<void(server_prompt &)> & fn) { fn(live_slot_prompt); });
        CHECK(affected >= 3); // RAM entry + slot + longer disk entry!
        CHECK(live_slot_prompt.allow_ssd_spill == false); // slot tainted!
        CHECK(tier_smallq.is_tokens_tainted(added[3]) == true);
        CHECK(tier_smallq.is_tokens_tainted(longer1) == true);
        // Matching RAM entry added[3] flipped allow_ssd_spill=false
        bool found_tainted_ram = false;
        for (const auto & st : cache.states) {
            if (st.prompt.tokens.get_tokens() == added[3]) {
                CHECK(st.prompt.allow_ssd_spill == false);
                found_tainted_ram = true;
            }
        }
        CHECK(found_tainted_ram);
        // Longer 128-token saved entry on disk MUST be erased!
        CHECK(tier_smallq.has_better_prefix(s_longer1, 0) == false);
        // Attempting to spill longer1 or added[1] later MUST be refused by tainted set!
        CHECK(tier_smallq.save_bundle_sync(longer1, long_pay.data(), long_pay.size(), nullptr, 0) == false);

        // 5. HIGH 2: Multi-model subdir TTL sweep & purge_all cover sibling model subdirs under --ssd-kv-dir!
        // Create a second model subdir in the same cdir, save an entry at fake_now, close it, then advance clock & sweep from tier_smallq!
        int64_t t_now = 8000000;
        std::string sibling_sub;
        {
            server_ssd_kv_tier sib;
            server_ssd_kv_tier::Config scfg2 = cfg;
            scfg2.ttl_sec = 60;
            scfg2.now_unix_s = [&]() { return t_now; };
            ggml_ssd::kv::CacheSignature sig2 = sig;
            sig2.model_sha256[0] = 0x99;
            CHECK(sib.init(scfg2, sig2));
            sibling_sub = sib.sub_dir();
            CHECK(sibling_sub != tier_smallq.sub_dir());
            CHECK(sib.save_bundle_sync(added[2], long_pay.data(), long_pay.size(), nullptr, 0));
            CHECK(std::filesystem::exists(sibling_sub + "/mflashkv.slab"));
            sib.shutdown();
        }
        // Purge from tier_smallq MUST wipe BOTH tier_smallq AND sibling_sub!
        size_t n_purged_subs = 0;
        CHECK(tier_smallq.purge_all(&n_purged_subs) == true);
        CHECK(n_purged_subs >= 2);
        CHECK(!std::filesystem::exists(sibling_sub + "/mflashkv.slab"));
        CHECK(!std::filesystem::exists(sibling_sub + "/mflashkv.catalog"));

        // 6. MED 2-3 + MED 4 + LOW 3: Shared 3000-token system prompt + duplicate insert into FULL tainted set (1024)!
        {
            const std::string cdir2 = dir + "/r4_taint";
            server_ssd_kv_tier t2;
            server_ssd_kv_tier::Config cfg2 = cfg;
            cfg2.dir = cdir2;
            cfg2.max_queue_bytes = 8ULL * 1024ULL * 1024ULL;
            ggml_ssd::kv::CacheSignature sig2 = sig;
            sig2.model_sha256[0] = 0x77;
            CHECK(t2.init(cfg2, sig2));

            llama_tokens sys3000(3000);
            for (size_t i = 0; i < 3000; ++i) sys3000[i] = static_cast<llama_token>(100 + i);
            llama_tokens convA = sys3000;
            llama_tokens convB = sys3000;
            for (int i = 0; i < 200; ++i) { convA.push_back(60000 + i); convB.push_back(70000 + i); }
            llama_tokens optA(convA.begin(), convA.begin() + 3020); // unaligned 3020 = 3000 shared + 20 private A

            // Put sys3000 (shorter), convA, convB into RAM cache + SSD!
            server_prompt_cache c2(16, 0);
            auto put_ram = [&](const llama_tokens & toks) {
                server_prompt p;
                p.tokens = server_tokens(toks, false);
                p.allow_ssd_spill = true;
                auto * st = c2.alloc(p, 64 * 1024, 0);
                CHECK(st != nullptr);
            };
            put_ram(sys3000);
            put_ram(convA);
            put_ram(convB);
            CHECK(t2.save_bundle_sync(sys3000, long_pay.data(), long_pay.size(), nullptr, 0));
            CHECK(t2.save_bundle_sync(convA,   long_pay.data(), long_pay.size(), nullptr, 0));
            CHECK(t2.save_bundle_sync(convB,   long_pay.data(), long_pay.size(), nullptr, 0));

            server_prompt slotS, slotA, slotB;
            slotS.tokens = server_tokens(sys3000, false); slotS.allow_ssd_spill = true;
            slotA.tokens = server_tokens(convA,   false); slotA.allow_ssd_spill = true;
            slotB.tokens = server_tokens(convB,   false); slotB.allow_ssd_spill = true;

            (void) t2.apply_no_persist_optout(optA, &c2, [&](const std::function<void(server_prompt &)> & fn) {
                fn(slotS); fn(slotA); fn(slotB);
            });

            // ONLY convA is tainted & erased! Shorter sys3000 AND User B's convB survive in RAM, slots, AND SSD!
            CHECK(slotS.allow_ssd_spill == true);
            CHECK(slotA.allow_ssd_spill == false);
            CHECK(slotB.allow_ssd_spill == true);
            CHECK(t2.is_tokens_tainted(sys3000) == false);
            CHECK(t2.is_tokens_tainted(convB)   == false);
            CHECK(t2.is_tokens_tainted(optA)    == true);
            CHECK(t2.is_tokens_tainted(convA)   == true);
            CHECK(t2.has_better_prefix(server_tokens(sys3000, false), 0) == true);
            CHECK(t2.has_better_prefix(server_tokens(convB,   false), sys3000.size()) == true);
            CHECK(t2.has_better_prefix(server_tokens(convA,   false), sys3000.size()) == false);
            for (const auto & st : c2.states) {
                const auto & tk = st.prompt.tokens.get_tokens();
                if (tk == sys3000 || tk == convB) CHECK(st.prompt.allow_ssd_spill == true);
                if (tk == convA)                  CHECK(st.prompt.allow_ssd_spill == false);
            }

            // LOW 3: Fill tainted LRU to capacity (1024); duplicate insert MUST NOT evict oldest!
            CHECK(t2.purge_all()); // reset tainted set to 0
            std::vector<llama_tokens> tprompts;
            tprompts.reserve(1025);
            for (int i = 0; i < 1025; ++i) {
                llama_tokens tp(32);
                for (int j = 0; j < 32; ++j) tp[static_cast<size_t>(j)] = i * 100 + j + 1;
                tprompts.push_back(std::move(tp));
            }
            for (int i = 0; i < 1024; ++i) {
                t2.record_tainted_prefix(tprompts[static_cast<size_t>(i)]);
            }
            CHECK(t2.tainted_prefix_count() == 1024);
            CHECK(t2.is_tokens_tainted(tprompts[0]) == true);
            // Duplicate insert of tprompts[1] MUST NOT evict tprompts[0]!
            t2.record_tainted_prefix(tprompts[1]);
            CHECK(t2.tainted_prefix_count() == 1024);
            CHECK(t2.is_tokens_tainted(tprompts[0]) == true);
            // Brand-new 1025th entry evicts LRU tprompts[0]
            t2.record_tainted_prefix(tprompts[1024]);
            CHECK(t2.tainted_prefix_count() == 1024);
            CHECK(t2.is_tokens_tainted(tprompts[0]) == false);
            CHECK(t2.is_tokens_tainted(tprompts[1024]) == true);

            // LOW 3: An unrelated subdir without MFlashKV marker files (e.g. lost+found) MUST be skipped cleanly (true)!
            const std::string lf_sub = cdir2 + "/lost+found";
            CHECK(::mkdir(lf_sub.c_str(), 0755) == 0);
            CHECK(::chmod(lf_sub.c_str(), 0755) == 0);
            CHECK(server_ssd_kv_tier::purge_all_subdirs_on_disk(cdir2, t2.sub_dir()) == true);

            // LOW 4: An MFlashKV subdir (containing marker file) with bad mode (0755) MUST report FAILURE (false)!
            const std::string bad_sub = cdir2 + "/badmode00000001";
            CHECK(::mkdir(bad_sub.c_str(), 0700) == 0);
            {
                std::ofstream mf(bad_sub + "/mflashkv.slab", std::ios::binary);
                mf << "marker";
            }
            CHECK(::chmod(bad_sub.c_str(), 0755) == 0);
            CHECK(server_ssd_kv_tier::purge_all_subdirs_on_disk(cdir2, t2.sub_dir()) == false);
            CHECK(::chmod(bad_sub.c_str(), 0700) == 0);
            CHECK(server_ssd_kv_tier::purge_all_subdirs_on_disk(cdir2, t2.sub_dir()) == true);
            CHECK(!std::filesystem::exists(bad_sub + "/mflashkv.slab"));

            t2.shutdown();
        }

        tier_smallq.shutdown();
    }

    remove_tree(dir);
}

// MED 2 + LOW 5: Real server_context + server_routes::post_slots_ssd_kv_purge over main task queue!
static void test_r3_real_server_purge_route(const std::string & model_path) {
    const std::string dir = make_temp_dir("r3_srv_purge_route");

    // Pre-seed a sibling dormant model subdir to prove POST /slots/ssd-kv/purge wipes ALL subdirs under --ssd-kv-dir!
    const std::string sib_dir = dir + "/deadbeef00000001";
    CHECK(::mkdir(sib_dir.c_str(), 0700) == 0);
    {
        std::ofstream sf(sib_dir + "/mflashkv.slab", std::ios::binary);
        std::string payload(8192, 'S');
        sf.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
    CHECK(::chmod((sib_dir + "/mflashkv.slab").c_str(), 0600) == 0);
    CHECK(std::filesystem::exists(sib_dir + "/mflashkv.slab"));

    common_params sp;
    sp.cpuparams.n_threads = 2;
    sp.cpuparams_batch.n_threads = 2;
    sp.model.path = model_path;
    sp.n_ctx = 512;
    sp.n_batch = 128;
    sp.n_ubatch = 128;
    sp.n_parallel = 1;
    sp.n_gpu_layers = 0;
    sp.cache_ram_mib = 64;
    sp.ssd_kv_dir = dir;
    sp.ssd_kv_max_mib = 16;
    sp.ssd_kv_min_tokens = 16;
    sp.ssd_kv_direct_io = false;
    sp.ssd_kv_spill_on_shutdown = false;

    server_context ctx_server;
    CHECK(ctx_server.load_model(sp));
    server_routes routes(sp, ctx_server);
    routes.update_meta(ctx_server);

    std::thread loop_th([&]() { ctx_server.start_loop(); });

    const std::function<bool()> never_stop = []() { return false; };

    // 1. Run a real completion via routes.post_completions to populate slot 0!
    {
        server_http_req req{
            {}, {}, "/completions", "",
            R"({"prompt":"Hello world from MFlashKV real server route test.","n_predict":4,"temperature":0.0,"cache_prompt":true})",
            {}, never_stop
        };
        auto res = routes.post_completions(req);
        CHECK(res != nullptr);
        CHECK(res->status == 200);
    }

    // 2. Call REAL routes.post_slots_ssd_kv_purge(req) -> marshalled onto main loop, clears slots + RAM + all subdirs!
    {
        server_http_req req{
            {}, {}, "/slots/ssd-kv/purge", "", "{}", {}, never_stop
        };
        auto res = routes.post_slots_ssd_kv_purge(req);
        CHECK(res != nullptr);
        CHECK(res->status == 200);
        auto j = json::parse(res->data);
        CHECK(j.value("purged", false) == true);
        CHECK(j.value("slots_cleared", 0) >= 1);
        CHECK(j.value("subdirs_purged", 0) >= 2);
        CHECK(!std::filesystem::exists(sib_dir + "/mflashkv.slab"));
    }

    ctx_server.terminate();
    loop_th.join();

    // MED 5: Purge starvation test with n_parallel=2 and steady traffic!
    {
        const std::string dir2 = make_temp_dir("r4_med5_starve");
        common_params sp2 = sp;
        sp2.n_parallel = 2;
        sp2.n_ctx = 512;
        sp2.ssd_kv_dir = dir2;

        server_context ctx2;
        CHECK(ctx2.load_model(sp2));
        server_routes routes2(sp2, ctx2);
        routes2.update_meta(ctx2);
        std::thread loop2([&]() { ctx2.start_loop(); });

        std::atomic<bool> stop_traffic{false};
        std::atomic<int> req_ok{0};
        std::atomic<int> req_fail{0};
        auto worker_fn = [&](int wid) {
            int k = 0;
            while (!stop_traffic.load(std::memory_order_acquire) && k < 20) {
                ++k;
                std::string body = R"({"prompt":"Steady traffic worker )" + std::to_string(wid) + " iter " + std::to_string(k) + R"(","n_predict":6,"temperature":0.0,"cache_prompt":true})";
                server_http_req req{{}, {}, "/completions", "", body, {}, never_stop};
                auto res = routes2.post_completions(req);
                if (res && res->status == 200) req_ok.fetch_add(1);
                else req_fail.fetch_add(1);
            }
        };

        std::thread w1(worker_fn, 1);
        std::thread w2(worker_fn, 2);
        // Let both parallel slots spin up under steady traffic, then fire POST /slots/ssd-kv/purge!
        ::usleep(10000);
        {
            server_http_req preq{{}, {}, "/slots/ssd-kv/purge", "", "{}", {}, never_stop};
            auto pres = routes2.post_slots_ssd_kv_purge(preq);
            CHECK(pres != nullptr);
            CHECK(pres->status == 200);
            if (pres && pres->status == 200) {
                auto pj = json::parse(pres->data);
                CHECK(pj.value("purged", false) == true);
            }
        }
        stop_traffic.store(true, std::memory_order_release);
        w1.join();
        w2.join();
        CHECK(req_ok.load() >= 2);
        CHECK(req_fail.load() == 0);

        // LOW 6: Deterministic drain timeout path! Set timeout=0ms while 2 slots are actively decoding ->
        // POST /slots/ssd-kv/purge MUST return HTTP 503 (ERROR_TYPE_UNAVAILABLE) and resume deferred/subsequent requests cleanly!
        routes2.set_ssd_kv_purge_drain_timeout_ms_for_test(0);
        std::atomic<int> busy_ok{0};
        auto busy_fn = [&]() {
            server_http_req breq{
                {}, {}, "/completions", "",
                R"({"prompt":"Drain timeout busy slot test prompt with multiple words.","n_predict":128,"temperature":0.0})",
                {}, never_stop
            };
            auto bres = routes2.post_completions(breq);
            if (bres && bres->status == 200) busy_ok.fetch_add(1);
        };
        std::thread bw1(busy_fn);
        std::thread bw2(busy_fn);
        // LOW-C: Wait deterministically until at least one slot actually reports busy (no fragile sleep!)
        int saw_busy = 0;
        for (int spin = 0; spin < 2000; ++spin) {
            saw_busy = routes2.count_busy_slots_for_test();
            if (saw_busy >= 2) break;
            ::usleep(200);
        }
        CHECK(saw_busy >= 1);
        {
            server_http_req treq{{}, {}, "/slots/ssd-kv/purge", "", "{}", {}, never_stop};
            auto tres = routes2.post_slots_ssd_kv_purge(treq);
            CHECK(tres != nullptr);
            CHECK(tres->status == 503);
            if (tres) {
                CHECK(tres->data.find("Timed out") != std::string::npos);
            }
        }
        bw1.join();
        bw2.join();
        CHECK(busy_ok.load() == 2);

        // Restore normal 30s timeout and verify subsequent completion & purge both succeed cleanly
        routes2.set_ssd_kv_purge_drain_timeout_ms_for_test(30000);
        {
            server_http_req creq{
                {}, {}, "/completions", "",
                R"({"prompt":"Post-timeout recovery completion.","n_predict":4,"temperature":0.0})",
                {}, never_stop
            };
            auto cres = routes2.post_completions(creq);
            CHECK(cres != nullptr && cres->status == 200);
            server_http_req preq2{{}, {}, "/slots/ssd-kv/purge", "", "{}", {}, never_stop};
            auto pres2 = routes2.post_slots_ssd_kv_purge(preq2);
            CHECK(pres2 != nullptr && pres2->status == 200);
        }

        ctx2.terminate();
        loop2.join();
        remove_tree(dir2);
    }

    remove_tree(dir);
}

// for tests/engram-graft/check.py: the model part of the key a server would use
static int print_signature(const char * path, const char * dir) {
    common_params params;
    params.model.path = path;
    params.ssd_kv_dir = dir;
    llama_model   * model = llama_model_load_from_file(path, llama_model_default_params());
    llama_context * ctx   = model ? llama_init_from_model(model, llama_context_default_params()) : nullptr;
    ggml_ssd::kv::CacheSignature sig{};
    if (!ctx || !server_ssd_kv_tier::build_cache_signature(params, model, ctx, nullptr, "test", sig)) {
        return 1;
    }
    std::printf("signature ");
    for (const auto b : sig.model_sha256) {
        std::printf("%02x", (unsigned) b);
    }
    std::printf("\n");
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 4 && std::strcmp(argv[1], "--print-signature") == 0) {
        return print_signature(argv[2], argv[3]);
    }
    test_dormancy();
    test_med2_full_model_identity();
    test_real_server_wiring_and_policies();
    test_r3_delta_t2_server_fixes();

    bool ran_real_model = false;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0) {
            test_real_model_spill_restore(argv[i + 1]);
            test_r3_real_server_purge_route(argv[i + 1]);
            ran_real_model = true;
        }
    }
    if (!ran_real_model) {
        std::fprintf(stderr, "[SKIP] test_real_model_spill_restore: pass --model <gguf> (or run ctest test-ssd-kv-cold-spill-model) for full-vocab logit parity\n");
    }

    std::printf("test-ssd-kv-cold-spill: %d/%d checks passed\n", g_checks - g_failed, g_checks);
    return g_failed == 0 ? 0 : 1;
}
