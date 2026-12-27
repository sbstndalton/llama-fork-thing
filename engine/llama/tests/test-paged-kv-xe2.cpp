#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-paged-kv.h"
#include "llama-kv-paged.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { \
        ++g_pass; \
    } else { \
        ++g_fail; \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
    } \
} while (0)

static void test_config_parsing() {
    auto v1 = llama_kv_paged_parse_u32_list("131072");
    CHECK(v1.size() == 1 && v1[0] == 131072u, "single hot_cells parse");

    auto v2 = llama_kv_paged_parse_u32_list("131072,262144");
    CHECK(v2.size() == 2 && v2[0] == 131072u && v2[1] == 262144u, "asymmetric per-device hot_cells parse");

    auto v3 = llama_kv_paged_parse_flag_list("1,0");
    CHECK(v3.size() == 2 && v3[0] == 1 && v3[1] == 0, "per-device idx_host flag parse");

    CHECK(llama_kv_paged_dev_index("SYCL0") == 0, "dev index SYCL0");
    CHECK(llama_kv_paged_dev_index("SYCL1") == 1, "dev index SYCL1");
    CHECK(llama_kv_paged_dev_index("CPU") == -1, "dev index CPU");

    llama_kv_paged_config cfg;
    cfg.hot_cells_per_dev = { 131072u, 262144u };
    cfg.page_cells = 256u;
    cfg.idx_host_dev = { 1, 0 };
    CHECK(cfg.hot_cells_for_dev(0, 1048576u) == 131072u, "dev0 asymmetric hot cells");
    CHECK(cfg.hot_cells_for_dev(1, 1048576u) == 262144u, "dev1 asymmetric hot cells");
    CHECK(cfg.hot_cells_for_dev(0, 65536u) == 0u, "hot >= kv_size disables paging");
    CHECK(cfg.idx_host_for_dev(0) == true, "dev0 idx host true");
    CHECK(cfg.idx_host_for_dev(1) == false, "dev1 idx host false");
}

static void test_page_table_lifecycle() {
    // Small simulated cache: 2048 logical cells, 1024 hot VRAM cells, 256 cells/page (8 logical pages, 4 hot slots)
    llama_kv_page_table pt;
    pt.init(2048, 1024, 256);
    CHECK(pt.n_pages == 8 && pt.n_hot_pages == 4, "page table dimensions");
    CHECK(pt.identity_valid, "identity initially valid");

    std::vector<llama_kv_page_table::page_action> actions;
    std::vector<int64_t> phys;

    // 1. Write cells 0..1023 -> 100% identity hot, 0 evictions, 0 flushes
    std::vector<int64_t> batch(256);
    for (int p = 0; p < 4; ++p) {
        for (int i = 0; i < 256; ++i) {
            batch[(size_t) i] = p * 256 + i;
        }
        CHECK(pt.prepare_write(batch.data(), batch.size(), actions, phys), "prepare_write hot page");
        CHECK(actions.empty(), "zero eviction/reload actions inside hot window");
        CHECK(phys[0] == p * 256 && phys[255] == p * 256 + 255, "identity physical mapping");
    }
    CHECK(pt.is_identity_for_prefix(1024), "identity valid across full hot window");
    CHECK(pt.n_evictions == 0 && pt.n_flushes == 0, "no evictions within hot window");

    // 2. Write page 4 (cells 1024..1279) -> evicts LRU page 0, emits EVICT_FLUSH_D2H(page=0, slot=0)
    for (int i = 0; i < 256; ++i) {
        batch[(size_t) i] = 1024 + i;
    }
    CHECK(pt.prepare_write(batch.data(), batch.size(), actions, phys), "prepare_write page 4");
    CHECK(actions.size() == 1 &&
          actions[0].kind == llama_kv_page_table::page_action::EVICT_FLUSH_D2H &&
          actions[0].page == 0 && actions[0].slot == 0, "evict page 0 flush D2H from slot 0");
    CHECK(pt.page_to_slot[0] == -1 && pt.page_in_cold[0] == 1, "page 0 now cold in RAM");
    CHECK(pt.page_to_slot[4] == 0 && phys[0] == 0 && phys[255] == 255, "page 4 mapped to slot 0");
    CHECK(!pt.identity_valid, "identity cleared after eviction");

    // 3. Cross-page ubatch touching page 4 (already hot in slot 0) + page 5 (new) -> pins page 4, evicts LRU page 1!
    std::vector<int64_t> cross(4);
    cross[0] = 1278; // page 4
    cross[1] = 1279; // page 4
    cross[2] = 1280; // page 5
    cross[3] = 1281; // page 5
    CHECK(pt.prepare_write(cross.data(), cross.size(), actions, phys), "prepare_write cross-page");
    CHECK(actions.size() == 1 && actions[0].page == 1 && actions[0].slot == 1, "evict LRU page 1 not pinned page 4");
    CHECK(pt.page_to_slot[4] == 0 && pt.page_to_slot[5] == 1, "page 4 kept, page 5 in slot 1");

    // 4. Cold-page hit tracking & promotion (threshold=3): hit cold page 0 three times -> promotes page 0 into LRU slot 2!
    int32_t cold_p = 0;
    pt.record_accesses_and_promote(&cold_p, 1, 3, 1, actions);
    CHECK(actions.empty() && pt.page_to_slot[0] == -1, "hit 1 < threshold");
    pt.record_accesses_and_promote(&cold_p, 1, 3, 1, actions);
    CHECK(actions.empty() && pt.page_to_slot[0] == -1, "hit 2 < threshold");
    pt.record_accesses_and_promote(&cold_p, 1, 3, 1, actions);
    CHECK(actions.size() == 2 &&
          actions[0].kind == llama_kv_page_table::page_action::EVICT_FLUSH_D2H &&
          actions[0].page == 2 && actions[0].slot == 2 &&
          actions[1].kind == llama_kv_page_table::page_action::PROMOTE_H2D &&
          actions[1].page == 0 && actions[1].slot == 2, "hit 3 promotes cold page 0 into LRU slot 2");
    CHECK(pt.page_to_slot[0] == 2 && pt.n_promotions == 1, "page 0 promoted");

    // 5. Partial-page write back into cold page 1 -> emits EVICT_FLUSH + RELOAD_H2D(page=1) so prior cells survive!
    int64_t mid_cell = 256 + 100; // page 1 (cold in RAM)
    CHECK(pt.prepare_write(&mid_cell, 1, actions, phys), "partial write to cold page 1");
    bool saw_reload = false;
    for (const auto & a : actions) {
        if (a.kind == llama_kv_page_table::page_action::RELOAD_H2D && a.page == 1) {
            saw_reload = true;
        }
    }
    CHECK(saw_reload, "cold page reloaded before partial overwrite");

    // 6. flush_all_dirty flushes every remaining dirty slot
    pt.flush_all_dirty(actions);
    CHECK(!actions.empty(), "flush_all_dirty emits flushes");
    for (uint32_t s = 0; s < pt.n_hot_pages; ++s) {
        CHECK(pt.slot_dirty[s] == 0, "slot clean after flush_all_dirty");
    }

    // 7. ensure_identity_prefix restores identity for short prefix <= hot_cells
    pt.ensure_identity_prefix(512, actions);
    CHECK(pt.is_identity_for_prefix(512), "identity restored for prefix 512");

    // 8. clear resets completely
    pt.clear();
    CHECK(pt.identity_valid && pt.page_to_slot[0] == -1 && pt.slot_to_page[0] == -1, "clear resets page table");
}

// Verify GGML_INTERNAL_OP_PAGED_SPARSE_FA exact numerical parity:
// Unpaged (all KV in hot buffer) vs Paged (half pages evicted to cold buffer, half hot in permuted slots),
// unsorted indices, causal -inf masking, across decode (n_q=1,3) and prefill (n_q=33) shapes!
static void test_paged_sparse_fa_parity() {
    constexpr int64_t D          = 256;
    constexpr int64_t H          = 16;
    constexpr int64_t n_kv       = 1024;
    constexpr int64_t hot_cells  = 512;
    constexpr int32_t page_cells = 256;
    constexpr int32_t n_pages    = (int32_t) (n_kv / page_cells); // 4 logical pages, 2 hot slots
    constexpr int64_t top_k      = 64;
    const float kq_scale         = 1.0f / std::sqrt((float) D);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    // Generate full logical K and V in q8_0
    const size_t row_sz = ggml_row_size(GGML_TYPE_Q8_0, D);
    std::vector<uint8_t> k_full(n_kv * row_sz);
    std::vector<uint8_t> v_full(n_kv * row_sz);
    std::vector<float> tmp(D);
    for (int64_t c = 0; c < n_kv; ++c) {
        for (int64_t d = 0; d < D; ++d) tmp[(size_t) d] = dist(rng);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), k_full.data() + (size_t) c * row_sz, 0, 1, D, nullptr);
        for (int64_t d = 0; d < D; ++d) tmp[(size_t) d] = dist(rng);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, tmp.data(), v_full.data() + (size_t) c * row_sz, 0, 1, D, nullptr);
    }

    // Simulate tiered layout:
    // Logical page 0 -> COLD (-1)
    // Logical page 1 -> HOT slot 1
    // Logical page 2 -> COLD (-1)
    // Logical page 3 -> HOT slot 0
    // (Permuted hot slots + cold backing store! Hot buffer deliberately zeroed for cold pages,
    //  Cold buffer deliberately poisoned for hot pages to prove the kernel reads the RIGHT tier!)
    std::vector<int32_t> page_table = { -1, 1, -1, 0 };
    std::vector<uint8_t> k_hot(hot_cells * row_sz, 0);
    std::vector<uint8_t> v_hot(hot_cells * row_sz, 0);
    std::vector<uint8_t> k_cold(n_kv * row_sz, 0x5A); // poison non-cold pages!
    std::vector<uint8_t> v_cold(n_kv * row_sz, 0x5A);

    for (int p = 0; p < n_pages; ++p) {
        const size_t p_off = (size_t) p * page_cells * row_sz;
        const size_t p_len = (size_t) page_cells * row_sz;
        if (page_table[(size_t) p] >= 0) {
            const size_t s_off = (size_t) page_table[(size_t) p] * page_cells * row_sz;
            std::memcpy(k_hot.data() + s_off, k_full.data() + p_off, p_len);
            std::memcpy(v_hot.data() + s_off, v_full.data() + p_off, p_len);
        } else {
            std::memcpy(k_cold.data() + p_off, k_full.data() + p_off, p_len);
            std::memcpy(v_cold.data() + p_off, v_full.data() + p_off, p_len);
        }
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr, "cpu backend init");

    for (int64_t n_q : { 1, 3, 33 }) {
        // Random Q [D, n_q, H, 1], unsorted indices [top_k, n_q] mixing hot+cold pages, mask [n_kv, n_q] F16
        std::vector<float> q_data((size_t) (D * n_q * H));
        for (float & x : q_data) x = dist(rng);

        std::vector<int32_t> idx_data((size_t) (top_k * n_q));
        std::vector<ggml_fp16_t> mask_data((size_t) (n_kv * n_q));
        std::vector<int32_t> perm((size_t) n_kv);
        std::iota(perm.begin(), perm.end(), 0);
        for (int64_t r = 0; r < n_q; ++r) {
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int64_t j = 0; j < top_k; ++j) {
                idx_data[(size_t) (r * top_k + j)] = perm[(size_t) j];
            }
            const int64_t causal_lim = (r == 0) ? 400 : (n_kv - 10);
            for (int64_t c = 0; c < n_kv; ++c) {
                mask_data[(size_t) (r * n_kv + c)] = ggml_fp32_to_fp16(c <= causal_lim ? 0.0f : -INFINITY);
            }
        }

        auto run_case = [&](bool paged) -> std::vector<float> {
            ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * tQ   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_q, H, 1);
            ggml_tensor * tK   = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, D, paged ? hot_cells : n_kv, 1, 1);
            ggml_tensor * tV   = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, D, paged ? hot_cells : n_kv, 1, 1);
            ggml_tensor * tIdx = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, n_q);
            ggml_tensor * tM   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_q);
            ggml_tensor * tPT  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pages);

            ggml_paged_sparse_fa_meta meta = {};
            meta.magic            = GGML_PAGED_SPARSE_FA_MAGIC;
            meta.is_paged         = paged ? 1 : 0;
            meta.cold_is_usm_host = 0;
            meta.page_cells       = page_cells;
            meta.n_pages          = n_pages;
            meta.n_hot_cells      = (int32_t) hot_cells;
            meta.k_cold_ptr       = paged ? k_cold.data() : nullptr;
            meta.v_cold_ptr       = paged ? v_cold.data() : nullptr;
            meta.k_cold_nb1       = row_sz;
            meta.v_cold_nb1       = row_sz;

            ggml_tensor * args[6] = { tQ, tK, tV, tIdx, tM, tPT };
            ggml_tensor * out = ggml_custom_4d(ctx, GGML_TYPE_F32, D, H, n_q, 1,
                    args, 6, nullptr, GGML_N_TASKS_MAX,
                    const_cast<char *>(GGML_INTERNAL_OP_PAGED_SPARSE_FA));
            uint64_t pbits = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&meta));
            int32_t n_kv_i = (int32_t) n_kv;
            std::memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS + 0], &pbits, sizeof(pbits));
            std::memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS + 2], &kq_scale, sizeof(kq_scale));
            std::memcpy(&out->op_params[GGML_INTERNAL_OP_PARAMS + 3], &n_kv_i, sizeof(n_kv_i));

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
            ggml_backend_tensor_set(tQ,   q_data.data(),   0, q_data.size() * sizeof(float));
            ggml_backend_tensor_set(tK,   paged ? k_hot.data() : k_full.data(), 0, (paged ? hot_cells : n_kv) * row_sz);
            ggml_backend_tensor_set(tV,   paged ? v_hot.data() : v_full.data(), 0, (paged ? hot_cells : n_kv) * row_sz);
            ggml_backend_tensor_set(tIdx, idx_data.data(), 0, idx_data.size() * sizeof(int32_t));
            ggml_backend_tensor_set(tM,   mask_data.data(),0, mask_data.size() * sizeof(ggml_fp16_t));
            ggml_backend_tensor_set(tPT,  page_table.data(),0, page_table.size() * sizeof(int32_t));

            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            ggml_backend_graph_compute(cpu, gf);

            std::vector<float> res((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return res;
        };

        auto ref_out   = run_case(false);
        auto paged_out = run_case(true);
        float max_diff = 0.0f;
        bool any_nan = false;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            if (!std::isfinite(ref_out[i]) || !std::isfinite(paged_out[i])) {
                any_nan = true;
            }
            max_diff = std::max(max_diff, std::fabs(ref_out[i] - paged_out[i]));
        }
        CHECK(!any_nan && max_diff == 0.0f, "paged vs unpaged sparse FA exact parity");
    }

    ggml_backend_free(cpu);
}

// Verify GGML_INTERNAL_OP_HOST_INDEXER_CPY + GGML_INTERNAL_OP_HOST_INDEXER exact parity vs ggml_lightning_indexer
static void test_host_indexer_parity() {
    constexpr int64_t dim    = 128;
    constexpr int64_t heads  = 4;
    constexpr int64_t n_kv   = 512;
    constexpr int64_t n_tok  = 3;

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const size_t row_sz = ggml_row_size(GGML_TYPE_Q8_0, dim);
    std::vector<uint8_t> k_host(n_kv * row_sz, 0);
    std::vector<float> k_f32_all((size_t) (n_kv * dim));
    for (float & x : k_f32_all) x = dist(rng);

    std::vector<float> q_data((size_t) (dim * heads * n_tok));
    for (float & x : q_data) x = dist(rng);
    std::vector<float> w_data((size_t) (heads * n_tok));
    for (float & x : w_data) x = dist(rng);
    std::vector<ggml_fp16_t> m_data((size_t) (n_kv * n_tok));
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t c = 0; c < n_kv; ++c) {
            m_data[(size_t) (t * n_kv + c)] = ggml_fp32_to_fp16(c <= (n_kv - 5 + t) ? 0.0f : -INFINITY);
        }
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_host_indexer_meta meta = {};
    meta.magic       = GGML_HOST_INDEXER_MAGIC;
    meta.is_usm_host = 0;
    meta.k_type      = GGML_TYPE_Q8_0;
    meta.n_embd      = dim;
    meta.kv_size     = n_kv;
    meta.nbk2        = row_sz;
    meta.nbk3        = n_kv * row_sz;
    meta.k_host_ptr  = k_host.data();

    // Populate all n_kv keys via GGML_INTERNAL_OP_HOST_INDEXER_CPY
    ggml_tensor * tKcur  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, 1, n_kv);
    ggml_tensor * tKidxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
    ggml_tensor * cpy_args[2] = { tKcur, tKidxs };
    ggml_tensor * tCpy = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1,
            cpy_args, 2, nullptr, GGML_N_TASKS_MAX,
            const_cast<char *>(GGML_INTERNAL_OP_HOST_INDEXER_CPY));
    uint64_t pbits = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&meta));
    std::memcpy(&tCpy->op_params[GGML_INTERNAL_OP_PARAMS + 0], &pbits, sizeof(pbits));

    // Also compute standard ggml_lightning_indexer over a tensor copy of k_host
    ggml_tensor * tQ   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, heads, n_tok, 1);
    ggml_tensor * tW   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, heads, n_tok, 1, 1);
    ggml_tensor * tM   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, n_tok);
    ggml_tensor * tKref = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, dim, 1, n_kv, 1);

    ggml_tensor * hi_args[3] = { tQ, tW, tM };
    ggml_tensor * tOutHost = ggml_custom_4d(ctx, GGML_TYPE_F32, n_kv, n_tok, 1, 1,
            hi_args, 3, nullptr, GGML_N_TASKS_MAX,
            const_cast<char *>(GGML_INTERNAL_OP_HOST_INDEXER));
    std::memcpy(&tOutHost->op_params[GGML_INTERNAL_OP_PARAMS + 0], &pbits, sizeof(pbits));

    ggml_tensor * tOutRef = ggml_lightning_indexer(ctx, tQ, tKref, tW, tM);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);

    std::vector<int64_t> idxs(n_kv);
    std::iota(idxs.begin(), idxs.end(), 0);
    ggml_backend_tensor_set(tKcur,  k_f32_all.data(), 0, k_f32_all.size() * sizeof(float));
    ggml_backend_tensor_set(tKidxs, idxs.data(),      0, idxs.size() * sizeof(int64_t));
    ggml_backend_tensor_set(tQ,     q_data.data(),    0, q_data.size() * sizeof(float));
    ggml_backend_tensor_set(tW,     w_data.data(),    0, w_data.size() * sizeof(float));
    ggml_backend_tensor_set(tM,     m_data.data(),    0, m_data.size() * sizeof(ggml_fp16_t));

    // Step 1: run host indexer cpy
    ggml_cgraph * gf1 = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf1, tCpy);
    ggml_backend_graph_compute(cpu, gf1);

    // Mirror populated k_host into tKref and run both indexers
    ggml_backend_tensor_set(tKref, k_host.data(), 0, k_host.size());
    ggml_cgraph * gf2 = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf2, tOutHost);
    ggml_build_forward_expand(gf2, tOutRef);
    ggml_backend_graph_compute(cpu, gf2);

    std::vector<float> out_host((size_t) (n_kv * n_tok));
    std::vector<float> out_ref((size_t) (n_kv * n_tok));
    ggml_backend_tensor_get(tOutHost, out_host.data(), 0, out_host.size() * sizeof(float));
    ggml_backend_tensor_get(tOutRef,  out_ref.data(),  0, out_ref.size() * sizeof(float));

    float max_diff = 0.0f;
    for (size_t i = 0; i < out_ref.size(); ++i) {
        if (std::isinf(out_ref[i]) && std::isinf(out_host[i]) && (out_ref[i] < 0) == (out_host[i] < 0)) {
            continue;
        }
        max_diff = std::max(max_diff, std::fabs(out_ref[i] - out_host[i]));
    }
    CHECK(max_diff == 0.0f, "host_indexer exact parity vs reference lightning_indexer");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
}


static void test_q8_0_word_unpack_parity() {
    // Verify the 34-word coalesced uint32_t unpack used by lightning_indexer_q8_0_f32_xe2_sycl
    // produces bit-identical (d, qs[0..127]) vs block_q8_0 across all 16 Xe2 lanes.
    std::mt19937 rng(20261220);
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
    std::vector<float> src(128);
    for (float & v : src) v = dist(rng);

    std::vector<uint8_t> raw(136, 0);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, src.data(), raw.data(), 0, 1, 128, nullptr);

    std::vector<float> ref_deq(128);
    const ggml_type_traits * tr = ggml_get_type_traits(GGML_TYPE_Q8_0);
    tr->to_float(raw.data(), ref_deq.data(), 128);

    const uint32_t * p32 = reinterpret_cast<const uint32_t *>(raw.data());
    uint32_t v0[16], v1[16], v2[2];
    for (int i = 0; i < 16; ++i) { v0[i] = p32[i]; v1[i] = p32[i + 16]; }
    v2[0] = p32[32]; v2[1] = p32[33];

    auto get_word = [&](int idx) -> uint32_t {
        if (idx < 16) return v0[idx];
        if (idx < 32) return v1[idx - 16];
        return v2[idx - 32];
    };

    float max_diff = 0.0f;
    for (int lane = 0; lane < 16; ++lane) {
        const int blk    = lane >> 2;
        const int sub    = lane & 3;
        const int off_b  = blk * 34;
        const int wd     = off_b >> 2;
        const int d_shft = (blk & 1) ? 16 : 0;
        const int off_q  = off_b + 2 + sub * 8;
        const int w0_idx = off_q >> 2;
        const int w2_idx = (blk & 1) ? 0 : (w0_idx + 2);

        const uint16_t d_u16 = (uint16_t) ((get_word(wd) >> d_shft) & 0xFFFFu);
        const float    d_val = ggml_fp16_to_fp32(d_u16);

        const uint32_t wa = get_word(w0_idx);
        const uint32_t wb = get_word(w0_idx + 1);
        const uint32_t wc = get_word(w2_idx);

        const uint32_t q0_3 = (blk & 1) ? wa : ((wa >> 16) | (wb << 16));
        const uint32_t q4_7 = (blk & 1) ? wb : ((wb >> 16) | (wc << 16));

        const int8_t qs[8] = {
            (int8_t) ( q0_3        & 0xFFu),
            (int8_t) ((q0_3 >>  8) & 0xFFu),
            (int8_t) ((q0_3 >> 16) & 0xFFu),
            (int8_t) ((q0_3 >> 24) & 0xFFu),
            (int8_t) ( q4_7        & 0xFFu),
            (int8_t) ((q4_7 >>  8) & 0xFFu),
            (int8_t) ((q4_7 >> 16) & 0xFFu),
            (int8_t) ((q4_7 >> 24) & 0xFFu),
        };
        for (int j = 0; j < 8; ++j) {
            const float got = (float) qs[j] * d_val;
            max_diff = std::max(max_diff, std::fabs(got - ref_deq[lane * 8 + j]));
        }
    }
    CHECK(max_diff == 0.0f, "Xe2 34-word Q8_0 unpack bit-exact parity across all 16 lanes / 128 dims");
}


static void test_tiered_safety_guards() {
    // Explicit architecture & kv_heads fail-closed helpers
    CHECK(llama_kv_tiered_arch_supported("nemochonk"),
          "nemochonk architecture explicitly allowed for tiered KV");
    CHECK(!llama_kv_tiered_arch_supported("qwen4exp"),
          "qwen4exp architecture refused for tiered KV");
    CHECK(!llama_kv_tiered_arch_supported(nullptr),
          "null architecture refused for tiered KV (fail closed)");
    CHECK(!llama_kv_tiered_arch_supported(""),
          "empty architecture refused for tiered KV (fail closed)");
    CHECK(!llama_kv_tiered_arch_supported("llama"),
          "unknown/other architecture refused for tiered KV (fail closed)");

    CHECK(llama_kv_paged_sparse_fa_kv_heads_ok(1),
          "paged sparse FA accepts kv_heads == 1");
    CHECK(!llama_kv_paged_sparse_fa_kv_heads_ok(0),
          "paged sparse FA rejects kv_heads == 0");
    CHECK(!llama_kv_paged_sparse_fa_kv_heads_ok(2),
          "paged sparse FA rejects kv_heads == 2 (qwen4exp)");

    // (a) qwen4exp-like hparams (indexer_top_k == 2048, kv_heads == 2) MUST be refused
    CHECK(!llama_kv_tiered_layer_eligible(false, true, false, false, false, 1, true, 0, 2048, "qwen4exp", 2),
          "qwen4exp-like hparams (indexer_top_k=2048, kv_heads=2) refused from tiered KV");
    // Even if qwen4exp had kv_heads == 1, it is still refused until explicitly validated
    CHECK(!llama_kv_tiered_layer_eligible(false, true, false, false, false, 1, true, 0, 2048, "qwen4exp", 1),
          "qwen4exp architecture refused even with kv_heads=1");
    // Even on nemochonk, kv_heads != 1 MUST be refused
    CHECK(!llama_kv_tiered_layer_eligible(false, true, false, false, false, 1, true, 0, 2048, "nemochonk", 2),
          "nemochonk with kv_heads=2 refused from tiered KV");
    // Missing/unknown architecture fails closed
    CHECK(!llama_kv_tiered_layer_eligible(false, true, false, false, false, 1, true, 0, 2048, nullptr, 1),
          "null arch with sparse indexer and kv_heads=1 refused from tiered KV");

    // Existing structural guards still hold on nemochonk
    CHECK(!llama_kv_tiered_layer_eligible(false, true, false, false, false, 1, true, 0, 0, "nemochonk", 1),
          "dense-attention model (indexer_top_k == 0) rejected from tiered KV");
    CHECK(!llama_kv_tiered_layer_eligible(true, true, false, false, false, 1, true, 0, 2048, "nemochonk", 1),
          "indexer layer rejected from tiered KV");
    CHECK(!llama_kv_tiered_layer_eligible(false, true, false, false, false, 2, true, 0, 2048, "nemochonk", 1),
          "multi-stream rejected from tiered KV");

    // (b) NemoChonk-like hparams (indexer_top_k == 2048, kv_heads == 1) IS accepted
    CHECK(llama_kv_tiered_layer_eligible(false, true, false, false, false, 1, true, 0, 2048, "nemochonk", 1),
          "nemochonk sparse-indexer attention layer (kv_heads=1) eligible for tiered KV");

    // (c) Default behaviour (LLAMA_KV_TIERED_HOT_CELLS unset) leaves tiered KV completely off
    {
        const char * prev_raw = std::getenv("LLAMA_KV_TIERED_HOT_CELLS");
        std::string prev = prev_raw ? prev_raw : "";
        const bool had_prev = (prev_raw != nullptr);
#if !defined(_WIN32)
        unsetenv("LLAMA_KV_TIERED_HOT_CELLS");
        const auto cfg_unset = llama_kv_paged_config::from_env();
        CHECK(!cfg_unset.has_tiered_hot_cells(),
              "env unset: has_tiered_hot_cells() is false");
        CHECK(cfg_unset.hot_cells_for_dev(0, 131072) == 0u,
              "env unset: hot_cells_for_dev(0, 131072) is 0");
        CHECK(cfg_unset.hot_cells_for_dev(1, 524288) == 0u,
              "env unset: hot_cells_for_dev(1, 524288) is 0");

        setenv("LLAMA_KV_TIERED_HOT_CELLS", "0", 1);
        const auto cfg_zero = llama_kv_paged_config::from_env();
        CHECK(!cfg_zero.has_tiered_hot_cells(),
              "env=0: has_tiered_hot_cells() is false");

        setenv("LLAMA_KV_TIERED_HOT_CELLS", "65536,131072", 1);
        const auto cfg_set = llama_kv_paged_config::from_env();
        CHECK(cfg_set.has_tiered_hot_cells(),
              "env=65536,131072: has_tiered_hot_cells() is true");
        CHECK(cfg_set.hot_cells_for_dev(0, 524288) == 65536u,
              "env=65536,131072: dev 0 resolves to 65536");
        CHECK(cfg_set.hot_cells_for_dev(1, 524288) == 131072u,
              "env=65536,131072: dev 1 resolves to 131072");

        if (had_prev) {
            setenv("LLAMA_KV_TIERED_HOT_CELLS", prev.c_str(), 1);
        } else {
            unsetenv("LLAMA_KV_TIERED_HOT_CELLS");
        }
#else
        (void) prev;
        (void) had_prev;
#endif
    }

    // K-shift must be disabled when tiered page groups are active, allowed otherwise
    CHECK(!llama_kv_tiered_can_shift(true),
          "get_can_shift returns false when tier_groups is non-empty");
    CHECK(llama_kv_tiered_can_shift(false),
          "get_can_shift allows shift when tier_groups is empty");
}

int main() {
    test_config_parsing();
    test_page_table_lifecycle();
    test_paged_sparse_fa_parity();
    test_host_indexer_parity();
    test_q8_0_word_unpack_parity();
    test_tiered_safety_guards();
    printf("test-paged-kv-xe2: %d/%d checks passed (%d failed)\n", g_pass, g_pass + g_fail, g_fail);
    return g_fail == 0 ? 0 : 1;
}
