#include "llama-cparams.h"
#include "llama-kv-cache.h"
#include "llama-model.h"

#include <cstdio>
#include <memory>
#include <numeric>
#include <vector>

// Synthetic 7-layer layout with both MTP and loop_adapter virtual layers:
//   trunk: 0..3 (n_layer = 4)
//   MTP:   4    (n_layer_nextn = 1; n_layer_base_all = 5)
//   loop:  5..6 (n_layer_loop_extra = 2; n_layer_all = 7)
// For hybrid arches: layers 0, 2, 5 are recurrent; layers 1, 3, 4, 6 are dense attention.
static void init_loop_mtp_model(llama_model & model, bool hybrid, bool with_indexer) {
    model.hparams = {};
    model.hparams.n_layer_all        = 7;
    model.hparams.n_layer_nextn      = 1;
    model.hparams.n_layer_loop_extra = 2;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    model.hparams.is_recr_impl.fill(0);
    model.hparams.swa_type = LLAMA_SWA_TYPE_NONE;
    model.hparams.n_swa    = 0;
    model.hparams.router_layer = -1;
    if (hybrid) {
        for (uint32_t il : { 0u, 2u, 5u }) {
            model.hparams.is_recr_impl[il] = 1;
            model.hparams.n_head_kv_arr[il]       = 0;
        }
    }
    if (with_indexer) {
        model.hparams.indexer_head_size = 4;
        model.hparams.indexer_n_head    = 1;
    }
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(model.hparams.n_layer_all);
}

static llama_cparams make_cparams(llama_context_type ctx_type) {
    llama_cparams cparams = {};
    cparams.ctx_type    = ctx_type;
    cparams.n_ctx       = 64;
    cparams.n_ctx_seq   = 64;
    cparams.n_seq_max   = 1;
    cparams.n_ubatch    = 16;
    cparams.flash_attn  = true;
    cparams.offload_kqv = false;
    cparams.kv_unified  = true;
    return cparams;
}

static llama_memory_params make_mparams(llama_context_type ctx_type) {
    llama_memory_params mparams = {};
    mparams.type_k   = GGML_TYPE_F16;
    mparams.type_v   = GGML_TYPE_F16;
    mparams.swa_full = false;
    mparams.no_alloc = true;
    mparams.ctx_type = ctx_type;
    return mparams;
}

static std::vector<uint32_t> eval_filter(const llama_memory_i::layer_filter_cb & cb, uint32_t n_all) {
    std::vector<uint32_t> out;
    for (uint32_t il = 0; il < n_all; ++il) {
        if (!cb || cb(il)) {
            out.push_back(il);
        }
    }
    return out;
}

static void assert_eq(const char * label, const std::vector<uint32_t> & got, const std::vector<uint32_t> & want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got {", label);
        for (size_t i = 0; i < got.size(); ++i) std::fprintf(stderr, "%s%u", i ? "," : "", got[i]);
        std::fprintf(stderr, "}, want {");
        for (size_t i = 0; i < want.size(); ++i) std::fprintf(stderr, "%s%u", i ? "," : "", want[i]);
        std::fprintf(stderr, "}\n");
        std::exit(1);
    }
}

int main() {
    llama_backend_init();

    // 1. qwen35 / qwen35moe / qwen3next: MTP create_memory() uses create_memory_attn(); must keep only MTP layer {4}, NOT loop layers {5,6}
    for (llm_arch arch : { LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE, LLM_ARCH_QWEN3NEXT }) {
        std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
        init_loop_mtp_model(*model, /*hybrid=*/true, /*with_indexer=*/false);

        const auto mp_def = make_mparams(LLAMA_CONTEXT_TYPE_DEFAULT);
        const auto cp_def = make_cparams(LLAMA_CONTEXT_TYPE_DEFAULT);
        const auto ml_def = model->get_memory_layers(mp_def, cp_def);
        assert_eq("hybrid_default_attn", eval_filter(ml_def.attn, 7), { 1, 3, 6 });
        assert_eq("hybrid_default_recr", eval_filter(ml_def.recr, 7), { 0, 2, 5 });

        const auto mp_mtp = make_mparams(LLAMA_CONTEXT_TYPE_MTP);
        const auto cp_mtp = make_cparams(LLAMA_CONTEXT_TYPE_MTP);
        std::unique_ptr<llama_memory_i> mem(model->create_memory(mp_mtp, cp_mtp));
        auto * kv = dynamic_cast<llama_kv_cache *>(mem.get());
        GGML_ASSERT(kv != nullptr);
        assert_eq("hybrid_mtp_kv_layers", kv->get_layer_ids(), { 4 });
    }

    // 2. Non-hybrid model (llama) with MTP + loop_adapter going through create_memory_attn() with null layers.attn
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_loop_mtp_model(*model, /*hybrid=*/false, /*with_indexer=*/false);

        std::unique_ptr<llama_memory_i> mem_def(model->create_memory(make_mparams(LLAMA_CONTEXT_TYPE_DEFAULT), make_cparams(LLAMA_CONTEXT_TYPE_DEFAULT)));
        auto * kv_def = dynamic_cast<llama_kv_cache *>(mem_def.get());
        GGML_ASSERT(kv_def != nullptr);
        assert_eq("llama_default_kv_layers", kv_def->get_layer_ids(), { 0, 1, 2, 3, 5, 6 });

        std::unique_ptr<llama_memory_i> mem_mtp(model->create_memory(make_mparams(LLAMA_CONTEXT_TYPE_MTP), make_cparams(LLAMA_CONTEXT_TYPE_MTP)));
        auto * kv_mtp = dynamic_cast<llama_kv_cache *>(mem_mtp.get());
        GGML_ASSERT(kv_mtp != nullptr);
        assert_eq("llama_mtp_kv_layers", kv_mtp->get_layer_ids(), { 4 });
    }

    // 3. nemochonk & qwen4exp: trunk idx must include loop virtual layer {6}, MTP attn/idx must keep only {4}
    for (llm_arch arch : { LLM_ARCH_NEMOCHONK, LLM_ARCH_QWEN4EXP }) {
        std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
        init_loop_mtp_model(*model, /*hybrid=*/true, /*with_indexer=*/true);

        const auto ml_def = model->get_memory_layers(make_mparams(LLAMA_CONTEXT_TYPE_DEFAULT), make_cparams(LLAMA_CONTEXT_TYPE_DEFAULT));
        assert_eq("idx_default_attn", eval_filter(ml_def.attn, 7), { 1, 3, 6 });
        assert_eq("idx_default_recr", eval_filter(ml_def.recr, 7), { 0, 2, 5 });
        assert_eq("idx_default_idx",  eval_filter(ml_def.idx,  7), { 1, 3, 6 });

        const auto ml_mtp = model->get_memory_layers(make_mparams(LLAMA_CONTEXT_TYPE_MTP), make_cparams(LLAMA_CONTEXT_TYPE_MTP));
        assert_eq("idx_mtp_attn", eval_filter(ml_mtp.attn, 7), { 4 });
        assert_eq("idx_mtp_recr", eval_filter(ml_mtp.recr, 7), {});
        assert_eq("idx_mtp_idx",  eval_filter(ml_mtp.idx,  7), { 4 });
    }

    std::printf("test-loop-mtp-memory: ALL PASSED\n");
    return 0;
}
