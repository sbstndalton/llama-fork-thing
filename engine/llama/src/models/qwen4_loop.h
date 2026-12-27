#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;

struct qwen4_loop_pass_mixer {
    int32_t layer_idx = -1;
    struct ggml_tensor * norm_w = nullptr;            // [n_embd, hc] F32
    struct ggml_tensor * mix_a  = nullptr;            // [hc*n_embd, rank] F16/F32 (transposed for ggml_mul_mat)
    struct ggml_tensor * mix_b  = nullptr;            // [rank, hc*n_embd] F16/F32 (transposed for ggml_mul_mat)
    // indexed by p - 1 (where p in 1..max_trained_passes-1)
    std::vector<struct ggml_tensor *> gamma_eff;      // [n_embd, hc] F32
    std::vector<struct ggml_tensor *> dkappa_plus_1;  // [n_embd, hc] F32 (1 + tanh(dkappa) or pre-folded)
};

struct qwen4_loop_adapter {
    bool        loaded            = false;
    int32_t     max_passes        = 1;     // T (typically 3)
    int32_t     core_start        = 12;
    int32_t     core_end          = 28;
    int32_t     hc_count          = 4;
    int32_t     hidden_size       = 2048;
    bool        delta_rms_match   = true;
    bool        sushi_compat      = false;
    float       default_cd_omega  = 0.0f;
    bool        default_cd_first  = true;
    bool        has_dflash_bridges = false;

    // Shared workspace entry weights (anchored at L[core_start] device)
    struct ggml_tensor * entry_norm_s = nullptr;      // [n_embd, hc] F32
    struct ggml_tensor * entry_norm_a = nullptr;      // [n_embd, hc] F32
    struct ggml_tensor * entry_a      = nullptr;      // [2*hc*n_embd, rank] F16/F32 (ggml mul_mat layout)
    struct ggml_tensor * entry_b      = nullptr;      // [rank, hc*n_embd] F16/F32 (ggml mul_mat layout)

    // indexed by p - 1 (p in 1..max_passes-1)
    std::vector<struct ggml_tensor *> gs_eff;         // [n_embd, hc] F32
    std::vector<struct ggml_tensor *> gm_eff;         // [n_embd, hc] F32

    // keyed by core physical layer id (e.g. 15, 19, 23, 27)
    std::unordered_map<int32_t, qwen4_loop_pass_mixer> mixers;

    std::vector<struct ggml_context *>       ctxs;
    std::vector<ggml_backend_buffer_t>       bufs;

    ~qwen4_loop_adapter();

    int32_t core_len() const { return core_end > core_start ? core_end - core_start : 0; }
};

// Parse metadata JSON (path may be a directory containing loop_adapter_mlx.json + .safetensors
// or direct path to loop_adapter_mlx.json / loop_adapter_mlx.safetensors) BEFORE tensor creation.
bool qwen4_loop_read_metadata(
        const std::string & path,
        qwen4_loop_adapter & out,
        std::string & out_safetensors_path,
        std::string & err);

// Load tensors from safetensors onto each layer's assigned GGML device backend.
bool qwen4_loop_load_tensors(
        const llama_model & model,
        const std::string & safetensors_path,
        qwen4_loop_adapter & adapter,
        std::string & err);
