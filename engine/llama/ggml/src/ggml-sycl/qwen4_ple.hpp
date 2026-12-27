#pragma once

#include "common.hpp"

// Fused SYCL kernels for Qwen4-Exp Per-Layer Embedding (PLE) blocks (build_ple).
// Gated behind GGML_SYCL_PLE_FUSED bitmask (default 0 = ALL OFF):
//   bit 0 (1): ple_gate_norm (16 compute ops -> 1 kernel)
//   bit 1 (2): ple_conv_add  (6 compute ops  -> 1 kernel)
//   bit 2 (4): diagnostic miss logging (log first unmatched PLE candidate once)
//   3:         both fusions enabled

int ggml_sycl_try_fuse_qwen4_ple(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);
