#pragma once

#include "common.hpp"

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_internal_top_k_rows_supported(const ggml_tensor * op);
void ggml_sycl_op_top_k_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

static inline bool ggml_sycl_top_k_mask_supported(const ggml_tensor * op) {
    return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;
}
