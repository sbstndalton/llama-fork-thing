#pragma once

#include "common.hpp"
#include "ggml-paged-kv.h"

// Supported checks + SYCL dispatch for internal tiered-paged sparse attention and host-USM indexer ops.
bool ggml_sycl_internal_paged_sparse_fa_supported(int device, const ggml_tensor * op);
void ggml_sycl_op_paged_sparse_fa(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_internal_host_indexer_supported(int device, const ggml_tensor * op);
void ggml_sycl_op_host_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_internal_host_indexer_cpy_supported(int device, const ggml_tensor * op);
void ggml_sycl_op_host_indexer_cpy(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
