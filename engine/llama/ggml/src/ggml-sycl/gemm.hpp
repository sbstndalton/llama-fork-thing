//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_GEMM_HPP
#define GGML_SYCL_GEMM_HPP

#include "ggml-sycl.h"

#if GGML_SYCL_DNNL

#include <cstdlib>
#include <cstring>

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"

#include "fastpath.hpp"
#include <cstdio>

class DnnlGemmWrapper {
public:
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    template<typename T>
    static constexpr dt to_dt() {
        if constexpr (std::is_same_v<T, float>) return dt::f32;
        else if constexpr (std::is_same_v<T, sycl::half>) return dt::f16;
        else if constexpr (std::is_same_v<T, int8_t>) return dt::s8;
#ifdef GGML_SYCL_HAS_BF16
        else if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) return dt::bf16;
#endif
        else static_assert(0);
    }

    static void gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, dnnl_dim_t stra0, dnnl_dim_t stra1, dnnl_dim_t stra2,
        const void * b, dt bt, dnnl_dim_t strb0, dnnl_dim_t strb1, dnnl_dim_t strb2,
        void * c, dt ct, const queue_ptr & q, dnnl_dim_t batches_a, dnnl_dim_t batches_b) {

        auto stream = ctx.stream_dnnl(q);
        auto eng = ctx.engine_dnnl(q);

        // broadcast as a size-1 dimension: oneDNN f16 matmul is wrong for shifted, only 2-byte aligned base pointers
        const dnnl_dim_t outer = std::min(batches_a, batches_b);
        const dnnl_dim_t ra    = batches_a / outer;
        const dnnl_dim_t rb    = batches_b / outer;
        GGML_ASSERT(ra * outer == batches_a && rb * outer == batches_b);

        static const bool deterministic = [] {
            const char * env = std::getenv("GGML_SYCL_DNN_DETERMINISTIC");
            const bool enabled = env && std::strcmp(env, "1") == 0;
            if (enabled) {
                GGML_LOG_INFO("SYCL oneDNN matmul: deterministic primitive attribute enabled\n");
            }
            return enabled;
        }();
#ifdef GGML_SYCL_F16
        const bool use_f16_math = (at != dt::s8 && bt != dt::s8);
#else
        const bool use_f16_math = false;
#endif

        auto build_matmul_entry = [&]() -> cached_matmul_entry {
            dnnl::memory::dims a_dims    = { outer, ra, m, k };
            dnnl::memory::dims a_strides = { stra2 * ra, stra2, stra1, stra0 };
            auto a_in_md = dnnl::memory::desc(a_dims, at, a_strides);

            dnnl::memory::dims b_dims    = { outer, rb, k, n };
            dnnl::memory::dims b_strides = { strb2 * rb, strb2, strb0, strb1 };
            auto b_in_md = dnnl::memory::desc(b_dims, bt, b_strides);

            dnnl::memory::dims c_dims    = { outer, std::max(ra, rb), m, n };
            dnnl::memory::dims c_strides = { m * n * std::max(ra, rb), m * n, 1, m };
            auto c_md    = dnnl::memory::desc(c_dims, ct, c_strides);

            dnnl::primitive_attr primitive_attr;
            primitive_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
            if (deterministic) {
                primitive_attr.set_deterministic(true);
            }
            if (use_f16_math) {
                primitive_attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
            }
            auto matmul_pd = dnnl::matmul::primitive_desc(eng, a_in_md, b_in_md, c_md, primitive_attr);
            return cached_matmul_entry {
                std::move(a_in_md),
                std::move(b_in_md),
                matmul_pd.dst_desc(),
                matmul_pd.scratchpad_desc(),
                dnnl::matmul(matmul_pd),
            };
        };

        cached_matmul_entry   local_cm;
        cached_matmul_entry * entry = &local_cm;
        if (ggml_sycl_fastpath_matmul_cache() > 0) {
            char keyb[384];
            std::snprintf(keyb, sizeof(keyb), "%p:%d:%d:%d:%d:%d:%d:%lld:%lld:%lld:%lld:%lld:%lld:%lld:%lld:%lld:%d:%d",
                          (const void *) q, m, n, k, (int) at, (int) bt, (int) ct,
                          (long long) outer, (long long) ra, (long long) rb,
                          (long long) stra0, (long long) stra1, (long long) stra2,
                          (long long) strb0, (long long) strb1, (long long) strb2,
                          (int) deterministic, (int) use_f16_math);
            auto it = ctx.matmul_cache.find(keyb);
            if (it == ctx.matmul_cache.end()) {
                if (ctx.matmul_cache.size() >= GGML_SYCL_MATMUL_CACHE_MAX_ENTRIES) {
                    ctx.matmul_cache.clear();
                }
                it = ctx.matmul_cache.emplace(keyb, build_matmul_entry()).first;
            }
            entry = &it->second;
        } else {
            local_cm = build_matmul_entry();
        }

        auto a_mem = dnnl::memory(entry->a_md, eng, const_cast<void*>(a));
        auto b_mem = dnnl::memory(entry->b_md, eng, const_cast<void*>(b));
        auto c_mem = dnnl::memory(entry->dst_md, eng, c);

        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * scratchpad_ptr = entry->scratchpad_md.get_size() > 0
            ? scratchpad.alloc(entry->scratchpad_md.get_size()) : nullptr;
        auto scratchpad_mem = dnnl::memory(entry->scratchpad_md, eng, scratchpad_ptr);

        std::unordered_map<int, dnnl::memory> matmul_args;
        matmul_args.reserve(4);
        matmul_args.insert({ DNNL_ARG_SRC, a_mem });
        matmul_args.insert({ DNNL_ARG_WEIGHTS, b_mem });
        matmul_args.insert({ DNNL_ARG_DST, c_mem });
        matmul_args.insert({ DNNL_ARG_SCRATCHPAD, scratchpad_mem });

        entry->prim.execute(stream, matmul_args);
    }

    static void row_gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, const void * b, dt bt, void * c, dt ct, const queue_ptr & q) {

        gemm(ctx, m, n, k, a, at, 1, k, k * m, b, bt, 1, k, n * k, c, ct, q, 1, 1);
    }

    // Transposed native layout C^T[N, M] = B^T[N, K] * A^T[K, M] so activations are DNNL_ARG_SRC
    // and weights are DNNL_ARG_WEIGHTS. Supports s8x s8 (per-row/per-col or K-group scales) and f16x s8.
    static bool row_gemm_int8(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * w_s8, const void * a_buf, dt a_dt,
        const void * w_scales, int w_group_k, dt w_scale_dt,
        void * c_f32, const queue_ptr & q) {
        const bool use_cache = ggml_sycl_fastpath_matmul_cache() > 0;
        std::string cached_key;
        try {
            auto stream = ctx.stream_dnnl(q);
            auto eng    = ctx.engine_dnnl(q);

            static const bool deterministic = [] {
                const char * env = std::getenv("GGML_SYCL_DNN_DETERMINISTIC");
                return env && std::strcmp(env, "1") == 0;
            }();
            const bool has_scales = (w_scales != nullptr && w_group_k > 0);

            // Throws dnnl::error on transient/runtime failures (caught below, never cached).
            // Returns built.ok == false on deterministic 'ref' fallback (negative-cached when use_cache).
            auto build_int8_entry = [&]() -> cached_int8_matmul_entry {
                cached_int8_matmul_entry built;
                // SRC = B^T: [1, N, K] row-major (strides {N*K, K, 1})
                const dnnl::memory::dims src_dims    = { 1, n, k };
                const dnnl::memory::dims src_strides = { (dnnl_dim_t) n * k, k, 1 };
                built.src_md = dnnl::memory::desc(src_dims, a_dt, src_strides);

                // WEIGHTS = A^T: [1, K, M] col-major (strides {M*K, 1, K}) since w_s8 is [M, K] row-major
                const dnnl::memory::dims wei_dims    = { 1, k, m };
                const dnnl::memory::dims wei_strides = { (dnnl_dim_t) m * k, 1, k };
                built.wei_md = dnnl::memory::desc(wei_dims, dt::s8, wei_strides);

                // DST = C^T: [1, N, M] row-major (strides {N*M, M, 1}) == C[M, N] col-major!
                const dnnl::memory::dims dst_dims    = { 1, n, m };
                const dnnl::memory::dims dst_strides = { (dnnl_dim_t) n * m, m, 1 };
                const auto dst_md = dnnl::memory::desc(dst_dims, dt::f32, dst_strides);

                dnnl::primitive_attr attr;
                attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
                if (deterministic) {
                    attr.set_deterministic(true);
                }
                if (a_dt == dt::f16) {
                    attr.set_fpmath_mode(dnnl::fpmath_mode::f16, /*apply_to_int=*/ true);
                }
                if (has_scales) {
                    const int n_groups = k / w_group_k;
                    // mask bits for [1, K, M]: bit 1 = K, bit 2 = M -> groups {w_group_k, 1}
                    attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 1) | (1 << 2), { w_group_k, 1 }, w_scale_dt);
                    // w_scales layout: [M, n_groups] row-major == [1, n_groups, M] with strides {M*n_groups, 1, n_groups}
                    const dnnl::memory::dims sc_dims    = { 1, n_groups, m };
                    const dnnl::memory::dims sc_strides = { (dnnl_dim_t) m * n_groups, 1, n_groups };
                    built.sc_md = dnnl::memory::desc(sc_dims, w_scale_dt, sc_strides);
                }

                auto matmul_pd = dnnl::matmul::primitive_desc(eng, built.src_md, built.wei_md, dst_md, attr);
                const std::string impl = matmul_pd.impl_info_str();
                if (impl.find("ref") != std::string::npos) {
                    static bool logged_ref = false;
                    if (!logged_ref) {
                        logged_ref = true;
                        GGML_LOG_WARN("SYCL oneDNN int8 matmul fell back to ref (%s), disabling\n", impl.c_str());
                    }
                    return built;
                }
                static bool logged_ok = false;
                if (!logged_ok) {
                    logged_ok = true;
                    GGML_LOG_INFO("SYCL oneDNN int8 matmul active: impl=%s a_dt=%d group_k=%d m=%d n=%d k=%d\n",
                                  impl.c_str(), (int) a_dt, w_group_k, m, n, k);
                }
                built.dst_md        = matmul_pd.dst_desc();
                built.scratchpad_md = matmul_pd.scratchpad_desc();
                built.prim          = dnnl::matmul(matmul_pd);
                built.ok            = true;
                return built;
            };

            cached_int8_matmul_entry         local_entry;
            const cached_int8_matmul_entry * entry_ptr = &local_entry;
            if (use_cache) {
                char keyb[256];
                std::snprintf(keyb, sizeof(keyb), "%p:%d:%d:%d:%d:%d:%d:%d:%d",
                              (const void *) q, m, n, k, (int) a_dt, w_group_k, (int) w_scale_dt,
                              (int) deterministic, (int) has_scales);
                cached_key = keyb;
                auto it = ctx.int8_matmul_cache.find(cached_key);
                if (it != ctx.int8_matmul_cache.end()) {
                    entry_ptr = &it->second;
                } else {
                    local_entry = build_int8_entry();
                    if (ctx.int8_matmul_cache.size() >= GGML_SYCL_MATMUL_CACHE_MAX_ENTRIES) {
                        ctx.int8_matmul_cache.clear();
                    }
                    it = ctx.int8_matmul_cache.emplace(cached_key, std::move(local_entry)).first;
                    entry_ptr = &it->second;
                }
            } else {
                local_entry = build_int8_entry();
            }
            const cached_int8_matmul_entry & entry = *entry_ptr;
            if (!entry.ok) {
                return false;
            }

            auto src_mem = dnnl::memory(entry.src_md, eng, const_cast<void *>(a_buf));
            auto wei_mem = dnnl::memory(entry.wei_md, eng, const_cast<void *>(w_s8));
            auto dst_mem = dnnl::memory(entry.dst_md, eng, c_f32);

            ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
            void * scratchpad_ptr = entry.scratchpad_md.get_size() > 0
                ? scratchpad.alloc(entry.scratchpad_md.get_size()) : nullptr;
            auto scratchpad_mem = dnnl::memory(entry.scratchpad_md, eng, scratchpad_ptr);

            std::unordered_map<int, dnnl::memory> args;
            args.reserve(5);
            args.insert({ DNNL_ARG_SRC, src_mem });
            args.insert({ DNNL_ARG_WEIGHTS, wei_mem });
            args.insert({ DNNL_ARG_DST, dst_mem });
            args.insert({ DNNL_ARG_SCRATCHPAD, scratchpad_mem });
            if (has_scales) {
                args.insert({ DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, dnnl::memory(entry.sc_md, eng, const_cast<void *>(w_scales)) });
            }
            entry.prim.execute(stream, args);
            return true;
        } catch (const dnnl::error & e) {
            if (use_cache && !cached_key.empty()) {
                ctx.int8_matmul_cache.erase(cached_key);
            }
            static bool logged_err = false;
            if (!logged_err) {
                logged_err = true;
                GGML_LOG_WARN("SYCL oneDNN int8 matmul error (status=%d): %s\n", (int) e.status, e.what());
            }
            return false;
        }
    }
};

#endif

#endif // GGML_SYCL_GEMM_HPP
