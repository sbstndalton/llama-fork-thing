#include "common.hpp"
#include "element_wise.hpp"
#include "hc_match.hpp"

// Isolated translation unit compiled with -fp-model=precise -ffp-contract=off (see CMakeLists.txt)
// so wide-residual HC write fusion preserves exact IEEE evaluation order and mul+add rounding
// without altering FMA/fast-math codegen on any other kernel in element_wise.cpp.

template <typename MixT, typename WT>
static void hc_write_fused_launch(
        const MixT * mix_d, const float * streams_d, const WT * w_d, const float * u_d,
        float * dst_d, int S, int64_t N, bool round_streams_f16, bool round_u_f16, queue_ptr stream) {
    if (N <= 0) {
        return;
    }
    constexpr int block_size = 256;
    const int num_blocks = (int) ((N + block_size - 1) / block_size);
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) num_blocks * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item) {
            const int64_t j = (int64_t) item.get_global_linear_id();
            if (j >= N) {
                return;
            }
            float x[8];
            const int64_t base = j * S;
            for (int k = 0; k < S; ++k) {
#ifdef GGML_SYCL_F16
                if constexpr (std::is_same_v<MixT, sycl::half>) {
                    // Match unfused to_fp16_sycl + F16 GEMM only when F16 src1 precision is enabled.
                    x[k] = round_streams_f16 ? ggml_sycl_round_f32_to_f16_rte(streams_d[base + k]) : streams_d[base + k];
                } else
#endif
                {
                    x[k] = streams_d[base + k];
                }
            }
            float uj;
#ifdef GGML_SYCL_F16
            if constexpr (std::is_same_v<WT, sycl::half>) {
                // Match unfused to_fp16_sycl(u) + F16 GEMM only when F16 src1 precision is enabled.
                uj = round_u_f16 ? ggml_sycl_round_f32_to_f16_rte(u_d[j]) : u_d[j];
            } else
#endif
            {
                uj = u_d[j];
            }
            for (int s = 0; s < S; ++s) {
                float acc = 0.0f;
                const int mrow = s * S;
                for (int k = 0; k < S; ++k) {
                    const float prod = static_cast<float>(mix_d[mrow + k]) * x[k];
                    acc = acc + prod;
                }
                const float upd = static_cast<float>(w_d[s]) * uj;
                dst_d[base + s] = acc + upd;
            }
        });
}

void ggml_sycl_op_hc_write_fused(ggml_backend_sycl_context & ctx, const ggml_tensor * mix,
                                 const ggml_tensor * streams, const ggml_tensor * w,
                                 const ggml_tensor * u, ggml_tensor * dst,
                                 bool round_streams_f16, bool round_u_f16) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    const int     S = (int) mix->ne[0];
    const int64_t N = streams->ne[1];
    GGML_ASSERT(S >= 2 && S <= 8);
    GGML_ASSERT(streams->type == GGML_TYPE_F32 && u->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * streams_d = (const float *) streams->data;
    const float * u_d       = (const float *) u->data;
    float *       dst_d     = (float *) dst->data;

    if (mix->type == GGML_TYPE_F16 && w->type == GGML_TYPE_F32) {
        hc_write_fused_launch((const sycl::half *) mix->data, streams_d, (const float *) w->data, u_d, dst_d, S, N, round_streams_f16, round_u_f16, main_stream);
    } else if (mix->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32) {
        hc_write_fused_launch((const float *) mix->data, streams_d, (const float *) w->data, u_d, dst_d, S, N, round_streams_f16, round_u_f16, main_stream);
    } else if (mix->type == GGML_TYPE_F16 && w->type == GGML_TYPE_F16) {
        hc_write_fused_launch((const sycl::half *) mix->data, streams_d, (const sycl::half *) w->data, u_d, dst_d, S, N, round_streams_f16, round_u_f16, main_stream);
    } else if (mix->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F16) {
        hc_write_fused_launch((const float *) mix->data, streams_d, (const sycl::half *) w->data, u_d, dst_d, S, N, round_streams_f16, round_u_f16, main_stream);
    } else {
        GGML_ABORT("hc_write_fused: unsupported mix/w types %s/%s", ggml_type_name(mix->type), ggml_type_name(w->type));
    }
}

