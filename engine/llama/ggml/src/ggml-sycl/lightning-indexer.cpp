#include <limits>
#include "lightning-indexer.hpp"
#include "dequantize.hpp"
#include "xmx.hpp"

// one sub-group of 4 x WARP_SIZE work-items per row: the most rows one launch can take
static constexpr int64_t LI_F32_MAX_ROWS = INT32_MAX / (4 * WARP_SIZE) * 4;

static void lightning_indexer_f32_sycl(
        const char * q, const char * k, const char * w, const char * m, float * dst,
        int64_t n_embd, int64_t n_head, int64_t n_batch, int64_t n_stream, int64_t n_kv,
        int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        ggml_type k_type,
        int64_t row0,
        queue_ptr stream) {

    constexpr int64_t LANES = WARP_SIZE;
    constexpr int64_t ELEMS_PER_LANE = 8;
    constexpr int64_t ROWS_PER_BLOCK = 4;
    constexpr int64_t BLOCK_SIZE = ROWS_PER_BLOCK * LANES;
    static_assert(LI_F32_MAX_ROWS % ROWS_PER_BLOCK == 0 && LI_F32_MAX_ROWS / ROWS_PER_BLOCK * BLOCK_SIZE <= INT32_MAX);

    const int64_t n_rows = n_batch * n_stream * n_kv;
    // rows [row0, row0 + LI_F32_MAX_ROWS): a launch of more than INT32_MAX work-items throws
    const int64_t n_launch = std::min(n_rows - row0, LI_F32_MAX_ROWS);
    const int64_t n_blocks = (n_launch + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    stream->parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(n_blocks * BLOCK_SIZE),
            sycl::range<1>(BLOCK_SIZE)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int64_t ir   = item.get_global_id(0);
            const int64_t lane = ir % LANES;
            const int64_t row  = row0 + ir / LANES;
            if (row >= n_rows) {
                return;
            }

            const int64_t i_bs     = row / n_kv;
            const int64_t i_kv     = row % n_kv;
            const int64_t i_batch  = i_bs / n_stream;
            const int64_t i_stream = i_bs % n_stream;

            // load K row slice into registers (row is contiguous, nbk0 == type size)
            const char * k_base = k + i_kv*nbk2 + i_stream*nbk3;
            float k_local[ELEMS_PER_LANE];
            if (k_type == GGML_TYPE_F16) {
                const sycl::half * k_row = (const sycl::half *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = static_cast<float>(k_row[lane*ELEMS_PER_LANE + j]);
                }
            } else if (k_type == GGML_TYPE_F32) {
                const float * k_row = (const float *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = k_row[lane*ELEMS_PER_LANE + j];
                }
            } else {
                const int64_t lane_base = lane * ELEMS_PER_LANE;
                switch (k_type) {
                    case GGML_TYPE_BF16: {
                        const sycl::ext::oneapi::bfloat16 * k_row = (const sycl::ext::oneapi::bfloat16 *) k_base;
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = static_cast<float>(k_row[lane_base + j]);
                        }
                    } break;
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1: {
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            const int64_t idx = lane_base + j;
                            const int64_t ib  = idx / QK4_0;
                            const int iqs     = idx % (QK4_0/2);
                            dfloat2 kv;
                            if (k_type == GGML_TYPE_Q4_0) {
                                dequantize_q4_0(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q4_1) {
                                dequantize_q4_1(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q5_0) {
                                dequantize_q5_0(k_base, ib, iqs, kv);
                            } else {
                                dequantize_q5_1(k_base, ib, iqs, kv);
                            }
                            k_local[j] = (idx % QK4_0) < (QK4_0/2) ? static_cast<float>(kv.x()) : static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_Q8_0: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_q8_0(k_base, elem0 / QK8_0, elem0 % QK8_0, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_IQ4_NL: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_iq4_nl(k_base, elem0 / QK4_NL, elem0 % QK4_NL, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    default:
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = 0.0f;
                        }
                        break;
                }
            }

            const char  * q_base = q + i_batch*nbq2 + i_stream*nbq3;
            const float * w_base = (const float *) (w + i_batch*nbw1 + i_stream*nbw3);

            float score = 0.0f;
            for (int64_t h = 0; h < n_head; ++h) {
                const float * q_row = (const float *) (q_base + h*nbq1);
                float dot = 0.0f;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    const int64_t i = lane*ELEMS_PER_LANE + j;
                    if (i < n_embd) {
                        dot += q_row[i] * k_local[j];
                    }
                }
                dot = sycl::reduce_over_group(item.get_sub_group(), dot, sycl::plus<float>());
                if (lane == 0) {
                    score += sycl::max(dot, 0.0f) * w_base[h];
                }
            }

            if (lane == 0) {
                const sycl::half * m_base = (const sycl::half *) (m + i_batch*nbm1 + (i_stream % nem3)*nbm3);
                // flat-index store: storing through a strided base pointer
                // hangs/misroutes writes on this stack when n_batch*n_stream > 1
                const int64_t dst_idx = i_kv + i_batch*(nb1/sizeof(float)) + i_stream*(nb3/sizeof(float));
                dst[dst_idx] = score + static_cast<float>(m_base[i_kv]);
            }
        });
}

static constexpr int LI_EMBD = 128;

// Reuse each key across heads and score eight keys per sub-group.
static constexpr int LI_VEC_KEYS        = 8;
static constexpr int LI_VEC_SG          = 4;
static constexpr int LI_VEC_LANE_E      = LI_EMBD / WARP_SIZE;
static constexpr int LI_VEC_KEYS_PER_WG = LI_VEC_KEYS * LI_VEC_SG;
static constexpr int LI_VEC_WG_SIZE     = LI_VEC_SG * WARP_SIZE;
static_assert(LI_VEC_LANE_E == 8 && LI_VEC_KEYS == 8, "the transposed reduction maps lane pair 2j, 2j+1 to key j");

template <typename k_t>
static inline void li_load8(const k_t * src, float * out) {
    if constexpr (std::is_same_v<k_t, float>) {
        const sycl::float4 a = *(const sycl::float4 *) src;
        const sycl::float4 b = *(const sycl::float4 *) (src + 4);
        out[0] = a.x(); out[1] = a.y(); out[2] = a.z(); out[3] = a.w();
        out[4] = b.x(); out[5] = b.y(); out[6] = b.z(); out[7] = b.w();
    } else if constexpr (std::is_same_v<k_t, sycl::half>) {
        const sycl::vec<sycl::half, 8> v = *(const sycl::vec<sycl::half, 8> *) src;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = static_cast<float>(v[j]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = static_cast<float>(src[j]);
        }
    }
}

template <typename k_t>
static void lightning_indexer_vec_sycl(
        const char * q, const char * k, const char * w, const char * m, char * dst,
        int n_head, int n_batch, int n_stream, int n_kv, int nem3, int n_kv_groups,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        size_t nb1, size_t nb3,
        queue_ptr stream) {

    stream->parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(n_stream, n_batch, (size_t) n_kv_groups * LI_VEC_WG_SIZE),
            sycl::range<3>(1, 1, LI_VEC_WG_SIZE)),
        [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const auto sg       = item.get_sub_group();
            const int  lane     = sg.get_local_linear_id();
            const int  i_stream = item.get_group(0);
            const int  i_batch  = item.get_group(1);
            const int  kv0      = item.get_group(2) * LI_VEC_KEYS_PER_WG + sg.get_group_linear_id() * LI_VEC_KEYS;

            float k_reg[LI_VEC_KEYS][LI_VEC_LANE_E];
#pragma unroll
            for (int j = 0; j < LI_VEC_KEYS; ++j) {
                if (kv0 + j < n_kv) {
                    const k_t * k_row = (const k_t *) (k + (size_t) (kv0 + j)*nbk2 + (size_t) i_stream*nbk3);
                    li_load8(k_row + lane*LI_VEC_LANE_E, k_reg[j]);
                } else {
#pragma unroll
                    for (int e = 0; e < LI_VEC_LANE_E; ++e) {
                        k_reg[j][e] = 0.0f;
                    }
                }
            }

            const char  * q_base = q + (size_t) i_batch*nbq2 + (size_t) i_stream*nbq3;
            const float * w_base = (const float *) (w + (size_t) i_batch*nbw1 + (size_t) i_stream*nbw3);

            // after the reduction lanes 2j and 2j+1 hold the dot product of key j
            float score = 0.0f;
            for (int h = 0; h < n_head; ++h) {
                float q_reg[LI_VEC_LANE_E];
                li_load8((const float *) (q_base + (size_t) h*nbq1) + lane*LI_VEC_LANE_E, q_reg);

                float dot[LI_VEC_KEYS];
#pragma unroll
                for (int j = 0; j < LI_VEC_KEYS; ++j) {
                    dot[j] = 0.0f;
#pragma unroll
                    for (int e = 0; e < LI_VEC_LANE_E; ++e) {
                        dot[j] += q_reg[e] * k_reg[j][e];
                    }
                }

                // each step halves the values per lane: the lower lane keeps the lower keys
#pragma unroll
                for (int n = LI_VEC_KEYS, o = WARP_SIZE / 2; n > 1; n /= 2, o /= 2) {
                    const bool hi = lane & o;
#pragma unroll
                    for (int j = 0; j < n / 2; ++j) {
                        const float keep = hi ? dot[j + n/2] : dot[j];
                        const float send = hi ? dot[j] : dot[j + n/2];
                        dot[j] = keep + sycl::permute_group_by_xor(sg, send, o);
                    }
                }
                const float sum = dot[0] + sycl::permute_group_by_xor(sg, dot[0], 1);

                score += sycl::max(sum, 0.0f) * w_base[h];
            }

            const int i_kv = kv0 + lane/2;
            if (lane % 2 == 0 && i_kv < n_kv) {
                const sycl::half * m_row = (const sycl::half *) (m + (size_t) i_batch*nbm1 + (size_t) (i_stream % nem3)*nbm3);
                // flat-index store, as in lightning_indexer_f32_sycl
                const size_t dst_idx = i_kv + (size_t) i_batch*(nb1/sizeof(float)) + (size_t) i_stream*(nb3/sizeof(float));
                ((float *) dst)[dst_idx] = score + static_cast<float>(m_row[i_kv]);
            }
        });
}

// Keep the native tile separate from the indexer work-group tuning.
template <typename S, int NSG = (S::TN <= 16 ? 4 : 1), int MT = (S::TM < 32 ? 32 / S::TM : 1), int NT = 4>
struct li_xmx_config : S {
    static constexpr int SUBGROUPS = NSG;
    static constexpr int KEYS      = NSG * S::TN;
    static constexpr int TOK       = MT * S::TM;
    static constexpr int WG_TOK    = NT * TOK;
    static constexpr int THREADS   = NSG * S::SG;
    static constexpr int COLS      = S::TN / S::SG;
    static_assert(NSG > 0 && MT > 0 && NT > 0 && S::TN % S::SG == 0 && LI_EMBD % S::TK == 0, "bad indexer tile");
};

// DIRECT_B: K is stored in the B type, so full key tiles load B from K as column-major and skip the pack
template <typename k_t, typename S, bool DIRECT_B>
static void lightning_indexer_xmx_sycl(
        ggml_backend_sycl_context & ctx,
        const char * q, const char * k, const char * w, const char * m, char * dst,
        int n_head, int n_batch, int n_stream, int n_kv, int nem3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        size_t nb1, size_t nb3,
        queue_ptr stream) {

    namespace mx = ggml_sycl_xmx::matrix;
    using EA = typename S::EA;
    using EB = typename S::EB;
    // Queries are padded to whole tiles: [stream][head][token][embd].
    const int n_batch_pad = (n_batch + S::TOK - 1) / S::TOK * S::TOK;
    ggml_sycl_pool_alloc<typename S::tsa> q_stage(ctx.pool(), (size_t) n_stream * n_head * n_batch_pad * LI_EMBD);
    typename S::tsa * q_packed = q_stage.get();

    stream->parallel_for(
        sycl::range<3>(n_stream, n_head, (size_t) n_batch_pad * LI_EMBD),
        [=](sycl::id<3> id) {
            const int s = id[0];
            const int h = id[1];
            const int t = id[2] / LI_EMBD;
            const int e = id[2] % LI_EMBD;
            float v = 0.0f;
            if (t < n_batch) {
                v = ((const float *) (q + (size_t) h*nbq1 + (size_t) t*nbq2 + (size_t) s*nbq3))[e];
            }
            q_packed[(((size_t) s*n_head + h)*n_batch_pad + t)*LI_EMBD + e] = EA::cvt(v);
        });

    const int n_kv_groups  = (n_kv + S::KEYS - 1) / S::KEYS;
    const int n_tok_groups = (n_batch + S::WG_TOK - 1) / S::WG_TOK;

    stream->submit([&](sycl::handler & cgh) {
        // Pack K according to the operand storage width.
        sycl::local_accessor<typename S::tsb, 1> k_tile(LI_EMBD * S::KEYS, cgh);
        sycl::local_accessor<float, 1> c_tile(S::SUBGROUPS * S::TOK * S::TN, cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>(n_stream, n_tok_groups, (size_t) n_kv_groups * S::THREADS),
                sycl::range<3>(1, 1, S::THREADS)),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(ggml_sycl_xmx::hw_sub_group_size(S::SG))]] {
                if constexpr (xmx_built<S::SG>()) {
                    const auto sg       = ggml_sycl_xmx::sub_group_of<S::SG>(item);
                    const int  sg_id    = sg.get_group_id()[0];
                    const int  lane     = sg.get_local_id()[0];
                    const int  i_stream = item.get_group(0);
                    const int  t_wg     = item.get_group(1) * S::WG_TOK;
                    const int  kv0      = item.get_group(2) * S::KEYS;

                    const bool direct_b = DIRECT_B && kv0 + S::KEYS <= n_kv;
                    for (int key = item.get_local_linear_id(); !direct_b && key < S::KEYS; key += S::THREADS) {
                        const int i_kv = kv0 + key;
#pragma unroll
                        for (int e = 0; e < LI_EMBD; e += 8) {
                            float kf[8] = {};
                            if (i_kv < n_kv) {
                                const k_t * k_row = (const k_t *) (k + (size_t) i_kv*nbk2 + (size_t) i_stream*nbk3);
                                li_load8(k_row + e, kf);
                            }
#pragma unroll
                            for (int j = 0; j < 8; j += S::VNNI) {
                                if constexpr (S::VNNI == 2) {
                                    auto * kt = (typename EB::pair *) &k_tile[0];
                                    kt[((e + j)/2)*S::KEYS + key] = EB::make(kf[j], kf[j + 1]);
                                } else {
                                    k_tile[(e + j)*S::KEYS + key] = EB::cvt(kf[j]);
                                }
                            }
                        }
                    }
                    if (!direct_b) {
                        sycl::group_barrier(item.get_group());
                    }

                    const auto k_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                 sycl::access::decorated::no>((const k_t *) (k + (size_t) i_stream*nbk3));
                    const size_t k_stride = nbk2 / sizeof(k_t);
                    const auto q_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                 sycl::access::decorated::no>(q_packed);
                    const auto b_ptr = k_tile.template get_multi_ptr<sycl::access::decorated::no>() + sg_id * S::TN * S::VNNI;
                    const auto c_ptr = c_tile.get_multi_ptr<sycl::access::decorated::no>() + sg_id * S::TOK * S::TN;
                    const float * c_sg = &c_tile[sg_id * S::TOK * S::TN];

                    const char * w_s   = w + (size_t) i_stream*nbw3;
                    const int    t_end = sycl::min(t_wg + S::WG_TOK, n_batch);

                    // with_b(kk, f) calls f with the B tile of embedding block kk
                    auto run = [&](auto && with_b) {
                        for (int t0 = t_wg; t0 < t_end; t0 += S::TOK) {
                            float score[S::TOK][S::COLS] = {};
                            for (int h = 0; h < n_head; ++h) {
                                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, S::TM, S::TN> acc[S::TOK / S::TM];
#pragma unroll
                                for (int mt = 0; mt < S::TOK / S::TM; ++mt) {
                                    mx::joint_matrix_fill(sg, acc[mt], 0.0f);
                                }

                                const size_t a_off = (((size_t) i_stream*n_head + h)*n_batch_pad + t0)*LI_EMBD;
#pragma unroll
                                for (int kk = 0; kk < LI_EMBD / S::TK; ++kk) {
                                    auto mad = [&](auto & sub_b) {
#pragma unroll
                                        for (int mt = 0; mt < S::TOK / S::TM; ++mt) {
                                            mx::joint_matrix<sycl::sub_group, typename S::ta, mx::use::a,
                                                             S::TM, S::TK, mx::layout::row_major> sub_a;
                                            mx::joint_matrix_load(sg, sub_a,
                                                q_ptr + a_off + mt * S::TM * LI_EMBD + kk * S::TK, LI_EMBD);
                                            mx::joint_matrix_mad(sg, acc[mt], sub_a, sub_b, acc[mt]);
                                        }
                                    };
                                    with_b(kk, mad);
                                }

#pragma unroll
                                for (int mt = 0; mt < S::TOK / S::TM; ++mt) {
                                    mx::joint_matrix_store(sg, acc[mt], c_ptr + mt * S::TM * S::TN,
                                                           S::TN, mx::layout::row_major);
                                }
                                ggml_sycl_xmx::group_barrier(sg);

#pragma unroll
                                for (int t = 0; t < S::TOK; ++t) {
                                    const int   i_batch = sycl::min(t0 + t, n_batch - 1);
                                    const float w_val   = ((const float *) (w_s + (size_t) i_batch*nbw1))[h];
#pragma unroll
                                    for (int c = 0; c < S::COLS; ++c) {
                                        score[t][c] += sycl::max(c_sg[t * S::TN + lane + c*S::SG], 0.0f) * w_val;
                                    }
                                }
                                ggml_sycl_xmx::group_barrier(sg);
                            }

#pragma unroll
                            for (int c = 0; c < S::COLS; ++c) {
                                const int i_kv = kv0 + sg_id * S::TN + lane + c*S::SG;
                                if (i_kv >= n_kv) {
                                    continue;
                                }
                                const int n_t = sycl::min(S::TOK, n_batch - t0);
#pragma unroll
                                for (int t = 0; t < S::TOK; ++t) {
                                    if (t < n_t) {
                                        const size_t i_batch = t0 + t;
                                        const sycl::half * m_row = (const sycl::half *) (m + i_batch*nbm1 + (size_t) (i_stream % nem3)*nbm3);
                                        const size_t dst_idx = i_kv + i_batch*(nb1/sizeof(float)) + (size_t) i_stream*(nb3/sizeof(float));
                                        ((float *) dst)[dst_idx] = score[t][c] + static_cast<float>(m_row[i_kv]);
                                    }
                                }
                            }
                        }
                    };

                    if constexpr (DIRECT_B) {
                        if (direct_b) {
                            // all B tiles of this work-group stay in registers for every head and token block
                            mx::joint_matrix<sycl::sub_group, typename S::tb, mx::use::b, S::TK, S::TN, mx::layout::col_major> b_reg[LI_EMBD / S::TK];
#pragma unroll
                            for (int kk = 0; kk < LI_EMBD / S::TK; ++kk) {
                                mx::joint_matrix_load(sg, b_reg[kk], k_ptr + (size_t) (kv0 + sg_id * S::TN) * k_stride + kk * S::TK, k_stride);
                            }
                            run([&](int kk, auto && f) { f(b_reg[kk]); });
                            return;
                        }
                    }
                    run([&](int kk, auto && f) {
                        mx::joint_matrix<sycl::sub_group, typename S::tb, mx::use::b, S::TK, S::TN, S::b_layout> sub_b;
                        mx::joint_matrix_load(sg, sub_b, b_ptr + kk * S::TK * S::KEYS, S::KEYS * S::VNNI);
                        f(sub_b);
                    });
                }
            });
    });
}

template <typename k_t>
static bool lightning_indexer_fast_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst, int xmx_combo) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];
    const int nem3     = m->ne[3];

    bool launched = false;
    if (xmx_combo >= 0) {
        xmx_visit_combo(xmx_combo, [&](auto combo) {
            using S = li_xmx_config<decltype(combo)>;
            if (n_batch > INT32_MAX - S::WG_TOK || n_batch > INT32_MAX - S::TOK || n_kv > INT32_MAX - S::KEYS) {
                return;
            }
            const size_t n_batch_pad = (n_batch + S::TOK - 1) / S::TOK * S::TOK;
            if ((size_t) n_head > SIZE_MAX / sizeof(typename S::tsa) / LI_EMBD / n_stream / n_batch_pad) {
                return;
            }
            // bf16 measured 2-4% slower from K than from the packed tile; IGC has no column-major B load for TN 64,
            // and SG8 is not tested
            constexpr bool direct_b = std::is_same_v<k_t, sycl::half> && std::is_same_v<typename S::tsb, sycl::half> &&
                                      S::TN == 16 && S::SG == 16;
            lightning_indexer_xmx_sycl<k_t, S, direct_b>(ctx,
                (const char *) q->data, (const char *) k->data, (const char *) w->data, (const char *) m->data, (char *) dst->data,
                n_head, n_batch, n_stream, n_kv, nem3,
                q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3], w->nb[1], w->nb[3], m->nb[1], m->nb[3], dst->nb[1], dst->nb[3],
                ctx.stream());
            launched = true;
        });
    }
    if (launched) {
        return true;
    }

    // Limit each launch to INT32_MAX work-items. Use the generic kernel if one token does not fit.
    const int n_kv_groups = (n_kv + LI_VEC_KEYS_PER_WG - 1) / LI_VEC_KEYS_PER_WG;
    const int step = INT32_MAX / LI_VEC_WG_SIZE / n_kv_groups / n_stream;
    if (step == 0) {
        return false;
    }
    for (int b0 = 0; b0 < n_batch; ) {
        const int count = std::min(step, n_batch - b0);
        lightning_indexer_vec_sycl<k_t>(
            (const char *) q->data + b0*q->nb[2], (const char *) k->data, (const char *) w->data + b0*w->nb[1],
            (const char *) m->data + b0*m->nb[1], (char *) dst->data + b0*dst->nb[1],
            n_head, count, n_stream, n_kv, nem3, n_kv_groups,
            q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3], w->nb[1], w->nb[3], m->nb[1], m->nb[3], dst->nb[1], dst->nb[3],
            ctx.stream());
        b0 += count;
    }
    return true;
}

// f16 16x16x16 (bit 2 of GGML_SYCL_LIGHTNING_INDEXER_XMX_SHAPES): B60, 4 heads 8-19% and 64 heads 33-47% faster than 8x16x16
static constexpr int LI_XMX_PREFER = 1 << 1;


static void lightning_indexer_f32_tiled_sycl(
        const char * q, const char * k, const char * w, const char * m, float * dst,
        int64_t n_embd, int64_t n_head, int64_t n_batch, int64_t n_stream, int64_t n_kv,
        int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        ggml_type k_type,
        queue_ptr stream) {

    constexpr int64_t LANES = WARP_SIZE;
    constexpr int64_t ELEMS_PER_LANE = 8;
    constexpr int64_t ROWS_PER_BLOCK = 4;
    constexpr int64_t BLOCK_SIZE = ROWS_PER_BLOCK * LANES;
    constexpr int64_t BQ = 16;

    const int64_t n_btiles = (n_batch + BQ - 1) / BQ;
    const int64_t n_rows = n_btiles * n_stream * n_kv;
    const int64_t n_blocks = (n_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    stream->parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(n_blocks * BLOCK_SIZE),
            sycl::range<1>(BLOCK_SIZE)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int64_t ir   = item.get_global_id(0);
            const int64_t lane = ir % LANES;
            const int64_t row  = ir / LANES;
            if (row >= n_rows) {
                return;
            }

            const sycl::sub_group sg = item.get_sub_group();
            const int64_t i_bs     = row / n_kv;
            const int64_t i_kv     = row % n_kv;
            const int64_t i_btile  = i_bs / n_stream;
            const int64_t i_stream = i_bs % n_stream;
            const int64_t b0       = i_btile * BQ;
            const int64_t b_cnt    = sycl::min<int64_t>(BQ, n_batch - b0);
            const int64_t dst_s1   = nb1 / sizeof(float);
            const int64_t dst_s3   = nb3 / sizeof(float);

            // Step 1: check causal mask across the BQ query tokens before touching K or Q
            float mv_lane = 0.0f;
            bool  fin_lane = false;
            if (lane < b_cnt) {
                const sycl::half * m_row = (const sycl::half *) (m + (b0 + lane)*nbm1 + (i_stream % nem3)*nbm3);
                mv_lane  = static_cast<float>(m_row[i_kv]);
                fin_lane = sycl::isfinite(mv_lane);
            }
            if (!sycl::any_of_group(sg, fin_lane)) {
                if (lane < b_cnt) {
                    const int64_t dst_idx = i_kv + (b0 + lane)*dst_s1 + i_stream*dst_s3;
                    dst[dst_idx] = mv_lane;
                }
                return;
            }

            // Step 2: load & dequantize K[i_kv] ONCE for all active tokens in this tile
            const char * k_base = k + i_kv*nbk2 + i_stream*nbk3;
            float k_local[ELEMS_PER_LANE];
            if (k_type == GGML_TYPE_F16) {
                const sycl::half * k_row = (const sycl::half *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = static_cast<float>(k_row[lane*ELEMS_PER_LANE + j]);
                }
            } else if (k_type == GGML_TYPE_F32) {
                const float * k_row = (const float *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = k_row[lane*ELEMS_PER_LANE + j];
                }
            } else {
                const int64_t lane_base = lane * ELEMS_PER_LANE;
                switch (k_type) {
                    case GGML_TYPE_BF16: {
                        const sycl::ext::oneapi::bfloat16 * k_row = (const sycl::ext::oneapi::bfloat16 *) k_base;
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = static_cast<float>(k_row[lane_base + j]);
                        }
                    } break;
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1: {
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            const int64_t idx = lane_base + j;
                            const int64_t ib  = idx / QK4_0;
                            const int iqs     = idx % (QK4_0/2);
                            dfloat2 kv;
                            if (k_type == GGML_TYPE_Q4_0) {
                                dequantize_q4_0(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q4_1) {
                                dequantize_q4_1(k_base, ib, iqs, kv);
                            } else if (k_type == GGML_TYPE_Q5_0) {
                                dequantize_q5_0(k_base, ib, iqs, kv);
                            } else {
                                dequantize_q5_1(k_base, ib, iqs, kv);
                            }
                            k_local[j] = (idx % QK4_0) < (QK4_0/2) ? static_cast<float>(kv.x()) : static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_Q8_0: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_q8_0(k_base, elem0 / QK8_0, elem0 % QK8_0, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    case GGML_TYPE_IQ4_NL: {
#pragma unroll
                        for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                            const int64_t elem0 = lane_base + 2 * pair;
                            dfloat2 kv;
                            dequantize_iq4_nl(k_base, elem0 / QK4_NL, elem0 % QK4_NL, kv);
                            k_local[2 * pair + 0] = static_cast<float>(kv.x());
                            k_local[2 * pair + 1] = static_cast<float>(kv.y());
                        }
                    } break;
                    default:
#pragma unroll
                        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                            k_local[j] = 0.0f;
                        }
                        break;
                }
            }

            // Step 3: score each active batch token against cached k_local[8]
            for (int64_t b = 0; b < b_cnt; ++b) {
                const float mv = sycl::select_from_group(sg, mv_lane, static_cast<uint32_t>(b));
                const int64_t i_batch = b0 + b;
                const int64_t dst_idx = i_kv + i_batch*dst_s1 + i_stream*dst_s3;
                if (!sycl::isfinite(mv)) {
                    if (lane == 0) {
                        dst[dst_idx] = mv;
                    }
                    continue;
                }

                const char  * q_base = q + i_batch*nbq2 + i_stream*nbq3;
                const float * w_base = (const float *) (w + i_batch*nbw1 + i_stream*nbw3);

                float score = 0.0f;
                for (int64_t h = 0; h < n_head; ++h) {
                    const float * q_row = (const float *) (q_base + h*nbq1);
                    float dot = 0.0f;
#pragma unroll
                    for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                        const int64_t i = lane*ELEMS_PER_LANE + j;
                        if (i < n_embd) {
                            dot += q_row[i] * k_local[j];
                        }
                    }
                    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (lane == 0) {
                        score += sycl::max(dot, 0.0f) * w_base[h];
                    }
                }
                if (lane == 0) {
                    dst[dst_idx] = score + mv;
                }
            }
        });
}


#if !defined(GGML_SYCL_SUPPORT_XMX) || (defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 16)
#define GGML_SYCL_IDX_DPAS_BUILD 0
#else
#define GGML_SYCL_IDX_DPAS_BUILD 1
#endif

#if GGML_SYCL_IDX_DPAS_BUILD
typedef short idx_dpas_short8 __attribute__((ext_vector_type(8)));
typedef int   idx_dpas_int8   __attribute__((ext_vector_type(8)));
typedef float idx_dpas_float8 __attribute__((ext_vector_type(8)));

static bool idx_dpas_support_arch(gpu_arch arch) {
    return arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31 ||
           arch == gpu_arch::intel_gpu_lnl_m   || arch == gpu_arch::intel_gpu_ptl_h   ||
           arch == gpu_arch::intel_gpu_ptl_u   || arch == gpu_arch::intel_gpu_wcl;
}

// acc += a x b (fp16 x fp16 -> fp32).
// a: 8 rows x 16 f16, one per lane per row (short8).
// b: 16 x 16 f16 as half2 pairs, 8 dwords per lane, one column per lane (int8).
static inline void idx_dpas_f16(const idx_dpas_short8 & a, const idx_dpas_int8 & b, idx_dpas_float8 & acc) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=128 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.hf.hf.8.8 (M1, 16) %0.0 %0.0 DB.0 DA(0,0)\n"
            "}\n"
            : "+rw"(acc)
            : "rw"(b), "rw"(a));
#else
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    GGML_UNUSED(acc);
#endif
}

// Xe2 XMX DPAS fp16 x fp16 -> fp32 Lightning Indexer for n_embd=128, n_head=4 (GGML_SYCL_INDEXER_DPAS=1).
// Supports K in F32 (Flash-Next pooled K), F16, BF16, and Q8_0 with <1e-7 NMSE (passes 1e-6 test-backend-ops gate).
// Each 128-thread workgroup (8 sub-groups x 16 lanes) owns 128 contiguous KV rows:
//   Phase 1: cooperatively stages 128 K rows via coalesced loads into SLM and unpacks 8 f16 K-chunks (kb[8]) into GRFs.
//   Phase 2: loops over query batch tiles of BQ=16 tokens (skipping fully -inf masked tiles with coalesced stores),
//            stages Q[16, 4, 128] as f16 into SLM, runs 8 dpas.hf.hf.8.8 per 2 tokens, and stores coalesced scores.
// Reads each K row from DRAM ONCE per ubatch when n_kv >= 8192 (32x less K traffic than BQ=16 tiled, 512x less than ref).
template <ggml_type K_TYPE>
static void lightning_indexer_f16_dpas_sycl(
        const char * q, const char * k, const char * w, const char * m, float * dst,
        int64_t n_batch, int64_t n_stream, int64_t n_kv, int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        queue_ptr stream) {

    constexpr int NSG = 8;
    constexpr int WG  = NSG * 16;  // 128 threads
    constexpr int TK  = WG;        // 128 KV rows per workgroup
    constexpr int KC  = 8;         // 128 / 16 f16 DPAS K-chunks per row
    constexpr int BQ  = 16;        // query tokens per inner tile (16 * 4 = 64 rows = 8 DPAS tiles)
    // SLM union size: 576 * 32B = 18432 B (4608 u32)
    //   Phase 1 (Q8_0):     128 * 35 u32 = 4480 u32 (17920 B)
    //   Phase 1 (F32/16):   2 half-passes of 128 * 33 u32 = 4224 u32 (16896 B)
    //   Phase 2:            sQ[4096 u32 = 16384 B] + sW[64 u32 = 256 B] + sFlag[8 u32 = 32 B] = 16672 B
    constexpr int SLM_F8 = 576;

    const int64_t n_ktiles  = (n_kv + TK - 1) / TK;
    const int64_t b_chunk   = (n_ktiles < 64 && n_batch >= 64) ? 64 : n_batch;
    const int64_t n_bchunks = (n_batch + b_chunk - 1) / b_chunk;
    const int64_t n_wgs     = n_ktiles * n_bchunks * n_stream;

    const int64_t dst_s1 = nb1 / (int64_t) sizeof(float);
    const int64_t dst_s3 = nb3 / (int64_t) sizeof(float);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<idx_dpas_float8, 1> sMem(sycl::range<1>(SLM_F8), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) (n_wgs * WG)), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int     tid      = (int) it.get_local_id(0);
                const int     sg_id    = tid >> 4;
                const int     lane     = tid & 15;
                const int64_t wg_id    = (int64_t) it.get_group(0);
                const int64_t i_ktile  = wg_id % n_ktiles;
                const int64_t tmp      = wg_id / n_ktiles;
                const int64_t i_bchunk = tmp % n_bchunks;
                const int64_t i_stream = tmp / n_bchunks;

                const int64_t kv0     = i_ktile * TK;
                const int64_t j       = kv0 + tid;
                const int64_t b_start = i_bchunk * b_chunk;
                const int64_t b_end   = sycl::min<int64_t>(n_batch, b_start + b_chunk);

                const sycl::sub_group sg = it.get_sub_group();
                uint32_t * sK = (uint32_t *) &sMem[0];

                // Phase 1: cooperatively load 128 KV rows into GRFs as 8 packed half2 chunks (kb[0..7])
                const char * k_stream = k + i_stream * nbk3;
                idx_dpas_int8 kb[KC];

                if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
                    constexpr int RW = 34; // 4 * 34 B / 4 = 34 dwords per K row
                    constexpr int SW = 35; // odd stride avoids bank conflicts
                    for (int e = tid; e < TK * RW; e += WG) {
                        const int kr = e / RW;
                        const int kw = e - kr * RW;
                        const int64_t j_load = (kv0 + kr < n_kv) ? (kv0 + kr) : (n_kv - 1);
                        sK[kr * SW + kw] = ((const uint32_t *) (k_stream + j_load * nbk2))[kw];
                    }
                    it.barrier(sycl::access::fence_space::local_space);

#pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        const int        wd = (34 * blk) / 4; // 0, 8, 17, 25
                        const uint32_t * wv = &sK[tid * SW + wd];
                        uint32_t         sc;
                        uint32_t         qv[8];
                        if ((blk & 1) == 0) {
                            sc = wv[0] & 0xFFFFu;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                qv[i] = (wv[i] >> 16) | (wv[i + 1] << 16);
                            }
                        } else {
                            sc = wv[0] >> 16;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                qv[i] = wv[i + 1];
                            }
                        }
                        const float dk = static_cast<float>(sycl::bit_cast<sycl::half>((uint16_t) sc));
#pragma unroll
                        for (int hb = 0; hb < 2; ++hb) {
                            const int kc = blk * 2 + hb;
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const uint32_t wq = qv[hb * 4 + (i >> 1)];
                                const int      sh = (i & 1) * 16;
                                const int      v0 = (int8_t) ((wq >> sh) & 0xFF);
                                const int      v1 = (int8_t) ((wq >> (sh + 8)) & 0xFF);
                                const sycl::half2 h2{ sycl::half((float) v0 * dk), sycl::half((float) v1 * dk) };
                                kb[kc][i] = (int) sycl::bit_cast<uint32_t>(h2);
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                } else {
                    // F32, F16, BF16: 2 half-passes of 64 elements (32 half2 dwords) per row, odd SLM stride 33
                    constexpr int HW = 32;
                    constexpr int SW = 33;
#pragma unroll
                    for (int half_k = 0; half_k < 2; ++half_k) {
                        for (int e = tid; e < TK * HW; e += WG) {
                            const int kr = e >> 5;
                            const int kw = e & 31;
                            const int64_t j_load = (kv0 + kr < n_kv) ? (kv0 + kr) : (n_kv - 1);
                            const char * krow = k_stream + j_load * nbk2;
                            uint32_t packed;
                            if constexpr (K_TYPE == GGML_TYPE_F32) {
                                const float * kf = (const float *) krow + half_k * 64 + kw * 2;
                                const sycl::half2 h2{ sycl::half(kf[0]), sycl::half(kf[1]) };
                                packed = sycl::bit_cast<uint32_t>(h2);
                            } else if constexpr (K_TYPE == GGML_TYPE_F16) {
                                packed = ((const uint32_t *) krow)[half_k * 32 + kw];
                            } else { // GGML_TYPE_BF16
                                const uint32_t bw = ((const uint32_t *) krow)[half_k * 32 + kw];
                                const float f0 = sycl::bit_cast<float>((bw & 0xFFFFu) << 16);
                                const float f1 = sycl::bit_cast<float>(bw & 0xFFFF0000u);
                                const sycl::half2 h2{ sycl::half(f0), sycl::half(f1) };
                                packed = sycl::bit_cast<uint32_t>(h2);
                            }
                            sK[kr * SW + kw] = packed;
                        }
                        it.barrier(sycl::access::fence_space::local_space);

#pragma unroll
                        for (int kc_loc = 0; kc_loc < 4; ++kc_loc) {
                            const int kc = half_k * 4 + kc_loc;
                            const uint32_t * sv = &sK[tid * SW + kc_loc * 8];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                kb[kc][i] = (int) sv[i];
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                }

                // Phase 2: reuse SLM for f16 Q / W / Flag across query tiles of BQ=16 tokens
                idx_dpas_short8 * sQ    = (idx_dpas_short8 *) sK;
                short *           sQs   = (short *) sK;
                float *           sW    = (float *) (sK + 4096);
                int *             sFlag = (int *) (sK + 4160);

                const char * m_stream = m + (i_stream % nem3) * nbm3;
                const char * q_stream = q + i_stream * nbq3;
                const char * w_stream = w + i_stream * nbw3;

                for (int64_t b0 = b_start; b0 < b_end; b0 += BQ) {
                    const int b_cnt = (int) sycl::min<int64_t>(BQ, b_end - b0);
                    float mv[BQ];
                    bool  any_fin_lane = false;
                    for (int b = 0; b < b_cnt; ++b) {
                        if (j < n_kv) {
                            const sycl::half * m_row = (const sycl::half *) (m_stream + (b0 + b) * nbm1);
                            mv[b] = static_cast<float>(m_row[j]);
                            any_fin_lane = any_fin_lane || sycl::isfinite(mv[b]);
                        } else {
                            mv[b] = -std::numeric_limits<float>::infinity();
                        }
                    }
                    const int sg_fin = sycl::any_of_group(sg, any_fin_lane) ? 1 : 0;
                    if (lane == 0) {
                        sFlag[sg_id] = sg_fin;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    const int any_fin = sFlag[0] | sFlag[1] | sFlag[2] | sFlag[3] |
                                        sFlag[4] | sFlag[5] | sFlag[6] | sFlag[7];
                    if (!any_fin) {
                        if (j < n_kv) {
                            for (int b = 0; b < b_cnt; ++b) {
                                dst[j + (b0 + b) * dst_s1 + i_stream * dst_s3] = mv[b];
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                        continue;
                    }

                    const int RT = (b_cnt + 1) / 2; // 1..8 DPAS tiles (each tile = 2 tokens x 4 heads = 8 rows)
                    const int n_q_elts = RT * 8 * 128;
                    for (int e = tid; e < n_q_elts; e += WG) {
                        const int  r    = e >> 7;
                        const int  d    = e & 127;
                        const int  bt   = r >> 2;
                        const int  h    = r & 3;
                        const int  t    = r >> 3;
                        const int  m0   = r & 7;
                        const int  kc   = d >> 4;
                        const int  l    = d & 15;
                        const float qv  = (bt < b_cnt)
                            ? ((const float *) (q_stream + (b0 + bt) * nbq2 + h * nbq1))[d]
                            : 0.0f;
                        sQs[((t * KC + kc) * 16 + l) * 8 + m0] = (short) sycl::bit_cast<uint16_t>(sycl::half(qv));
                    }
                    if (tid < b_cnt * 4) {
                        const int bt = tid >> 2;
                        const int h  = tid & 3;
                        sW[tid] = ((const float *) (w_stream + (b0 + bt) * nbw1))[h];
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    for (int tt = 0; tt < RT; ++tt) {
                        idx_dpas_float8 s = 0.0f;
#pragma unroll
                        for (int kc = 0; kc < KC; ++kc) {
                            idx_dpas_f16(sQ[(tt * KC + kc) * 16 + lane], kb[kc], s);
                        }
                        if (j < n_kv) {
                            const int b_even = 2 * tt;
                            const int64_t idx0 = j + (b0 + b_even) * dst_s1 + i_stream * dst_s3;
                            if (!sycl::isfinite(mv[b_even])) {
                                dst[idx0] = mv[b_even];
                            } else {
                                const float sc0 =
                                    sycl::fmax(s[0], 0.0f) * sW[b_even * 4 + 0] +
                                    sycl::fmax(s[1], 0.0f) * sW[b_even * 4 + 1] +
                                    sycl::fmax(s[2], 0.0f) * sW[b_even * 4 + 2] +
                                    sycl::fmax(s[3], 0.0f) * sW[b_even * 4 + 3];
                                dst[idx0] = sc0 + mv[b_even];
                            }
                            const int b_odd = 2 * tt + 1;
                            if (b_odd < b_cnt) {
                                const int64_t idx1 = j + (b0 + b_odd) * dst_s1 + i_stream * dst_s3;
                                if (!sycl::isfinite(mv[b_odd])) {
                                    dst[idx1] = mv[b_odd];
                                } else {
                                    const float sc1 =
                                        sycl::fmax(s[4], 0.0f) * sW[b_odd * 4 + 0] +
                                        sycl::fmax(s[5], 0.0f) * sW[b_odd * 4 + 1] +
                                        sycl::fmax(s[6], 0.0f) * sW[b_odd * 4 + 2] +
                                        sycl::fmax(s[7], 0.0f) * sW[b_odd * 4 + 3];
                                    dst[idx1] = sc1 + mv[b_odd];
                                }
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
}
#endif // GGML_SYCL_IDX_DPAS_BUILD



// Xe2 (bmg_g21) bit-exact F32 Lightning Indexer for Q8_0 keys (n_embd=128, n_head=4, WARP_SIZE=16).
// Gated by GGML_SYCL_INDEXER_Q8_F32=1 (default OFF).
// Caches Q[BQ][4][128] and W[BQ][4] in bank-conflict-free SLM once per 128-key workgroup,
// loads each 136-byte Q8_0 key row with 2.125 coalesced uint32_t subgroup transactions
// (unpacked via subgroup shuffles with identical dfloat dequantization and F32 reduction order
// to lightning_indexer_f32_sycl -> 0.0 ULP bit-exact parity at full VRAM bandwidth).
static void lightning_indexer_q8_0_f32_xe2_sycl(
        const char * q, const char * k, const char * w, const char * m, float * dst,
        int64_t n_batch, int64_t n_stream, int64_t n_kv, int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        queue_ptr stream) {

    static_assert(WARP_SIZE == 16, "lightning_indexer_q8_0_f32_xe2_sycl requires WARP_SIZE == 16");
    static_assert(sizeof(block_q8_0) == 34 && QK8_0 == 32, "unexpected block_q8_0 layout");

    constexpr int64_t BQ        = 16;
    constexpr int64_t SG_PER_WG = 8;
    constexpr int64_t KV_PER_SG = 16;
    constexpr int64_t KV_PER_WG = SG_PER_WG * KV_PER_SG; // 128 keys per WG
    constexpr int64_t WG_SIZE   = SG_PER_WG * WARP_SIZE; // 128 work-items

    const int64_t n_btiles = (n_batch + BQ - 1) / BQ;
    const int64_t n_kv_wgs = (n_kv + KV_PER_WG - 1) / KV_PER_WG;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> q_slm(sycl::range<1>(BQ * 4 * 128), cgh);
        sycl::local_accessor<float, 1> w_slm(sycl::range<1>(BQ * 4), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>((size_t) n_stream, (size_t) n_btiles, (size_t) (n_kv_wgs * WG_SIZE)),
                sycl::range<3>(1, 1, (size_t) WG_SIZE)),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int     tid      = (int) item.get_local_id(2);
                const int     sg_id    = tid >> 4;
                const int     lane     = tid & 15;
                const int64_t i_stream = (int64_t) item.get_group(0);
                const int64_t b0       = (int64_t) item.get_group(1) * BQ;
                const int64_t b_cnt    = sycl::min<int64_t>(BQ, n_batch - b0);
                const int64_t kv_wg    = (int64_t) item.get_group(2) * KV_PER_WG;

                // Cooperatively load Q[0..b_cnt-1][0..3][0..127] into bank-conflict-free SLM:
                // q_slm[((b*4 + h)*8 + j)*16 + lane] = q_row[lane*8 + j].
                const int lane_t = tid >> 3;
                const int j_t    = tid & 7;
                for (int64_t b = 0; b < b_cnt; ++b) {
                    const char * q_b = q + (b0 + b) * nbq2 + i_stream * nbq3;
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float * q_row = (const float *) (q_b + h * nbq1);
                        q_slm[((b * 4 + h) * 8 + j_t) * 16 + lane_t] = q_row[tid];
                    }
                }
                if (tid < b_cnt * 4) {
                    const int b = tid >> 2;
                    const int h = tid & 3;
                    const float * w_b = (const float *) (w + (b0 + b) * nbw1 + i_stream * nbw3);
                    w_slm[tid] = w_b[h];
                }
                item.barrier(sycl::access::fence_space::local_space);

                const sycl::sub_group sg = item.get_sub_group();
                const int64_t dst_s1 = nb1 / (int64_t) sizeof(float);
                const int64_t dst_s3 = nb3 / (int64_t) sizeof(float);

                const int blk    = lane >> 2; // 0..3
                const int sub    = lane & 3;  // 0..3
                const int off_b  = blk * 34;
                const int wd     = off_b >> 2;
                const int d_shft = (blk & 1) ? 16 : 0;
                const int off_q  = off_b + 2 + sub * 8;
                const int w0_idx = off_q >> 2;
                const int w2_idx = (blk & 1) ? 0 : (w0_idx + 2);

                const char * k_stream = k + i_stream * nbk3;
                const char * m_stream = m + (i_stream % nem3) * nbm3;

                for (int64_t k_it = 0; k_it < KV_PER_SG; ++k_it) {
                    const int64_t i_kv = kv_wg + k_it * SG_PER_WG + sg_id;
                    if (i_kv >= n_kv) {
                        break;
                    }

                    // Causal mask fast-skip across all b_cnt query tokens
                    float mv_lane  = 0.0f;
                    bool  fin_lane = false;
                    if (lane < b_cnt) {
                        const sycl::half * m_row = (const sycl::half *) (m_stream + (b0 + lane) * nbm1);
                        mv_lane  = static_cast<float>(m_row[i_kv]);
                        fin_lane = sycl::isfinite(mv_lane);
                    }
                    if (!sycl::any_of_group(sg, fin_lane)) {
                        if (lane < b_cnt) {
                            dst[i_kv + (b0 + lane) * dst_s1 + i_stream * dst_s3] = mv_lane;
                        }
                        continue;
                    }

                    // Coalesced 34-word load of 136-byte Q8_0 key row
                    const uint32_t * p32 = (const uint32_t *) (k_stream + i_kv * nbk2);
                    const uint32_t v0 = p32[lane];
                    const uint32_t v1 = p32[lane + 16];
                    const uint32_t v2 = (lane < 2) ? p32[lane + 32] : 0u;

                    auto get_word = [&](int idx) -> uint32_t {
                        const uint32_t a = sycl::select_from_group(sg, v0, static_cast<uint32_t>(idx & 15));
                        const uint32_t b = sycl::select_from_group(sg, v1, static_cast<uint32_t>(idx & 15));
                        const uint32_t c = sycl::select_from_group(sg, v2, static_cast<uint32_t>(idx & 1));
                        return (idx < 16) ? a : ((idx < 32) ? b : c);
                    };

                    const uint32_t d_word = get_word(wd);
                    const uint16_t d_u16  = static_cast<uint16_t>((d_word >> d_shft) & 0xFFFFu);
                    const dfloat   d_val  = static_cast<dfloat>(sycl::bit_cast<sycl::half>(d_u16));

                    const uint32_t wa = get_word(w0_idx);
                    const uint32_t wb = get_word(w0_idx + 1);
                    const uint32_t wc = get_word(w2_idx);

                    const uint32_t q0_3 = (blk & 1) ? wa : ((wa >> 16) | (wb << 16));
                    const uint32_t q4_7 = (blk & 1) ? wb : ((wb >> 16) | (wc << 16));

                    float k_local[8];
                    k_local[0] = static_cast<float>(static_cast<dfloat>(static_cast<int8_t>( q0_3        & 0xFFu)) * d_val);
                    k_local[1] = static_cast<float>(static_cast<dfloat>(static_cast<int8_t>((q0_3 >>  8) & 0xFFu)) * d_val);
                    k_local[2] = static_cast<float>(static_cast<dfloat>(static_cast<int8_t>((q0_3 >> 16) & 0xFFu)) * d_val);
                    k_local[3] = static_cast<float>(static_cast<dfloat>(static_cast<int8_t>((q0_3 >> 24) & 0xFFu)) * d_val);
                    k_local[4] = static_cast<float>(static_cast<dfloat>(static_cast<int8_t>( q4_7        & 0xFFu)) * d_val);
                    k_local[5] = static_cast<float>(static_cast<dfloat>(static_cast<int8_t>((q4_7 >>  8) & 0xFFu)) * d_val);
                    k_local[6] = static_cast<float>(static_cast<dfloat>(static_cast<int8_t>((q4_7 >> 16) & 0xFFu)) * d_val);
                    k_local[7] = static_cast<float>(static_cast<dfloat>(static_cast<int8_t>((q4_7 >> 24) & 0xFFu)) * d_val);

                    for (int64_t b = 0; b < b_cnt; ++b) {
                        const float mv = sycl::select_from_group(sg, mv_lane, static_cast<uint32_t>(b));
                        const int64_t i_batch = b0 + b;
                        const int64_t dst_idx = i_kv + i_batch * dst_s1 + i_stream * dst_s3;
                        if (!sycl::isfinite(mv)) {
                            if (lane == 0) {
                                dst[dst_idx] = mv;
                            }
                            continue;
                        }

                        float score = 0.0f;
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            const int q_base_off = ((int) b * 4 + h) * 128;
                            float dot = 0.0f;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                dot += q_slm[q_base_off + j * 16 + lane] * k_local[j];
                            }
                            dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                            if (lane == 0) {
                                score += sycl::max(dot, 0.0f) * w_slm[b * 4 + h];
                            }
                        }
                        if (lane == 0) {
                            dst[dst_idx] = score + mv;
                        }
                    }
                }
            });
    });
}

void ggml_sycl_op_lightning_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);
    GGML_ASSERT(k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q5_1 || k->type == GGML_TYPE_Q5_0 ||
                k->type == GGML_TYPE_Q4_1 || k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_IQ4_NL);

    GGML_TENSOR_LOCALS(int64_t, neq, q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, k, nb);
    GGML_TENSOR_LOCALS(size_t,  nbw, w, nb);
    GGML_TENSOR_LOCALS(int64_t, nem, m, ne);
    GGML_TENSOR_LOCALS(size_t,  nbm, m, nb);
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    // input rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));
    GGML_ASSERT(nb0  == ggml_type_size(dst->type));

    const int64_t n_embd   = neq0;
    const int64_t n_head   = neq1;
    const int64_t n_batch  = neq2;
    const int64_t n_stream = neq3;
    const int64_t n_kv     = nek2;

    GGML_ASSERT(n_embd == WARP_SIZE * 8);

#if GGML_SYCL_IDX_DPAS_BUILD
    const bool k_dpas_ok = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16 ||
                            k->type == GGML_TYPE_BF16 || k->type == GGML_TYPE_Q8_0);
    if (g_ggml_sycl_indexer_dpas > 0 &&
        k_dpas_ok && n_embd == 128 && n_head == 4 && n_kv > 0 && n_batch > 0 &&
        idx_dpas_support_arch(ggml_sycl_info().devices[ctx.device].hw_info.arch) &&
        nbk2 % 4 == 0 && nbk3 % 4 == 0 && ((uintptr_t) k->data % 4) == 0) {
        static bool logged_dpas = false;
        if (!logged_dpas) {
            logged_dpas = true;
            GGML_LOG_INFO("[sycl-indexer-dpas] Xe2 DPAS f16xf16 lightning_indexer active (k_type=%s, n_embd=%lld, n_head=%lld, n_batch=%lld, n_kv=%lld)\n",
                          ggml_type_name(k->type), (long long) n_embd, (long long) n_head, (long long) n_batch, (long long) n_kv);
        }
        switch (k->type) {
            case GGML_TYPE_F32:
                lightning_indexer_f16_dpas_sycl<GGML_TYPE_F32>(
                        (const char *) q->data, (const char *) k->data,
                        (const char *) w->data, (const char *) m->data, (float *) dst->data,
                        n_batch, n_stream, n_kv, nem3,
                        nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, ctx.stream());
                return;
            case GGML_TYPE_F16:
                lightning_indexer_f16_dpas_sycl<GGML_TYPE_F16>(
                        (const char *) q->data, (const char *) k->data,
                        (const char *) w->data, (const char *) m->data, (float *) dst->data,
                        n_batch, n_stream, n_kv, nem3,
                        nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, ctx.stream());
                return;
            case GGML_TYPE_BF16:
                lightning_indexer_f16_dpas_sycl<GGML_TYPE_BF16>(
                        (const char *) q->data, (const char *) k->data,
                        (const char *) w->data, (const char *) m->data, (float *) dst->data,
                        n_batch, n_stream, n_kv, nem3,
                        nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, ctx.stream());
                return;
            case GGML_TYPE_Q8_0:
                lightning_indexer_f16_dpas_sycl<GGML_TYPE_Q8_0>(
                        (const char *) q->data, (const char *) k->data,
                        (const char *) w->data, (const char *) m->data, (float *) dst->data,
                        n_batch, n_stream, n_kv, nem3,
                        nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, ctx.stream());
                return;
            default:
                break;
        }
    }
#endif

    const bool aligned = reinterpret_cast<uintptr_t>(q->data) % 16 == 0 &&
                         reinterpret_cast<uintptr_t>(k->data) % 16 == 0 &&
                         nbq1 % 16 == 0 && nbq2 % 16 == 0 && nbq3 % 16 == 0 &&
                         nbk2 % 16 == 0 && nbk3 % 16 == 0;
    const int64_t max_index = INT32_MAX - 128;
    const bool small_shape = n_head > 0 && n_batch > 0 && n_stream > 0 && n_kv > 0 && nem3 > 0 &&
                             n_head <= max_index && n_batch <= max_index && n_stream <= max_index &&
                             n_kv <= max_index && nem3 <= max_index;
    if (g_ggml_sycl_lightning_indexer && aligned && small_shape) {
        const int type_bit = k->type == GGML_TYPE_F32  ? GGML_SYCL_LIGHTNING_INDEXER_XMX_F32 :
                             k->type == GGML_TYPE_F16  ? GGML_SYCL_LIGHTNING_INDEXER_XMX_F16 :
                             k->type == GGML_TYPE_BF16 ? GGML_SYCL_LIGHTNING_INDEXER_XMX_BF16 : 0;
        const int xmx_combo = n_batch >= 8 && (g_ggml_sycl_lightning_indexer_xmx_types & type_bit) &&
                              g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F32 ?
            // the A operand is the f32 q
            xmx_pick_combo(ctx.stream(), GGML_TYPE_F32, k->type, GGML_PREC_UNDEFINED, g_ggml_sycl_lightning_indexer_xmx_shapes,
                           LI_XMX_PREFER) : -1;
        bool launched = false;
        switch (k->type) {
            case GGML_TYPE_F32:  launched = lightning_indexer_fast_sycl<float>(ctx, dst, xmx_combo); break;
            case GGML_TYPE_F16:  launched = lightning_indexer_fast_sycl<sycl::half>(ctx, dst, xmx_combo); break;
            case GGML_TYPE_BF16: launched = lightning_indexer_fast_sycl<sycl::ext::oneapi::bfloat16>(ctx, dst, xmx_combo); break;
            default: break;
        }
        if (launched) {
            return;
        }
    }

    if (g_ggml_sycl_indexer_q8_f32 > 0 &&
        k->type == GGML_TYPE_Q8_0 && n_embd == 128 && n_head == 4 &&
        n_batch > 0 && n_kv > 0 && WARP_SIZE == 16 &&
        reinterpret_cast<uintptr_t>(k->data) % 4 == 0 &&
        nbk2 % 4 == 0 && nbk3 % 4 == 0) {
        static bool logged_q8_f32_once = false;
        if (!logged_q8_f32_once) {
            logged_q8_f32_once = true;
            GGML_LOG_INFO("[sycl-indexer-q8-f32] Xe2 bit-exact coalesced Q8_0 SLM-Q lightning_indexer active (n_embd=128, n_head=4, n_batch=%lld, n_kv=%lld)\n",
                          (long long) n_batch, (long long) n_kv);
        }
        lightning_indexer_q8_0_f32_xe2_sycl(
                (const char *) q->data, (const char *) k->data,
                (const char *) w->data, (const char *) m->data, (float *) dst->data,
                n_batch, n_stream, n_kv, nem3,
                nbq1, nbq2, nbq3,
                nbk2, nbk3,
                nbw1, nbw3,
                nbm1, nbm3,
                nb1, nb3,
                ctx.stream());
        return;
    }

    if (g_ggml_sycl_indexer_tiled > 0 && n_batch >= 2) {
        lightning_indexer_f32_tiled_sycl(
                (const char *) q->data, (const char *) k->data,
                (const char *) w->data, (const char *) m->data, (float *) dst->data,
                n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                nbq1, nbq2, nbq3,
                nbk2, nbk3,
                nbw1, nbw3,
                nbm1, nbm3,
                nb1, nb3,
                k->type,
                ctx.stream());
        return;
    }

    for (int64_t row0 = 0; row0 < n_batch * n_stream * n_kv; row0 += LI_F32_MAX_ROWS) {
        lightning_indexer_f32_sycl(
                (const char *) q->data, (const char *) k->data,
                (const char *) w->data, (const char *) m->data, (float *) dst->data,
                n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                nbq1, nbq2, nbq3,
                nbk2, nbk3,
                nbw1, nbw3,
                nbm1, nbm3,
                nb1, nb3,
                k->type,
                row0,
                ctx.stream());
    }
}
