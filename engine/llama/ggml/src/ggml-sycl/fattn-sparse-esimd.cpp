#include "fattn-sparse-esimd.hpp"
#include "fattn-sparse-plan.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#ifdef GGML_SYCL_SUPPORT_XMX
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

static constexpr bool sparse_fa_esimd_built() {
#if !defined(GGML_SYCL_SUPPORT_XMX)
    return false;
#elif defined(GGML_SYCL_XMX_AOT_SG)
    return GGML_SYCL_XMX_AOT_SG == 16;
#else
    return true;
#endif
}

template <int D, bool KV_Q8, int WG> struct sparse_fa_esimd_kernel {
    static_assert(WG == 16 || WG == 32, "sparse_fa_esimd_kernel requires WG 16 or 32");
    static constexpr int RQ  = (int) SPARSE_FA_PP_RQ;
    static constexpr int BKV = 32;
    static constexpr int KD  = D / 16;
    static constexpr int NB  = D / 32;

    static constexpr uint32_t SLM_IDX_OFF  = 0;
    static constexpr uint32_t SLM_MASK_OFF = SLM_IDX_OFF + (uint32_t) BKV * sizeof(int32_t);
    static constexpr uint32_t SLM_K_OFF    = SLM_MASK_OFF + 32u * (uint32_t) BKV * sizeof(uint16_t);
    static constexpr uint32_t SLM_V_OFF    = SLM_K_OFF + (uint32_t) ((BKV / 16) * KD * 8 * 16) * sizeof(uint32_t);
    static constexpr uint32_t SLM_TOTAL    = SLM_V_OFF + (uint32_t) ((BKV / 16) * KD * 8 * 16) * sizeof(uint32_t);

    const char *    Q_ptr;
    const char *    K_ptr;
    const char *    V_ptr;
    const char *    mask_ptr;
    float *         dst_ptr;
    const int32_t * indices;
    const int32_t * tile_cnt;
    size_t          q_nb1;
    size_t          q_nb2;
    size_t          k_nb1;
    size_t          k_nb2;
    size_t          v_nb1;
    size_t          v_nb2;
    size_t          mask_nb1;
    size_t          dst_nb1;
    size_t          dst_nb2;
    float           scale;
    int32_t         q_off;
    int32_t         n_q_chunk;
    int32_t         n_kv;
    int32_t         n_tiles_chunk;
    int32_t         G;
    ggml_sycl_sparse_fa_pp_grid grid;

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (sparse_fa_esimd_built()) {
            run(it);
        }
    }

    template <bool F16_KV>
    static ESIMD_INLINE sycl::ext::intel::esimd::simd<sycl::half, 32> load_kv_32(
            const char * base, size_t nb1, size_t nb2, int32_t idx, int32_t hkv, int blk) {
        using namespace sycl::ext::intel::esimd;
        const char * row = base + (size_t) idx * nb1 + (size_t) hkv * nb2;
        if constexpr (!F16_KV) {
            const char * bptr = row + (size_t) blk * 34u;
            const uint16_t d_bits = *(const uint16_t *) bptr;
            const float d_f = (float) sycl::bit_cast<sycl::half>(d_bits);
            const simd<int8_t, 32> q8 = block_load<int8_t, 32>((const int8_t *) (bptr + 2), element_aligned_tag{});
            return convert<sycl::half>(convert<float>(q8) * d_f);
        } else {
            const sycl::half * hptr = (const sycl::half *) row + blk * 32;
            simd<uint32_t, 16> raw32 = block_load<uint32_t, 16>((const uint32_t *) hptr, element_aligned_tag{});
            return raw32.template bit_cast_view<sycl::half>();
        }
    }

    static ESIMD_INLINE sycl::ext::intel::esimd::simd<sycl::half, 64> load_kv_64(
            const char * base, size_t nb1, size_t nb2, int32_t idx, int32_t hkv, int blk_pair) {
        using namespace sycl::ext::intel::esimd;
        const char * row = base + (size_t) idx * nb1 + (size_t) hkv * nb2;
        const sycl::half * hptr = (const sycl::half *) row + blk_pair * 64;
        simd<uint32_t, 32> raw32 = block_load<uint32_t, 32>((const uint32_t *) hptr, element_aligned_tag{});
        return raw32.template bit_cast_view<sycl::half>();
    }

    static ESIMD_INLINE void store_k_blk(
            const sycl::ext::intel::esimd::simd<uint32_t, 16> & iota16,
            uint32_t k_slm_0,
            int blk,
            sycl::ext::intel::esimd::simd<sycl::half, 32> kh0,
            sycl::ext::intel::esimd::simd<sycl::half, 32> kh1) {
        using namespace sycl::ext::intel::esimd;
        simd<uint32_t, 16> k_u32_0 = kh0.template bit_cast_view<uint32_t>();
        simd<uint32_t, 16> k_u32_1 = kh1.template bit_cast_view<uint32_t>();
        simd<uint32_t, 32> k_pair;
        k_pair.template select<16, 2>(0) = k_u32_0;
        k_pair.template select<16, 2>(1) = k_u32_1;
        simd<uint64_t, 16> k_u64 = k_pair.template bit_cast_view<uint64_t>();
        slm_scatter<uint64_t, 16>(iota16 + (k_slm_0 + (uint32_t) blk * 1024u), k_u64);
    }

    static ESIMD_INLINE void store_v_blk(
            uint32_t sub_fill,
            uint32_t sp_fill,
            int blk,
            sycl::ext::intel::esimd::simd<sycl::half, 32> vh0,
            sycl::ext::intel::esimd::simd<sycl::half, 32> vh1) {
        using namespace sycl::ext::intel::esimd;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            simd<uint16_t, 32> pair16;
            simd<sycl::half, 16> v0h = vh0.template select<16, 1>(kh * 16);
            simd<sycl::half, 16> v1h = vh1.template select<16, 1>(kh * 16);
            pair16.template select<16, 2>(0) = v0h.template bit_cast_view<uint16_t>();
            pair16.template select<16, 2>(1) = v1h.template bit_cast_view<uint16_t>();
            const uint32_t v_off = SLM_V_OFF +
                ((sub_fill * (uint32_t) KD + (uint32_t) (2 * blk + kh)) * 8u + sp_fill) * 64u;
            simd<uint32_t, 16> v_u32 = pair16.template bit_cast_view<uint32_t>();
            slm_block_store<uint32_t, 16>(v_off, v_u32);
        }
    }

    ESIMD_INLINE void fill_k_slice(
            const sycl::ext::intel::esimd::simd<uint32_t, 16> & iota16,
            uint32_t k_slm_0,
            int32_t hkv,
            int32_t cnt,
            int32_t slot0,
            int32_t slot1,
            int32_t idx0,
            int32_t idx1) const {
        using namespace sycl::ext::intel::esimd;
        if constexpr (!KV_Q8) {
#pragma unroll
            for (int bp = 0; bp < NB / 2; ++bp) {
                simd<sycl::half, 64> kh0_64 = (slot0 < cnt)
                    ? load_kv_64(K_ptr, k_nb1, k_nb2, idx0, hkv, bp)
                    : simd<sycl::half, 64>(sycl::half(0.0f));
                simd<sycl::half, 64> kh1_64 = (slot1 < cnt)
                    ? load_kv_64(K_ptr, k_nb1, k_nb2, idx1, hkv, bp)
                    : simd<sycl::half, 64>(sycl::half(0.0f));
                store_k_blk(iota16, k_slm_0, 2 * bp,
                            kh0_64.template select<32, 1>(0),
                            kh1_64.template select<32, 1>(0));
                store_k_blk(iota16, k_slm_0, 2 * bp + 1,
                            kh0_64.template select<32, 1>(32),
                            kh1_64.template select<32, 1>(32));
            }
        } else {
#pragma unroll
            for (int blk = 0; blk < NB; ++blk) {
                simd<sycl::half, 32> kh0 = (slot0 < cnt)
                    ? load_kv_32<false>(K_ptr, k_nb1, k_nb2, idx0, hkv, blk)
                    : simd<sycl::half, 32>(sycl::half(0.0f));
                simd<sycl::half, 32> kh1 = (slot1 < cnt)
                    ? load_kv_32<false>(K_ptr, k_nb1, k_nb2, idx1, hkv, blk)
                    : simd<sycl::half, 32>(sycl::half(0.0f));
                store_k_blk(iota16, k_slm_0, blk, kh0, kh1);
            }
        }
    }

    ESIMD_INLINE void fill_v_slice(
            uint32_t sub_fill,
            uint32_t sp_fill,
            int32_t hkv,
            int32_t cnt,
            int32_t slot0,
            int32_t slot1,
            int32_t idx0,
            int32_t idx1) const {
        using namespace sycl::ext::intel::esimd;
        if constexpr (!KV_Q8) {
#pragma unroll
            for (int bp = 0; bp < NB / 2; ++bp) {
                simd<sycl::half, 64> vh0_64 = (slot0 < cnt)
                    ? load_kv_64(V_ptr, v_nb1, v_nb2, idx0, hkv, bp)
                    : simd<sycl::half, 64>(sycl::half(0.0f));
                simd<sycl::half, 64> vh1_64 = (slot1 < cnt)
                    ? load_kv_64(V_ptr, v_nb1, v_nb2, idx1, hkv, bp)
                    : simd<sycl::half, 64>(sycl::half(0.0f));
                store_v_blk(sub_fill, sp_fill, 2 * bp,
                            vh0_64.template select<32, 1>(0),
                            vh1_64.template select<32, 1>(0));
                store_v_blk(sub_fill, sp_fill, 2 * bp + 1,
                            vh0_64.template select<32, 1>(32),
                            vh1_64.template select<32, 1>(32));
            }
        } else {
#pragma unroll
            for (int blk = 0; blk < NB; ++blk) {
                simd<sycl::half, 32> vh0 = (slot0 < cnt)
                    ? load_kv_32<false>(V_ptr, v_nb1, v_nb2, idx0, hkv, blk)
                    : simd<sycl::half, 32>(sycl::half(0.0f));
                simd<sycl::half, 32> vh1 = (slot1 < cnt)
                    ? load_kv_32<false>(V_ptr, v_nb1, v_nb2, idx1, hkv, blk)
                    : simd<sycl::half, 32>(sycl::half(0.0f));
                store_v_blk(sub_fill, sp_fill, blk, vh0, vh1);
            }
        }
    }

    ESIMD_INLINE void run(sycl::nd_item<1> it) const {
#ifdef GGML_SYCL_SUPPORT_XMX
        using namespace sycl::ext::intel::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;

        slm_init<SLM_TOTAL>();

        const int32_t tid = (int32_t) it.get_local_id(0);
        const ggml_sycl_sparse_fa_pp_item job =
            ggml_sycl_sparse_fa_pp_map(grid, G, n_tiles_chunk, q_off, n_q_chunk, (int32_t) it.get_group(0), tid);
        const int32_t hkv          = job.hkv;
        const int32_t t            = job.tile;
        const int32_t h            = job.h;
        const int32_t q_base       = job.q_base;
        const int32_t q_tile_end   = job.q_tile_end;
        const int32_t q_wg_start   = job.q_wg_start;
        const int32_t q_wg_rows    = job.q_wg_rows;
        const bool    active       = job.active;
        const bool    use_slm_mask = q_wg_rows <= 32;

        const int32_t cnt = tile_cnt[t];
        if (cnt <= 0) {
            if (active) {
                const simd<float, 16> zf(0.0f);
#pragma unroll
                for (int r = 0; r < RQ; ++r) {
                    if (q_base + r < q_tile_end) {
                        float * out_r = (float *) ((char *) dst_ptr + (size_t) (q_base + r) * dst_nb2 + (size_t) h * dst_nb1);
#pragma unroll
                        for (int kd = 0; kd < KD; ++kd) {
                            block_store<float, 16>(out_r + kd * 16, zf, element_aligned_tag{});
                        }
                    }
                }
            }
            return;
        }

        simd<sycl::half, RQ * 16> q_blk[KD];
        simd<float, RQ * 16>      o_blk[KD];
#pragma unroll
        for (int kd = 0; kd < KD; ++kd) {
            q_blk[kd] = sycl::half(0.0f);
            o_blk[kd] = 0.0f;
        }
        if (active) {
#pragma unroll
            for (int r = 0; r < RQ; ++r) {
                if (q_base + r < q_tile_end) {
                    const float * q_row = (const float *) (Q_ptr + (size_t) (q_base + r) * q_nb1 + (size_t) h * q_nb2);
#pragma unroll
                    for (int kd = 0; kd < KD; ++kd) {
                        const simd<float, 16> qf = block_load<float, 16>(q_row + kd * 16, element_aligned_tag{});
                        q_blk[kd].template select<16, 1>(r * 16) = convert<sycl::half>(qf);
                    }
                }
            }
        }

        simd<float, RQ> m_vec(-1e30f);
        simd<float, RQ> l_vec(0.0f);

        const int32_t * t_idx   = indices + (size_t) t * (size_t) n_kv;
        const int32_t   safe_i0 = t_idx[0];
        const simd<uint32_t, 16> iota16(0u, 64u);

        const int32_t  ktid     = (WG == 32) ? (tid & 15) : tid;
        const uint32_t sub_fill = (uint32_t) (ktid >> 3);
        const uint32_t sp_fill  = (uint32_t) (ktid & 7);
        const uint32_t ln0      = 2u * sp_fill;
        const uint32_t k_slm_0  = SLM_K_OFF + sub_fill * (uint32_t) (KD * 512) + ln0 * 4u;

        constexpr float LOG2E = 1.44269504088896341f;

        for (int32_t k0 = 0; k0 < cnt; k0 += BKV) {
            if (use_slm_mask) {
                simd<int32_t, 16> iv0(safe_i0);
                simd<int32_t, 16> iv1(safe_i0);
                if (k0 + BKV <= cnt) {
                    iv0 = block_load<int32_t, 16>(t_idx + k0, element_aligned_tag{});
                    iv1 = block_load<int32_t, 16>(t_idx + k0 + 16, element_aligned_tag{});
                } else {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (k0 + j < cnt) {
                            iv0[j] = t_idx[k0 + j];
                        }
                        if (k0 + 16 + j < cnt) {
                            iv1[j] = t_idx[k0 + 16 + j];
                        }
                    }
                }
                const simd<uint32_t, 16> mo0 = iv0.template bit_cast_view<uint32_t>() * 2u;
                const simd<uint32_t, 16> mo1 = iv1.template bit_cast_view<uint32_t>() * 2u;
                for (int32_t mr = tid; mr < q_wg_rows; mr += WG) {
                    const int32_t q_row_idx = q_wg_start + mr;
                    if (q_row_idx < q_tile_end) {
                        const uint16_t * m_row =
                            (const uint16_t *) (mask_ptr + (size_t) q_row_idx * mask_nb1);
                        simd<uint16_t, 16> m0 = gather<uint16_t, 16>(m_row, mo0);
                        simd<uint16_t, 16> m1 = gather<uint16_t, 16>(m_row, mo1);
                        slm_block_store<uint16_t, 16>(SLM_MASK_OFF + (uint32_t) mr * 64u, m0);
                        slm_block_store<uint16_t, 16>(SLM_MASK_OFF + (uint32_t) mr * 64u + 32u, m1);
                    }
                }
            } else {
                if (tid < 2) {
                    const int32_t base_s = k0 + tid * 16;
                    simd<int32_t, 16> iv(safe_i0);
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (base_s + j < cnt) {
                            iv[j] = t_idx[base_s + j];
                        }
                    }
                    slm_block_store<int32_t, 16>(SLM_IDX_OFF + (uint32_t) tid * 64u, iv);
                }
            }

            const int32_t slot0 = k0 + 2 * ktid;
            const int32_t slot1 = slot0 + 1;
            const int32_t idx0  = (slot0 < cnt) ? t_idx[slot0] : safe_i0;
            const int32_t idx1  = (slot1 < cnt) ? t_idx[slot1] : safe_i0;

            if constexpr (WG == 32) {
                if (tid < 16) {
                    fill_k_slice(iota16, k_slm_0, hkv, cnt, slot0, slot1, idx0, idx1);
                } else {
                    fill_v_slice(sub_fill, sp_fill, hkv, cnt, slot0, slot1, idx0, idx1);
                }
            } else {
                fill_k_slice(iota16, k_slm_0, hkv, cnt, slot0, slot1, idx0, idx1);
                fill_v_slice(sub_fill, sp_fill, hkv, cnt, slot0, slot1, idx0, idx1);
            }

            barrier();

            if (active) {
                for (int sub = 0; sub < 2; ++sub) {
                    const int32_t s_base = k0 + sub * 16;
                    if (s_base >= cnt) {
                        break;
                    }
                    const int32_t n_valid = ((cnt - s_base) < 16) ? (cnt - s_base) : 16;

                    simd<float, RQ * 16> S(0.0f);
                    const uint32_t k_base_off = SLM_K_OFF + (uint32_t) (sub * KD) * 512u;
#pragma unroll
                    for (int kd = 0; kd < KD; ++kd) {
                        simd<uint32_t, 8 * 16> k_vnni =
                            slm_block_load<uint32_t, 8 * 16>(k_base_off + (uint32_t) kd * 512u);
                        const simd<sycl::half, 16 * 16> k_h = k_vnni.template bit_cast_view<sycl::half>();
                        S = xmx::dpas<8, RQ, float, float>(S, k_h, q_blk[kd]);
                    }

                    simd<uint32_t, 16> m_offs(0u);
                    if (!use_slm_mask) {
                        simd<int32_t, 16> idx16 =
                            slm_block_load<int32_t, 16>(SLM_IDX_OFF + (uint32_t) sub * 64u);
                        m_offs = idx16.template bit_cast_view<uint32_t>() * 2u;
                    }
                    const simd_mask<16> slot_ok = (simd<int32_t, 16>(0, 1) < n_valid);
                    const simd<uint16_t, 16> exp_mask(0x7C00u);

                    simd<sycl::half, RQ * 16> P_half(sycl::half(0.0f));
#pragma unroll
                    for (int r = 0; r < RQ; ++r) {
                        if (q_base + r < q_tile_end) {
                            simd<uint16_t, 16> m_u16;
                            if (use_slm_mask) {
                                const uint32_t mr_off =
                                    (uint32_t) (q_base + r - q_wg_start) * 64u + (uint32_t) sub * 32u;
                                m_u16 = slm_block_load<uint16_t, 16>(SLM_MASK_OFF + mr_off);
                            } else {
                                const uint16_t * m_row =
                                    (const uint16_t *) (mask_ptr + (size_t) (q_base + r) * mask_nb1);
                                m_u16 = gather<uint16_t, 16>(m_row, m_offs);
                            }
                            const simd_mask<16> valid =
                                ((m_u16 & exp_mask) != exp_mask) & slot_ok;
                            if (valid.any()) {
                                const simd<sycl::half, 16> m_h = m_u16.template bit_cast_view<sycl::half>();
                                const simd<float, 16> m_f = convert<float>(m_h);
                                simd<float, 16> scores = S.template select<16, 1>(r * 16) * scale + m_f;
                                scores.merge(-1e30f, !valid);

                                const float row_max = hmax<float>(scores);
                                const float m_old   = m_vec[r];
                                float       m_new   = m_old;
                                if (row_max > m_old) {
                                    m_new    = row_max;
                                    m_vec[r] = m_new;
                                    if (m_old > -1e29f) {
                                        const simd<float, 1> av = exp2(simd<float, 1>((m_old - m_new) * LOG2E));
                                        const float alpha = av[0];
                                        l_vec[r] *= alpha;
#pragma unroll
                                        for (int kd = 0; kd < KD; ++kd) {
                                            o_blk[kd].template select<16, 1>(r * 16) *= alpha;
                                        }
                                    }
                                }

                                simd<float, 16> p_f = exp2((scores - m_new) * LOG2E);
                                p_f.merge(0.0f, !valid);

                                const float p_sum = reduce<float>(p_f, std::plus<>{});
                                l_vec[r] += p_sum;
                                P_half.template select<16, 1>(r * 16) = convert<sycl::half>(p_f);
                            }
                        }
                    }

                    const uint32_t v_base_off = SLM_V_OFF + (uint32_t) (sub * KD) * 512u;
#pragma unroll
                    for (int kd = 0; kd < KD; ++kd) {
                        simd<uint32_t, 8 * 16> v_vnni =
                            slm_block_load<uint32_t, 8 * 16>(v_base_off + (uint32_t) kd * 512u);
                        const simd<sycl::half, 16 * 16> v_h = v_vnni.template bit_cast_view<sycl::half>();
                        o_blk[kd] = xmx::dpas<8, RQ, float, float>(o_blk[kd], v_h, P_half);
                    }
                }
            }

            barrier();
        }

        if (active) {
#pragma unroll
            for (int r = 0; r < RQ; ++r) {
                if (q_base + r < q_tile_end) {
                    const float lv = l_vec[r];
                    const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                    float * out_r = (float *) ((char *) dst_ptr + (size_t) (q_base + r) * dst_nb2 + (size_t) h * dst_nb1);
#pragma unroll
                    for (int kd = 0; kd < KD; ++kd) {
                        block_store<float, 16>(
                            out_r + kd * 16,
                            o_blk[kd].template select<16, 1>(r * 16) * inv_l,
                            element_aligned_tag{});
                    }
                }
            }
        }
#else
        (void) it;
#endif
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> };
    }
};

bool ggml_sycl_flash_attn_ext_sparse_esimd_supported(dpct::queue_ptr stream, const ggml_tensor * dst) {
    if (!g_ggml_sycl_enable_esimd || !sparse_fa_esimd_built() || !stream || !dst) {
        return false;
    }
    if (stream->ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording) {
        return false;
    }

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    if (!Q || !K || !V || !mask || sinks ||
        ggml_flash_attn_ext_has_bias(dst) || ggml_flash_attn_ext_bias_is_indexed(dst) || dst->src[5] ||
        ggml_flash_attn_ext_get_return_lse(dst)) {
        return false;
    }

    float max_bias = 0.0f, logit_softcap = 0.0f;
    std::memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    std::memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    if (Q->type != GGML_TYPE_F32 || mask->type != GGML_TYPE_F16 ||
        (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) || V->type != K->type) {
        return false;
    }

    const int64_t d = Q->ne[0];
    if ((d != 256 && d != 128) || K->ne[0] != d || V->ne[0] != d) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    if (K->ne[2] <= 0 || V->ne[2] != K->ne[2] || Q->ne[2] <= 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    if (mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1]) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || mask->nb[0] != sizeof(sycl::half) ||
        K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }

    if (((uintptr_t) Q->data % 4) != 0 || (Q->nb[1] % 4) != 0 || (Q->nb[2] % 4) != 0) {
        return false;
    }
    if (K->type == GGML_TYPE_F16) {
        if (((uintptr_t) K->data % 4) != 0 || (K->nb[1] % 4) != 0 || (K->nb[2] % 4) != 0 ||
            ((uintptr_t) V->data % 4) != 0 || (V->nb[1] % 4) != 0 || (V->nb[2] % 4) != 0) {
            return false;
        }
    } else {
        if (((uintptr_t) K->data % 2) != 0 || (K->nb[1] % 2) != 0 || (K->nb[2] % 2) != 0 ||
            ((uintptr_t) V->data % 2) != 0 || (V->nb[1] % 2) != 0 || (V->nb[2] % 2) != 0) {
            return false;
        }
    }
    if (((uintptr_t) mask->data % 2) != 0 || (mask->nb[1] % 2) != 0) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || ((uintptr_t) dst->data % 4) != 0 ||
        dst->nb[0] != sizeof(float) ||
        dst->nb[1] != (size_t) d * sizeof(float) ||
        dst->nb[2] != (size_t) Q->ne[2] * (size_t) d * sizeof(float)) {
        return false;
    }

    const auto dev = stream->get_device();
    const auto sgs = dev.get_info<sycl::info::device::sub_group_sizes>();
    if (std::find(sgs.begin(), sgs.end(), (size_t) 16) == sgs.end()) {
        return false;
    }
    if (dev.get_info<sycl::info::device::max_work_group_size>() < 16) {
        return false;
    }
    const size_t need_slm = (d == 256)
        ? sparse_fa_esimd_kernel<256, false, 32>::SLM_TOTAL
        : sparse_fa_esimd_kernel<128, false, 32>::SLM_TOTAL;
    if (dev.get_info<sycl::info::device::local_mem_size>() < need_slm) {
        return false;
    }
    return true;
}

template <int D, bool KV_Q8, int WG>
static void sparse_fa_esimd_submit(dpct::queue_ptr stream, const ggml_tensor * dst, const int32_t * indices,
                                   const int32_t * tile_cnt, int64_t q_off, int64_t n_q_chunk, int64_t n_tiles) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float scale = 0.0f;
    std::memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));

    const int32_t G = (int32_t) (Q->ne[2] / K->ne[2]);
    const ggml_sycl_sparse_fa_pp_grid grid = ggml_sycl_sparse_fa_pp_make_grid(WG, G);
    const size_t n_wgs = (size_t) K->ne[2] * (size_t) n_tiles * (size_t) grid.n_wg_per_kv;

    stream->parallel_for(sycl::nd_range<1>(n_wgs * (size_t) WG, (size_t) WG), sparse_fa_esimd_kernel<D, KV_Q8, WG>{
        (const char *) Q->data, (const char *) K->data, (const char *) V->data, (const char *) mask->data,
        (float *) dst->data, indices, tile_cnt,
        Q->nb[1], Q->nb[2], K->nb[1], K->nb[2], V->nb[1], V->nb[2], mask->nb[1], dst->nb[1], dst->nb[2],
        scale, (int32_t) q_off, (int32_t) n_q_chunk, (int32_t) K->ne[1], (int32_t) n_tiles, G, grid });
}

template <int D, bool KV_Q8>
static void sparse_fa_esimd_submit_wg(int wg, dpct::queue_ptr stream, const ggml_tensor * dst, const int32_t * indices,
                                      const int32_t * tile_cnt, int64_t q_off, int64_t n_q_chunk, int64_t n_tiles) {
    if (wg == 32) {
        sparse_fa_esimd_submit<D, KV_Q8, 32>(stream, dst, indices, tile_cnt, q_off, n_q_chunk, n_tiles);
    } else {
        sparse_fa_esimd_submit<D, KV_Q8, 16>(stream, dst, indices, tile_cnt, q_off, n_q_chunk, n_tiles);
    }
}

void ggml_sycl_flash_attn_ext_sparse_esimd_launch(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                                  const int32_t * indices, const int32_t * tile_cnt,
                                                  int64_t q_off, int64_t n_q_chunk, int64_t n_tiles) {
    dpct::queue_ptr stream = ctx.stream();
    const int64_t d     = dst->src[0]->ne[0];
    const bool    kv_q8 = dst->src[1]->type == GGML_TYPE_Q8_0;
    const int     wg    = stream->get_device().get_info<sycl::info::device::max_work_group_size>() >= 32 ? 32 : 16;

    static std::atomic<bool> logged{ false };
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[sparse-fa-prefill] active (D=%lld, kv=%s, n_q=%lld, n_kv=%lld, H=%lld, Hkv=%lld, WG=%d)\n",
                      (long long) d, kv_q8 ? "q8_0" : "f16", (long long) dst->src[0]->ne[1],
                      (long long) dst->src[1]->ne[1], (long long) dst->src[0]->ne[2], (long long) dst->src[1]->ne[2], wg);
    }

    GGML_ASSERT(d == 256 || d == 128);
    if (d == 256) {
        kv_q8 ? sparse_fa_esimd_submit_wg<256, true >(wg, stream, dst, indices, tile_cnt, q_off, n_q_chunk, n_tiles)
              : sparse_fa_esimd_submit_wg<256, false>(wg, stream, dst, indices, tile_cnt, q_off, n_q_chunk, n_tiles);
    } else {
        kv_q8 ? sparse_fa_esimd_submit_wg<128, true >(wg, stream, dst, indices, tile_cnt, q_off, n_q_chunk, n_tiles)
              : sparse_fa_esimd_submit_wg<128, false>(wg, stream, dst, indices, tile_cnt, q_off, n_q_chunk, n_tiles);
    }
}
