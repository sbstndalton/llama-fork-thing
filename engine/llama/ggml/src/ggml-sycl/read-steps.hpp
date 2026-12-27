#ifndef GGML_SYCL_READ_STEPS_HPP
#define GGML_SYCL_READ_STEPS_HPP

// Three steps of a prompt ubatch that can be done faster with the same result, bit for bit. No SYCL in here: the
// kernels and the CPU test (tests/test-read-steps.cpp) share it. Each has its own switch, all are off by default:
//   GGML_SYCL_READ_MMID=1     one routing table for the MUL_MAT_IDs of a layer (same ids), packing in blocks
//   GGML_SYCL_READ_HC_POST=1  hc_post computes 4 values per work-item
//   GGML_SYCL_READ_MOE_SUM=1  MUL + ADD chain over the experts in one launch, every product and sum still rounded
// They count TOKENS of the ubatch, not rows of a tensor: a 26 token prompt has 104 rows in a 4-stream tensor.

#include "ggml.h"
#include "ggml-impl.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

enum ggml_sycl_read_step : uint32_t {
    GGML_SYCL_READ_MMID    = 1u << 0,
    GGML_SYCL_READ_HC_POST = 1u << 1,
    GGML_SYCL_READ_MOE_SUM = 1u << 2,
};

static constexpr int64_t GGML_SYCL_READ_MIN_TOKENS = 64;

inline uint32_t ggml_sycl_read_steps_parse(const char * mmid, const char * hc_post, const char * moe_sum) {
    const auto on = [](const char * e) { return e != nullptr && std::atoi(e) > 0; };
    return (on(mmid) ? GGML_SYCL_READ_MMID : 0u) | (on(hc_post) ? GGML_SYCL_READ_HC_POST : 0u) |
           (on(moe_sum) ? GGML_SYCL_READ_MOE_SUM : 0u);
}

inline bool ggml_sycl_read_step_wanted(uint32_t mask, ggml_sycl_read_step step, int64_t n_tokens) {
    return (mask & step) != 0 && n_tokens >= GGML_SYCL_READ_MIN_TOKENS;
}

// What a routing table was built from. Valid until something writes into the ids.
struct ggml_sycl_read_schedule_key {
    const void * ids      = nullptr;
    size_t       nb1      = 0;
    int64_t      n_as     = 0;
    int64_t      n_ids    = 0;
    int64_t      n_tokens = 0;
    bool         valid    = false;

    bool matches(const void * ids_, size_t nb1_, int64_t n_as_, int64_t n_ids_, int64_t n_tokens_) const {
        return valid && ids == ids_ && nb1 == nb1_ && n_as == n_as_ && n_ids == n_ids_ && n_tokens == n_tokens_;
    }

    void written(const void * data, size_t size) {
        const uintptr_t w0 = (uintptr_t) data;
        const uintptr_t i0 = (uintptr_t) ids;
        const uintptr_t i1 = i0 + (size_t) (n_tokens - 1) * nb1 + (size_t) n_ids * sizeof(int32_t);
        if (w0 < i1 && i0 < w0 + size) {
            valid = false;
        }
    }
};

// Packing for tiles of 32 columns and pairs of K (VNNI 2): one group of 256 work-items does 32 columns x 32 K.
// Item lid reads 4 values of one column, then writes two pairs. out index = kq * Npad + column, in pairs.
static constexpr int GGML_SYCL_READ_PACK_BN = 32;
static constexpr int GGML_SYCL_READ_PACK_K  = 32;
static constexpr int GGML_SYCL_READ_PACK_WG = 256;

inline bool ggml_sycl_read_pack_ok(int bn, int vnni, int64_t K, const void * base, size_t nb1, size_t nb2, const void * out) {
    return bn == GGML_SYCL_READ_PACK_BN && vnni == 2 && K > 0 && K % GGML_SYCL_READ_PACK_K == 0 &&
           (uintptr_t) base % 16 == 0 && nb1 % 16 == 0 && nb2 % 16 == 0 && (uintptr_t) out % 4 == 0;
}

struct ggml_sycl_read_pack_in  { int col; int k; int slot0; int slot1; };  // slots of the pairs (k, k+1), (k+2, k+3)
struct ggml_sycl_read_pack_out { int col; int kq; int slot; };

static constexpr int GGML_SYCL_READ_PACK_SLOTS = 16 * 33;  // 33: neighbouring rows of the table fall into different banks

inline ggml_sycl_read_pack_in ggml_sycl_read_pack_read(int k_block, int lid) {
    const int col = lid >> 3;
    const int c4  = lid & 7;
    return { col, k_block * GGML_SYCL_READ_PACK_K + c4 * 4, (c4 * 2) * 33 + col, (c4 * 2 + 1) * 33 + col };
}

// n = 0, 1: the two pairs this item writes
inline ggml_sycl_read_pack_out ggml_sycl_read_pack_write(int k_block, int lid, int n) {
    const int idx = lid + n * GGML_SYCL_READ_PACK_WG;
    const int kp  = idx >> 5;
    const int col = idx & 31;
    return { col, k_block * (GGML_SYCL_READ_PACK_K / 2) + kp, kp * 33 + col };
}

// MUL(experts [D, K, T], weights [1, K, T]), K views of the products, K - 1 ADDs from the first expert to the last
struct ggml_sycl_read_moe_sum {
    const ggml_tensor * experts = nullptr;
    const ggml_tensor * weights = nullptr;
    ggml_tensor *       dst     = nullptr;
    int                 skip    = 0;
};

inline bool ggml_sycl_read_match_moe_sum(const ggml_cgraph * cgraph, int i0, ggml_sycl_read_moe_sum & m) {
    const ggml_tensor * mul = cgraph->nodes[i0];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || (mul->flags & GGML_TENSOR_FLAG_OUTPUT) || mul->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * e = mul->src[0];
    const ggml_tensor * w = mul->src[1];
    const int64_t D = e->ne[0], K = e->ne[1], T = e->ne[2];
    if (e->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || K < 2 || K > 32 || D % 4 != 0 || e->ne[3] != 1 ||
        w->ne[0] != 1 || w->ne[1] != K || w->ne[2] != T || w->ne[3] != 1 ||
        e->nb[0] != sizeof(float) || e->nb[1] % 16 != 0 || e->nb[2] % 16 != 0 ||
        w->nb[1] % sizeof(float) != 0 || w->nb[2] % sizeof(float) != 0) {
        return false;
    }
    const int skip = (int) (2 * K - 1);
    if (i0 + skip >= cgraph->n_nodes || ggml_node_get_use_count(cgraph, i0) != K) {
        return false;
    }
    for (int k = 0; k < (int) K; ++k) {
        const ggml_tensor * v = cgraph->nodes[i0 + 1 + k];
        if (v->op != GGML_OP_VIEW || v->view_src != mul || v->view_offs != (size_t) k * mul->nb[1] ||
            v->ne[0] != D || v->ne[1] != T || v->ne[2] != 1 || v->ne[3] != 1 || v->nb[0] != sizeof(float) ||
            v->nb[1] != mul->nb[2] || (v->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(cgraph, i0 + 1 + k) != 1) {
            return false;
        }
    }
    const ggml_tensor * sum = cgraph->nodes[i0 + 1];
    for (int k = 1; k < (int) K; ++k) {
        const int j = i0 + (int) K + k;
        const ggml_tensor * a = cgraph->nodes[j];
        if (a->op != GGML_OP_ADD || a->type != GGML_TYPE_F32 || a->src[0] != sum || a->src[1] != cgraph->nodes[i0 + 1 + k] ||
            a->ne[0] != D || a->ne[1] != T || a->ne[2] != 1 || a->ne[3] != 1 || a->nb[0] != sizeof(float) || a->nb[1] % 16 != 0) {
            return false;
        }
        if (k + 1 < (int) K && ((a->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, j) != 1)) {
            return false;
        }
        sum = a;
    }
    m = { e, w, cgraph->nodes[i0 + skip], skip };
    return true;
}

#endif // GGML_SYCL_READ_STEPS_HPP
