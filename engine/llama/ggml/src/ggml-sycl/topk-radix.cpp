#include "topk-radix.hpp"
#include "topk-gvr.hpp"

#include "common.hpp"

#include <algorithm>
#include <cstdlib>

// Large-k top-k by radix select on an order-preserving unsigned key.
//
// The k-th largest key of a row is found by four most-significant-first passes over its
// 8-bit digits: histogram the digit over the candidate set, walk the buckets from the
// top, and recurse into the bucket where the running count reaches what is still
// needed. Everything strictly above that bucket is in the top-k. A final pass emits
// every column whose key beats the pivot, then exactly as many pivot-equal columns as
// are still missing, so duplicate keys yield exactly k distinct indices.
//
// SLM holds only the histogram, so unlike the scan-merge kernels the cost does not grow
// with k. One work-group owns a row and runs every pass, so a top-k is one launch and
// needs no pool scratch. The row is re-read once per pass rather than compacted, which
// keeps the candidate set implicit: (key & mask) == prefix.
//
// The output is the set of winning indices in no particular order, which is what the
// reference op provides (it swaps its first two outputs to say so) and what
// test-backend-ops compares.

static constexpr int SYCL_TOP_K_RADIX_BITS       = 8;
static constexpr int SYCL_TOP_K_RADIX_BUCKETS    = 1 << SYCL_TOP_K_RADIX_BITS;
// Private histogram copies, interleaved per bucket so neighbouring lanes hit
// neighbouring banks. Lanes of one instruction spread over the copies, which is what
// bounds the atomic serialisation on tie-heavy rows.
static constexpr int SYCL_TOP_K_RADIX_HIST_COPIES = 8;
static constexpr int SYCL_TOP_K_RADIX_HIST_SIZE   = SYCL_TOP_K_RADIX_BUCKETS * SYCL_TOP_K_RADIX_HIST_COPIES;
// Past the histogram: pivot digit, pivot bucket count, remaining need, then the two
// emit counters.
static constexpr int SYCL_TOP_K_RADIX_SLM_WORDS   = SYCL_TOP_K_RADIX_HIST_SIZE + 5;

// Larger float <=> larger key. Delegates to the shared portable bit-cast helper in topk-gvr.hpp
// so CPU parity tests and SYCL radix/GVR kernels agree bit-for-bit.
static inline uint32_t top_k_radix_key(float f) {
    return topk_gvr_key(f);
}

static void top_k_radix_select_f32(
    const float *   src,
    int32_t *       dst_idx,
    const int       ncols,
    const int       k,
    uint32_t *      slm,
    const sycl::nd_item<1> & item_ct1
) {
    using local_atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                          sycl::memory_scope::work_group,
                                          sycl::access::address_space::local_space>;

    const int tid        = item_ct1.get_local_id(0);
    const int block_size = item_ct1.get_local_range(0);

    uint32_t * hist     = slm;
    uint32_t * s_digit  = slm + SYCL_TOP_K_RADIX_HIST_SIZE;
    uint32_t * s_bucket = slm + SYCL_TOP_K_RADIX_HIST_SIZE + 1;
    uint32_t * s_need   = slm + SYCL_TOP_K_RADIX_HIST_SIZE + 2;
    uint32_t * s_cnt_gt = slm + SYCL_TOP_K_RADIX_HIST_SIZE + 3;
    uint32_t * s_cnt_eq = slm + SYCL_TOP_K_RADIX_HIST_SIZE + 4;

    if (tid == 0) {
        *s_cnt_gt = 0;
        *s_cnt_eq = 0;
    }

    const int copy = tid & (SYCL_TOP_K_RADIX_HIST_COPIES - 1);

    uint32_t prefix = 0;   // digits fixed so far, in place
    uint32_t mask   = 0;   // which bits of prefix are fixed
    uint32_t need   = (uint32_t) k;

    for (int shift = 32 - SYCL_TOP_K_RADIX_BITS; shift >= 0; shift -= SYCL_TOP_K_RADIX_BITS) {
        for (int i = tid; i < SYCL_TOP_K_RADIX_HIST_SIZE; i += block_size) {
            hist[i] = 0;
        }
        sycl::group_barrier(item_ct1.get_group());

        for (int col = tid; col < ncols; col += block_size) {
            const uint32_t key = top_k_radix_key(src[col]);
            if ((key & mask) == prefix) {
                const uint32_t bucket = (key >> shift) & (SYCL_TOP_K_RADIX_BUCKETS - 1);
                local_atomic(hist[bucket * SYCL_TOP_K_RADIX_HIST_COPIES + copy]).fetch_add(1u);
            }
        }
        sycl::group_barrier(item_ct1.get_group());

        // Lane t takes bucket 255 - t, so an inclusive scan over lanes counts from the top
        // bucket downward. The pivot is the unique bucket whose cumulative count first
        // reaches need; the previous cumulative count is what the higher buckets contribute.
        uint32_t cnt = 0;
        if (tid < SYCL_TOP_K_RADIX_BUCKETS) {
            const uint32_t * h = hist + (SYCL_TOP_K_RADIX_BUCKETS - 1 - tid) * SYCL_TOP_K_RADIX_HIST_COPIES;
            for (int c = 0; c < SYCL_TOP_K_RADIX_HIST_COPIES; c++) {
                cnt += h[c];
            }
        }
        const uint32_t incl = sycl::inclusive_scan_over_group(item_ct1.get_group(), cnt, sycl::plus<uint32_t>());

        if (tid < SYCL_TOP_K_RADIX_BUCKETS && incl >= need && incl - cnt < need) {
            *s_digit = (uint32_t) (SYCL_TOP_K_RADIX_BUCKETS - 1 - tid);
            *s_bucket = cnt;
            *s_need   = need - (incl - cnt);
        }
        sycl::group_barrier(item_ct1.get_group());

        const uint32_t digit      = *s_digit;
        const uint32_t bucket_cnt = *s_bucket;
        need   = *s_need;
        prefix |= digit << shift;
        mask   |= (uint32_t) (SYCL_TOP_K_RADIX_BUCKETS - 1) << shift;

        // Every candidate in the pivot bucket is wanted: the remaining digits cannot
        // change the answer, and the masked emit below is exact as it stands.
        if (bucket_cnt == need) {
            break;
        }
        // The next pass rewrites hist and s_*; the reads above must land first.
        sycl::group_barrier(item_ct1.get_group());
    }

    sycl::group_barrier(item_ct1.get_group());

    // Exactly k - need columns have (key & mask) > prefix; the first need of the pivot-equal
    // columns fill the tail. Both counters live in SLM since the whole row is this group.
    const uint32_t base_eq = (uint32_t) k - need;

    for (int col = tid; col < ncols; col += block_size) {
        const uint32_t kp = top_k_radix_key(src[col]) & mask;
        if (kp > prefix) {
            const uint32_t pos = local_atomic(*s_cnt_gt).fetch_add(1u);
            dst_idx[pos] = col;
        } else if (kp == prefix) {
            const uint32_t pos = local_atomic(*s_cnt_eq).fetch_add(1u);
            if (pos < need) {
                dst_idx[base_eq + pos] = col;
            }
        }
    }
}

static void top_k_radix_f32_sycl(
    ggml_backend_sycl_context & ctx,
    const float * src,
    int32_t * dst_indices,
    const int64_t ncols,
    const int64_t nrows,
    const int k,
    dpct::queue_ptr main_stream
) {
    GGML_ASSERT(ncols <= INT32_MAX);

    // One group per row; every pass is a strided sweep of the row, so lanes in flight is the
    // only lever, and the device's own limit is the answer -- there is nothing here that
    // wants a smaller group. Must still cover the 256 buckets for the scan step.
    const int block_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
    GGML_ASSERT(block_size >= SYCL_TOP_K_RADIX_BUCKETS);

    const sycl::range<1> block_dims(block_size);
    const sycl::range<1> grid_dims(nrows);

    main_stream->submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(SYCL_TOP_K_RADIX_SLM_WORDS), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(grid_dims * block_dims, block_dims),
            [=](sycl::nd_item<1> item_ct1) {
                const int row = item_ct1.get_group(0);

                top_k_radix_select_f32(
                    src + (int64_t) row * ncols, dst_indices + (int64_t) row * k,
                    (int) ncols, k,
                    slm.get_multi_ptr<sycl::access::decorated::no>().get(),
                    item_ct1);
            });
    });
}

// One work-group owns a whole row above, which leaves the device idle whenever a graph
// has fewer rows than it has cores -- the common case at batch size 1, where the
// sparse-attention indexer and the backend sampler both top-k a single row. The kernels
// below spread one row over several groups instead.
//
// A digit pass now needs the whole row's histogram before any group can pick the pivot,
// so the per-pass state moves to global memory and the passes become separate launches:
// a work-group barrier no longer spans the row. Each group still accumulates into SLM
// and contributes 256 global atomics at the end, so global traffic is per-group, not
// per-element. The last group to finish a pass (the one whose fetch_add returns G - 1)
// does the scan for the row and clears the histogram for the next pass, which keeps the
// launch count at one per digit rather than two.
//
// Running all four digits unconditionally costs nothing in correctness: once a bucket
// holds exactly the elements still needed, later digits only extend the prefix, and the
// count of columns above that longer prefix grows by exactly as much as `need` shrinks.
// The emit below therefore stays exact whatever pass the answer settled on.

static constexpr int SYCL_TOP_K_RADIX_ROW_DONE   = SYCL_TOP_K_RADIX_BUCKETS + 0;
static constexpr int SYCL_TOP_K_RADIX_ROW_PREFIX = SYCL_TOP_K_RADIX_BUCKETS + 1;
static constexpr int SYCL_TOP_K_RADIX_ROW_MASK   = SYCL_TOP_K_RADIX_BUCKETS + 2;
static constexpr int SYCL_TOP_K_RADIX_ROW_NEED   = SYCL_TOP_K_RADIX_BUCKETS + 3;
static constexpr int SYCL_TOP_K_RADIX_ROW_CNT_GT = SYCL_TOP_K_RADIX_BUCKETS + 4;
static constexpr int SYCL_TOP_K_RADIX_ROW_CNT_EQ = SYCL_TOP_K_RADIX_BUCKETS + 5;
static constexpr int SYCL_TOP_K_RADIX_ROW_WORDS  = SYCL_TOP_K_RADIX_BUCKETS + 6;

// How wide the split goes is a property of the device, not of the model: enough groups to
// cover the cores, and no more. Past that the extra groups add histogram traffic without
// adding bandwidth (measured on this device: 20 and 40 groups tie, 60 and 160 lose).
//
// nsm is max_compute_units / 16, i.e. it counts an Xe core as 16 EUs. That is a core's
// width on Xe-HPG, but an Xe2 core is 8 XVEs wide, so on Battlemage the field reads half
// the cores actually present (10 for a 20-core B60). The measured curve is flat from one
// group per core to two and only falls off at three, so a factor of two covers the device
// on Xe2 and lands in the flat region on Xe-HPG. It is the one number here that a correct
// core count would remove; it was tuned on Xe2 and has not been measured on Xe-HPG.
static constexpr int SYCL_TOP_K_RADIX_GROUPS_PER_NSM = 2;
// Splitting trades one kernel for five. Below the width at which the single-group kernel
// runs longer than those four extra launches, it wins on its own; measured break-even on
// this device sits just under 64K columns.
static constexpr int SYCL_TOP_K_RADIX_MIN_SPLIT_COLS = 65536;
// A partition thinner than this cannot keep a group's sweep busy.
static constexpr int SYCL_TOP_K_RADIX_MIN_PART_COLS  = 4096;

static int top_k_radix_split_groups(const int device, const int64_t ncols, const int64_t nrows) {
    const int64_t target = (int64_t) SYCL_TOP_K_RADIX_GROUPS_PER_NSM * ggml_sycl_info().devices[device].nsm;

    // One group per row already, so a graph with rows enough to cover the device gains
    // nothing from splitting and would only pay the extra launches.
    if (ncols < SYCL_TOP_K_RADIX_MIN_SPLIT_COLS || nrows >= target) {
        return 1;
    }

    const int64_t by_rows = target / nrows;   // floor: never overshoot a row that is nearly covered
    const int64_t by_cols = ncols / SYCL_TOP_K_RADIX_MIN_PART_COLS;

    return (int) std::max<int64_t>(1, std::min(by_rows, by_cols));
}

using top_k_radix_gatomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::device,
                                             sycl::access::address_space::global_space>;

static void top_k_radix_split_pass_f32(
    const float *   src,
    uint32_t *      state,
    const int       ncols,
    const int       k,
    const int       shift,
    const bool      first,
    const int       part,
    const int       nparts,
    uint32_t *      slm,
    const sycl::nd_item<1> & item_ct1
) {
    using local_atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                          sycl::memory_scope::work_group,
                                          sycl::access::address_space::local_space>;

    const int tid        = item_ct1.get_local_id(0);
    const int block_size = item_ct1.get_local_range(0);

    uint32_t * hist   = slm;
    uint32_t * s_last = slm + SYCL_TOP_K_RADIX_HIST_SIZE;
    uint32_t * s_row  = slm + SYCL_TOP_K_RADIX_HIST_SIZE + 1;   // prefix, mask, need

    // The previous launch is the barrier that publishes these, so a plain load is enough.
    // One lane reads them and the group takes them from SLM: a device-scope atomic load
    // is uncached here, and having every work-item issue three of them off the same
    // address costs more than the whole sweep below.
    if (tid == 0) {
        s_row[0] = first ? 0u : state[SYCL_TOP_K_RADIX_ROW_PREFIX];
        s_row[1] = first ? 0u : state[SYCL_TOP_K_RADIX_ROW_MASK];
        s_row[2] = first ? (uint32_t) k : state[SYCL_TOP_K_RADIX_ROW_NEED];
    }

    for (int i = tid; i < SYCL_TOP_K_RADIX_HIST_SIZE; i += block_size) {
        hist[i] = 0;
    }
    sycl::group_barrier(item_ct1.get_group());

    const uint32_t prefix = s_row[0];
    const uint32_t mask   = s_row[1];
    const uint32_t need   = s_row[2];

    const int copy  = tid & (SYCL_TOP_K_RADIX_HIST_COPIES - 1);
    const int chunk = (ncols + nparts - 1) / nparts;
    const int col0  = part * chunk;
    const int col1  = std::min(ncols, col0 + chunk);

    for (int col = col0 + tid; col < col1; col += block_size) {
        const uint32_t key = top_k_radix_key(src[col]);
        if ((key & mask) == prefix) {
            const uint32_t bucket = (key >> shift) & (SYCL_TOP_K_RADIX_BUCKETS - 1);
            local_atomic(hist[bucket * SYCL_TOP_K_RADIX_HIST_COPIES + copy]).fetch_add(1u);
        }
    }
    sycl::group_barrier(item_ct1.get_group());

    // One global atomic per bucket per group, not per element.
    for (int b = tid; b < SYCL_TOP_K_RADIX_BUCKETS; b += block_size) {
        uint32_t sum = 0;
        for (int c = 0; c < SYCL_TOP_K_RADIX_HIST_COPIES; c++) {
            sum += hist[b * SYCL_TOP_K_RADIX_HIST_COPIES + c];
        }
        if (sum) {
            top_k_radix_gatomic(state[b]).fetch_add(sum);
        }
    }

    // Publish this group's bins, then claim the scan if this group is the row's last.
    // The group-wide barrier flushes the atomics above; only the claiming lane needs the
    // release, so the device-scope fence is paid once per group rather than per work-item.
    sycl::group_barrier(item_ct1.get_group());
    if (tid == 0) {
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
        sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> done(state[SYCL_TOP_K_RADIX_ROW_DONE]);
        *s_last = (done.fetch_add(1u) == (uint32_t) (nparts - 1)) ? 1u : 0u;
    }
    sycl::group_barrier(item_ct1.get_group());

    if (*s_last == 0u) {
        return;
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);

    // Lane t takes bucket 255 - t, so an inclusive scan counts down from the top bucket.
    uint32_t cnt = 0;
    if (tid < SYCL_TOP_K_RADIX_BUCKETS) {
        cnt = top_k_radix_gatomic(state[SYCL_TOP_K_RADIX_BUCKETS - 1 - tid]).load();
    }
    const uint32_t incl = sycl::inclusive_scan_over_group(item_ct1.get_group(), cnt, sycl::plus<uint32_t>());

    if (tid < SYCL_TOP_K_RADIX_BUCKETS && incl >= need && incl - cnt < need) {
        const uint32_t digit = (uint32_t) (SYCL_TOP_K_RADIX_BUCKETS - 1 - tid);
        top_k_radix_gatomic(state[SYCL_TOP_K_RADIX_ROW_PREFIX]).store(prefix | (digit << shift));
        top_k_radix_gatomic(state[SYCL_TOP_K_RADIX_ROW_MASK]).store(
            mask | ((uint32_t) (SYCL_TOP_K_RADIX_BUCKETS - 1) << shift));
        top_k_radix_gatomic(state[SYCL_TOP_K_RADIX_ROW_NEED]).store(need - (incl - cnt));
    }
    sycl::group_barrier(item_ct1.get_group());

    // Clear for the next pass; the next launch is the barrier that orders this.
    for (int b = tid; b < SYCL_TOP_K_RADIX_BUCKETS; b += block_size) {
        top_k_radix_gatomic(state[b]).store(0u);
    }
    if (tid == 0) {
        top_k_radix_gatomic(state[SYCL_TOP_K_RADIX_ROW_DONE]).store(0u);
    }
}

static void top_k_radix_split_emit_f32(
    const float *   src,
    int32_t *       dst_idx,
    uint32_t *      state,
    const int       ncols,
    const int       k,
    const int       part,
    const int       nparts,
    uint32_t *      slm,
    const sycl::nd_item<1> & item_ct1
) {
    using local_atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                          sycl::memory_scope::work_group,
                                          sycl::access::address_space::local_space>;

    const int tid        = item_ct1.get_local_id(0);
    const int block_size = item_ct1.get_local_range(0);

    uint32_t * s_gt      = slm;
    uint32_t * s_eq      = slm + 1;
    uint32_t * s_base_gt = slm + 2;
    uint32_t * s_base_eq = slm + 3;

    uint32_t * s_row = slm + 4;   // prefix, mask, need

    if (tid == 0) {
        *s_gt = 0;
        *s_eq = 0;
        s_row[0] = state[SYCL_TOP_K_RADIX_ROW_PREFIX];
        s_row[1] = state[SYCL_TOP_K_RADIX_ROW_MASK];
        s_row[2] = state[SYCL_TOP_K_RADIX_ROW_NEED];
    }
    sycl::group_barrier(item_ct1.get_group());

    const uint32_t prefix = s_row[0];
    const uint32_t mask   = s_row[1];
    const uint32_t need   = s_row[2];

    // Exactly k - need columns beat the pivot; the first need pivot-equal ones fill the tail.
    const uint32_t base_eq = (uint32_t) k - need;

    const int chunk = (ncols + nparts - 1) / nparts;
    const int col0  = part * chunk;
    const int col1  = std::min(ncols, col0 + chunk);

    // Counting first and reserving one range per group keeps the row's two counters out of
    // the inner loop: a per-element global atomic on a single address serialises the whole
    // emit, and at k in the thousands that alone outweighs every read the kernel does.
    for (int col = col0 + tid; col < col1; col += block_size) {
        const uint32_t kp = top_k_radix_key(src[col]) & mask;
        if (kp > prefix) {
            local_atomic(*s_gt).fetch_add(1u);
        } else if (kp == prefix) {
            local_atomic(*s_eq).fetch_add(1u);
        }
    }
    sycl::group_barrier(item_ct1.get_group());

    if (tid == 0) {
        const uint32_t n_gt = *s_gt;
        const uint32_t n_eq = *s_eq;
        *s_base_gt = n_gt ? top_k_radix_gatomic(state[SYCL_TOP_K_RADIX_ROW_CNT_GT]).fetch_add(n_gt) : 0u;
        *s_base_eq = n_eq ? top_k_radix_gatomic(state[SYCL_TOP_K_RADIX_ROW_CNT_EQ]).fetch_add(n_eq) : 0u;
        *s_gt = 0;
        *s_eq = 0;
    }
    sycl::group_barrier(item_ct1.get_group());

    const uint32_t base_gt_g = *s_base_gt;
    const uint32_t base_eq_g = *s_base_eq;

    for (int col = col0 + tid; col < col1; col += block_size) {
        const uint32_t kp = top_k_radix_key(src[col]) & mask;
        if (kp > prefix) {
            dst_idx[base_gt_g + local_atomic(*s_gt).fetch_add(1u)] = col;
        } else if (kp == prefix) {
            const uint32_t pos = base_eq_g + local_atomic(*s_eq).fetch_add(1u);
            if (pos < need) {
                dst_idx[base_eq + pos] = col;
            }
        }
    }
}

static void top_k_radix_split_f32_sycl(
    ggml_backend_sycl_context & ctx,
    const float * src,
    int32_t * dst_indices,
    const int64_t ncols,
    const int64_t nrows,
    const int k,
    const int nparts,
    dpct::queue_ptr main_stream
) {
    GGML_ASSERT(ncols <= INT32_MAX);
    GGML_ASSERT(nparts > 1);

    const int block_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
    GGML_ASSERT(block_size >= SYCL_TOP_K_RADIX_BUCKETS);

    const size_t state_words = (size_t) nrows * SYCL_TOP_K_RADIX_ROW_WORDS;
    ggml_sycl_pool_alloc<uint32_t> state_alloc(ctx.pool(), state_words);
    uint32_t * state = state_alloc.get();

    // Zero histogram, done counter and both emit counters. prefix/mask/need are seeded by
    // the first pass, which ignores the stored values.
    // The queue is in-order, so the passes below are already ordered after this fill.
    SYCL_CHECK(CHECK_TRY_ERROR(main_stream->memset(state, 0, state_words * sizeof(uint32_t))));

    const sycl::range<1> block_dims(block_size);
    const sycl::range<1> grid_dims(nrows * nparts);

    bool first = true;
    for (int shift = 32 - SYCL_TOP_K_RADIX_BITS; shift >= 0; shift -= SYCL_TOP_K_RADIX_BITS) {
        const bool is_first = first;
        first = false;
        main_stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(SYCL_TOP_K_RADIX_HIST_SIZE + 4), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(grid_dims * block_dims, block_dims),
                [=](sycl::nd_item<1> item_ct1) {
                    const int g    = item_ct1.get_group(0);
                    const int row  = g / nparts;
                    const int part = g % nparts;

                    top_k_radix_split_pass_f32(
                        src + (int64_t) row * ncols,
                        state + (int64_t) row * SYCL_TOP_K_RADIX_ROW_WORDS,
                        (int) ncols, k, shift, is_first, part, nparts,
                        slm.get_multi_ptr<sycl::access::decorated::no>().get(),
                        item_ct1);
                });
        });
    }

    main_stream->submit([&](sycl::handler &cgh) {
        sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(8), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(grid_dims * block_dims, block_dims),
            [=](sycl::nd_item<1> item_ct1) {
                const int g    = item_ct1.get_group(0);
                const int row  = g / nparts;
                const int part = g % nparts;

                top_k_radix_split_emit_f32(
                    src + (int64_t) row * ncols,
                    dst_indices + (int64_t) row * k,
                    state + (int64_t) row * SYCL_TOP_K_RADIX_ROW_WORDS,
                    (int) ncols, k, part, nparts,
                    slm.get_multi_ptr<sycl::access::decorated::no>().get(),
                    item_ct1);
            });
    });
}

// Opt-in single-pass Self-Sampling GVR exact top-k kernel (GGML_SYCL_TOP_K_GVR, default OFF).
// One work-group owns a row: stratified sample + bitonic sort in SLM, single streaming pass
// counting admitted elements and staging candidates, exact crossing-bin 4-pass MSB radix, or
// in-kernel exact 4-pass radix fallback on invariant miss. Zero D2H sync (SYCL-Graph safe).
static constexpr int SYCL_TOP_K_GVR_SLM_WORDS = SYCL_TOP_K_RADIX_HIST_SIZE + 18;

static void top_k_gvr_select_f32(
    const float *   src,
    int32_t *       dst_idx,
    uint32_t *      cand_keys,
    int32_t *       cand_idxs,
    const int       ncols,
    const int       k,
    const int       cand_cap,
    uint32_t *      slm,
    const sycl::nd_item<1> & item_ct1
) {
    using local_atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                          sycl::memory_scope::work_group,
                                          sycl::access::address_space::local_space>;

    const int tid        = item_ct1.get_local_id(0);
    const int block_size = item_ct1.get_local_range(0);
    const int copy       = tid & (SYCL_TOP_K_RADIX_HIST_COPIES - 1);

    uint32_t * hist          = slm;
    uint32_t * ctrl          = slm + SYCL_TOP_K_RADIX_HIST_SIZE;
    uint32_t * s_admit_cnt   = ctrl + 0;
    uint32_t * s_cand_cnt    = ctrl + 1;
    uint32_t * s_fallback    = ctrl + 2;
    uint32_t * s_pivot_bin   = ctrl + 3;
    uint32_t * s_need_in_bin = ctrl + 4;
    uint32_t * s_bin_cnt     = ctrl + 5;
    uint32_t * s_digit       = ctrl + 6;
    uint32_t * s_bucket      = ctrl + 7;
    uint32_t * s_need        = ctrl + 8;
    uint32_t * s_cnt_gt      = ctrl + 9;
    uint32_t * s_cnt_eq      = ctrl + 10;
    uint32_t * s_lo_outer    = ctrl + 11;
    uint32_t * s_lo_inner    = ctrl + 12;
    uint32_t * s_hi_inner    = ctrl + 13;
    uint32_t * s_hi_outer    = ctrl + 14;
    uint32_t * s_has_admit   = ctrl + 15;
    uint32_t * s_inv_lo      = ctrl + 16;
    uint32_t * s_inv_hi      = ctrl + 17;

    // 1. Gather stratified sample into hist[0..TOPK_GVR_SAMPLE_SIZE-1] and bitonic-sort descending.
    uint32_t * sample = hist;
    for (int i = tid; i < TOPK_GVR_SAMPLE_SIZE; i += block_size) {
        const int64_t idx = topk_gvr_sample_index(ncols, i, TOPK_GVR_SAMPLE_SIZE);
        sample[i] = top_k_radix_key(src[idx]);
    }
    sycl::group_barrier(item_ct1.get_group());

    for (int size = 2; size <= TOPK_GVR_SAMPLE_SIZE; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < (TOPK_GVR_SAMPLE_SIZE >> 1); i += block_size) {
                const int lo = ((i & ~(stride - 1)) << 1) | (i & (stride - 1));
                const int hi = lo | stride;
                const bool want_desc = ((lo & size) == 0);
                const uint32_t a = sample[lo];
                const uint32_t b = sample[hi];
                if (want_desc ? (a < b) : (a > b)) {
                    sample[lo] = b;
                    sample[hi] = a;
                }
            }
            sycl::group_barrier(item_ct1.get_group());
        }
    }

    if (tid == 0) {
        const topk_gvr_window w = topk_gvr_compute_window(sample, TOPK_GVR_SAMPLE_SIZE, ncols, k);
        *s_lo_outer  = w.lo_outer;
        *s_lo_inner  = w.lo_inner;
        *s_hi_inner  = w.hi_inner;
        *s_hi_outer  = w.hi_outer;
        *s_has_admit = w.has_admit ? 1u : 0u;
        *s_inv_lo    = static_cast<uint32_t>(w.inner_inv_scale & 0xFFFFFFFFu);
        *s_inv_hi    = static_cast<uint32_t>(w.inner_inv_scale >> 32);
        *s_admit_cnt = 0u;
        *s_cand_cnt  = 0u;
        *s_fallback  = 0u;
    }
    // Wait until lane 0 finishes reading sample[] before clearing hist[].
    sycl::group_barrier(item_ct1.get_group());

    const topk_gvr_window win{
        *s_lo_outer,
        *s_lo_inner,
        *s_hi_inner,
        *s_hi_outer,
        static_cast<uint64_t>(*s_inv_lo) | (static_cast<uint64_t>(*s_inv_hi) << 32),
        *s_has_admit != 0u
    };

    // 2. Single streaming pass over src[0..ncols).
    for (int i = tid; i < SYCL_TOP_K_RADIX_HIST_SIZE; i += block_size) {
        hist[i] = 0u;
    }
    sycl::group_barrier(item_ct1.get_group());

    for (int col = tid; col < ncols; col += block_size) {
        const uint32_t key = top_k_radix_key(src[col]);
        const int cls = topk_gvr_classify(key, win);
        if (cls == -1) {
            const uint32_t pos = local_atomic(*s_admit_cnt).fetch_add(1u);
            if (pos < static_cast<uint32_t>(k)) {
                dst_idx[pos] = col;
            }
        } else if (cls >= 0) {
            local_atomic(hist[cls * SYCL_TOP_K_RADIX_HIST_COPIES + copy]).fetch_add(1u);
            const uint32_t pos = local_atomic(*s_cand_cnt).fetch_add(1u);
            if (pos < static_cast<uint32_t>(cand_cap)) {
                cand_keys[pos] = key;
                cand_idxs[pos] = col;
            }
        }
    }
    sycl::group_barrier(item_ct1.get_group());

    const uint32_t cnt_admit = *s_admit_cnt;
    const uint32_t cnt_cand  = *s_cand_cnt;
    const uint32_t ku        = static_cast<uint32_t>(k);

    if (tid == 0) {
        const bool bad = (cnt_admit > ku) ||
                         (cnt_cand > static_cast<uint32_t>(cand_cap)) ||
                         (cnt_admit < ku && cnt_cand < ku - cnt_admit);
        *s_fallback = bad ? 1u : 0u;
    }
    sycl::group_barrier(item_ct1.get_group());

    // 3a. Exact fallback: full in-kernel 4-pass radix overwrites dst_idx[0..k-1].
    if (*s_fallback != 0u) {
        top_k_radix_select_f32(src, dst_idx, ncols, k, slm, item_ct1);
        return;
    }

    if (cnt_admit == ku) {
        return;
    }

    // 3b. Find the crossing bin in descending order via group inclusive scan.
    const uint32_t need_total = ku - cnt_admit;
    uint32_t bin_cnt = 0u;
    if (tid < SYCL_TOP_K_RADIX_BUCKETS) {
        const uint32_t * h = hist + (SYCL_TOP_K_RADIX_BUCKETS - 1 - tid) * SYCL_TOP_K_RADIX_HIST_COPIES;
        for (int c = 0; c < SYCL_TOP_K_RADIX_HIST_COPIES; c++) {
            bin_cnt += h[c];
        }
    }
    const uint32_t incl = sycl::inclusive_scan_over_group(item_ct1.get_group(), bin_cnt, sycl::plus<uint32_t>());
    if (tid < SYCL_TOP_K_RADIX_BUCKETS && incl >= need_total && incl - bin_cnt < need_total) {
        *s_pivot_bin   = static_cast<uint32_t>(SYCL_TOP_K_RADIX_BUCKETS - 1 - tid);
        *s_need_in_bin = need_total - (incl - bin_cnt);
        *s_bin_cnt     = bin_cnt;
    }
    if (tid == 0) {
        *s_cnt_gt = 0u;
        *s_cnt_eq = 0u;
    }
    sycl::group_barrier(item_ct1.get_group());

    const int      pivot_bin   = static_cast<int>(*s_pivot_bin);
    const uint32_t need_in_bin = *s_need_in_bin;
    const uint32_t pivot_total = *s_bin_cnt;
    const uint32_t base_bin    = cnt_admit + (need_total - need_in_bin);

    // 4. Emit every staged candidate strictly above pivot_bin (and all of pivot_bin if exact fit).
    for (uint32_t i = static_cast<uint32_t>(tid); i < cnt_cand; i += static_cast<uint32_t>(block_size)) {
        const int b = topk_gvr_bin_of_key(cand_keys[i], win);
        if (b > pivot_bin) {
            const uint32_t pos = local_atomic(*s_cnt_gt).fetch_add(1u);
            dst_idx[cnt_admit + pos] = cand_idxs[i];
        } else if (pivot_total == need_in_bin && b == pivot_bin) {
            const uint32_t pos = local_atomic(*s_cnt_eq).fetch_add(1u);
            dst_idx[base_bin + pos] = cand_idxs[i];
        }
    }
    if (pivot_total == need_in_bin) {
        return;
    }

    // 5. Refine ONLY the candidates inside pivot_bin with exact 4-pass MSB radix.
    uint32_t prefix = 0u;
    uint32_t mask   = 0u;
    uint32_t need   = need_in_bin;

    for (int shift = 32 - SYCL_TOP_K_RADIX_BITS; shift >= 0; shift -= SYCL_TOP_K_RADIX_BITS) {
        for (int i = tid; i < SYCL_TOP_K_RADIX_HIST_SIZE; i += block_size) {
            hist[i] = 0u;
        }
        sycl::group_barrier(item_ct1.get_group());

        for (uint32_t i = static_cast<uint32_t>(tid); i < cnt_cand; i += static_cast<uint32_t>(block_size)) {
            const uint32_t key = cand_keys[i];
            if (topk_gvr_bin_of_key(key, win) == pivot_bin && (key & mask) == prefix) {
                const uint32_t bucket = (key >> shift) & (SYCL_TOP_K_RADIX_BUCKETS - 1);
                local_atomic(hist[bucket * SYCL_TOP_K_RADIX_HIST_COPIES + copy]).fetch_add(1u);
            }
        }
        sycl::group_barrier(item_ct1.get_group());

        uint32_t cnt = 0u;
        if (tid < SYCL_TOP_K_RADIX_BUCKETS) {
            const uint32_t * h = hist + (SYCL_TOP_K_RADIX_BUCKETS - 1 - tid) * SYCL_TOP_K_RADIX_HIST_COPIES;
            for (int c = 0; c < SYCL_TOP_K_RADIX_HIST_COPIES; c++) {
                cnt += h[c];
            }
        }
        const uint32_t sincl = sycl::inclusive_scan_over_group(item_ct1.get_group(), cnt, sycl::plus<uint32_t>());
        if (tid < SYCL_TOP_K_RADIX_BUCKETS && sincl >= need && sincl - cnt < need) {
            *s_digit  = static_cast<uint32_t>(SYCL_TOP_K_RADIX_BUCKETS - 1 - tid);
            *s_bucket = cnt;
            *s_need   = need - (sincl - cnt);
        }
        sycl::group_barrier(item_ct1.get_group());

        const uint32_t digit      = *s_digit;
        const uint32_t bucket_cnt = *s_bucket;
        need   = *s_need;
        prefix |= digit << shift;
        mask   |= static_cast<uint32_t>(SYCL_TOP_K_RADIX_BUCKETS - 1) << shift;
        if (bucket_cnt == need) {
            break;
        }
        sycl::group_barrier(item_ct1.get_group());
    }

    if (tid == 0) {
        *s_cnt_gt = 0u;
        *s_cnt_eq = 0u;
    }
    sycl::group_barrier(item_ct1.get_group());

    const uint32_t base_eq = base_bin + (need_in_bin - need);
    for (uint32_t i = static_cast<uint32_t>(tid); i < cnt_cand; i += static_cast<uint32_t>(block_size)) {
        const uint32_t key = cand_keys[i];
        if (topk_gvr_bin_of_key(key, win) == pivot_bin) {
            const uint32_t kp = key & mask;
            if (kp > prefix) {
                const uint32_t pos = local_atomic(*s_cnt_gt).fetch_add(1u);
                dst_idx[base_bin + pos] = cand_idxs[i];
            } else if (kp == prefix) {
                const uint32_t pos = local_atomic(*s_cnt_eq).fetch_add(1u);
                if (pos < need) {
                    dst_idx[base_eq + pos] = cand_idxs[i];
                }
            }
        }
    }
}

static void top_k_gvr_f32_sycl(
    ggml_backend_sycl_context & ctx,
    const float * src,
    int32_t * dst_indices,
    const int64_t ncols,
    const int64_t nrows,
    const int k,
    dpct::queue_ptr main_stream
) {
    GGML_ASSERT(ncols <= INT32_MAX);
    GGML_ASSERT(ncols >= TOPK_GVR_SAMPLE_SIZE);

    const int block_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
    GGML_ASSERT(block_size >= SYCL_TOP_K_RADIX_BUCKETS);

    const int64_t cand_cap = topk_gvr_cand_cap(ncols, k);
    const size_t  cand_n   = static_cast<size_t>(nrows) * static_cast<size_t>(cand_cap);

    ggml_sycl_pool_alloc<uint32_t> keys_alloc(ctx.pool(), cand_n);
    ggml_sycl_pool_alloc<int32_t>  idxs_alloc(ctx.pool(), cand_n);
    uint32_t * cand_keys = keys_alloc.get();
    int32_t  * cand_idxs = idxs_alloc.get();

    const sycl::range<1> block_dims(block_size);
    const sycl::range<1> grid_dims(nrows);

    main_stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> slm(sycl::range<1>(SYCL_TOP_K_GVR_SLM_WORDS), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(grid_dims * block_dims, block_dims),
            [=](sycl::nd_item<1> item_ct1) {
                const int64_t row = item_ct1.get_group(0);

                top_k_gvr_select_f32(
                    src + row * ncols,
                    dst_indices + row * k,
                    cand_keys + row * cand_cap,
                    cand_idxs + row * cand_cap,
                    static_cast<int>(ncols),
                    k,
                    static_cast<int>(cand_cap),
                    slm.get_multi_ptr<sycl::access::decorated::no>().get(),
                    item_ct1);
            });
    });
}

bool ggml_sycl_top_k_gvr_enabled() {
    static const bool enabled = topk_gvr_parse_bool_flag(std::getenv("GGML_SYCL_TOP_K_GVR"));
    return enabled;
}

void ggml_sycl_top_k_radix(
    ggml_backend_sycl_context & ctx,
    const float *   src,
    int32_t *       dst_indices,
    const int64_t   ncols,
    const int64_t   nrows,
    const int       k,
    dpct::queue_ptr main_stream
) {
    if (ggml_sycl_top_k_gvr_enabled() && topk_gvr_should_dispatch(ncols, nrows, k)) {
        top_k_gvr_f32_sycl(ctx, src, dst_indices, ncols, nrows, k, main_stream);
        return;
    }

    const int nparts = top_k_radix_split_groups(ctx.device, ncols, nrows);
    if (nparts > 1) {
        top_k_radix_split_f32_sycl(ctx, src, dst_indices, ncols, nrows, k, nparts, main_stream);
    } else {
        top_k_radix_f32_sycl(ctx, src, dst_indices, ncols, nrows, k, main_stream);
    }
}
