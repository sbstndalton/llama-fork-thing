#include "common.hpp"

#include <atomic>
#include <cstring>

// The MoE sum of GGML_SYCL_READ_MOE_SUM, alone in this file because the file is compiled without FMA contraction
// (CMakeLists.txt): the separate MUL and ADD nodes round every product before it is added, so this must too.

static uint32_t read_steps_env() {
    return ggml_sycl_read_steps_parse(std::getenv("GGML_SYCL_READ_MMID"), std::getenv("GGML_SYCL_READ_HC_POST"),
                                      std::getenv("GGML_SYCL_READ_MOE_SUM"));
}

static std::atomic<uint32_t> & read_steps_mask() {
    static std::atomic<uint32_t> mask{ read_steps_env() };
    return mask;
}

static std::atomic<uint64_t> g_read_step_count[4];

bool ggml_sycl_read_step_on(ggml_sycl_read_step step, int64_t n_tokens) {
    return ggml_sycl_read_step_wanted(read_steps_mask().load(std::memory_order_relaxed), step, n_tokens);
}

void ggml_sycl_read_step_count(int what) {
    if (g_read_step_count[what].fetch_add(1, std::memory_order_relaxed) == 0) {
        static const char * names[4] = { "routing table built", "routing table reused", "hc_post", "moe sum" };
        GGML_LOG_INFO("[sycl-read-steps] first use: %s\n", names[what]);
    }
}

// for tests: both paths in one process
extern "C" void ggml_backend_sycl_read_steps_set(uint32_t mask) {
    read_steps_mask().store(mask);
}

extern "C" uint64_t ggml_backend_sycl_read_steps_count(int what) {
    return what >= 0 && what < 4 ? g_read_step_count[what].load() : 0;
}

void ggml_sycl_read_moe_sum_f32(queue_ptr stream, const ggml_sycl_read_moe_sum & m) {
    const float * experts = (const float *) m.experts->data;
    const float * weights = (const float *) m.weights->data;
    float *       dst     = (float *) m.dst->data;
    const int64_t D4 = m.experts->ne[0] / 4;
    const int64_t K  = m.experts->ne[1];
    const int64_t T  = m.experts->ne[2];
    const size_t  e1 = m.experts->nb[1] / sizeof(float), e2 = m.experts->nb[2] / sizeof(float);
    const size_t  w1 = m.weights->nb[1] / sizeof(float), w2 = m.weights->nb[2] / sizeof(float);
    const size_t  d1 = m.dst->nb[1] / sizeof(float);
    constexpr size_t WG = 256;

    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) T, ((size_t) D4 + WG - 1) / WG * WG), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> item) {
            const size_t  t = item.get_global_id(0);
            const int64_t i = (int64_t) item.get_global_id(1);
            if (i >= D4) {
                return;
            }
            const float * e = experts + t * e2;
            const float * w = weights + t * w2;
            sycl::float4 sum = ((const sycl::float4 *) e)[i] * w[0];
            for (int64_t k = 1; k < K; ++k) {
                const sycl::float4 product = ((const sycl::float4 *) (e + (size_t) k * e1))[i] * w[(size_t) k * w1];
                sum = sum + product;
            }
            ((sycl::float4 *) (dst + t * d1))[i] = sum;
        });
}
