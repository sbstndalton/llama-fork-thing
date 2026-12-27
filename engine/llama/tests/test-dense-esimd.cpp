// Bit-exact verification of dense fused_dequant_gemm ESIMD path (GGML_SYCL_MMID_ESIMD=2)
// and accuracy report for default ESIMD path (GGML_SYCL_MMID_ESIMD=1) vs SPMD joint_matrix
// fallback (GGML_SYCL_MMID_ESIMD=0) on synthetic IQ3_XXS / Q4_K / Q6_K / Q8_0 tensors.
// Includes N=17 and N=49 BN-mismatch shapes (ceil(N/16) != ceil(N/32)).
// Uses subprocesses per mode so GGML_SYCL_MMID_ESIMD is cached once per process (zero getenv per launch).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-sycl.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

static void fill_deterministic(std::vector<float> & v, uint32_t seed) {
    uint64_t x = seed * 0x9e3779b97f4a7c15ULL + 1;
    for (size_t i = 0; i < v.size(); ++i) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        const uint32_t r = (uint32_t) ((x * 0x2545F4914F6CDD1DULL) >> 32);
        v[i] = ((float) (r & 0xFFFFu) / 32768.0f) - 1.0f;
    }
}

static bool run_mul_mat_sycl(ggml_backend_t backend, ggml_type qtype, int64_t M, int64_t N, int64_t K,
                             const std::vector<uint8_t> & qbytes, const std::vector<float> & b_f32,
                             std::vector<float> & out) {
    struct ggml_init_params params = {
        /* mem_size   */ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /* mem_buffer */ nullptr,
        /* no_alloc   */ true,
    };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;

    ggml_tensor * a = ggml_new_tensor_2d(ctx, qtype, K, M);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * c = ggml_mul_mat(ctx, a, b);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(a, qbytes.data(), 0, qbytes.size());
    ggml_backend_tensor_set(b, b_f32.data(), 0, b_f32.size() * sizeof(float));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    out.resize((size_t) M * (size_t) N);
    if (st == GGML_STATUS_SUCCESS) {
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return st == GGML_STATUS_SUCCESS;
}

struct Shape { int64_t M; int64_t N; int64_t K; };

static const ggml_type kTypes[] = {
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
};

static const Shape kShapes[] = {
    { 64, 17, 256 },   // BN-mismatch: ceil(17/16)=2 vs ceil(17/32)=1
    { 128, 32, 512 },
    { 96, 48, 256 },
    { 64, 49, 256 },   // BN-mismatch: ceil(49/16)=4 vs ceil(49/32)=2
};

static int run_dump(const char * out_path) {
    ggml_backend_dev_t dev = nullptr;
    try {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    } catch (const std::exception & e) {
        std::printf("SKIP no SYCL GPU platform (%s)\n", e.what());
        return 77;
    }
    if (!dev) {
        std::printf("SKIP no SYCL GPU device\n");
        return 77;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        std::printf("SKIP failed to init SYCL backend\n");
        return 77;
    }

    FILE * fp = std::fopen(out_path, "wb");
    if (!fp) {
        std::perror("fopen");
        ggml_backend_free(backend);
        return 1;
    }

    for (ggml_type qt : kTypes) {
        for (const Shape & sh : kShapes) {
            std::vector<float> a_f32((size_t) sh.M * (size_t) sh.K);
            std::vector<float> b_f32((size_t) sh.N * (size_t) sh.K);
            fill_deterministic(a_f32, 200u + (uint32_t) qt * 13u + (uint32_t) sh.N);
            fill_deterministic(b_f32, 700u + (uint32_t) qt * 7u + (uint32_t) sh.K);

            const size_t qsize = ggml_row_size(qt, sh.K) * (size_t) sh.M;
            std::vector<uint8_t> qbytes(qsize);
            ggml_quantize_chunk(qt, a_f32.data(), qbytes.data(), 0, sh.M, sh.K, nullptr);

            std::vector<float> out;
            if (!run_mul_mat_sycl(backend, qt, sh.M, sh.N, sh.K, qbytes, b_f32, out)) {
                std::fprintf(stderr, "FAIL run %s %lldx%lldx%lld\n", ggml_type_name(qt),
                             (long long) sh.M, (long long) sh.N, (long long) sh.K);
                std::fclose(fp);
                ggml_backend_free(backend);
                return 1;
            }
            const uint64_t n = out.size();
            std::fwrite(&n, sizeof(n), 1, fp);
            std::fwrite(out.data(), sizeof(float), n, fp);
        }
    }

    std::fclose(fp);
    ggml_backend_free(backend);
    return 0;
}

static bool read_all(const char * path, std::vector<std::vector<float>> & vecs) {
    FILE * fp = std::fopen(path, "rb");
    if (!fp) return false;
    uint64_t n = 0;
    while (std::fread(&n, sizeof(n), 1, fp) == 1) {
        std::vector<float> v(n);
        if (std::fread(v.data(), sizeof(float), n, fp) != n) {
            std::fclose(fp);
            return false;
        }
        vecs.push_back(std::move(v));
    }
    std::fclose(fp);
    return true;
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--dump") == 0) {
        return run_dump(argv[2]);
    }

    // Always verify deterministic quantization of all 4 target types on CPU first
    int cpu_ok = 0;
    for (ggml_type qt : kTypes) {
        const Shape & sh = kShapes[0];
        std::vector<float> a_f32((size_t) sh.M * (size_t) sh.K);
        fill_deterministic(a_f32, 100u + (uint32_t) qt);
        const size_t qsize = ggml_row_size(qt, sh.K) * (size_t) sh.M;
        std::vector<uint8_t> qbytes(qsize);
        const size_t nbytes = ggml_quantize_chunk(qt, a_f32.data(), qbytes.data(), 0, sh.M, sh.K, nullptr);
        if (nbytes != qsize) {
            std::fprintf(stderr, "FAIL cpu quantize %s: %zu != %zu\n", ggml_type_name(qt), nbytes, qsize);
            return 1;
        }
        ++cpu_ok;
    }
    std::printf("CPU_QUANT_CHECK_PASS %d/4\n", cpu_ok);

    // Run mode 0 (SPMD ref), mode 2 (ESIMD bit-exact), mode 1 (ESIMD default) in fresh subprocesses
    const std::string self = argv[0];
    const char * f0 = "/tmp/test-dense-esimd-m0.bin";
    const char * f2 = "/tmp/test-dense-esimd-m2.bin";
    const char * f1 = "/tmp/test-dense-esimd-m1.bin";

    auto run_mode = [&](int mode, const char * fpath) -> int {
        std::string cmd = "GGML_SYCL_MMID_ESIMD=" + std::to_string(mode) + " \"" + self + "\" --dump \"" + fpath + "\"";
        int rc = std::system(cmd.c_str());
        if (rc == -1) return 1;
        return WIFEXITED(rc) ? WEXITSTATUS(rc) : 1;
    };

    int rc0 = run_mode(0, f0);
    if (rc0 == 77) return 77;
    if (rc0 != 0) return rc0;
    int rc2 = run_mode(2, f2);
    if (rc2 != 0) return rc2;
    int rc1 = run_mode(1, f1);
    if (rc1 != 0) return rc1;

    std::vector<std::vector<float>> v0, v2, v1;
    if (!read_all(f0, v0) || !read_all(f2, v2) || !read_all(f1, v1) ||
        v0.size() != v2.size() || v0.size() != v1.size()) {
        std::fprintf(stderr, "FAIL reading dumped outputs\n");
        return 1;
    }

    int passed = 0;
    int total = 0;
    size_t idx = 0;
    float global_m1_abs = 0.0f;
    float global_m1_rel = 0.0f;
    for (ggml_type qt : kTypes) {
        for (const Shape & sh : kShapes) {
            ++total;
            const auto & r0 = v0[idx];
            const auto & r2 = v2[idx];
            const auto & r1 = v1[idx];
            ++idx;

            size_t mismatches = 0;
            float max_abs_m2 = 0.0f;
            float max_abs_m1 = 0.0f;
            float max_rel_m1 = 0.0f;
            for (size_t i = 0; i < r0.size(); ++i) {
                uint32_t u0 = 0, u2 = 0;
                std::memcpy(&u0, &r0[i], 4);
                std::memcpy(&u2, &r2[i], 4);
                if (u0 != u2) {
                    ++mismatches;
                    const float d = std::fabs(r0[i] - r2[i]);
                    if (d > max_abs_m2) max_abs_m2 = d;
                }
                const float d1 = std::fabs(r0[i] - r1[i]);
                if (d1 > max_abs_m1) max_abs_m1 = d1;
                const float denom = std::fmax(std::fabs(r0[i]), 1e-6f);
                const float rel1 = d1 / denom;
                if (rel1 > max_rel_m1) max_rel_m1 = rel1;
            }
            if (max_abs_m1 > global_m1_abs) global_m1_abs = max_abs_m1;
            if (max_rel_m1 > global_m1_rel) global_m1_rel = max_rel_m1;
            if (mismatches > 0) {
                std::fprintf(stderr, "FAIL mode2 bitexact %s %lldx%lldx%lld mismatches=%zu max_abs=%g\n",
                             ggml_type_name(qt), (long long) sh.M, (long long) sh.N, (long long) sh.K,
                             mismatches, max_abs_m2);
                return 1;
            }
            std::printf("PASS mode2-bitexact %s %lldx%lldx%lld | mode1 max_abs=%.3e max_rel=%.3e\n",
                        ggml_type_name(qt), (long long) sh.M, (long long) sh.N, (long long) sh.K,
                        max_abs_m1, max_rel_m1);
            ++passed;
        }
    }

    std::remove(f0);
    std::remove(f2);
    std::remove(f1);
    std::printf("ALL_DENSE_ESIMD_BITEXACT_PASS %d/%d | mode1_global max_abs=%.3e max_rel=%.3e\n",
                passed, total, global_m1_abs, global_m1_rel);
    return 0;
}
