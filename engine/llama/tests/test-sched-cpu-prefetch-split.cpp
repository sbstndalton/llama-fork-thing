// Unit tests for GGML_SCHED_CPU_PREFETCH_SPLIT (Pass 4.5 + multi-level view chasing +
// requires_copy guard + event capability guard + async prefetch/event ordering):
// Uses an asynchronous deferred-copy mock GPU backend that poisons destination host buffers
// with NaN until ggml_backend_event_synchronize() completes the background transfer, so any
// missing or misordered event synchronization fails deterministically.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

struct deferred_copy {
    std::vector<uint8_t> payload;
    void * dst = nullptr;
    uint64_t seq = 0;
    bool flushed = false;
};

struct mock_gpu_state {
    bool caps_events       = true;
    int n_graph_computes   = 0;
    int n_get_tensor_async = 0;
    int n_event_records    = 0;
    int n_event_syncs      = 0;
    uint64_t next_seq      = 1;
    std::vector<int> split_node_counts;
    std::vector<std::string> trace;
    std::vector<deferred_copy> pending_copies;
    std::mutex mu;
};

static mock_gpu_state g_mock;

struct mock_buf_ctx {
    void * data = nullptr;
    size_t size = 0;
};

static void mock_buf_free(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    std::free(ctx->data);
    delete ctx;
}

static void * mock_buf_get_base(ggml_backend_buffer_t buffer) {
    return static_cast<mock_buf_ctx *>(buffer->context)->data;
}

static void mock_buf_set_tensor(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    std::memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

static void mock_buf_get_tensor(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static void mock_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<mock_buf_ctx *>(buffer->context);
    std::memset(ctx->data, value, ctx->size);
}

static const ggml_backend_buffer_i g_mock_buf_i = {
    /* .free_buffer     = */ mock_buf_free,
    /* .get_base        = */ mock_buf_get_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ nullptr,
    /* .set_tensor      = */ mock_buf_set_tensor,
    /* .get_tensor      = */ mock_buf_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ mock_buf_clear,
    /* .reset           = */ nullptr,
    /* .set_tensor_n    = */ nullptr,
    /* .get_tensor_n    = */ nullptr,
    /* .cpy_tensor_n    = */ nullptr,
};

static const char * mock_buft_name(ggml_backend_buffer_type_t) { return "MockGPU"; }

static ggml_backend_buffer_t mock_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = new mock_buf_ctx();
    size_t sz  = ((size > 0 ? size : 64) + 63) & ~size_t(63);
    ctx->size  = sz;
    void * ptr = nullptr;
    if (posix_memalign(&ptr, 64, sz) != 0 || ptr == nullptr) {
        std::abort();
    }
    std::memset(ptr, 0, sz);
    ctx->data  = ptr;
    return ggml_backend_buffer_init(buft, g_mock_buf_i, ctx, ctx->size);
}

static size_t mock_buft_alignment(ggml_backend_buffer_type_t) { return 64; }
static bool   mock_buft_is_host(ggml_backend_buffer_type_t)   { return false; }

static ggml_backend_buffer_type g_mock_buft = {
    /* .iface = */ {
        /* .get_name         = */ mock_buft_name,
        /* .alloc_buffer     = */ mock_buft_alloc,
        /* .alloc_buffer_n   = */ nullptr,
        /* .get_alignment    = */ mock_buft_alignment,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ nullptr,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ mock_buft_is_host,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};

static const char * mock_dev_name(ggml_backend_dev_t) { return "MockGPU0"; }
static const char * mock_dev_desc(ggml_backend_dev_t) { return "Mock Async GPU"; }
static void mock_dev_mem(ggml_backend_dev_t, size_t * free_mem, size_t * total_mem) {
    *free_mem = *total_mem = 1ULL << 30;
}
static enum ggml_backend_dev_type mock_dev_type(ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void mock_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    std::memset(props, 0, sizeof(*props));
    props->name = mock_dev_name(dev);
    props->description = mock_dev_desc(dev);
    props->memory_free = props->memory_total = 1ULL << 30;
    props->type = GGML_BACKEND_DEVICE_TYPE_GPU;
    props->caps.async  = true;
    props->caps.events = g_mock.caps_events;
}
static ggml_backend_buffer_type_t mock_dev_buft(ggml_backend_dev_t) { return &g_mock_buft; }
static bool mock_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    return op->op != GGML_OP_MUL_MAT_ID;
}
static bool mock_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &g_mock_buft;
}

struct mock_event_ctx {
    uint64_t recorded_seq = 0;
};

static ggml_backend_event_t mock_dev_event_new(ggml_backend_dev_t dev) {
    if (!g_mock.caps_events) {
        return nullptr;
    }
    auto * ev = new ggml_backend_event();
    ev->device = dev;
    ev->context = new mock_event_ctx();
    return ev;
}
static void mock_dev_event_free(ggml_backend_dev_t, ggml_backend_event_t ev) {
    delete static_cast<mock_event_ctx *>(ev->context);
    delete ev;
}

static void flush_deferred_copies_up_to(uint64_t target_seq) {
    // Perform the host write on a separate worker thread to simulate real async DMA completion
    std::thread worker([target_seq]() {
        std::lock_guard<std::mutex> lk(g_mock.mu);
        for (auto & c : g_mock.pending_copies) {
            if (!c.flushed && c.seq <= target_seq) {
                std::memcpy(c.dst, c.payload.data(), c.payload.size());
                c.flushed = true;
            }
        }
    });
    worker.join();
}

static void mock_dev_event_sync(ggml_backend_dev_t, ggml_backend_event_t ev) {
    uint64_t rec = 0;
    {
        std::lock_guard<std::mutex> lk(g_mock.mu);
        g_mock.n_event_syncs++;
        g_mock.trace.push_back("event_sync");
        rec = static_cast<mock_event_ctx *>(ev->context)->recorded_seq;
    }
    flush_deferred_copies_up_to(rec);
}

static ggml_backend_device g_mock_dev = {
    /* .iface = */ {
        /* .get_name             = */ mock_dev_name,
        /* .get_description      = */ mock_dev_desc,
        /* .get_memory           = */ mock_dev_mem,
        /* .get_type             = */ mock_dev_type,
        /* .get_props            = */ mock_dev_props,
        /* .init_backend         = */ nullptr,
        /* .get_buffer_type      = */ mock_dev_buft,
        /* .get_host_buffer_type = */ nullptr,
        /* .buffer_from_host_ptr = */ nullptr,
        /* .supports_op          = */ mock_dev_supports_op,
        /* .supports_buft        = */ mock_dev_supports_buft,
        /* .offload_op           = */ nullptr,
        /* .event_new            = */ mock_dev_event_new,
        /* .event_free           = */ mock_dev_event_free,
        /* .event_synchronize    = */ mock_dev_event_sync,
    },
    /* .reg     = */ nullptr,
    /* .context = */ nullptr,
};

struct mock_be_ctx {
    ggml_backend_t cpu_exec = nullptr;
};

static const char * mock_be_name(ggml_backend_t) { return "MockGPU0"; }
static void mock_be_free(ggml_backend_t be) {
    auto * ctx = static_cast<mock_be_ctx *>(be->context);
    ggml_backend_free(ctx->cpu_exec);
    delete ctx;
    delete be;
}
static void mock_be_set_async(ggml_backend_t, ggml_tensor * t, const void * data, size_t off, size_t sz) {
    std::memcpy(static_cast<char *>(t->data) + off, data, sz);
}
static void mock_be_get_async(ggml_backend_t, const ggml_tensor * t, void * data, size_t off, size_t sz) {
    std::lock_guard<std::mutex> lk(g_mock.mu);
    g_mock.n_get_tensor_async++;
    g_mock.trace.push_back(std::string("get_async:") + t->name);
    deferred_copy dc;
    dc.payload.resize(sz);
    std::memcpy(dc.payload.data(), static_cast<const char *>(t->data) + off, sz);
    dc.dst = data;
    dc.seq = g_mock.next_seq++;
    dc.flushed = false;
    // Poison destination with NaN bytes (0xFF -> quiet NaN for IEEE-754 float) until event_sync/backend_sync!
    std::memset(data, 0xFF, sz);
    g_mock.pending_copies.push_back(std::move(dc));
}
static void mock_be_sync(ggml_backend_t) {
    uint64_t up_to = 0;
    {
        std::lock_guard<std::mutex> lk(g_mock.mu);
        g_mock.trace.push_back("gpu_sync");
        up_to = g_mock.next_seq;
    }
    flush_deferred_copies_up_to(up_to);
}
static ggml_status mock_be_graph_compute(ggml_backend_t be, ggml_cgraph * cgraph) {
    auto * ctx = static_cast<mock_be_ctx *>(be->context);
    int non_views = 0;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    for (int i = 0; i < n_nodes; ++i) {
        enum ggml_op op = ggml_graph_node(cgraph, i)->op;
        if (op != GGML_OP_VIEW && op != GGML_OP_RESHAPE && op != GGML_OP_PERMUTE && op != GGML_OP_TRANSPOSE) {
            non_views++;
        }
    }
    {
        std::lock_guard<std::mutex> lk(g_mock.mu);
        g_mock.n_graph_computes++;
        g_mock.split_node_counts.push_back(non_views);
        g_mock.trace.push_back("gpu_compute:" + std::to_string(non_views));
    }
    return ggml_backend_graph_compute(ctx->cpu_exec, cgraph);
}
static void mock_be_event_record(ggml_backend_t, ggml_backend_event_t ev) {
    std::lock_guard<std::mutex> lk(g_mock.mu);
    g_mock.n_event_records++;
    g_mock.trace.push_back("event_record");
    static_cast<mock_event_ctx *>(ev->context)->recorded_seq = g_mock.next_seq > 0 ? g_mock.next_seq - 1 : 0;
}
static void mock_be_event_wait(ggml_backend_t, ggml_backend_event_t) {}

static const ggml_backend_i g_mock_be_i = {
    /* .get_name                = */ mock_be_name,
    /* .free                    = */ mock_be_free,
    /* .set_tensor_async        = */ mock_be_set_async,
    /* .get_tensor_async        = */ mock_be_get_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ mock_be_sync,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ mock_be_graph_compute,
    /* .event_record            = */ mock_be_event_record,
    /* .event_wait              = */ mock_be_event_wait,
    /* .graph_optimize          = */ nullptr,
    /* .set_tensor_bg           = */ nullptr,
    /* .bg_fence                = */ nullptr,
    /* .bg_poll                 = */ nullptr,
    /* .bg_sync                 = */ nullptr,
};

static ggml_guid_t mock_guid() {
    static ggml_guid g = { 0x4d, 0x6f, 0x63, 0x6b, 0x47, 0x50, 0x55, 0x30,
                           0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08 };
    return &g;
}

static ggml_backend_t create_mock_gpu_backend() {
    g_mock_buft.device = &g_mock_dev;
    auto * ctx = new mock_be_ctx();
    ctx->cpu_exec = ggml_backend_cpu_init();
    auto * be = new ggml_backend();
    be->guid    = mock_guid();
    be->iface   = g_mock_be_i;
    be->device  = &g_mock_dev;
    be->context = ctx;
    return be;
}

struct run_opts {
    int  env_mode          = 1;     // -1 = unset, 0 = "0", 1 = "1"
    int  n_indep_gpu_ops   = 6;
    bool nested_view       = false;
    bool view_nonzero_offs = false;
    int  mutate_at_k       = -1;    // >= 0: in-place mutate latent (or nested v1) at k == mutate_at_k
    bool mutate_nested_v1  = false;
    bool caps_events       = true;
    bool parallel          = false;
    int  n_layers          = 1;
    int  n_tokens          = 1;
    bool use_select_unused = false; // ggml_build_forward_select with unselected branch (requires_copy == false)
    int  deep_view_chain   = 0;     // if > 0, wrap latent in N nested view_1d ops (tests >64 graceful fallback)
};

struct run_result {
    std::vector<float> out;
    int n_splits = 0;
    int n_get_async = 0;
    int n_event_records = 0;
    int n_event_syncs = 0;
    int n_gpu_computes = 0;
    std::vector<std::string> trace;
};

static void reset_mock(bool caps_events) {
    std::lock_guard<std::mutex> lk(g_mock.mu);
    g_mock.caps_events       = caps_events;
    g_mock.n_graph_computes  = 0;
    g_mock.n_get_tensor_async = 0;
    g_mock.n_event_records   = 0;
    g_mock.n_event_syncs     = 0;
    g_mock.next_seq          = 1;
    g_mock.split_node_counts.clear();
    g_mock.trace.clear();
    g_mock.pending_copies.clear();
}

static run_result run_shortcut_moe_case(const run_opts & opt) {
    if (opt.env_mode < 0) {
        unsetenv("GGML_SCHED_CPU_PREFETCH_SPLIT");
    } else {
        setenv("GGML_SCHED_CPU_PREFETCH_SPLIT", opt.env_mode ? "1" : "0", 1);
    }
    reset_mock(opt.caps_events);

    ggml_backend_t gpu = create_mock_gpu_backend();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t backends[2] = { gpu, cpu };
    ggml_backend_buffer_type_t bufts[2] = { &g_mock_buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 2048, opt.parallel, false);

    const int D = 16;
    const int T = opt.n_tokens;
    const int full_N = D * T;
    const int slice_D = opt.view_nonzero_offs ? 8 : D;
    const int out_N = slice_D * T;

    ggml_init_params wparams = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * wctx = ggml_init(wparams);
    ggml_tensor * x_in = (T == 1)
        ? ggml_new_tensor_1d(wctx, GGML_TYPE_F32, D)
        : ggml_new_tensor_2d(wctx, GGML_TYPE_F32, D, T);
    ggml_set_name(x_in, "x_in");
    ggml_set_input(x_in);
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(wctx, &g_mock_buft);
    std::vector<float> x_vals(full_N);
    for (int i = 0; i < full_N; ++i) {
        x_vals[i] = 0.125f * ((i % 19) + 1) - 0.5f * ((i / 19) % 3);
    }
    ggml_backend_tensor_set(x_in, x_vals.data(), 0, full_N * sizeof(float));

    std::vector<uint8_t> gbuf(ggml_tensor_overhead() * 512 + ggml_graph_overhead_custom(2048, false));
    ggml_init_params gparams = { gbuf.size(), gbuf.data(), true };
    ggml_context * ctx = ggml_init(gparams);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);

    std::vector<ggml_tensor *> gpu_assign;
    std::vector<ggml_tensor *> cpu_assign;

    ggml_tensor * cur = x_in;
    for (int il = 0; il < opt.n_layers; ++il) {
        ggml_tensor * latent = ggml_scale(ctx, cur, 1.5f + 0.05f * il);
        ggml_set_name(latent, ("shortcut_latent_l" + std::to_string(il)).c_str());
        ggml_tensor * w = ggml_scale(ctx, cur, 0.5f + 0.02f * il);
        ggml_set_name(w, ("shortcut_w_l" + std::to_string(il)).c_str());
        gpu_assign.push_back(latent);
        gpu_assign.push_back(w);

        ggml_tensor * latent_for_cpu = latent;
        ggml_tensor * w_for_cpu = w;
        ggml_tensor * v1_holder = nullptr;

        if (opt.view_nonzero_offs) {
            // Non-zero byte offset into latent and w
            size_t byte_off = (size_t)(4 * sizeof(float));
            if (T == 1) {
                v1_holder = ggml_view_1d(ctx, latent, slice_D, byte_off);
                latent_for_cpu = ggml_reshape_1d(ctx, v1_holder, slice_D);
                w_for_cpu = ggml_view_1d(ctx, w, slice_D, byte_off);
            } else {
                v1_holder = ggml_view_2d(ctx, latent, slice_D, T, latent->nb[1], byte_off);
                latent_for_cpu = v1_holder;
                w_for_cpu = ggml_view_2d(ctx, w, slice_D, T, w->nb[1], byte_off);
            }
            ggml_set_name(latent_for_cpu, ("shortcut_latent_off_l" + std::to_string(il)).c_str());
            ggml_set_name(w_for_cpu, ("shortcut_w_off_l" + std::to_string(il)).c_str());
        } else if (opt.deep_view_chain > 0) {
            // Wire an explicit >64 unflattened view_src chain (e.g. custom/corrupted view chain)
            ggml_tensor * v = latent;
            for (int d = 0; d < opt.deep_view_chain; ++d) {
                ggml_tensor * next_v = ggml_view_1d(ctx, v, D, 0);
                next_v->view_src = v;
                v = next_v;
            }
            int actual_depth = 0;
            for (const ggml_tensor * cur_v = v; cur_v && cur_v->view_src; cur_v = cur_v->view_src) {
                actual_depth++;
            }
            if (actual_depth < opt.deep_view_chain) {
                std::fprintf(stderr, "FAIL: expected view_src depth >= %d, got %d\n", opt.deep_view_chain, actual_depth);
                std::exit(1);
            }
            latent_for_cpu = v;
            ggml_set_name(latent_for_cpu, ("shortcut_latent_deep_l" + std::to_string(il)).c_str());
        } else if (opt.nested_view) {
            if (T == 1) {
                v1_holder = ggml_view_1d(ctx, latent, D, 0);
                ggml_tensor * v2 = ggml_reshape_2d(ctx, v1_holder, 4, 4);
                latent_for_cpu   = ggml_reshape_1d(ctx, v2, D);
            } else {
                v1_holder = ggml_view_2d(ctx, latent, D, T, latent->nb[1], 0);
                ggml_tensor * v2 = ggml_reshape_3d(ctx, v1_holder, 4, 4, T);
                latent_for_cpu   = ggml_reshape_2d(ctx, v2, D, T);
            }
            ggml_set_name(latent_for_cpu, ("shortcut_latent_nested_l" + std::to_string(il)).c_str());
        }

        ggml_build_forward_expand(gf, latent_for_cpu);
        ggml_build_forward_expand(gf, w_for_cpu);

        ggml_tensor * shared = cur;
        for (int k = 0; k < opt.n_indep_gpu_ops; ++k) {
            shared = ggml_scale(ctx, shared, 1.03f);
            gpu_assign.push_back(shared);
            ggml_build_forward_expand(gf, shared);
            if (opt.mutate_at_k == k) {
                ggml_tensor * mut_target = (opt.mutate_nested_v1 && v1_holder != nullptr) ? v1_holder : latent;
                ggml_tensor * mut = ggml_scale_inplace(ctx, mut_target, 1.25f);
                gpu_assign.push_back(mut);
                ggml_build_forward_expand(gf, mut);
            }
        }
        ggml_set_name(shared, ("shared_l" + std::to_string(il)).c_str());
        ggml_build_forward_expand(gf, shared);

        ggml_tensor * cpu_out = nullptr;
        if (opt.use_select_unused) {
            // Both `latent_for_cpu` and `w_for_cpu` are produced in Split 0A before >=4 independent
            // GPU `shared` ops (Split 0B).
            // Branch 0 (unselected, requires_copy == false): consumes `w_for_cpu` (early-ready in 0A, untouched in 0B).
            ggml_tensor * unused_out = ggml_scale(ctx, w_for_cpu, 2.0f);
            cpu_assign.push_back(unused_out);

            // Branch 1 (selected): consumes ONLY `latent_for_cpu` (early-ready in 0A -> Pass 4.5 splits 0A/0B!).
            ggml_tensor * used_out = ggml_scale(ctx, latent_for_cpu, 0.75f);
            cpu_assign.push_back(used_out);

            ggml_tensor * branches[2] = { unused_out, used_out };
            cpu_out = ggml_build_forward_select(gf, branches, 2, /* idx = */ 1);
            ggml_set_name(cpu_out, ("cpu_sel_out_l" + std::to_string(il)).c_str());
        } else {
            ggml_tensor * cpu_sum = ggml_add(ctx, latent_for_cpu, w_for_cpu);
            ggml_tensor * cpu_mul = ggml_scale(ctx, cpu_sum, 0.75f);
            cpu_assign.push_back(cpu_sum);
            cpu_assign.push_back(cpu_mul);
            cpu_out = cpu_mul;
            ggml_set_name(cpu_out, ("cpu_moe_out_l" + std::to_string(il)).c_str());
            ggml_build_forward_expand(gf, cpu_out);
        }

        ggml_tensor * shared_match = shared;
        if (opt.view_nonzero_offs) {
            size_t byte_off = (size_t)(4 * sizeof(float));
            shared_match = (T == 1)
                ? ggml_view_1d(ctx, shared, slice_D, byte_off)
                : ggml_view_2d(ctx, shared, slice_D, T, shared->nb[1], byte_off);
        }
        ggml_tensor * layer_out = ggml_add(ctx, shared_match, cpu_out);
        ggml_set_name(layer_out, ("layer_out_l" + std::to_string(il)).c_str());
        gpu_assign.push_back(layer_out);
        ggml_build_forward_expand(gf, layer_out);
        cur = layer_out;
    }

    ggml_set_output(cur);

    ggml_backend_sched_reset(sched);
    for (ggml_tensor * t : gpu_assign) {
        ggml_backend_sched_set_tensor_backend(sched, t, gpu);
    }
    for (ggml_tensor * t : cpu_assign) {
        ggml_backend_sched_set_tensor_backend(sched, t, cpu);
    }

    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        std::fprintf(stderr, "FAIL: alloc_graph failed\n");
        std::exit(1);
    }

    run_result res;
    res.n_splits = ggml_backend_sched_get_n_splits(sched);
    ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
    if (st != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL: graph_compute failed\n");
        std::exit(1);
    }
    res.out.resize(out_N);
    ggml_backend_tensor_get(cur, res.out.data(), 0, out_N * sizeof(float));

    // Verify no NaN poison leaked into output
    for (size_t i = 0; i < res.out.size(); ++i) {
        if (std::isnan(res.out[i])) {
            std::fprintf(stderr, "FAIL: NaN poison leaked at output[%zu] (missing event_sync!)\n", i);
            std::exit(1);
        }
    }

    {
        std::lock_guard<std::mutex> lk(g_mock.mu);
        res.n_get_async     = g_mock.n_get_tensor_async;
        res.n_event_records = g_mock.n_event_records;
        res.n_event_syncs   = g_mock.n_event_syncs;
        res.n_gpu_computes  = g_mock.n_graph_computes;
        res.trace           = g_mock.trace;
    }

    ggml_free(ctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    ggml_backend_sched_free(sched);
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return res;
}

static void assert_bit_exact(const char * label, const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        std::fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", label, a.size(), b.size());
        std::exit(1);
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL [%s]: bit mismatch at [%zu]: %.8f vs %.8f\n", label, i, a[i], b[i]);
            std::exit(1);
        }
    }
}

static int find_trace_prefix(const std::vector<std::string> & trace, const std::string & prefix, int start = 0) {
    for (int i = start; i < (int) trace.size(); ++i) {
        if (trace[i].rfind(prefix, 0) == 0) {
            return i;
        }
    }
    return -1;
}

static void assert_overlap_trace_order(const char * label, const std::vector<std::string> & trace) {
    // Expected order for Split 0A -> prefetch(2) -> event_record -> Split 0B -> event_sync -> Split 2:
    const int i_gpu_a = find_trace_prefix(trace, "gpu_compute:", 0);
    const int i_get1  = find_trace_prefix(trace, "get_async:",   i_gpu_a + 1);
    const int i_get2  = find_trace_prefix(trace, "get_async:",   i_get1 + 1);
    const int i_rec   = find_trace_prefix(trace, "event_record", i_get2 + 1);
    const int i_gpu_b = find_trace_prefix(trace, "gpu_compute:", i_rec + 1);
    const int i_sync  = find_trace_prefix(trace, "event_sync",   i_gpu_b + 1);
    if (i_gpu_a < 0 || i_get1 < 0 || i_get2 < 0 || i_rec < 0 || i_gpu_b < 0 || i_sync < 0) {
        std::fprintf(stderr, "FAIL [%s]: invalid overlap trace ordering:", label);
        for (const auto & s : trace) {
            std::fprintf(stderr, " %s", s.c_str());
        }
        std::fprintf(stderr, "\n");
        std::exit(1);
    }
}

} // namespace

int main() {
    // test1: Shortcut-MoE split ON vs OFF + strict trace ordering + async NaN-poison sync proof
    {
        run_opts o0; o0.env_mode = 0; o0.n_indep_gpu_ops = 6;
        run_opts o1; o1.env_mode = 1; o1.n_indep_gpu_ops = 6;
        auto r0 = run_shortcut_moe_case(o0);
        auto r1 = run_shortcut_moe_case(o1);
        assert_bit_exact("test1_shortcut_6ops", r0.out, r1.out);
        if (r0.n_splits != 3 || r1.n_splits != 4) {
            std::fprintf(stderr, "FAIL [test1]: expected splits 3->4, got %d->%d\n", r0.n_splits, r1.n_splits);
            return 1;
        }
        if (r0.n_get_async != 0 || r1.n_get_async != 2 || r1.n_event_records != 1 || r1.n_event_syncs < 1) {
            std::fprintf(stderr, "FAIL [test1]: unexpected prefetch/event counts: async=%d rec=%d sync=%d\n",
                         r1.n_get_async, r1.n_event_records, r1.n_event_syncs);
            return 1;
        }
        assert_overlap_trace_order("test1", r1.trace);
        std::printf("PASS test1: Shortcut-MoE split + async deferred sync + trace order (3->4 splits, bit-exact)\n");
    }

    // test2: Multi-level nested view AND non-zero view_offs > 0
    {
        run_opts o0; o0.env_mode = 0; o0.nested_view = true;
        run_opts o1; o1.env_mode = 1; o1.nested_view = true;
        auto r0 = run_shortcut_moe_case(o0);
        auto r1 = run_shortcut_moe_case(o1);
        assert_bit_exact("test2_nested_view", r0.out, r1.out);
        if (r1.n_splits != 4 || r1.n_get_async != 2) {
            std::fprintf(stderr, "FAIL [test2a]: expected 4 splits & 2 prefetches, got %d & %d\n", r1.n_splits, r1.n_get_async);
            return 1;
        }
        assert_overlap_trace_order("test2a_nested", r1.trace);

        run_opts v0; v0.env_mode = 0; v0.view_nonzero_offs = true;
        run_opts v1; v1.env_mode = 1; v1.view_nonzero_offs = true;
        auto rv0 = run_shortcut_moe_case(v0);
        auto rv1 = run_shortcut_moe_case(v1);
        assert_bit_exact("test2b_view_offs", rv0.out, rv1.out);
        if (rv1.n_splits != 4 || rv1.n_get_async != 2) {
            std::fprintf(stderr, "FAIL [test2b]: expected 4 splits & 2 prefetches for view_offs>0, got %d & %d\n",
                         rv1.n_splits, rv1.n_get_async);
            return 1;
        }
        assert_overlap_trace_order("test2b_view_offs", rv1.trace);
        std::printf("PASS test2: Nested views + view_offs>0 (4 splits, 2 prefetches, trace order, bit-exact)\n");
    }

    // test3: In-place writer guards (>=4 trailing ops, <4 trailing ops, and nested-view mutation)
    {
        // 3a: mutate at k=1 of 6 -> 4 trailing indep ops -> splits after writer
        run_opts o0; o0.env_mode = 0; o0.mutate_at_k = 1;
        run_opts o1; o1.env_mode = 1; o1.mutate_at_k = 1;
        auto r0 = run_shortcut_moe_case(o0);
        auto r1 = run_shortcut_moe_case(o1);
        assert_bit_exact("test3a_inplace_ge4", r0.out, r1.out);
        if (r1.n_splits != 4 || r1.n_get_async != 2) {
            std::fprintf(stderr, "FAIL [test3a]: expected 4 splits & 2 prefetches, got %d & %d\n", r1.n_splits, r1.n_get_async);
            return 1;
        }
        assert_overlap_trace_order("test3a", r1.trace);

        // 3b: mutate at k=3 of 6 -> only 2 trailing indep ops (<4) -> must NOT split
        run_opts s0; s0.env_mode = 0; s0.mutate_at_k = 3;
        run_opts s1; s1.env_mode = 1; s1.mutate_at_k = 3;
        auto rs0 = run_shortcut_moe_case(s0);
        auto rs1 = run_shortcut_moe_case(s1);
        assert_bit_exact("test3b_inplace_lt4", rs0.out, rs1.out);
        if (rs1.n_splits != 3 || rs1.n_get_async != 0) {
            std::fprintf(stderr, "FAIL [test3b]: expected 3 splits & 0 prefetches when <4 ops after writer, got %d & %d\n",
                         rs1.n_splits, rs1.n_get_async);
            return 1;
        }

        // 3c: mutate intermediate nested view v1 at k=1 while CPU consumes reshape(v1)
        run_opts n0; n0.env_mode = 0; n0.nested_view = true; n0.mutate_at_k = 1; n0.mutate_nested_v1 = true;
        run_opts n1; n1.env_mode = 1; n1.nested_view = true; n1.mutate_at_k = 1; n1.mutate_nested_v1 = true;
        auto rn0 = run_shortcut_moe_case(n0);
        auto rn1 = run_shortcut_moe_case(n1);
        assert_bit_exact("test3c_inplace_nested", rn0.out, rn1.out);
        if (rn1.n_splits != 4 || rn1.n_get_async != 2) {
            std::fprintf(stderr, "FAIL [test3c]: expected 4 splits & 2 prefetches for nested-view in-place write, got %d & %d\n",
                         rn1.n_splits, rn1.n_get_async);
            return 1;
        }
        assert_overlap_trace_order("test3c", rn1.trace);
        std::printf("PASS test3: In-place writer guards (>=4 split, <4 suppress, nested-view mutation, bit-exact)\n");
    }

    // test4: <4 independent ops threshold guard
    {
        run_opts o0; o0.env_mode = 0; o0.n_indep_gpu_ops = 3;
        run_opts o1; o1.env_mode = 1; o1.n_indep_gpu_ops = 3;
        auto r0 = run_shortcut_moe_case(o0);
        auto r1 = run_shortcut_moe_case(o1);
        assert_bit_exact("test4_lt4_ops", r0.out, r1.out);
        if (r1.n_splits != 3 || r1.n_get_async != 0) {
            std::fprintf(stderr, "FAIL [test4]: expected 3 splits & 0 prefetches, got %d & %d\n", r1.n_splits, r1.n_get_async);
            return 1;
        }
        std::printf("PASS test4: Threshold guard (<4 indep ops -> 0 extra splits, bit-exact)\n");
    }

    // test5: Unset GGML_SCHED_CPU_PREFETCH_SPLIT defaults to OFF (0)
    {
        run_opts ou; ou.env_mode = -1; ou.n_indep_gpu_ops = 6;
        run_opts o0; o0.env_mode = 0;  o0.n_indep_gpu_ops = 6;
        auto ru = run_shortcut_moe_case(ou);
        auto r0 = run_shortcut_moe_case(o0);
        assert_bit_exact("test5_unset_default_off", ru.out, r0.out);
        if (ru.n_splits != 3 || ru.n_get_async != 0) {
            std::fprintf(stderr, "FAIL [test5]: unset env must default OFF (3 splits, 0 prefetches), got %d & %d\n",
                         ru.n_splits, ru.n_get_async);
            return 1;
        }
        std::printf("PASS test5: Unset GGML_SCHED_CPU_PREFETCH_SPLIT defaults OFF (3 splits, 0 prefetches)\n");
    }

    // test6: Backend lacking event support (caps.events = false) -> no extra split
    {
        run_opts o0; o0.env_mode = 0; o0.caps_events = false;
        run_opts o1; o1.env_mode = 1; o1.caps_events = false;
        auto r0 = run_shortcut_moe_case(o0);
        auto r1 = run_shortcut_moe_case(o1);
        assert_bit_exact("test6_no_events", r0.out, r1.out);
        if (r1.n_splits != 3 || r1.n_get_async != 0 || r1.n_event_records != 0) {
            std::fprintf(stderr, "FAIL [test6]: no-event backend must not split (expected 3/0/0), got %d/%d/%d\n",
                         r1.n_splits, r1.n_get_async, r1.n_event_records);
            return 1;
        }
        std::printf("PASS test6: Event capability guard (caps.events=false -> 0 extra splits, 0 prefetches)\n");
    }

    // test7: ggml_build_forward_select with Split 0A/0B active: selected branch prefetches latent (1 copy),
    // unselected branch's w_for_cpu (early-ready in 0A, requires_copy == false) is NOT prefetched!
    {
        run_opts o0; o0.env_mode = 0; o0.use_select_unused = true;
        run_opts o1; o1.env_mode = 1; o1.use_select_unused = true;
        auto r0 = run_shortcut_moe_case(o0);
        auto r1 = run_shortcut_moe_case(o1);
        assert_bit_exact("test7_requires_copy_select", r0.out, r1.out);
        if (r1.n_splits != 4 || r1.n_get_async != 1 || r1.n_event_records != 1) {
            std::fprintf(stderr, "FAIL [test7]: expected 4 splits, 1 prefetch (selected only), 1 event_record, got %d/%d/%d\n",
                         r1.n_splits, r1.n_get_async, r1.n_event_records);
            return 1;
        }
        bool saw_latent = false;
        bool saw_w = false;
        for (const auto & e : r1.trace) {
            if (e == "get_async:shortcut_latent_l0") saw_latent = true;
            if (e == "get_async:shortcut_w_l0") saw_w = true;
        }
        if (!saw_latent || saw_w) {
            std::fprintf(stderr, "FAIL [test7]: trace must prefetch shortcut_latent_l0 only (saw_latent=%d saw_w=%d)\n",
                         (int) saw_latent, (int) saw_w);
            return 1;
        }
        std::printf("PASS test7: requires_copy guard exercised on real 4-split graph (1 selected prefetch, 0 unselected, bit-exact)\n");
    }

    // test8: Multi-layer repeated GPU->CPU->GPU->CPU buffer reuse + parallel=true (n_copies > 1)
    {
        run_opts o0; o0.env_mode = 0; o0.n_layers = 3; o0.parallel = true; o0.nested_view = true;
        run_opts o1; o1.env_mode = 1; o1.n_layers = 3; o1.parallel = true; o1.nested_view = true;
        auto r0 = run_shortcut_moe_case(o0);
        auto r1 = run_shortcut_moe_case(o1);
        assert_bit_exact("test8_multilayer_parallel", r0.out, r1.out);
        if (r1.n_splits != r0.n_splits + 3 || r1.n_get_async != 6 || r1.n_event_records < r0.n_event_records + 3 || r1.n_event_syncs < 6) {
            std::fprintf(stderr, "FAIL [test8]: expected +3 splits / 6 async / 3 rec / 3 sync, got %d->%d / %d / %d / %d\n",
                         r0.n_splits, r1.n_splits, r1.n_get_async, r1.n_event_records, r1.n_event_syncs);
            return 1;
        }
        std::printf("PASS test8: Multi-layer (3L) + parallel=true reuse (%d->%d splits, 6 prefetches, bit-exact)\n",
                     r0.n_splits, r1.n_splits);
    }

    // test9: n_tokens sweep 1..33 (including 31, 32, 33 boundary) with 2D Shortcut-MoE graphs
    {
        for (int nt = 1; nt <= 33; ++nt) {
            run_opts o0; o0.env_mode = 0; o0.n_tokens = nt; o0.nested_view = (nt % 2 == 0);
            run_opts o1; o1.env_mode = 1; o1.n_tokens = nt; o1.nested_view = (nt % 2 == 0);
            auto r0 = run_shortcut_moe_case(o0);
            auto r1 = run_shortcut_moe_case(o1);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "test9_ntok_%d", nt);
            assert_bit_exact(lbl, r0.out, r1.out);
            if (r1.n_splits != 4 || r1.n_get_async != 2) {
                std::fprintf(stderr, "FAIL [%s]: expected 4 splits & 2 prefetches, got %d & %d\n",
                             lbl, r1.n_splits, r1.n_get_async);
                return 1;
            }
            assert_overlap_trace_order(lbl, r1.trace);
        }
        std::printf("PASS test9: n_tokens 1..33 boundary sweep (all 33/33 bit-exact, 4 splits, 2 prefetches, trace verified)\n");
    }

    // test10: Deep view_src chain (>64 views) falls back gracefully without aborting (flags ON & OFF)
    {
        run_opts o0; o0.env_mode = 0; o0.deep_view_chain = 70;
        run_opts o1; o1.env_mode = 1; o1.deep_view_chain = 70;
        auto r0 = run_shortcut_moe_case(o0);
        auto r1 = run_shortcut_moe_case(o1);
        assert_bit_exact("test10_deep_view_fallback", r0.out, r1.out);
        if (r1.n_splits != 3 || r1.n_get_async != 0) {
            std::fprintf(stderr, "FAIL [test10]: >64 deep view chain must gracefully skip split/prefetch (expected 3/0), got %d/%d\n",
                         r1.n_splits, r1.n_get_async);
            return 1;
        }
        std::printf("PASS test10: Deep view_src chain (depth=70 > 64) graceful fallback (no abort, 3 splits, 0 prefetches, bit-exact)\n");
    }

    std::printf("ALL 10/10 test-sched-cpu-prefetch-split TESTS PASSED\n");
    return 0;
}
