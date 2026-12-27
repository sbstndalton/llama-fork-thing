// Clean-room MIT test for PR-UP3 (llama#34202) shared compute buffer teardown order
// and LLAMA_SHARE_COMPUTE_BUFFERS kill-switch on real llama_context pairs.

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef _WIN32
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
    } \
} while (0)

static bool decode_one(llama_context * ctx, llama_token tok) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch batch = llama_batch_get_one(&tok, 1);
    return llama_decode(ctx, batch) == 0;
}

static llama_context_params make_ctx_params(llama_context * parent) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 64;
    cp.n_batch   = 16;
    cp.n_ubatch  = 16;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.ctx_other = parent;
    return cp;
}

// 1. Valid lifecycle: parent + child share compute buffers, alternate decodes, child freed before parent.
static void test_valid_teardown_order(llama_model * model) {
    setenv("LLAMA_SHARE_COMPUTE_BUFFERS", "1", 1);

    auto cp_parent = make_ctx_params(nullptr);
    llama_context * parent = llama_init_from_model(model, cp_parent);
    CHECK(parent != nullptr);

    auto cp_child = make_ctx_params(parent);
    llama_context * child = llama_init_from_model(model, cp_child);
    CHECK(child != nullptr);

    CHECK(decode_one(parent, 1));
    CHECK(decode_one(child,  1));
    CHECK(decode_one(parent, 1));

    // Free child first, then parent — must succeed cleanly.
    llama_free(child);
    llama_free(parent);
    unsetenv("LLAMA_SHARE_COMPUTE_BUFFERS");
}

// 2. Kill-switch LLAMA_SHARE_COMPUTE_BUFFERS=0: child does NOT attach to parent,
// so freeing parent before child does not trigger ctx_children assertion and child can still decode.
static void test_killswitch_disables_sharing(llama_model * model) {
    setenv("LLAMA_SHARE_COMPUTE_BUFFERS", "0", 1);

    auto cp_parent = make_ctx_params(nullptr);
    llama_context * parent = llama_init_from_model(model, cp_parent);
    CHECK(parent != nullptr);

    auto cp_child = make_ctx_params(parent);
    llama_context * child = llama_init_from_model(model, cp_child);
    CHECK(child != nullptr);

    CHECK(decode_one(parent, 1));
    // With sharing disabled, parent has no registered child and can be freed first.
    llama_free(parent);
    CHECK(decode_one(child, 1));
    llama_free(child);
    unsetenv("LLAMA_SHARE_COMPUTE_BUFFERS");
}

#ifndef _WIN32
// 3. Out-of-order teardown death test: freeing parent while a shared child is still alive
// must abort immediately via GGML_ASSERT(ctx_children.empty()), making post-free child use impossible.
static void test_parent_freed_before_child_aborts(const char * model_path) {
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        setenv("LLAMA_SHARE_COMPUTE_BUFFERS", "1", 1);
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * m = llama_model_load_from_file(model_path, mp);
        if (!m) {
            _exit(2);
        }
        llama_context * parent = llama_init_from_model(m, make_ctx_params(nullptr));
        llama_context * child  = llama_init_from_model(m, make_ctx_params(parent));
        if (!parent || !child) {
            _exit(3);
        }
        // Illegal teardown order: parent freed while child still attached -> must SIGABRT
        llama_free(parent);
        // Should never reach here
        llama_free(child);
        llama_model_free(m);
        _exit(0);
    }
    int status = 0;
    CHECK(waitpid(pid, &status, 0) == pid);
    CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
}
#endif

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 2;
    }
    const char * model_path = argv[1];

    llama_backend_init();

    // Run fork death test BEFORE loading model in parent (clean fork state).
#ifndef _WIN32
    test_parent_freed_before_child_aborts(model_path);
#endif

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    CHECK(model != nullptr);
    if (model != nullptr) {
        test_valid_teardown_order(model);
        test_killswitch_disables_sharing(model);
        llama_model_free(model);
    }

    llama_backend_free();

    std::printf("test-shared-compute-teardown: %d/%d checks passed\n", g_checks - g_failed, g_checks);
    return g_failed == 0 ? 0 : 1;
}
