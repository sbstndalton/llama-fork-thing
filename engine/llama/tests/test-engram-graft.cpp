// Engram graft (docs/engram-graft.md)
//   no arguments:               the text window, on its own
//   ref DIR [bline] [shuffle]:  hash, rows, gate and result for the tokens in DIR, for tests/engram-graft/check.py

#include "../src/llama-engram-graft.h"

#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static int n_fail = 0;

static void check(bool ok, const char * what) {
    printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    n_fail += !ok;
}

static void test_text() {
    const std::string euro = "\xE2\x82\xAC";
    const std::string fffd = "\xEF\xBF\xBD";
    for (bool strict : { false, true }) {
        printf("%s\n", strict ? "B-Line rules" : "reference rules");
        llama_engram_text t(strict);
        check(t.feed("ab", 2) && t.win == "ab", "plain text");
        check(t.feed(euro.data(), 2) == !strict && t.win == "ab" && t.pend.size() == 2, "unfinished character waits");
        check(t.feed(euro.data() + 2, 1) && t.win == "ab" + euro && t.pend.empty(), "and is added when complete");
        check(t.feed("\x82x", 2) == !strict && t.win == "ab" + euro + (strict ? "" : fffd) + "x", "stray byte");
        check(!t.feed("", 0) && t.win.empty(), "control token starts a new text");
        check(t.feed("\xED\xA0\x80", 3) == !strict && t.win == (strict ? "" : fffd + fffd + fffd), "surrogate");

        t.reset();
        for (int i = 0; i < 100; ++i) {
            t.feed(euro.data(), 3);
        }
        check(t.win.size() == 255 && t.win.compare(0, 3, euro) == 0, "the window is cut between characters");
    }
}

template <typename T>
static std::vector<T> load(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("cannot read " + path);
    }
    std::vector<T> v((size_t) f.tellg()/sizeof(T));
    f.seekg(0);
    f.read((char *) v.data(), v.size()*sizeof(T));
    return v;
}

template <typename T>
static void save(const std::string & path, const std::vector<T> & v) {
    std::ofstream(path, std::ios::binary).write((const char *) v.data(), v.size()*sizeof(T));
}

static int run_ref(const std::string & dir, bool bline, bool shuffle) {
    llama_engram_graft::params p;
    p.path    = dir + "/graft.gguf";
    p.bline   = bline;
    p.shuffle = shuffle;

    const auto lens    = load<int32_t>(dir + "/token_len.bin");
    const auto bytes   = load<char>   (dir + "/token_bytes.bin");
    auto       streams = load<float>  (dir + "/streams.bin"); // [n_stream, n_embd, n_tokens]

    const int64_t n_tokens = lens.size();
    const int64_t n_stream = 3;
    const int64_t n_embd   = streams.size()/n_stream/n_tokens;
    const int64_t n_col    = llama_engram_graft::N_COL;
    const int64_t n_dim    = llama_engram_graft::N_DIM;

    const llama_engram_graft graft(p, ggml_backend_cpu_buffer_type(), n_embd, n_stream);

    std::string          wins;
    std::vector<int64_t> ids (n_tokens*n_col, -1);
    std::vector<float>   rows(n_tokens*n_col*n_dim, 0.0f);
    std::vector<float>   keep(n_tokens, 0.0f);
    llama_engram_text    text(bline);
    for (int64_t i = 0, off = 0; i < n_tokens; off += lens[i++]) {
        const bool ok = text.feed(bytes.data() + off, lens[i]);
        wins += text.win + '\0';
        if (ok && graft.hash(text.win, &ids[i*n_col])) {
            keep[i] = 1.0f;
            if (!graft.read_rows(&ids[i*n_col], n_col, &rows[i*n_col*n_dim])) {
                throw std::runtime_error("read error");
            }
        }
    }

    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true }));
    ggml_tensor * t_streams = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_stream, n_embd*n_tokens);
    ggml_tensor * t_rows    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_col*n_dim, n_tokens);
    ggml_tensor * t_keep    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1, n_tokens);
    ggml_tensor * out       = graft.build(ctx.get(), t_streams, t_rows, t_keep);
    ggml_cgraph * gf        = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);

    ggml_backend_ptr        cpu(ggml_backend_cpu_init());
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu.get()));
    ggml_backend_tensor_set(t_streams, streams.data(), 0, ggml_nbytes(t_streams));
    ggml_backend_tensor_set(t_rows,    rows.data(),    0, ggml_nbytes(t_rows));
    ggml_backend_tensor_set(t_keep,    keep.data(),    0, ggml_nbytes(t_keep));
    ggml_backend_cpu_set_n_threads(cpu.get(), 8);
    if (ggml_backend_graph_compute(cpu.get(), gf) != GGML_STATUS_SUCCESS) {
        throw std::runtime_error("compute failed");
    }

    const auto get = [&](const char * name) {
        ggml_tensor * t = ggml_graph_get_tensor(gf, name);
        std::vector<float> v(ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
        return v;
    };
    ggml_backend_tensor_get(out, streams.data(), 0, ggml_nbytes(out));
    save(dir + "/out_win.bin",     std::vector<char>(wins.begin(), wins.end()));
    save(dir + "/out_ids.bin",     ids);
    save(dir + "/out_rows.bin",    rows);
    save(dir + "/out_keep.bin",    keep);
    save(dir + "/out_gate.bin",    get("engram_graft_gate"));
    save(dir + "/out_delta.bin",   get("engram_graft_delta"));
    save(dir + "/out_streams.bin", streams);
    printf("ref: %d tokens, width %d\n", (int) n_tokens, (int) n_embd);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc > 2 && strcmp(argv[1], "ref") == 0) {
        bool bline   = false;
        bool shuffle = false;
        for (int i = 3; i < argc; ++i) {
            bline   = bline   || strcmp(argv[i], "bline")   == 0;
            shuffle = shuffle || strcmp(argv[i], "shuffle") == 0;
        }
        try {
            return run_ref(argv[2], bline, shuffle);
        } catch (const std::exception & e) {
            fprintf(stderr, "error: %s\n", e.what());
            return 1;
        }
    }
    test_text();
    printf("%d failed\n", n_fail);
    return n_fail > 0;
}
