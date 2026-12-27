#pragma once

#include "llama.h"

#include "ggml-cpp.h"
#include "llama-cpp.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct llama_ubatch;

// Engram graft: the n-gram lookup memory of a donor model (DeepSeek-V4.1, layer 1) read into one residual stream of
// another model by a small trained adapter. Off unless LLAMA_ENGRAM_GRAFT names a graft file, see docs/engram-graft.md.
//
// per token: last bytes of the text -> donor tokens -> 24 table rows (2 to 4 tokens, 8 heads each) -> e [6144]
//   k, v = W_key n, W_val n   n = rms_norm(e)*norm_e
//   g    = sigmoid(<rms_norm(h)*norm_h, rms_norm(k)*norm_k>/sqrt(n_embd) + bias), closed below tau
//   h   += alpha*gamma*g*v      h: one stream of the hyper-connections, before layer 1

// the end of the text as whole UTF-8 characters; the bytes of an unfinished character wait for the next token
struct llama_engram_text {
    static constexpr size_t N_MAX = 256;

    // strict: the rules of the B-Line server, else those of the PyTorch reference
    // - broken bytes are dropped and the token gets no lookup (reference: U+FFFD)
    // - a token that ends inside a character gets no lookup (reference: it repeats the lookup of the text so far)
    explicit llama_engram_text(bool strict = false) : strict(strict) {}

    void reset();

    // add the bytes of one token; false: no lookup for this token
    // a token without bytes (control token) starts a new text
    bool feed(const char * data, size_t n);

    std::string win;
    std::string pend;

private:
    bool strict;
};

struct llama_engram_graft {
    static constexpr int N_GRAM = 4;
    static constexpr int N_HEAD = 8;
    static constexpr int N_COL  = (N_GRAM - 1)*N_HEAD;
    static constexpr int N_DIM  = 256; // of one row
    static constexpr int N_SCL  = 8;   // scales of one row, one for 32 values

    struct params {
        std::string path;
        std::string path_table;        // empty: the path stored in the graft file
        float       alpha   = 1.0f;
        bool        shuffle = false;   // control: wrong rows of the same heads
        bool        bline   = false;   // text rules and gate of the B-Line server instead of the PyTorch reference
    };

    // false when the switch is off
    static bool params_from_env(params & p);

    // throws std::runtime_error when anything does not fit
    llama_engram_graft(const params & p, ggml_backend_buffer_type_t buft, int64_t n_embd, int64_t n_stream);
    ~llama_engram_graft();

    llama_engram_graft(const llama_engram_graft &) = delete;
    llama_engram_graft & operator=(const llama_engram_graft &) = delete;

    // table rows of the last tokens of a text, false if the text has no donor token
    bool hash(const std::string & text, int64_t * ids) const;

    // ask for rows ahead of read_rows(), so the SSD works on all of them in parallel; the page cache keeps the common ones
    void prefetch_rows(const int64_t * ids, size_t n) const;

    // n rows as floats, false on a read error
    bool read_rows(const int64_t * ids, size_t n, float * out) const;

    // the token of a sequence at a position, LLAMA_TOKEN_NULL if there is none
    using token_at = std::function<llama_token(llama_seq_id, llama_pos)>;

    // rows [N_COL*N_DIM, n_tokens] and keep [n_tokens] (0: no lookup) of a ubatch
    void lookup(const llama_vocab * vocab, const llama_ubatch & ubatch, const token_at & prev, float * rows, float * keep) const;

    // streams [n_stream, n_embd*n_tokens], rows [N_COL*N_DIM, n_tokens], keep [1, n_tokens]
    ggml_tensor * build(ggml_context * ctx, ggml_tensor * streams, ggml_tensor * rows, ggml_tensor * keep) const;

    // identity of everything that changes the result: graft file and table (path, size, time) and the settings; never 0
    // a chat computed with another one must not be continued
    uint64_t id = 0;

    params  par;
    int64_t n_embd;
    int64_t n_stream;

    struct {
        std::atomic<uint64_t> n_tokens{0}; // seen
        std::atomic<uint64_t> n_lookup{0}; // with a lookup
        std::atomic<uint64_t> n_error {0}; // without one after a read error
        std::atomic<uint64_t> t_hash_us{0};
        std::atomic<uint64_t> t_read_us{0};
    } mutable stats;

private:
    int32_t stream = 0;
    float   eps    = 0.0f;
    float   tau    = 0.0f;
    float   gamma  = 0.0f;
    float   bias   = 0.0f;

    int32_t                         pad = 0;   // already a compressed id
    std::vector<int32_t>            token_map; // donor token -> compressed id
    std::array<uint64_t, N_GRAM>    mult;
    std::array<int64_t,  N_COL>     prime;
    std::array<int64_t,  N_COL>     offset;

    int      fd    = -1;
    uint64_t off_w = 0;
    uint64_t off_s = 0;

    std::array<float, 256> lut_w;
    std::array<float, 256> lut_s;

    llama_model_ptr donor; // vocab only

    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    ggml_tensor * norm_e = nullptr;
    ggml_tensor * norm_h = nullptr;
    ggml_tensor * norm_k = nullptr;
    ggml_tensor * w_key  = nullptr;
    ggml_tensor * w_val  = nullptr;
    ggml_tensor * read   = nullptr; // [n_stream], 1 for the target stream
    ggml_tensor * write  = nullptr; // [1, n_stream], the same
};
