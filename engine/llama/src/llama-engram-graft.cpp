#include "llama-engram-graft.h"

#include "llama-batch.h"
#include "llama-cpp.h"
#include "llama-impl.h"

#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <stdexcept>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

//
// llama_engram_text
//

void llama_engram_text::reset() {
    win.clear();
    pend.clear();
}

bool llama_engram_text::feed(const char * data, size_t n) {
    if (n == 0 || (strict && n > N_MAX)) {
        reset();
        return false;
    }
    pend.append(data, n);

    const size_t len = pend.size();
    const auto   at  = [&](size_t i) { return (uint32_t) (uint8_t) pend[i]; };

    size_t i     = 0;
    size_t n_new = 0;
    bool   bad   = false;
    while (i < len) {
        const uint32_t b = at(i);
        const size_t   k = b < 0x80 ? 1 : (b & 0xE0) == 0xC0 ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b & 0xF8) == 0xF0 ? 4 : 0;
        if (k > 0 && i + k > len) {
            break; // unfinished
        }
        bool ok = k > 0;
        if (k > 1) {
            static constexpr uint32_t cp_min[5] = { 0, 0, 0x80, 0x800, 0x10000 };
            uint32_t cp = b & (0x7Fu >> k);
            for (size_t j = 1; j < k; ++j) {
                ok = ok && (at(i + j) & 0xC0) == 0x80;
                cp = cp << 6 | (at(i + j) & 0x3F);
            }
            ok = ok && cp >= cp_min[k] && cp <= 0x10FFFF && !(cp >= 0xD800 && cp <= 0xDFFF);
        }
        if (ok) {
            win.append(pend, i, k);
            n_new += k;
            i     += k;
        } else {
            if (!strict) {
                win += "\xEF\xBF\xBD";
            }
            bad = true;
            i  += 1;
        }
    }
    pend.erase(0, i);

    if (win.size() > N_MAX) {
        size_t cut = win.size() - N_MAX;
        while (cut < win.size() && ((uint8_t) win[cut] & 0xC0) == 0x80) {
            ++cut;
        }
        win.erase(0, cut);
    }

    return !win.empty() && !(strict && (bad || !pend.empty() || n_new == 0));
}

//
// llama_engram_graft
//

bool llama_engram_graft::params_from_env(params & p) {
    const auto str = [](const char * name) { const char * v = getenv(name); return std::string(v ? v : ""); };
    const auto on  = [&](const char * name) { return atoi(str(name).c_str()) != 0; };

    p.path = str("LLAMA_ENGRAM_GRAFT");
    if (p.path.empty()) {
        return false;
    }
    p.path_table = str("LLAMA_ENGRAM_GRAFT_TABLE");
    p.shuffle    = on("LLAMA_ENGRAM_GRAFT_SHUFFLE");
    p.bline      = on("LLAMA_ENGRAM_GRAFT_BLINE");

    const std::string alpha = str("LLAMA_ENGRAM_GRAFT_ALPHA");
    if (!alpha.empty()) {
        char * end = nullptr;
        p.alpha = strtof(alpha.c_str(), &end);
        if (*end != 0 || !std::isfinite(p.alpha) || p.alpha < 0.0f) {
            throw std::runtime_error("LLAMA_ENGRAM_GRAFT_ALPHA must be a number >= 0");
        }
    }
    return true;
}

// typed access to the metadata of the graft file, throws on a missing key or another type
struct engram_graft_meta {
    const gguf_context * gguf;

    int64_t key(const char * name, gguf_type type) const {
        const int64_t id = gguf_find_key(gguf, name);
        if (id < 0 || gguf_get_kv_type(gguf, id) != type) {
            throw std::runtime_error(format("engram graft: missing or wrong key %s", name));
        }
        return id;
    }
    uint32_t    u32(const char * name) const { return gguf_get_val_u32(gguf, key(name, GGUF_TYPE_UINT32)); }
    uint64_t    u64(const char * name) const { return gguf_get_val_u64(gguf, key(name, GGUF_TYPE_UINT64)); }
    float       f32(const char * name) const { return gguf_get_val_f32(gguf, key(name, GGUF_TYPE_FLOAT32)); }
    std::string str(const char * name) const { return gguf_get_val_str(gguf, key(name, GGUF_TYPE_STRING)); }

    template <typename T>
    std::vector<T> arr(const char * name, gguf_type type) const {
        const int64_t id = key(name, GGUF_TYPE_ARRAY);
        if (gguf_get_arr_type(gguf, id) != type) {
            throw std::runtime_error(format("engram graft: wrong array type of %s", name));
        }
        const T * data = (const T *) gguf_get_arr_data(gguf, id);
        return std::vector<T>(data, data + gguf_get_arr_n(gguf, id));
    }
};

static void engram_graft_check(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(format("engram graft: %s", what));
    }
}

static uint64_t engram_graft_id(const llama_engram_graft::params & p, const std::string & path_table) {
    uint64_t h = 14695981039346656037ull; // FNV-1a
    const auto add = [&](const void * data, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            h = (h ^ ((const uint8_t *) data)[i])*1099511628211ull;
        }
    };
    for (const std::string & path : { p.path, path_table }) {
        const uint64_t size = std::filesystem::file_size(path);
        const int64_t  time = std::filesystem::last_write_time(path).time_since_epoch().count();
        add(path.c_str(), path.size() + 1);
        add(&size, sizeof(size));
        add(&time, sizeof(time));
    }
    const uint8_t flags = (p.shuffle ? 1 : 0) | (p.bline ? 2 : 0);
    add(&p.alpha, sizeof(p.alpha));
    add(&flags,   sizeof(flags));
    return h ? h : 1;
}

llama_engram_graft::llama_engram_graft(const params & p, ggml_backend_buffer_type_t buft, int64_t n_embd, int64_t n_stream) :
        par(p), n_embd(n_embd), n_stream(n_stream) {
    ggml_context * ctx_file_raw = nullptr;
    gguf_context_ptr gguf(gguf_init_from_file(par.path.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_file_raw }));
    ggml_context_ptr ctx_file(ctx_file_raw);
    if (!gguf) {
        throw std::runtime_error(format("engram graft: cannot read %s", par.path.c_str()));
    }
    const engram_graft_meta meta = { gguf.get() };

    engram_graft_check(meta.u32("engram_graft.version") == 1, "unknown version");
    engram_graft_check(meta.u32("engram_graft.layer")   == 1, "only layer 1 is supported");
    stream = (int32_t) meta.u32("engram_graft.stream");
    eps    = meta.f32("engram_graft.eps");
    tau    = meta.f32("engram_graft.tau");
    gamma  = meta.f32("engram_graft.gamma");
    bias   = meta.f32("engram_graft.gate_bias");
    engram_graft_check(stream >= 0 && stream < n_stream, "the target stream does not exist in this model");
    engram_graft_check(eps > 0.0f && tau >= 0.0f && tau <= 1.0f && std::isfinite(gamma) && std::isfinite(bias), "bad gate constants");

    // hash
    token_map = meta.arr<int32_t>("engram_graft.token_map", GGUF_TYPE_INT32);
    pad       = (int32_t) meta.u32("engram_graft.pad_id");
    const auto m = meta.arr<uint64_t>("engram_graft.multipliers", GGUF_TYPE_UINT64);
    const auto q = meta.arr<uint64_t>("engram_graft.primes",      GGUF_TYPE_UINT64);
    const uint64_t n_rows = meta.u64("engram_graft.table.rows");
    engram_graft_check(m.size() == N_GRAM && q.size() == N_COL, "expected 4 multipliers and 24 primes");
    std::copy(m.begin(), m.end(), mult.begin());
    uint64_t sum = 0;
    for (int c = 0; c < N_COL; ++c) {
        engram_graft_check(q[c] >= 2 && q[c] <= n_rows - std::min(n_rows, sum), "the table has too few rows for the hash");
        prime[c]  = (int64_t) q[c];
        offset[c] = (int64_t) sum;
        sum += q[c];
    }

    // donor tokenizer, stored in the same file
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    donor.reset(llama_model_load_from_file(par.path.c_str(), mparams));
    engram_graft_check(donor != nullptr, "cannot load the donor tokenizer");
    engram_graft_check((size_t) llama_vocab_n_tokens(llama_model_get_vocab(donor.get())) <= token_map.size(), "the token map is too short for the donor tokenizer");

    // table
    for (int b = 0; b < 256; ++b) {
        // FP8 E4M3FN values and UE8M0 scales; the codes for NaN (and scale 0) read as 0
        const int   e = b >> 3 & 15;
        const float v = e == 0 ? ldexpf((float) (b & 7), -9) : (b & 0x7F) == 0x7F ? 0.0f : ldexpf(1.0f + (b & 7)/8.0f, e - 7);
        lut_w[b] = b & 0x80 ? -v : v;
        lut_s[b] = b == 0 || b == 255 ? 0.0f : ldexpf(1.0f, b - 127);
    }
    off_w = meta.u64("engram_graft.table.offset_weight");
    off_s = meta.u64("engram_graft.table.offset_scale");
    const std::string path_table = par.path_table.empty() ? meta.str("engram_graft.table.path") : par.path_table;
    const uint64_t    n_bytes    = meta.u64("engram_graft.table.bytes");
    engram_graft_check(n_rows <= INT64_MAX/(N_DIM + N_SCL) && off_w <= n_bytes && off_s <= n_bytes &&
            n_rows*N_DIM <= n_bytes - off_w && n_rows*N_SCL <= n_bytes - off_s, "the table does not fit its file");

    // adapter
    const auto src = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ggml_get_tensor(ctx_file.get(), name);
        if (!t || t->ne[0] != ne0 || t->ne[1] != ne1 || ggml_nelements(t) != ne0*ne1) {
            throw std::runtime_error(format("engram graft: tensor %s is missing or does not fit this model", name));
        }
        return t;
    };
    constexpr int64_t n_e = N_COL*N_DIM;
    const std::vector<std::pair<ggml_tensor *, ggml_tensor **>> tensors = {
        { src("engram_graft.norm_e.weight", n_e,    1),      &norm_e },
        { src("engram_graft.norm_h.weight", n_embd, 1),      &norm_h },
        { src("engram_graft.norm_k.weight", n_embd, 1),      &norm_k },
        { src("engram_graft.w_key.weight",  n_e,    n_embd), &w_key  },
        { src("engram_graft.w_val.weight",  n_e,    n_embd), &w_val  },
    };
    ctx.reset(ggml_init({ /*.mem_size =*/ (tensors.size() + 2)*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true }));
    engram_graft_check(ctx != nullptr, "out of memory");
    for (const auto & [t, dst] : tensors) {
        *dst = ggml_dup_tensor(ctx.get(), t);
        ggml_set_name(*dst, t->name);
    }
    read  = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_stream);
    write = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 1, n_stream);
    ggml_set_name(read,  "engram_graft.read");
    ggml_set_name(write, "engram_graft.write");
    buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    engram_graft_check(buf != nullptr, "cannot allocate the adapter");
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (const auto & [t, dst] : tensors) {
        ggml_backend_tensor_set(*dst, t->data, 0, ggml_nbytes(t));
    }
    std::vector<float> one(n_stream, 0.0f);
    one[stream] = 1.0f;
    ggml_backend_tensor_set(read,  one.data(), 0, ggml_nbytes(read));
    ggml_backend_tensor_set(write, one.data(), 0, ggml_nbytes(write));

    id = engram_graft_id(par, path_table);

#ifdef _WIN32
    throw std::runtime_error("engram graft: not supported on Windows");
#else
    // last, so that nothing after it can throw and leak it
    fd = open(path_table.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0 || (uint64_t) st.st_size != n_bytes) {
        if (fd >= 0) {
            close(fd);
        }
        throw std::runtime_error(format("engram graft: table %s is missing or not the one the graft file was made for", path_table.c_str()));
    }
#ifdef POSIX_FADV_RANDOM
    posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#endif
#endif

    LLAMA_LOG_INFO("%s: %s, table %s (%" PRIu64 " rows), stream %d, tau %.3f, gamma %.4f, alpha %.2f%s%s, %.1f MiB on %s\n", __func__,
            par.path.c_str(), path_table.c_str(), n_rows, stream, tau, gamma, par.alpha, par.bline ? ", B-Line rules" : "",
            par.shuffle ? ", SHUFFLED CONTROL" : "", ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0, ggml_backend_buft_name(buft));
}

llama_engram_graft::~llama_engram_graft() {
#ifndef _WIN32
    if (fd >= 0) {
        close(fd);
    }
#endif
    if (stats.n_tokens > 0) {
        LLAMA_LOG_INFO("%s: %" PRIu64 " tokens, %" PRIu64 " looked up, %" PRIu64 " read errors, %.1f us/token text and hash, %.1f us/token read\n", __func__,
                stats.n_tokens.load(), stats.n_lookup.load(), stats.n_error.load(),
                (double) stats.t_hash_us/stats.n_tokens, (double) stats.t_read_us/stats.n_tokens);
    }
}

bool llama_engram_graft::hash(const std::string & text, int64_t * ids) const {
    const llama_vocab * vocab = llama_model_get_vocab(donor.get());

    std::vector<llama_token> toks(text.size() + 8);
    const int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), toks.data(), (int32_t) toks.size(), false, !par.bline);
    if (n <= 0) {
        return false;
    }

    // once a token is missing or dead, every older one is too
    std::array<uint64_t, N_GRAM> t;
    bool blocked = false;
    for (int s = 0; s < N_GRAM; ++s) {
        const llama_token id = s < n ? toks[n - 1 - s] : -1;
        const int32_t     c  = id >= 0 && (size_t) id < token_map.size() ? token_map[id] : -1;
        blocked = blocked || c < 0;
        t[s] = (uint64_t) (blocked ? pad : c);
    }

    uint64_t mix = t[0]*mult[0];
    for (int s = 1; s < N_GRAM; ++s) {
        mix ^= t[s]*mult[s];
        for (int h = 0; h < N_HEAD; ++h) {
            const int c = (s - 1)*N_HEAD + h;
            // the reference takes the modulo of a signed number, with the sign of the divisor
            int64_t r = (int64_t) mix % prime[c];
            r = r < 0 ? r + prime[c] : r;
            if (par.shuffle) {
                // one to one within the head, never the same row
                r = (r + prime[c]/2 + 1) % prime[c];
            }
            ids[c] = offset[c] + r;
        }
    }
    return true;
}

void llama_engram_graft::prefetch_rows(const int64_t * ids, size_t n) const {
#ifdef POSIX_FADV_WILLNEED
    for (size_t i = 0; i < n; ++i) {
        posix_fadvise(fd, (off_t) (off_w + (uint64_t) ids[i]*N_DIM), N_DIM, POSIX_FADV_WILLNEED);
        posix_fadvise(fd, (off_t) (off_s + (uint64_t) ids[i]*N_SCL), N_SCL, POSIX_FADV_WILLNEED);
    }
#else
    GGML_UNUSED(ids); GGML_UNUSED(n);
#endif
}

bool llama_engram_graft::read_rows(const int64_t * ids, size_t n, float * out) const {
#ifdef _WIN32
    GGML_UNUSED(ids); GGML_UNUSED(n); GGML_UNUSED(out);
    return false;
#else
    uint8_t w[N_DIM];
    uint8_t s[N_SCL];
    for (size_t i = 0; i < n; ++i, out += N_DIM) {
        if (pread(fd, w, sizeof(w), (off_t) (off_w + (uint64_t) ids[i]*N_DIM)) != (ssize_t) sizeof(w) ||
            pread(fd, s, sizeof(s), (off_t) (off_s + (uint64_t) ids[i]*N_SCL)) != (ssize_t) sizeof(s)) {
            return false;
        }
        for (int j = 0; j < N_DIM; ++j) {
            out[j] = lut_w[w[j]]*lut_s[s[j/(N_DIM/N_SCL)]];
        }
    }
    return true;
#endif
}

void llama_engram_graft::lookup(const llama_vocab * vocab, const llama_ubatch & ubatch, const token_at & prev, float * rows, float * keep) const {
    constexpr size_t n_e = N_COL*N_DIM;

    const int64_t t0 = ggml_time_us();

    std::string piece;
    const auto get_piece = [&](llama_token tok) {
        piece.resize(64);
        int32_t n = llama_token_to_piece(vocab, tok, &piece[0], (int32_t) piece.size(), 0, false);
        if (n < 0) {
            piece.resize(-n);
            n = llama_token_to_piece(vocab, tok, &piece[0], (int32_t) piece.size(), 0, false);
        }
        piece.resize(std::max(n, 0));
    };

    struct seq_text {
        llama_engram_text text;
        llama_pos         last;
    };
    std::map<llama_seq_id, seq_text> texts;

    std::vector<int64_t>  ids;
    std::vector<uint32_t> active;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        keep[i] = 0.0f;
        if (!ubatch.token || (ubatch.is_mixed() && ubatch.type[i])) {
            continue; // an image or audio embedding has no text
        }
        // the text of a sequence comes from the KV cells, so it follows every edit, restore and rollback of the cache
        const llama_seq_id seq = ubatch.seq_id[i][0];
        const llama_pos    pos = ubatch.pos[i];
        auto it = texts.find(seq);
        if (it == texts.end() || it->second.last != pos - 1) {
            llama_engram_text text(par.bline);
            std::vector<std::string> hist;
            size_t n_bytes = 0;
            // twice the window: the first piece can start inside a character, what that leaves is cut off again
            for (llama_pos p = pos - 1; p >= 0 && n_bytes < 2*llama_engram_text::N_MAX; --p) {
                const llama_token tok = prev(seq, p);
                if (tok < 0) {
                    break;
                }
                get_piece(tok);
                if (piece.empty()) {
                    break; // control token
                }
                hist.push_back(piece);
                n_bytes += piece.size();
            }
            for (auto h = hist.rbegin(); h != hist.rend(); ++h) {
                text.feed(h->data(), h->size());
            }
            it = texts.insert_or_assign(seq, seq_text { std::move(text), pos - 1 }).first;
        }
        it->second.last = pos;

        get_piece(ubatch.token[i]);
        ids.resize((active.size() + 1)*N_COL);
        if (it->second.text.feed(piece.data(), piece.size()) && hash(it->second.text.win, &ids[active.size()*N_COL])) {
            active.push_back(i);
        }
    }

    const int64_t t1 = ggml_time_us();

    std::fill(rows, rows + (size_t) ubatch.n_tokens*n_e, 0.0f);
    prefetch_rows(ids.data(), active.size()*N_COL);
    for (size_t a = 0; a < active.size(); ++a) {
        float * dst = rows + active[a]*n_e;
        if (read_rows(&ids[a*N_COL], N_COL, dst)) {
            keep[active[a]] = 1.0f;
        } else {
            // the model goes on without the memory for this token
            std::fill(dst, dst + n_e, 0.0f);
            if (stats.n_error++ == 0) {
                LLAMA_LOG_ERROR("%s: cannot read the engram table, tokens go without a lookup\n", __func__);
            }
        }
    }

    stats.n_tokens  += ubatch.n_tokens;
    stats.n_lookup  += active.size();
    stats.t_hash_us += t1 - t0;
    stats.t_read_us += ggml_time_us() - t1;
}

ggml_tensor * llama_engram_graft::build(ggml_context * ctx0, ggml_tensor * streams, ggml_tensor * rows, ggml_tensor * keep) const {
    const int64_t n_tokens = rows->ne[1];
    GGML_ASSERT(streams->ne[0] == n_stream && streams->ne[1] == n_embd*n_tokens);

    ggml_tensor * e = ggml_mul(ctx0, ggml_rms_norm(ctx0, rows, eps), norm_e);
    ggml_tensor * k = ggml_mul_mat(ctx0, w_key, e);
    ggml_tensor * v = ggml_mul_mat(ctx0, w_val, e);
    ggml_tensor * h = ggml_reshape_2d(ctx0, ggml_mul_mat(ctx0, read, streams), n_embd, n_tokens);
    ggml_set_name(h, "engram_graft_h");

    ggml_tensor * hn = ggml_mul(ctx0, ggml_rms_norm(ctx0, h, eps), norm_h);
    ggml_tensor * kn = ggml_mul(ctx0, ggml_rms_norm(ctx0, k, eps), norm_k);
    ggml_tensor * z  = ggml_scale_bias(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, hn, kn)), 1.0f/sqrtf((float) n_embd), bias);
    ggml_tensor * g  = ggml_sigmoid(ctx0, z);
    if (par.bline) {
        g = ggml_relu(ctx0, ggml_scale_bias(ctx0, g, 1.0f, -tau));   // max(0, g - tau)
    } else {
        ggml_tensor * below = ggml_step(ctx0, ggml_scale_bias(ctx0, g, -1.0f, tau));
        g = ggml_mul(ctx0, g, ggml_scale_bias(ctx0, below, -1.0f, 1.0f)); // g >= tau ? g : 0
    }
    g = ggml_mul(ctx0, g, keep);
    ggml_set_name(g, "engram_graft_gate");

    ggml_tensor * d = ggml_mul(ctx0, v, ggml_scale(ctx0, g, par.alpha*gamma));
    ggml_set_name(d, "engram_graft_delta");
    return ggml_add(ctx0, streams, ggml_mul_mat(ctx0, write, ggml_reshape_2d(ctx0, d, 1, n_embd*n_tokens)));
}
