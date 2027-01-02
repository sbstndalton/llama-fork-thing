#include "server-slot-sched.h"

#include "common.h"
#include "file-lock.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <regex>

static constexpr float   SLOT_SIM_MIN_KEEP_RATIO   = 0.25f;
static constexpr size_t  CACHE_PROBATION_MAX_TOKS  = 4096;
static constexpr size_t  CACHE_PROTECT_MIN_TOKS    = 16384;
static constexpr size_t  CACHE_PROBATION_SLICE_PCT = 15;

static int slot_token_tier(int32_t n_tokens) {
    if (n_tokens <= 0) {
        return 0;
    }
    if ((size_t) n_tokens <= CACHE_PROBATION_MAX_TOKS) {
        return 1;
    }
    if ((size_t) n_tokens <= CACHE_PROTECT_MIN_TOKS) {
        return 2;
    }
    return 3;
}

static bool disk_entry_is_protected(const server_prompt_cache_disk_entry & entry) {
    return entry.promoted || entry.tokens.size() > CACHE_PROTECT_MIN_TOKS;
}

static bool disk_entry_is_small_probation(const server_prompt_cache_disk_entry & entry) {
    return !entry.promoted && entry.tokens.size() <= CACHE_PROBATION_MAX_TOKS;
}

static bool cache_state_is_protected(const server_prompt_cache_state & state) {
    return state.promoted || (size_t) state.prompt.n_tokens() > CACHE_PROTECT_MIN_TOKS;
}

static size_t sat_add(size_t a, size_t b) {
    return a > SIZE_MAX - b ? SIZE_MAX : a + b;
}

static bool is_obsolete_disk_prefix(const server_prompt_cache_disk_entry & entry, const server_tokens & tokens) {
    const size_t n_cur = entry.tokens.size();
    return 0 < n_cur && n_cur < tokens.size() && tokens.get_common_prefix(entry.tokens) == n_cur;
}

static std::list<std::shared_ptr<const common_prompt_checkpoint>>::iterator find_tightest_interior_ckpt(
        std::list<std::shared_ptr<const common_prompt_checkpoint>> & ckpts, size_t min_keep) {
    if (ckpts.size() <= min_keep) {
        return ckpts.end();
    }
    // protect the oldest checkpoint; protect newest two when min_keep >= 3, else newest one
    const size_t n_protect_tail = min_keep >= 3 ? 2 : 1;
    const auto it_end = std::prev(ckpts.end(), n_protect_tail);
    auto best_ckpt = ckpts.end();
    int64_t best_span = 0;
    for (auto c = std::next(ckpts.begin()); c != it_end; ++c) {
        const int64_t span = (*std::next(c))->n_tokens - (*std::prev(c))->n_tokens;
        if (best_ckpt == ckpts.end() || span < best_span) {
            best_ckpt = c;
            best_span = span;
        }
    }
    return best_ckpt;
}

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache_disk
//

namespace fs = std::filesystem;

static const char * FILE_EXT     = ".cache";
static const char * FILE_EXT_TMP = ".tmp";

// of any compat id, other files in the directory are left alone
static const std::regex re_file_name("[0-9a-f]{16}-[0-9a-f]{32}\\.cache");
static const std::regex re_file_name_tmp("[0-9a-f]{16}-[0-9a-f]{32}\\.cache\\.tmp");

struct server_cache_disk_header {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 2; // to be increased when the file format changes

    uint64_t n_tokens      = 0;
    uint64_t n_checkpoints = 0;

    // in bytes
    uint64_t size_tokens      = 0; // server_tokens::serialize()
    uint64_t size_main        = 0;
    uint64_t size_drft        = 0;
    uint64_t size_checkpoints = 0; // headers included
};
static_assert(sizeof(server_cache_disk_header) == 56, "unexpected header size");

struct server_cache_disk_checkpoint {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;

    // in bytes
    uint64_t size_tgt  = 0;
    uint64_t size_dft  = 0;
    uint64_t size_spec = 0;
};
static_assert(sizeof(server_cache_disk_checkpoint) == 40, "unexpected checkpoint header size");

static std::string make_name(const std::string & compat, const server_tokens::prompt_hash & hash) {
    static const char hex[] = "0123456789abcdef";

    // half of the hash is enough for a file name
    std::string res = compat + "-";
    for (size_t i = 0; i < hash.size() / 2; i++) {
        res += hex[hash[i] >> 4];
        res += hex[hash[i] & 0xf];
    }
    return res + FILE_EXT;
}

static void read_bytes(std::ifstream & in, void * data, size_t size) {
    in.read((char *) data, size);
    if (in.bad() || !in.is_open()) {
        throw std::ios_base::failure("cannot read cache file");
    }
    if (!in.good()) {
        throw std::runtime_error("unexpected end of file");
    }
}

static void consume_bytes(uint64_t & remaining, uint64_t size) {
    if (size > remaining) {
        throw std::runtime_error("invalid cache file size");
    }
    remaining -= size;
}

static void write_bytes(std::ofstream & out, const void * data, size_t size) {
    out.write((const char *) data, size);
}

// reads the header and the tokens, the stream is left at the start of the state
static server_cache_disk_header read_header(std::ifstream & in, const std::string & compat, bool has_mtmd, server_prompt_cache_disk_entry & entry) {
    server_cache_disk_header header;
    read_bytes(in, &header, sizeof(header));

    if (header.magic != server_cache_disk_header().magic || header.version != server_cache_disk_header().version) {
        throw std::runtime_error("unsupported file version");
    }

    uint64_t remaining = entry.size;
    consume_bytes(remaining, sizeof(header));
    consume_bytes(remaining, header.size_tokens);
    consume_bytes(remaining, header.size_main);
    consume_bytes(remaining, header.size_drft);
    if (header.size_tokens % sizeof(llama_token) != 0 || header.size_checkpoints != remaining ||
            header.n_checkpoints > remaining / sizeof(server_cache_disk_checkpoint)) {
        throw std::runtime_error("invalid header");
    }

    llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
    read_bytes(in, tokens_data.data(), header.size_tokens);

    entry.tokens = server_tokens::deserialize(tokens_data, has_mtmd);

    if (entry.tokens.size() != header.n_tokens || make_name(compat, entry.tokens.get_hash()) != entry.name) {
        throw std::runtime_error("the tokens do not match the file name");
    }

    return header;
}

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd)
        : dir(dir), compat(compat), limit_size(limit_size), has_mtmd(has_mtmd), lock_path((this->dir / ".lock").string()) {
    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return;
    }
    refresh();

    const size_t n_usable = std::count_if(entries.begin(), entries.end(), [](const auto & entry) {
        return !entry.tokens.empty();
    });

    SRV_INF("disk prompt cache '%s': %zu prompts, %zu other files, %.3f MiB (limit: %.3f MiB)\n",
            this->dir.string().c_str(), n_usable, entries.size() - n_usable, size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
}

void server_prompt_cache_disk::refresh() {
    entry_list known = std::move(entries);
    entries.clear();

    std::error_code ec;
    for (const auto & file : fs::directory_iterator(dir, ec)) {
        if (!file.is_regular_file(ec)) {
            continue;
        }

        const std::string name = file.path().filename().string();

        // a file is written under the lock, so this one was left by a server that was killed
        if (std::regex_match(name, re_file_name_tmp)) {
            fs::remove(file.path(), ec);
            continue;
        }

        if (!std::regex_match(name, re_file_name)) {
            continue;
        }

        const auto size_file = file.file_size(ec);
        if (ec || size_file > SIZE_MAX) {
            continue;
        }

        server_prompt_cache_disk_entry entry;
        entry.name   = name;
        entry.size   = size_file;
        entry.t_used = file.last_write_time(ec);

        if (string_starts_with(name, compat + "-")) {
            const auto it = std::find_if(known.begin(), known.end(), [&entry](const auto & cur) {
                return cur.name == entry.name && cur.size == entry.size;
            });

            if (it != known.end() && !it->tokens.empty()) {
                // the header of a known file is not read again
                entry.tokens   = std::move(it->tokens);
                entry.promoted = it->promoted;
                known.erase(it);
            } else {
                try {
                    std::ifstream in(file.path(), std::ios::binary);
                    read_header(in, compat, has_mtmd, entry);
                } catch (const std::ios_base::failure & e) {
                    SRV_WRN("skipping '%s': %s\n", name.c_str(), e.what());
                } catch (const std::bad_alloc & e) {
                    SRV_ERR("failed to allocate memory for '%s': %s\n", name.c_str(), e.what());
                    entry.tokens.clear();
                } catch (const std::exception & e) {
                    SRV_WRN("removing '%s': %s\n", name.c_str(), e.what());
                    fs::remove(file.path(), ec);
                    continue;
                }
            }
        }

        entries.push_back(std::move(entry));
    }

    entries.sort([](const auto & a, const auto & b) {
        return a.t_used < b.t_used;
    });
    dir_mtime = fs::last_write_time(dir, ec);
}

size_t server_prompt_cache_disk::size() const {
    size_t res = 0;

    for (const auto & entry : entries) {
        res += entry.size;
    }

    return res;
}

server_prompt_cache_disk_stats server_prompt_cache_disk::get_stats() const {
    server_prompt_cache_disk_stats res = stats;
    res.n_files = entries.size();
    res.size    = size();
    return res;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::remove(entry_list::iterator it) {
    std::error_code ec;
    fs::remove(dir / it->name, ec);

    return entries.erase(it);
}

void server_prompt_cache_disk::touch(entry_list::iterator it) {
    std::error_code ec;
    it->t_used   = fs::file_time_type::clock::now();
    it->promoted = true;
    fs::last_write_time(dir / it->name, it->t_used, ec);

    entries.splice(entries.end(), entries, it);
}

// tool calls can put the last user message several tasks back
static std::vector<std::shared_ptr<const common_prompt_checkpoint>> select_checkpoints(const server_prompt & prompt) {
    std::vector<std::shared_ptr<const common_prompt_checkpoint>> res;
    if (prompt.checkpoints.empty()) {
        return res;
    }

    // not created by a task, e.g. loaded from a file: nothing is known about them
    const int id_task = prompt.checkpoints.back()->id_task;
    if (id_task == -1) {
        return { prompt.checkpoints.begin(), prompt.checkpoints.end() };
    }

    const common_prompt_checkpoint * ckpt_system = nullptr;
    const common_prompt_checkpoint * ckpt_user   = nullptr;
    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->n_tokens <= prompt.n_system) {
            ckpt_system = ckpt.get();
        }
        if (ckpt->n_tokens <= prompt.last_user_pos) {
            ckpt_user = ckpt.get();
        }
    }

    for (const auto & ckpt : prompt.checkpoints) {
        if (ckpt->id_task == id_task || ckpt.get() == ckpt_system || ckpt.get() == ckpt_user) {
            res.push_back(ckpt);
        }
    }

    return res;
}

bool server_prompt_cache_disk::save(const server_prompt_cache_state & state) {
    const auto & tokens = state.prompt.tokens;

    if (tokens.empty() || state.data.main.empty()) {
        return false;
    }
    if (!are_lora_equal(state.prompt.lora, lora)) {
        stats.n_skips_lora++;
        return false;
    }
    if (tokens.size() < (size_t) min_tokens) {
        stats.n_skips_min_tokens++;
        return false;
    }

    const auto checkpoints = select_checkpoints(state.prompt);
    const std::string name = make_name(compat, tokens.get_hash());

    std::vector<char> tokens_data;
    try {
        tokens_data = tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("failed to serialize the prompt: %s\n", e.what());
        return false;
    }

    server_cache_disk_header header;
    header.n_tokens      = tokens.size();
    header.n_checkpoints = checkpoints.size();
    header.size_tokens   = tokens_data.size();
    header.size_main     = state.data.main.size();
    header.size_drft     = state.data.drft.size();

    for (const auto & ckpt : checkpoints) {
        header.size_checkpoints += sizeof(server_cache_disk_checkpoint) + ckpt->data_tgt.size() + ckpt->data_dft.size() + ckpt->data_spec.size();
    }

    const size_t size_file = sizeof(header) + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints;

    if (limit_size > 0 && size_file > limit_size) {
        stats.n_skips_quota++;
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->name == name) {
            SRV_TRC(" - prompt is already on disk, '%s'\n", name.c_str());
            touch(it);
            return true;
        }
    }

    // Do not let a burst of first-touch short prompts evict protected (> 16K or promoted) entries.
    // Inherit promoted from state.promoted or any obsolete disk prefix being replaced by this turn.
    bool inherited_promoted = state.promoted || state.prompt.promoted;
    for (const auto & cur : entries) {
        if (is_obsolete_disk_prefix(cur, tokens) && cur.promoted) {
            inherited_promoted = true;
            break;
        }
    }
    const bool incoming_is_small_probation = !inherited_promoted && tokens.size() <= CACHE_PROBATION_MAX_TOKS;
    if (limit_size > 0 && incoming_is_small_probation) {
        size_t bytes_protected = 0;
        for (const auto & cur : entries) {
            if (!is_obsolete_disk_prefix(cur, tokens) && disk_entry_is_protected(cur)) {
                bytes_protected = sat_add(bytes_protected, cur.size);
            }
        }
        if (bytes_protected > 0 && bytes_protected > limit_size - size_file) {
            stats.n_skips_quota++;
            SRV_TRC(" - skipping first-touch short prompt (%zu tokens, %.3f MiB) to protect disk cache entries\n",
                    tokens.size(), size_file / (1024.0 * 1024.0));
            return false;
        }
    }

    const int64_t t_start = ggml_time_us();

    const fs::path path     = dir / name;
    const fs::path path_tmp = dir / (name + FILE_EXT_TMP);

    std::error_code ec;
    {
        std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);

        write_bytes(out, &header, sizeof(header));
        write_bytes(out, tokens_data.data(), tokens_data.size());
        write_bytes(out, state.data.main.data(), state.data.main.size());
        write_bytes(out, state.data.drft.data(), state.data.drft.size());

        for (const auto & ckpt : checkpoints) {
            server_cache_disk_checkpoint ckpt_header;
            ckpt_header.n_tokens  = ckpt->n_tokens;
            ckpt_header.pos_min   = ckpt->pos_min;
            ckpt_header.pos_max   = ckpt->pos_max;
            ckpt_header.size_tgt  = ckpt->data_tgt.size();
            ckpt_header.size_dft  = ckpt->data_dft.size();
            ckpt_header.size_spec = ckpt->data_spec.size();

            write_bytes(out, &ckpt_header, sizeof(ckpt_header));
            write_bytes(out, ckpt->data_tgt.data(), ckpt->data_tgt.size());
            write_bytes(out, ckpt->data_dft.data(), ckpt->data_dft.size());
            write_bytes(out, ckpt->data_spec.data(), ckpt->data_spec.size());
        }

        out.close();
        if (!out.good()) {
            SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    // a reader never sees a half written file
    fs::rename(path_tmp, path, ec);
    if (ec) {
        SRV_ERR("failed to rename '%s': %s\n", path_tmp.string().c_str(), ec.message().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    server_prompt_cache_disk_entry entry;
    entry.name   = name;
    entry.size   = size_file;
    entry.t_used = fs::last_write_time(path, ec);

    // same as what refresh() reads from the file, a clone would also copy the media data
    llama_tokens packed(tokens_data.size() / sizeof(llama_token));
    memcpy(packed.data(), tokens_data.data(), tokens_data.size());
    entry.tokens = server_tokens::deserialize(packed, has_mtmd);

    for (auto it = entries.begin(); it != entries.end();) {
        if (is_obsolete_disk_prefix(*it, tokens)) {
            SRV_TRC(" - removing obsolete prompt with length %zu from disk, '%s'\n", it->tokens.size(), it->name.c_str());
            inherited_promoted = inherited_promoted || it->promoted;
            it = remove(it);
        } else {
            ++it;
        }
    }
    entry.promoted = inherited_promoted;

    if (limit_size > 0) {
        auto pick_disk_victim = [&]() -> entry_list::iterator {
            // Pass 1: oldest un-promoted small entry (includes other-compat/unreadable entries)
            for (auto it = entries.begin(); it != entries.end(); ++it) {
                if (disk_entry_is_small_probation(*it)) {
                    return it;
                }
            }
            // Pass 2: oldest remaining un-promoted entry up to the protection threshold
            for (auto it = entries.begin(); it != entries.end(); ++it) {
                if (!disk_entry_is_protected(*it)) {
                    return it;
                }
            }
            // Pass 3: only non-probationary incoming prompts may displace protected entries
            if (!incoming_is_small_probation && !entries.empty()) {
                return entries.begin();
            }
            return entries.end();
        };

        while (!entries.empty() && size() > limit_size - size_file) {
            const auto it_victim = pick_disk_victim();
            if (it_victim == entries.end()) {
                break;
            }
            SRV_TRC(" - making room on disk, removing '%s' (%zu tokens, size = %.3f MiB)\n",
                    it_victim->name.c_str(), it_victim->tokens.size(), it_victim->size / (1024.0 * 1024.0));
            remove(it_victim);
            stats.n_evictions++;
        }
    }

    entries.push_back(std::move(entry));
    dir_mtime = fs::last_write_time(dir, ec);

    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += ggml_time_us() - t_start;

    SRV_INF("saved prompt with %zu tokens to disk, %.3f MiB, '%s'\n", tokens.size(), size_file / (1024.0 * 1024.0), name.c_str());

    return true;
}

bool server_prompt_is_better_match(size_t lcp, float f_keep, size_t lcp_best, float f_keep_best) {
    return f_keep >= 0.25f && f_keep > f_keep_best && lcp > lcp_best;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    auto   it_best       = entries.end();
    size_t n_prefix_best = n_prefix_min + min_tokens;

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        const size_t n_cur = it->tokens.size();
        if (n_cur == 0 || n_cur > n_tokens_max) {
            continue;
        }

        const size_t n_prefix_cur = tokens.get_common_prefix(it->tokens);

        if (server_prompt_is_better_match(n_prefix_cur, float(n_prefix_cur) / n_cur, n_prefix_best, f_keep_min)) {
            n_prefix_best = n_prefix_cur;
            it_best       = it;
        }
    }

    return it_best;
}

bool server_prompt_cache_disk::has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min) {
    return find(tokens, n_prefix_min, n_tokens_max, f_keep_min) != entries.end();
}

bool server_prompt_cache_disk::load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min) {
    if (find(tokens, n_prefix_min, n_tokens_max, f_keep_min) == entries.end()) {
        std::error_code ec;
        if (fs::last_write_time(dir, ec) == dir_mtime && !ec) {
            return false;
        }
    }

    common_file_lock lock(lock_path);
    if (!lock.acquire()) {
        return false;
    }
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max, f_keep_min);
    if (it == entries.end()) {
        return false;
    }

    SRV_TRC(" - found better prompt on disk with length %zu\n", it->tokens.size());

    return read(it, state);
}

bool server_prompt_cache_disk::read(entry_list::iterator it, server_prompt_cache_state & state) {
    server_prompt_cache_state res;

    const int64_t t_start = ggml_time_us();

    try {
        std::ifstream in(dir / it->name, std::ios::binary);

        server_prompt_cache_disk_entry cur;
        cur.name = it->name;
        cur.size = it->size;
        const auto header = read_header(in, compat, has_mtmd, cur);

        res.prompt.tokens = std::move(cur.tokens);

        res.data.main.resize(header.size_main);
        res.data.drft.resize(header.size_drft);
        read_bytes(in, res.data.main.data(), header.size_main);
        read_bytes(in, res.data.drft.data(), header.size_drft);

        uint64_t remaining = header.size_checkpoints;
        for (uint64_t i = 0; i < header.n_checkpoints; i++) {
            server_cache_disk_checkpoint ckpt_header;
            consume_bytes(remaining, sizeof(ckpt_header));
            read_bytes(in, &ckpt_header, sizeof(ckpt_header));
            consume_bytes(remaining, ckpt_header.size_tgt);
            consume_bytes(remaining, ckpt_header.size_dft);
            consume_bytes(remaining, ckpt_header.size_spec);

            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = ckpt_header.n_tokens;
            ckpt->pos_min  = ckpt_header.pos_min;
            ckpt->pos_max  = ckpt_header.pos_max;
            ckpt->data_tgt.resize(ckpt_header.size_tgt);
            ckpt->data_dft.resize(ckpt_header.size_dft);
            ckpt->data_spec.resize(ckpt_header.size_spec);
            read_bytes(in, ckpt->data_tgt.data(), ckpt_header.size_tgt);
            read_bytes(in, ckpt->data_dft.data(), ckpt_header.size_dft);
            read_bytes(in, ckpt->data_spec.data(), ckpt_header.size_spec);

            res.prompt.checkpoints.push_back(std::move(ckpt));
        }
        if (remaining != 0) {
            throw std::runtime_error("invalid checkpoint size");
        }
    } catch (const std::ios_base::failure & e) {
        SRV_WRN("skipping '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::exception & e) {
        SRV_WRN("removing '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    }

    SRV_INF("loaded prompt with %zu tokens from disk, %.3f MiB, '%s'\n", it->tokens.size(), it->size / (1024.0 * 1024.0), it->name.c_str());

    stats.n_loads++;
    stats.size_loaded += it->size;
    stats.t_load      += ggml_time_us() - t_start;

    touch(it);

    state = std::move(res);

    return true;
}

template <typename T>
static void compat_add(std::string & buf, const T & value) {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
    buf.append((const char *) &value, sizeof(value));
}

static void compat_add(std::string & buf, const std::string & value) {
    compat_add(buf, (uint64_t) value.size());
    buf += value;
}

// a file is known by its path, size and time, reading a model to hash it takes too long
static void compat_add_file(std::string & buf, const std::string & path) {
    std::error_code ec;
    compat_add(buf, path);
    compat_add(buf, (uint64_t) (path.empty() ? 0 : fs::file_size(path, ec)));
    compat_add(buf, (int64_t)  (path.empty() ? 0 : fs::last_write_time(path, ec).time_since_epoch().count()));
}

// a split model is loaded from all of its files, params only has the first one
static void compat_add_model(std::string & buf, const std::string & path) {
    compat_add_file(buf, path);

    static const std::regex re("(.*)-(\\d{5})-of-(\\d{5})\\.gguf");
    std::smatch match;
    if (!std::regex_match(path, match, re)) {
        return;
    }
    const int n_split = std::stoi(match[3]);
    for (int i = 1; i <= n_split; i++) {
        compat_add_file(buf, string_format("%s-%05d-of-%05d.gguf", match[1].str().c_str(), i, n_split));
    }
}

std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft) {
    std::string buf;

    compat_add(buf, id_tgt);
    compat_add_model(buf, params.model.path);
    compat_add_file(buf, params.mmproj.path);
    compat_add_model(buf, params.speculative.draft.mparams.path);
    compat_add(buf, (uint8_t) id_dft.has_value());
    if (id_dft) {
        compat_add(buf, *id_dft);
        compat_add(buf, (uint64_t) params.speculative.types.size());
        for (const auto type : params.speculative.types) {
            compat_add(buf, (int32_t) type);
        }
    }

    for (const auto & lora : params.lora_adapters) {
        compat_add_file(buf, lora.path);
        compat_add(buf, lora.scale);
    }

    for (const auto & cvec : params.control_vectors) {
        compat_add_file(buf, cvec.fname);
        compat_add(buf, cvec.strength);
    }
    compat_add(buf, params.control_vector_layer_start);
    compat_add(buf, params.control_vector_layer_end);

    compat_add(buf, (uint8_t) params.swa_full);

    return hash_sha256_hex(buf.data(), buf.size()).substr(0, 16);
}

//
// server_prompt_cache
//

bool are_loop_equal(int32_t d1, float o1, int32_t d2, float o2) {
    return d1 == d2 && std::fabs(o1 - o2) <= 1e-6f;
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::external_size() const {
    return external_bytes ? external_bytes() : 0;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() &&
                are_lora_equal(it->prompt.lora, prompt.lora) &&
                are_loop_equal(it->prompt.loop_depth, it->prompt.loop_cd_omega, prompt.loop_depth, prompt.loop_cd_omega)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size = sat_add(checkpoints_size, ckpt->size());
    }

    const bool base_over_limit = limit_size > 0 &&
            (state_size_tgt > limit_size || state_size_dft > limit_size - state_size_tgt);
    size_t state_size_new = sat_add(sat_add(state_size_tgt, state_size_dft), checkpoints_size);

    server_prompt prompt_trimmed;
    const server_prompt * prompt_to_store = &prompt;

    // If only checkpoints push an incoming prompt over limit_size, trim tightest interior
    // checkpoints on a copy (down to oldest + newest two, then oldest + newest) before giving up.
    if (limit_size > 0 && !base_over_limit && prompt.checkpoints.size() > 2 &&
            (checkpoints_size > limit_size - (state_size_tgt + state_size_dft))) {
        prompt_trimmed = prompt.clone();
        size_t n_incoming_trimmed     = 0;
        size_t bytes_incoming_trimmed = 0;
        while (state_size_new > limit_size) {
            auto it_ckpt = find_tightest_interior_ckpt(prompt_trimmed.checkpoints, 3);
            if (it_ckpt == prompt_trimmed.checkpoints.end()) {
                it_ckpt = find_tightest_interior_ckpt(prompt_trimmed.checkpoints, 2);
            }
            if (it_ckpt == prompt_trimmed.checkpoints.end()) {
                break;
            }
            const size_t freed = (*it_ckpt)->size();
            prompt_trimmed.checkpoints.erase(it_ckpt);
            state_size_new         -= freed;
            bytes_incoming_trimmed += freed;
            n_incoming_trimmed++;
        }
        if (n_incoming_trimmed > 0) {
            SRV_TRC(" - trimmed %zu incoming context checkpoint(s) (%.3f MiB) to fit cache limit\n",
                    n_incoming_trimmed, bytes_incoming_trimmed / (1024.0 * 1024.0));
        }
        prompt_to_store = &prompt_trimmed;
    }

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && (base_over_limit || state_size_new > limit_size)) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    auto is_obsolete_ram_prefix = [&](const server_prompt_cache_state & s) {
        const int len = s.prompt.tokens.get_common_prefix(prompt.tokens);
        return len == (int) s.prompt.tokens.size() &&
                are_lora_equal(s.prompt.lora, prompt.lora) &&
                are_loop_equal(s.prompt.loop_depth, s.prompt.loop_cd_omega, prompt.loop_depth, prompt.loop_cd_omega);
    };

    // Read-only pass: determine inherited promoted bit before deciding admission so a rejected
    // prompt never destroys previously cached obsolete prefixes.
    bool inherited_promoted = prompt.promoted;
    for (const auto & s : states) {
        if (is_obsolete_ram_prefix(s) && (s.promoted || s.prompt.promoted)) {
            inherited_promoted = true;
            break;
        }
    }

    // Protect existing long (> 16K) or promoted conversations from being displaced by a first-touch short entry
    const bool incoming_is_probationary = !inherited_promoted && (size_t) prompt_to_store->n_tokens() <= CACHE_PROTECT_MIN_TOKS;
    if (limit_size > 0 && incoming_is_probationary) {
        size_t protected_bytes = 0;
        for (const auto & s : states) {
            if (cache_state_is_protected(s)) {
                protected_bytes = sat_add(protected_bytes, s.size());
            }
        }
        if (protected_bytes > 0 && state_size_new > limit_size - std::min(limit_size, protected_bytes)) {
            SRV_TRC(" - skipping first-touch probationary prompt (%d tokens, %.3f MiB) to protect cached conversations\n",
                    prompt_to_store->n_tokens(), state_size_new / (1024.0 * 1024.0));
            return nullptr;
        }
    }

    // Admitted: now remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        if (is_obsolete_ram_prefix(*it)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", it->prompt.n_tokens());

            inherited_promoted = inherited_promoted || it->promoted || it->prompt.promoted;
            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        size_t n_trimmed     = 0;
        size_t bytes_trimmed = 0;
        while (size() + state_size_new > limit_size && evict("making room for prompt cache entry", true, &n_trimmed, &bytes_trimmed)) {}
        if (n_trimmed > 0) {
            SRV_TRC(" - trimmed %zu context checkpoint(s) (%.3f MiB)\n", n_trimmed, bytes_trimmed / (1024.0 * 1024.0));
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ prompt_to_store == &prompt_trimmed ? std::move(prompt_trimmed) : prompt.clone(),
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    states.back().promoted        = inherited_promoted;
    states.back().prompt.promoted = inherited_promoted;
    states.back().priority        = age + get_value(states.back());

    return &states.back();
}

void server_prompt_cache::save_to_disk(const server_prompt_cache_state & state) {
    if (disk) {
        disk->save(state);
    }
}

void server_prompt_cache::flush_to_disk() {
    for (const auto & state : states) {
        save_to_disk(state);
    }
}

void server_prompt_cache::drop_leftovers(const server_prompt_cache_state & state) {
    for (auto it = states.begin(); it != states.end();) {
        const int n_tokens = it->prompt.n_tokens();
        const int n_rest   = n_tokens - (int) it->prompt.tokens.get_common_prefix(state.prompt.tokens);
        if (&*it != &state && it->leftover && n_rest <= std::min(n_tokens / 4, 16384)) {
            SRV_TRC(" - removing an older copy of the same conversation with %d tokens\n", n_tokens);
            it = states.erase(it);
        } else {
            ++it;
        }
    }
}

double server_prompt_cache::get_value(const server_prompt_cache_state & state) {
    const double n_tokens = state.prompt.n_tokens();
    return n_tokens * n_tokens / std::max<size_t>(1, state.size());
}

bool server_prompt_cache::evict(const char * reason, bool allow_trim, size_t * n_trimmed, size_t * bytes_trimmed) {
    // Classify entries into S3-FIFO probationary (un-promoted, <= 16K) vs protected (promoted or > 16K).
    bool   has_protected      = false;
    size_t probationary_bytes = 0;
    auto   it_prob_oldest     = states.end();
    for (auto it = states.begin(); it != states.end(); ++it) {
        if (cache_state_is_protected(*it)) {
            if (&*it != keep) {
                has_protected = true;
            }
        } else {
            probationary_bytes += it->size();
            if (&*it != keep && it_prob_oldest == states.end()) {
                it_prob_oldest = it;
            }
        }
    }

    const size_t probation_cap = (limit_size / 100) * CACHE_PROBATION_SLICE_PCT +
                                 ((limit_size % 100) * CACHE_PROBATION_SLICE_PCT) / 100;
    const bool probation_over_slice = limit_size > 0 && probationary_bytes > probation_cap;

    auto evict_probationary_fifo = [&]() {
        SRV_WRN(" - %s, removing oldest probationary entry (%d tokens, size = %.3f MiB)\n",
                reason, it_prob_oldest->prompt.n_tokens(), it_prob_oldest->size() / (1024.0 * 1024.0));
        // Do not advance global `age` on probationary eviction so one-hit wonders cannot poison priorities.
        save_to_disk(*it_prob_oldest);
        if (on_evict) {
            on_evict(std::move(*it_prob_oldest));
        }
        states.erase(it_prob_oldest);
    };

    // If the probationary tier exceeds its target slice while protected entries exist, reclaim it FIFO
    // before trimming checkpoints off protected entries or invoking global GreedyDual-Size eviction.
    if (has_protected && it_prob_oldest != states.end() && probation_over_slice) {
        evict_probationary_fifo();
        return true;
    }

    if (allow_trim && trim_ckpts_min > 0) {
        const size_t min_keep = std::max<size_t>(3, (size_t) trim_ckpts_min);

        auto best_state = states.end();
        std::list<std::shared_ptr<const common_prompt_checkpoint>>::iterator best_ckpt;
        int64_t best_span = 0;

        for (auto it = states.begin(); it != states.end(); ++it) {
            auto & ckpts = it->prompt.checkpoints;
            if (&*it == keep || ckpts.size() <= min_keep) {
                continue;
            }
            // never touch the oldest or the newest two checkpoints
            const auto it_end = std::prev(ckpts.end(), 2);
            for (auto c = std::next(ckpts.begin()); c != it_end; ++c) {
                const int64_t span = (*std::next(c))->n_tokens - (*std::prev(c))->n_tokens;
                if (best_state == states.end() ||
                        span < best_span ||
                        (span == best_span && it->priority < best_state->priority)) {
                    best_state = it;
                    best_ckpt  = c;
                    best_span  = span;
                }
            }
        }

        if (best_state != states.end()) {
            const double old_val = get_value(*best_state);
            const size_t freed   = (*best_ckpt)->size();
            best_state->prompt.checkpoints.erase(best_ckpt);
            best_state->priority += get_value(*best_state) - old_val;
            if (n_trimmed) {
                (*n_trimmed)++;
            }
            if (bytes_trimmed) {
                *bytes_trimmed += freed;
            }
            return true;
        }
    }

    // Even below the slice target, evict probationary entries FIFO before protected entries
    // so an age-jump from a prior main-tier eviction can never evict an older long chat first.
    if (has_protected && it_prob_oldest != states.end()) {
        evict_probationary_fifo();
        return true;
    }

    auto it_min = states.end();
    for (auto it = states.begin(); it != states.end(); ++it) {
        // the first one of equal entries, they are sorted from old to new
        if (&*it != keep && (it_min == states.end() || it->priority < it_min->priority)) {
            it_min = it;
        }
    }
    if (it_min == states.end()) {
        return false;
    }

    SRV_WRN(" - %s, removing the cheapest entry (%d tokens, size = %.3f MiB)\n", reason, it_min->prompt.n_tokens(), it_min->size() / (1024.0 * 1024.0));

    age = std::max(age, it_min->priority);

    save_to_disk(*it_min);
    if (on_evict) {
        on_evict(std::move(*it_min));
    }
    states.erase(it_min);

    return true;
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best, int32_t loop_depth_new, float loop_cd_omega_new) const {
    // a prompt made with another lora or loop config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new) || !are_loop_equal(prompt.loop_depth, prompt.loop_cd_omega, loop_depth_new, loop_cd_omega_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size();
    float f_sim_best = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new) ||
                !are_loop_equal(it->prompt.loop_depth, it->prompt.loop_cd_omega, loop_depth_new, loop_cd_omega_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora/loop config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        if (server_prompt_is_better_match(lcp_cur, f_keep_cur, lcp, f_keep_best)) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot, int32_t loop_depth_new, float loop_cd_omega_new) const {
    int lcp = 0;
    float f_keep = -1.0f;
    if (find_better(prompt, tokens_new, lora_new, lcp, f_keep, loop_depth_new, loop_cd_omega_new) != states.cend()) {
        return true;
    }
    return disk && !lora_should_clear_cache(disk->lora, lora_new) && disk->has_better(tokens_new, lcp, n_ctx_slot, f_keep);
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot, int32_t loop_depth_new, float loop_cd_omega_new) {
    int lcp_best = 0;
    float f_keep_best = -1.0f;
    auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best, f_keep_best, loop_depth_new, loop_cd_omega_new);
    if (disk && !lora_should_clear_cache(disk->lora, lora_new)) {
        server_prompt_cache_state state;
        if (disk->load(tokens_new, lcp_best, n_ctx_slot, state, f_keep_best)) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__\n");
            state.prompt.lora     = disk->lora;
            state.promoted        = true;
            state.prompt.promoted = true;
            lcp_best = state.prompt.tokens.get_common_prefix(tokens_new);
            states.push_back(std::move(state));
            it_found = std::prev(states.cend());
        }
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        const bool has_draft_state = !it_best->data.drft.empty();
        if (has_draft_state != (ctx_dft != nullptr)) {
            SRV_WRN("%s", "cached prompt does not match the draft context, skipping\n");
            states.erase(it_best);
            return true;
        }

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (ctx_dft) {
                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        // the task can use only the start of a prompt that belongs to another conversation. do not take it away from there
        // a short rest is not worth a second copy, that is mostly the same conversation without the last answer
        const int n_tokens_cached = it_best->prompt.n_tokens();
        const int n_tokens_rest   = n_tokens_cached - lcp_best;
        if (n_tokens_rest > std::min(n_tokens_cached / 10, 8192)) {
            SRV_INF(" - the task uses %d of %d tokens, the cached prompt is kept\n", lcp_best, n_tokens_cached);
            it_best->priority        = age + get_value(*it_best);
            it_best->promoted        = true;
            it_best->prompt.promoted = true;
            drop_leftovers(*it_best);
            it_best->leftover = true;
            prompt = it_best->prompt.clone();
        } else {
            prompt = std::move(it_best->prompt);
            prompt.promoted = true;
            states.erase(it_best);
        }

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        size_t n_trimmed     = 0;
        size_t bytes_trimmed = 0;
        while (size() > limit_size && evict("cache size limit reached", true, &n_trimmed, &bytes_trimmed)) {}
        if (n_trimmed > 0) {
            SRV_TRC(" - trimmed %zu context checkpoint(s) (%.3f MiB)\n", n_trimmed, bytes_trimmed / (1024.0 * 1024.0));
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (n_tokens() > limit_tokens_cur && evict("cache token limit reached", false)) {}
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB resident, %.3f MiB queued-spill (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), external_size() / (1024.0 * 1024.0),
            limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        const int tier_a = slot_token_tier(a->prompt->n_tokens());
        const int tier_b = slot_token_tier(b->prompt->n_tokens());
        if (tier_a != tier_b) {
            return tier_a < tier_b;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache, int32_t loop_depth_new, float loop_cd_omega_new) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // a new request would take the cells that a paused request needs to resume, so it waits
    for (const auto & slot : slots) {
        if (slot.is_paused) {
            return {};
        }
    }

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora or loop config
            if (lora_should_clear_cache(slot.prompt->lora, lora) ||
                    !are_loop_equal(slot.prompt->loop_depth, slot.prompt->loop_cd_omega, loop_depth_new, loop_cd_omega_new)) {
                SLT_TRC(slot, "%s", " - skipping, other lora/loop config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur  = float(lcp_len) / task.tokens.size();
            const float f_keep_cur = float(lcp_len) / tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f, f_keep = %.3f\n",
                    f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity, f_keep_cur);

            // Prevent a short task sharing a common prefix from hijacking a much longer idle slot
            if (task.id_slot == -1 && f_keep_cur < SLOT_SIM_MIN_KEEP_RATIO) {
                SLT_TRC(slot, " - skipping, f_keep = %.3f < %.3f\n", f_keep_cur, SLOT_SIM_MIN_KEEP_RATIO);
                continue;
            }

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora, ret->n_ctx, loop_depth_new, loop_cd_omega_new);

    return { ret->id, update_cache };
}

int32_t server_prompt::get_shareable_prefix(const server_tokens & input, bool exact) const {
    const int32_t n = tokens.get_common_prefix(input);
    const bool has_new_tokens = n < (int32_t) input.size();
    if (!exact || n == 0 || (n == n_tokens() && has_new_tokens)) {
        return n;
    }

    // the live state is past the split, only a checkpoint can be shared
    return get_reuse(n, has_new_tokens, 0, INT32_MAX).n_past;
}

server_slot_donor server_slot_sched::select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const {
    server_slot_donor ret;

    int32_t n_done_best = 0;

    for (const auto & slot : slots) {
        if (!slot.can_donate || !slot.is_processing || slot.task == nullptr || slot.id == id_slot) {
            continue;
        }

        // what the slot has now, and what it has once its prompt is processed
        const int32_t n_done = slot.prompt->get_shareable_prefix(task.tokens, donor_exact);
        int32_t       n_cur  = slot.task->tokens.get_common_prefix(task.tokens);

        if (donor_exact) {
            // the task needs at least 1 token of its own to evaluate [TAG_PROMPT_LOGITS]
            if (n_cur > 0 && n_cur == (int32_t) task.tokens.size()) {
                n_cur--;

                // the split would be inside a media chunk
                if (task.tokens[n_cur] == LLAMA_TOKEN_NULL) {
                    n_cur = 0;
                }
            }

            // the slot is already past the shared tokens
            if (slot.n_task_done > n_cur) {
                n_cur = 0;
            }
        }

        n_cur = std::max(n_cur, n_done);

        SLT_TRC(slot, " - checking donor, n_tokens = %d, n_done = %d, n_have = %d\n", n_cur, n_done, n_have);

        if (n_cur < n_have + n_donor_min) {
            continue;
        }

        // the longest prefix wins, then the slot that is the furthest along
        if (n_cur > ret.n_tokens || (n_cur == ret.n_tokens && n_done > n_done_best)) {
            ret         = { slot.id, n_cur };
            n_done_best = n_done;
        }
    }

    return ret;
}

// can the request of this slot be paused and recomputed later?
static bool can_preempt(const server_slot_info & slot) {
    if (slot.is_protected) {
        return false;
    }

    // an idle slot holds no request, and only plain completions are replayed: the other task types are stateless (embedding, rerank) or run their own decode loop (TTS, realtime)
    if (!slot.is_processing || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        return false;
    }

    // parallel completions (several outputs from one prompt): the children wait for the shared prefix of the parent and share its cells, pausing either side could break that hand-over
    // requests that only reuse a cached prefix are fine
    if (slot.task->is_parent() || slot.task->is_child() || slot.task->n_tokens_shared > 0) {
        return false;
    }

    // the tokens before the invocation of an aLoRA are processed without the adapter, the recompute does not
    if (slot.is_alora) {
        return false;
    }

    if (slot.is_paused) {
        // only when the recompute is under way, otherwise it holds no cells
        if (slot.prompt->n_tokens() == 0) {
            return false;
        }
    } else if (!slot.is_running) {
        return false;
    }

    return slot.is_text_only;
}

// is the request of this slot running and able to release cells when it ends?
static bool can_release_cells(const server_slot_info & slot) {
    if (!slot.is_processing || slot.audio_wait) {
        return false;
    }

    // they drive their own decode loop and may stay open, nothing is gained by waiting for them
    if (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
        return false;
    }

    // paused requests that are not recomputing yet do not run
    return !slot.is_paused || slot.prompt->n_tokens() > 0;
}

int server_slot_sched::select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const {
    GGML_ASSERT(slots.size() == n_undecoded.size());

    const server_slot_info * victim = nullptr;
    int32_t n_cached_victim = 0;
    int n_candidates = 0;

    for (size_t i = 0; i < slots.size(); i++) {
        const auto & slot = slots[i];

        if (!can_preempt(slot)) {
            continue;
        }

        // tokens of this slot with cells in the cache
        const int32_t n_cached = slot.prompt->n_tokens() - n_undecoded[i];
        GGML_ASSERT(n_cached >= 0);

        // a request with nothing in the cache frees nothing
        if (n_cached == 0) {
            continue;
        }

        n_candidates++;

        // pause the newest request
        if (!victim || slot.task->id > victim->task->id) {
            victim = &slot;
            n_cached_victim = n_cached;
        }
    }

    if (!victim) {
        return -1;
    }

    // the request that cannot get a cell is the only one that can be paused, it waits for the others that cannot be paused, unless they do not exist: then it does not fit on its own
    if (n_candidates == 1 && victim->id == id_failed) {
        const bool has_others = std::any_of(slots.begin(), slots.end(), [&](const server_slot_info & slot) {
            return slot.id != victim->id && can_release_cells(slot);
        });

        if (!has_others) {
            return -1;
        }
    }

    SLT_WRN(*victim, "KV cache is full, pausing the request to recompute it later, n_tokens = %d, n_slots_busy = %d\n", n_cached_victim, n_candidates);

    return victim->id;
}

bool server_slot_sched::can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const {
    const server_slot_info * slot = nullptr;
    for (const auto & other : slots) {
        if (other.id == id_slot) {
            slot = &other;
            break;
        }
    }

    GGML_ASSERT(slot);

    if (slot->prompt->n_tokens() > 0) {
        return true; // recompute under way
    }

    // tokens held by the running requests, each one also needs a cell for its next token
    // a request that recomputes is going to hold all of its tokens again
    int64_t n_others = 0;

    for (const auto & other : slots) {
        if (other.id != slot->id && can_release_cells(other)) {
            n_others += (other.is_paused ? other.n_preempt_tokens : other.prompt->n_tokens()) + 1;
        }
    }

    if (n_others == 0) {
        return true;
    }

    // the recompute would fill the cache and pause a request again, which wastes the work
    return slot->preempt_epoch != n_release &&
           n_others + (int64_t) slot->n_preempt_tokens + 1 <= (int64_t) n_ctx;
}
