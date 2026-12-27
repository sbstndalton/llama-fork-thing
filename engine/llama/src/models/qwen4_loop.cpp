#include "qwen4_loop.h"

#include "../llama-impl.h"
#include "../llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

namespace {

static std::string read_file_str(const std::string & path, std::string & err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "failed to open file: " + path;
        return {};
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

// Minimal, zero-dependency JSON helpers for loop_adapter_mlx.json & safetensors headers.
static size_t skip_ws(const std::string & s, size_t i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) {
        ++i;
    }
    return i;
}

static bool parse_json_string(const std::string & s, size_t & i, std::string & out) {
    i = skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') {
        return false;
    }
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') {
            return true;
        }
        if (c == '\\' && i < s.size()) {
            char esc = s[i++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                default:   out.push_back(esc); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

static size_t skip_json_value(const std::string & s, size_t i) {
    i = skip_ws(s, i);
    if (i >= s.size()) {
        return i;
    }
    if (s[i] == '"') {
        std::string tmp;
        parse_json_string(s, i, tmp);
        return i;
    }
    if (s[i] == '{' || s[i] == '[') {
        char open = s[i];
        char close = (open == '{') ? '}' : ']';
        int depth = 0;
        bool in_str = false;
        while (i < s.size()) {
            char c = s[i++];
            if (in_str) {
                if (c == '\\' && i < s.size()) {
                    ++i;
                } else if (c == '"') {
                    in_str = false;
                }
            } else {
                if (c == '"') {
                    in_str = true;
                } else if (c == open) {
                    ++depth;
                } else if (c == close) {
                    if (--depth == 0) {
                        return i;
                    }
                }
            }
        }
        return i;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
           s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') {
        ++i;
    }
    return i;
}

static bool find_json_field(const std::string & obj, const std::string & key, std::string & val_raw) {
    size_t i = skip_ws(obj, 0);
    if (i >= obj.size() || obj[i] != '{') {
        return false;
    }
    ++i;
    while (i < obj.size()) {
        i = skip_ws(obj, i);
        if (i >= obj.size() || obj[i] == '}') {
            return false;
        }
        if (obj[i] == ',') {
            ++i;
            continue;
        }
        std::string k;
        if (!parse_json_string(obj, i, k)) {
            return false;
        }
        i = skip_ws(obj, i);
        if (i >= obj.size() || obj[i] != ':') {
            return false;
        }
        ++i;
        size_t vs = skip_ws(obj, i);
        size_t ve = skip_json_value(obj, vs);
        if (k == key) {
            val_raw = obj.substr(vs, ve - vs);
            return true;
        }
        i = ve;
    }
    return false;
}

static int32_t json_int(const std::string & obj, const std::string & key, int32_t def) {
    std::string raw;
    if (!find_json_field(obj, key, raw) || raw.empty()) {
        return def;
    }
    return (int32_t) std::strtol(raw.c_str(), nullptr, 10);
}

static float json_float(const std::string & obj, const std::string & key, float def) {
    std::string raw;
    if (!find_json_field(obj, key, raw) || raw.empty()) {
        return def;
    }
    return std::strtof(raw.c_str(), nullptr);
}

static bool json_bool(const std::string & obj, const std::string & key, bool def) {
    std::string raw;
    if (!find_json_field(obj, key, raw)) {
        return def;
    }
    if (raw == "true") return true;
    if (raw == "false") return false;
    return def;
}

static std::string json_str(const std::string & obj, const std::string & key, const std::string & def) {
    std::string raw;
    if (!find_json_field(obj, key, raw) || raw.empty()) {
        return def;
    }
    size_t i = 0;
    std::string out;
    if (parse_json_string(raw, i, out)) {
        return out;
    }
    return def;
}

static std::vector<int32_t> json_int_array(const std::string & obj, const std::string & key) {
    std::string raw;
    std::vector<int32_t> out;
    if (!find_json_field(obj, key, raw)) {
        return out;
    }
    size_t i = skip_ws(raw, 0);
    if (i >= raw.size() || raw[i] != '[') {
        return out;
    }
    ++i;
    while (i < raw.size()) {
        i = skip_ws(raw, i);
        if (i >= raw.size() || raw[i] == ']') {
            break;
        }
        if (raw[i] == ',') {
            ++i;
            continue;
        }
        char * endp = nullptr;
        long v = std::strtol(raw.c_str() + i, &endp, 10);
        if (endp == raw.c_str() + i) {
            break;
        }
        out.push_back((int32_t) v);
        i = (size_t) (endp - raw.c_str());
    }
    return out;
}

struct st_tensor_info {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_start = 0;
    uint64_t off_end   = 0;
};

static bool parse_safetensors_header(
        const std::string & hdr,
        std::map<std::string, st_tensor_info> & out,
        std::string & err) {
    size_t i = skip_ws(hdr, 0);
    if (i >= hdr.size() || hdr[i] != '{') {
        err = "safetensors header is not a JSON object";
        return false;
    }
    ++i;
    while (i < hdr.size()) {
        i = skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] == '}') {
            return true;
        }
        if (hdr[i] == ',') {
            ++i;
            continue;
        }
        std::string name;
        if (!parse_json_string(hdr, i, name)) {
            err = "failed parsing safetensors tensor key";
            return false;
        }
        i = skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != ':') {
            err = "expected ':' after key " + name;
            return false;
        }
        ++i;
        size_t vs = skip_ws(hdr, i);
        size_t ve = skip_json_value(hdr, vs);
        if (name != "__metadata__") {
            std::string entry = hdr.substr(vs, ve - vs);
            st_tensor_info info;
            info.dtype = json_str(entry, "dtype", "");
            for (int32_t d : json_int_array(entry, "shape")) {
                info.shape.push_back((int64_t) d);
            }
            std::string offs_raw;
            if (find_json_field(entry, "data_offsets", offs_raw)) {
                size_t oi = skip_ws(offs_raw, 0);
                if (oi < offs_raw.size() && offs_raw[oi] == '[') {
                    ++oi;
                    char * e1 = nullptr;
                    info.off_start = std::strtoull(offs_raw.c_str() + oi, &e1, 10);
                    oi = (size_t) (e1 - offs_raw.c_str());
                    while (oi < offs_raw.size() && (offs_raw[oi] == ',' || offs_raw[oi] == ' ')) {
                        ++oi;
                    }
                    char * e2 = nullptr;
                    info.off_end = std::strtoull(offs_raw.c_str() + oi, &e2, 10);
                }
            }
            out.emplace(std::move(name), std::move(info));
        }
        i = ve;
    }
    return true;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static bool read_st_f32(
        std::ifstream & ifs,
        uint64_t data_base,
        const std::map<std::string, st_tensor_info> & infos,
        const std::string & name,
        std::vector<float> & out,
        std::vector<int64_t> & shape,
        std::string & err) {
    auto it = infos.find(name);
    if (it == infos.end()) {
        err = "missing safetensors weight: " + name;
        return false;
    }
    const auto & info = it->second;
    shape = info.shape;
    uint64_t nelem = 1;
    for (int64_t d : shape) {
        nelem *= (uint64_t) d;
    }
    const uint64_t bytes = info.off_end - info.off_start;
    ifs.clear();
    ifs.seekg((std::streamoff) (data_base + info.off_start), std::ios::beg);
    if (!ifs) {
        err = "seek failed reading " + name;
        return false;
    }
    out.resize((size_t) nelem);
    if (info.dtype == "F32") {
        if (bytes != nelem * 4) {
            err = "size mismatch for F32 tensor " + name;
            return false;
        }
        ifs.read(reinterpret_cast<char *>(out.data()), (std::streamsize) bytes);
    } else if (info.dtype == "BF16") {
        if (bytes != nelem * 2) {
            err = "size mismatch for BF16 tensor " + name;
            return false;
        }
        std::vector<uint16_t> tmp((size_t) nelem);
        ifs.read(reinterpret_cast<char *>(tmp.data()), (std::streamsize) bytes);
        for (size_t k = 0; k < (size_t) nelem; ++k) {
            out[k] = bf16_to_f32(tmp[k]);
        }
    } else if (info.dtype == "F16") {
        if (bytes != nelem * 2) {
            err = "size mismatch for F16 tensor " + name;
            return false;
        }
        std::vector<ggml_fp16_t> tmp((size_t) nelem);
        ifs.read(reinterpret_cast<char *>(tmp.data()), (std::streamsize) bytes);
        for (size_t k = 0; k < (size_t) nelem; ++k) {
            out[k] = ggml_fp16_to_fp32(tmp[k]);
        }
    } else {
        err = "unsupported dtype '" + info.dtype + "' for " + name;
        return false;
    }
    if (!ifs) {
        err = "read failed for tensor " + name;
        return false;
    }
    return true;
}

// Convert row-major [K, N] (Python *_t checkpoint tensor) to GGML row-major [N, K] (ggml ne[0]=K, ne[1]=N)
// so ggml_mul_mat(A, x) matches x @ W_t cleanly.
static std::vector<float> transpose_kn_to_nk(const std::vector<float> & src, int64_t K, int64_t N) {
    std::vector<float> dst((size_t) (K * N));
    for (int64_t k = 0; k < K; ++k) {
        for (int64_t n = 0; n < N; ++n) {
            dst[(size_t) n * (size_t) K + (size_t) k] = src[(size_t) k * (size_t) N + (size_t) n];
        }
    }
    return dst;
}

} // namespace

qwen4_loop_adapter::~qwen4_loop_adapter() {
    for (auto buf : bufs) {
        if (buf) {
            ggml_backend_buffer_free(buf);
        }
    }
    bufs.clear();
    for (auto ctx : ctxs) {
        if (ctx) {
            ggml_free(ctx);
        }
    }
    ctxs.clear();
}

bool qwen4_loop_read_metadata(
        const std::string & path,
        qwen4_loop_adapter & out,
        std::string & out_safetensors_path,
        std::string & err) {
    if (path.empty()) {
        err = "empty loop adapter path";
        return false;
    }

    std::filesystem::path p(path);
    std::string json_path;
    struct stat st {};
    if (stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        json_path            = (p / "loop_adapter_mlx.json").string();
        out_safetensors_path = (p / "loop_adapter_mlx.safetensors").string();
    } else if (p.extension() == ".json") {
        json_path            = path;
        out_safetensors_path = (p.parent_path() / "loop_adapter_mlx.safetensors").string();
    } else {
        out_safetensors_path = path;
        json_path            = (p.parent_path() / "loop_adapter_mlx.json").string();
        if (!std::filesystem::exists(json_path)) {
            std::filesystem::path alt = p;
            alt.replace_extension(".json");
            json_path = alt.string();
        }
    }

    std::string json_str_raw = read_file_str(json_path, err);
    if (json_str_raw.empty()) {
        return false;
    }
    if (!std::filesystem::exists(out_safetensors_path)) {
        err = "loop adapter safetensors not found: " + out_safetensors_path;
        return false;
    }

    out.max_passes         = json_int  (json_str_raw, "num_passes", 1);
    out.core_start         = json_int  (json_str_raw, "core_start", 12);
    out.core_end           = json_int  (json_str_raw, "core_end", 28);
    out.hc_count           = json_int  (json_str_raw, "hc_count", 4);
    out.hidden_size        = json_int  (json_str_raw, "hidden_size", 2048);
    out.delta_rms_match    = json_bool (json_str_raw, "delta_rms_match", true);
    out.sushi_compat       = json_bool (json_str_raw, "sushi_compat", false);
    out.default_cd_omega   = json_float(json_str_raw, "loop_cd_omega", 0.0f);
    out.default_cd_first   = json_str  (json_str_raw, "loop_cd_ref", "first") != "penult";
    out.has_dflash_bridges = json_bool (json_str_raw, "has_dflash_bridges", false);

    if (out.max_passes < 2 || out.max_passes > 16 || out.core_end <= out.core_start || out.hc_count <= 1 || out.hidden_size <= 0) {
        err = "invalid loop adapter metadata dimensions (num_passes must be in 2..16)";
        return false;
    }

    out.mixers.clear();
    for (int32_t lid : json_int_array(json_str_raw, "mixer_layers")) {
        qwen4_loop_pass_mixer m;
        m.layer_idx = lid;
        out.mixers.emplace(lid, std::move(m));
    }

    return true;
}

bool qwen4_loop_load_tensors(
        const llama_model & model,
        const std::string & safetensors_path,
        qwen4_loop_adapter & adapter,
        std::string & err) {
    if (adapter.max_passes < 2) {
        return true;
    }

    const auto & hparams = model.hparams;
    if ((int32_t) hparams.dsv4_hc_mult != adapter.hc_count || (int32_t) hparams.n_embd != adapter.hidden_size) {
        err = "loop adapter hc_count/hidden_size mismatch with base model";
        return false;
    }
    if (adapter.core_start < 0 || adapter.core_end > (int32_t) hparams.n_layer()) {
        err = "loop adapter core_start..core_end out of base model layer bounds";
        return false;
    }
    for (int32_t il = adapter.core_start; il < adapter.core_end; ++il) {
        if (hparams.is_ple(il)) {
            err = "loop adapter core range overlaps PLE layer";
            return false;
        }
    }

    std::ifstream ifs(safetensors_path, std::ios::binary);
    if (!ifs) {
        err = "failed to open safetensors file: " + safetensors_path;
        return false;
    }
    uint64_t hlen = 0;
    ifs.read(reinterpret_cast<char *>(&hlen), sizeof(hlen));
    if (!ifs || hlen == 0 || hlen > (64u << 20)) {
        err = "invalid safetensors header length";
        return false;
    }
    std::string hdr(hlen, '\0');
    ifs.read(hdr.data(), (std::streamsize) hlen);
    if (!ifs) {
        err = "failed reading safetensors header";
        return false;
    }
    const uint64_t data_base = sizeof(hlen) + hlen;

    std::map<std::string, st_tensor_info> infos;
    if (!parse_safetensors_header(hdr, infos, err)) {
        return false;
    }

    // Group tensor allocations by target layer's backend buffer type.
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    std::map<ggml_backend_buffer_type_t, size_t> count_map;
    auto buft_for_layer = [&](int32_t il) -> ggml_backend_buffer_type_t {
        if ((size_t) il < model.layers.size() && model.layers[il].hc_attn_norm && model.layers[il].hc_attn_norm->buffer) {
            return ggml_backend_buffer_get_type(model.layers[il].hc_attn_norm->buffer);
        }
        return ggml_backend_dev_buffer_type(model.dev_layer(il));
    };

    const int32_t n_passes_extra = adapter.max_passes - 1;
    const ggml_backend_buffer_type_t entry_buft = buft_for_layer(adapter.core_start);
    count_map[entry_buft] += (size_t) (4 + 2 * n_passes_extra);
    for (const auto & kv : adapter.mixers) {
        const auto buft = buft_for_layer(kv.first);
        count_map[buft] += (size_t) (3 + 2 * n_passes_extra);
    }

    for (const auto & kv : count_map) {
        ggml_init_params gp = {
            /*.mem_size   =*/ (kv.second + 8) * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * gctx = ggml_init(gp);
        if (!gctx) {
            err = "failed to allocate ggml context for loop adapter";
            return false;
        }
        ctx_map[kv.first] = gctx;
        adapter.ctxs.push_back(gctx);
    }

    struct pending_upload {
        ggml_tensor * dst;
        std::vector<float> data;
    };
    std::vector<pending_upload> uploads;

    const int64_t d   = adapter.hidden_size;
    const int64_t hc  = adapter.hc_count;
    const int64_t hcd = hc * d;

    auto check_hcd_shape = [&](const char * label, const std::vector<int64_t> & sh, const std::vector<float> & data) -> bool {
        const bool ok_shape = (sh.size() == 2 && sh[0] == hc && sh[1] == d) ||
                              (sh.size() == 1 && sh[0] == hcd);
        if (!ok_shape || data.size() != (size_t) hcd) {
            err = std::string("loop tensor shape/size mismatch for ") + label;
            return false;
        }
        return true;
    };

    auto add_tensor_2d = [&](ggml_context * ctx, const char * name, int64_t ne0, int64_t ne1, std::vector<float> && data) -> ggml_tensor * {
        if (ne0 <= 0 || ne1 <= 0 || (uint64_t) ne0 > (uint64_t) (SIZE_MAX / (size_t) ne1) ||
            data.size() != (size_t) ne0 * (size_t) ne1) {
            err = std::string("loop tensor byte/shape mismatch for ") + name;
            return nullptr;
        }
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        uploads.push_back({ t, std::move(data) });
        return t;
    };

    // 1. Workspace entry weights & pass scalars
    {
        ggml_context * ectx = ctx_map.at(entry_buft);
        std::vector<float> d_ns, d_na, d_ea, d_eb;
        std::vector<int64_t> sh_ns, sh_na, sh_ea, sh_eb;
        if (!read_st_f32(ifs, data_base, infos, "workspace_entry.norm_s.weight", d_ns, sh_ns, err) ||
            !read_st_f32(ifs, data_base, infos, "workspace_entry.norm_a.weight", d_na, sh_na, err) ||
            !read_st_f32(ifs, data_base, infos, "workspace_entry.entry_a_t",     d_ea, sh_ea, err) ||
            !read_st_f32(ifs, data_base, infos, "workspace_entry.entry_b_t",     d_eb, sh_eb, err)) {
            return false;
        }
        if (!check_hcd_shape("workspace_entry.norm_s.weight", sh_ns, d_ns) ||
            !check_hcd_shape("workspace_entry.norm_a.weight", sh_na, d_na)) {
            return false;
        }
        if (sh_ea.size() != 2 || sh_ea[0] != 2 * hcd || sh_ea[1] <= 0 ||
            sh_eb.size() != 2 || sh_eb[0] != sh_ea[1] || sh_eb[1] != hcd) {
            err = "loop workspace_entry projection shape mismatch";
            return false;
        }
        adapter.entry_norm_s = add_tensor_2d(ectx, "loop_entry_norm_s", d, hc, std::move(d_ns));
        adapter.entry_norm_a = add_tensor_2d(ectx, "loop_entry_norm_a", d, hc, std::move(d_na));
        adapter.entry_a      = add_tensor_2d(ectx, "loop_entry_a", sh_ea[0], sh_ea[1], transpose_kn_to_nk(d_ea, sh_ea[0], sh_ea[1]));
        adapter.entry_b      = add_tensor_2d(ectx, "loop_entry_b", sh_eb[0], sh_eb[1], transpose_kn_to_nk(d_eb, sh_eb[0], sh_eb[1]));
        if (!adapter.entry_norm_s || !adapter.entry_norm_a || !adapter.entry_a || !adapter.entry_b) {
            return false;
        }

        adapter.gs_eff.resize((size_t) n_passes_extra, nullptr);
        adapter.gm_eff.resize((size_t) n_passes_extra, nullptr);
        for (int32_t p = 1; p < adapter.max_passes; ++p) {
            std::vector<float> gs, gm;
            std::vector<int64_t> sh_gs, sh_gm;
            std::string k_gs = "pass." + std::to_string(p) + ".workspace_entry.gs_tanh";
            if (!read_st_f32(ifs, data_base, infos, k_gs, gs, sh_gs, err)) {
                return false;
            }
            if (!check_hcd_shape(k_gs.c_str(), sh_gs, gs)) {
                return false;
            }
            std::string k_gm_t = "pass." + std::to_string(p) + ".workspace_entry.gm_tanh";
            std::string k_gm_used = k_gm_t;
            if (infos.count(k_gm_t)) {
                if (!read_st_f32(ifs, data_base, infos, k_gm_t, gm, sh_gm, err)) {
                    return false;
                }
            } else {
                k_gm_used = "pass." + std::to_string(p) + ".workspace_entry.gm";
                if (!read_st_f32(ifs, data_base, infos, k_gm_used, gm, sh_gm, err)) {
                    return false;
                }
                if (adapter.delta_rms_match && !adapter.sushi_compat) {
                    for (float & v : gm) {
                        v = std::tanh(v);
                    }
                }
            }
            if (!check_hcd_shape(k_gm_used.c_str(), sh_gm, gm)) {
                return false;
            }
            adapter.gs_eff[(size_t) (p - 1)] = add_tensor_2d(ectx, ("loop_p" + std::to_string(p) + "_gs").c_str(), d, hc, std::move(gs));
            adapter.gm_eff[(size_t) (p - 1)] = add_tensor_2d(ectx, ("loop_p" + std::to_string(p) + "_gm").c_str(), d, hc, std::move(gm));
            if (!adapter.gs_eff[(size_t) (p - 1)] || !adapter.gm_eff[(size_t) (p - 1)]) {
                return false;
            }
        }
    }

    // 2. Per-boundary cross-pass mixers
    for (auto & kv : adapter.mixers) {
        const int32_t lid = kv.first;
        auto & mix = kv.second;
        ggml_context * mctx = ctx_map.at(buft_for_layer(lid));
        const std::string lp = "mixer." + std::to_string(lid);

        std::vector<float> dn, da, db;
        std::vector<int64_t> shn, sha, shb;
        if (!read_st_f32(ifs, data_base, infos, lp + ".norm.weight", dn, shn, err) ||
            !read_st_f32(ifs, data_base, infos, lp + ".mix_a_t",     da, sha, err) ||
            !read_st_f32(ifs, data_base, infos, lp + ".mix_b_t",     db, shb, err)) {
            return false;
        }
        if (!check_hcd_shape((lp + ".norm.weight").c_str(), shn, dn)) {
            return false;
        }
        if (sha.size() != 2 || sha[0] != hcd || sha[1] <= 0 ||
            shb.size() != 2 || shb[0] != sha[1] || shb[1] != hcd) {
            err = "loop mixer shape mismatch at layer " + std::to_string(lid);
            return false;
        }
        mix.norm_w = add_tensor_2d(mctx, ("loop_m" + std::to_string(lid) + "_norm").c_str(), d, hc, std::move(dn));
        mix.mix_a  = add_tensor_2d(mctx, ("loop_m" + std::to_string(lid) + "_a").c_str(), sha[0], sha[1], transpose_kn_to_nk(da, sha[0], sha[1]));
        mix.mix_b  = add_tensor_2d(mctx, ("loop_m" + std::to_string(lid) + "_b").c_str(), shb[0], shb[1], transpose_kn_to_nk(db, shb[0], shb[1]));
        if (!mix.norm_w || !mix.mix_a || !mix.mix_b) {
            return false;
        }

        mix.gamma_eff.resize((size_t) n_passes_extra, nullptr);
        mix.dkappa_plus_1.resize((size_t) n_passes_extra, nullptr);
        for (int32_t p = 1; p < adapter.max_passes; ++p) {
            const std::string pp = "pass." + std::to_string(p) + ".mixer." + std::to_string(lid);
            std::vector<float> gam, opdk;
            std::vector<int64_t> sh_gam, sh_opdk;

            std::string k_gam = pp + ".gamma_tanh";
            if (infos.count(k_gam)) {
                if (!read_st_f32(ifs, data_base, infos, k_gam, gam, sh_gam, err)) {
                    return false;
                }
            } else {
                k_gam = pp + ".gamma";
                if (!read_st_f32(ifs, data_base, infos, k_gam, gam, sh_gam, err)) {
                    return false;
                }
                if (adapter.delta_rms_match && !adapter.sushi_compat) {
                    for (float & v : gam) {
                        v = std::tanh(v);
                    }
                }
            }
            if (!check_hcd_shape(k_gam.c_str(), sh_gam, gam)) {
                return false;
            }

            std::string k_dk = pp + ".one_plus_dkappa_tanh";
            if (infos.count(k_dk)) {
                if (!read_st_f32(ifs, data_base, infos, k_dk, opdk, sh_opdk, err)) {
                    return false;
                }
            } else {
                k_dk = pp + ".one_plus_dkappa";
                if (!read_st_f32(ifs, data_base, infos, k_dk, opdk, sh_opdk, err)) {
                    return false;
                }
                if (adapter.delta_rms_match && !adapter.sushi_compat) {
                    for (float & v : opdk) {
                        v = 1.0f + std::tanh(v - 1.0f);
                    }
                }
            }
            if (!check_hcd_shape(k_dk.c_str(), sh_opdk, opdk)) {
                return false;
            }

            mix.gamma_eff[(size_t) (p - 1)]     = add_tensor_2d(mctx, ("loop_p" + std::to_string(p) + "_m" + std::to_string(lid) + "_g").c_str(), d, hc, std::move(gam));
            mix.dkappa_plus_1[(size_t) (p - 1)] = add_tensor_2d(mctx, ("loop_p" + std::to_string(p) + "_m" + std::to_string(lid) + "_dk").c_str(), d, hc, std::move(opdk));
            if (!mix.gamma_eff[(size_t) (p - 1)] || !mix.dkappa_plus_1[(size_t) (p - 1)]) {
                return false;
            }
        }
    }

    // 3. Allocate backend buffers and upload weights onto each device
    for (const auto & kv : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(kv.second, kv.first);
        if (!buf) {
            err = "failed to allocate backend buffer for loop adapter on " + std::string(ggml_backend_buft_name(kv.first));
            return false;
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        adapter.bufs.push_back(buf);
        LLAMA_LOG_INFO("%s: %10s loop adapter buffer size = %6.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf), (double) ggml_backend_buffer_get_size(buf) / (1024.0 * 1024.0));
    }

    for (const auto & up : uploads) {
        if (!up.dst || up.data.size() * sizeof(float) != ggml_nbytes(up.dst)) {
            err = "loop adapter tensor byte size mismatch";
            return false;
        }
        ggml_backend_tensor_set(up.dst, up.data.data(), 0, up.data.size() * sizeof(float));
    }

    adapter.loaded = true;
    LLAMA_LOG_INFO("%s: loaded Looped-Qwen4 adapter (passes=1..%d, core=%d..%d, mixers=%zu, delta_rms_match=%d)\n",
            __func__, adapter.max_passes, adapter.core_start, adapter.core_end,
            adapter.mixers.size(), adapter.delta_rms_match ? 1 : 0);
    return true;
}
