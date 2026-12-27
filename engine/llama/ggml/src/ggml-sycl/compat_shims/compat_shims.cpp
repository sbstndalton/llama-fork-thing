#include "compat_shims.hpp"

#include <algorithm>
#include <cctype>

namespace ggml_sycl_compat {

namespace {

static std::string to_lower(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

} // namespace

std::vector<shim_spec> select_compat_shims(const shim_query & query) {
    std::vector<shim_spec> out;
    const std::string st   = to_lower(query.spec_type);
    const std::string arch = to_lower(query.arch_name);

    if (st == "draft-dflash2") {
        out.push_back(make_shim_dflash2_draft());
    } else if (st == "draft-mtp") {
        out.push_back(make_shim_mtp_draft());
    }

    if (arch.find("inkling2") != std::string::npos) {
        out.push_back(make_shim_inkling2_arch());
    }

    return out;
}

std::vector<std::string> select_compat_shim_names(const shim_query & query) {
    const auto specs = select_compat_shims(query);
    std::vector<std::string> names;
    names.reserve(specs.size());
    for (const auto & s : specs) {
        names.emplace_back(s.name);
    }
    return names;
}

} // namespace ggml_sycl_compat
