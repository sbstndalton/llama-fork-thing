#ifndef GGML_SYCL_COMPAT_SHIMS_HPP
#define GGML_SYCL_COMPAT_SHIMS_HPP

#include "shim_dflash2_draft.hpp"
#include "shim_mtp_draft.hpp"
#include "shim_inkling2_arch.hpp"

#include <string>
#include <vector>

namespace ggml_sycl_compat {

struct shim_query {
    std::string spec_type; // e.g. "draft-dflash2", "draft-mtp", "none"
    std::string arch_name; // GGUF general.architecture, e.g. "inkling2", "qwen4exp"
};

// Select all modular compatibility shims matching the model traits (spec_type / GGUF arch).
// Never matches on hard-coded model filenames.
std::vector<shim_spec> select_compat_shims(const shim_query & query);

// Collect just the shim names for [SYCL_FASTPATH_REPORT] JSON output.
std::vector<std::string> select_compat_shim_names(const shim_query & query);

} // namespace ggml_sycl_compat

#endif // GGML_SYCL_COMPAT_SHIMS_HPP
