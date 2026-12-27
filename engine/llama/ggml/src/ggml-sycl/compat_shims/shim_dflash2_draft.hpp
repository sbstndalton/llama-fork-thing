#ifndef GGML_SYCL_SHIM_DFLASH2_DRAFT_HPP
#define GGML_SYCL_SHIM_DFLASH2_DRAFT_HPP

#include <string>
#include <utility>
#include <vector>

// Disposable compatibility shim for block-parallel draft-dflash2 speculative drafters.
// Keeps p-min=0.6 (avoiding prose regression seen at p-min=0) and enables auto ubatch/threads.
// Deletable in a single diff when draft-dflash2 models retire.
namespace ggml_sycl_compat {

struct shim_spec {
    const char * name;
    std::vector<std::pair<std::string, std::string>> env_defaults;
    double draft_p_min = 0.0;
    int    draft_n_max = 0; // 0 = leave model/CLI default
};

inline shim_spec make_shim_dflash2_draft() {
    return shim_spec{
        "shim_dflash2_draft",
        {
            { "UNSLOTH_DRAFT_UBATCH_AUTO",  "1"     },
            { "UNSLOTH_DRAFT_THREADS_AUTO", "1"     },
            { "AE_DFLASH_DRAFT_VOCAB",      "98304" },
        },
        /*draft_p_min=*/ 0.6,
        /*draft_n_max=*/ 7,
    };
}

} // namespace ggml_sycl_compat

#endif // GGML_SYCL_SHIM_DFLASH2_DRAFT_HPP
