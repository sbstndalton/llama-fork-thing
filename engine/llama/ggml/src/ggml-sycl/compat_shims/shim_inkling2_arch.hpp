#ifndef GGML_SYCL_SHIM_INKLING2_ARCH_HPP
#define GGML_SYCL_SHIM_INKLING2_ARCH_HPP

#include "shim_dflash2_draft.hpp"

// Disposable compatibility shim for Inkling2-family arch quirks.
// Isolates Inkling2 fusion/wave32/NVFP4 defaults outside core SYCL kernels.
// Deletable in a single diff when the family retires.
namespace ggml_sycl_compat {

inline shim_spec make_shim_inkling2_arch() {
    return shim_spec{
        "shim_inkling2_arch",
        {
            { "GGML_SYCL_FA_DPAS_F16_WAVE32", "8"  },
            { "GGML_SYCL_MOE_NVFP4_FAST",     "3"  },
        },
        /*draft_p_min=*/ 0.0,
        /*draft_n_max=*/ 0,
    };
}

} // namespace ggml_sycl_compat

#endif // GGML_SYCL_SHIM_INKLING2_ARCH_HPP
