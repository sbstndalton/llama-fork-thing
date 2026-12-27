#ifndef GGML_SYCL_SHIM_MTP_DRAFT_HPP
#define GGML_SYCL_SHIM_MTP_DRAFT_HPP

#include "shim_dflash2_draft.hpp"

// Disposable compatibility shim for autoregressive draft-mtp drafters.
// Uses p-min=0.0 with probabilistic sampling and n-max=3.
// Deletable in a single diff.
namespace ggml_sycl_compat {

inline shim_spec make_shim_mtp_draft() {
    return shim_spec{
        "shim_mtp_draft",
        {},
        /*draft_p_min=*/ 0.0,
        /*draft_n_max=*/ 3,
    };
}

} // namespace ggml_sycl_compat

#endif // GGML_SYCL_SHIM_MTP_DRAFT_HPP
