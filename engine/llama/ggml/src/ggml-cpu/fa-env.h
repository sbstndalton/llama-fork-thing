#pragma once
#include <cstdlib>

// Strict "1"-only parser for CPU Flash Attention env flags (GGML_CPU_FA_*).
static inline bool ggml_cpu_fa_env_is_one(const char * name) {
    const char * flag = std::getenv(name);
    return flag != nullptr && flag[0] == '1' && flag[1] == '\0';
}
