#pragma once

#include <cstdlib>

// Parse a boolean environment switch where unset (nullptr) and empty ("") behave
// identically, returning default_on. Any non-empty value is parsed via std::atoi(env) != 0.
static inline bool llama_env_flag_parse(const char * env, bool default_on) {
    if (env == nullptr || *env == '\0') {
        return default_on;
    }
    return std::atoi(env) != 0;
}

static inline bool llama_env_flag(const char * name, bool default_on) {
    return llama_env_flag_parse(std::getenv(name), default_on);
}
