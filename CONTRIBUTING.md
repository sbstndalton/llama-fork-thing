# Contributing to llama-fork-thing

Issues and pull requests are welcome. Keep things plain, honest, and tested.

## Ground rules

- **License:** Everything you contribute is under the MIT License (see `LICENSE`). Do not submit code copied from GPL/AGPL or non-OSI repositories.
- **Credit upstream:** This is an unofficial fork of [`llama.cpp`](https://github.com/ggml-org/llama.cpp). Fixes that belong upstream should also go upstream.
- **Keep custom switches opt-in:** New SYCL kernels or heuristics must default **OFF** unless upstream turns them on, so baseline `llama.cpp` behavior stays intact when flags are unset.
- **Show real measurements:** Performance PRs should state exact hardware, driver/oneAPI version, model/quant, context length, command, and verify output parity (not just tokens/sec).
- **Small, focused commits:** Run CPU unit tests (`ctest`) and, if touching SYCL kernels, verify a clean SYCL build before opening a PR.
