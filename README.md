# llama-fork-thing

`llama-fork-thing` is an independent, unofficial Intel Arc SYCL fork of [`llama.cpp`](https://github.com/ggml-org/llama.cpp), built and tuned on two 16 GB Intel Arc Pro B50 cards (`BMG-G21`, Xe2). It exists because we wanted fast, long-context local inference on dual Intel Arc GPUs without waiting for every Xe2 kernel quirk to settle upstream — and yes, we really named it that.

> **Credits up front (MIT License — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)):**
> Built on **[`llama.cpp`](https://github.com/ggml-org/llama.cpp)** (MIT, The ggml authors; synced through `525dba565`, 2026-12-25), with early Intel Arc SYCL ideas adapted from **Strata** (MIT, Niko1221 & contributors), SSD/CPU-tier ports adapted from **InferSSD** (Apache-2.0, full notice in [`engine/llama/licenses/NOTICE-inferssd`](engine/llama/licenses/NOTICE-inferssd)), and optimization ideas acknowledged from the broader local-inference ecosystem (`vLLM`, `SGLang`, `TensorRT-LLM`, `intel/llm-scaler`, `oneDNN`, `OpenVINO`, `ik_llama.cpp`, `ExLlamaV3`, `oMLX`, `MTPLX`, `HALOGEN`, `B-Line`, `Xenithium`, `Xe Serve`, `chonk.cpp`, `Sneo`). Not affiliated with or endorsed by `ggml-org`.

---

## What it does better

All custom SYCL kernels and server guards default **OFF** so unset builds match upstream `llama.cpp` behavior. When opted in:

- **Faster long-context prompt reading on Xe2:** ESIMD sparse-attention prefill (`GGML_SYCL_SPARSE_FA_PREFILL=1`) plus fused prompt-read steps (`GGML_SYCL_READ_MMID=1`, `GGML_SYCL_READ_HC_POST=1`, `GGML_SYCL_READ_MOE_SUM=1`) lifted Qwen4-35B-A3B prompt reading on 2× Arc Pro B50 from ~829 tok/s to ~1,170–1,226 tok/s at 70K–130K context.
- **Xe2 ESIMD & DPAS kernel suite:** dedicated Battlemage paths for sparse attention (`GGML_SYCL_SPARSE_FA=1`), F16-KV DPAS for DFlash2 drafters (`GGML_SYCL_FA_DPAS_F16=1`), DPAS lightning-indexer scoring (`GGML_SYCL_INDEXER_DPAS=1`), fused hyper-connections (`GGML_SYCL_HC_FUSED=1`), and fused PLE ops (`GGML_SYCL_PLE_FUSED=3`).
- **Two-slot interactive serving without trashing your main chat:** `--kv-pool-protect-slot 0` protects an interactive slot inside a shared `--kv-unified` KV pool, `--sleep-keep-cache` keeps prompt caches across sleep/wake cycles, and `--cache-ram-trim-ckpts` prunes redundant intermediate checkpoints so RAM prompt caching goes further.
- **Cross-host AVX-512 build guard:** `-DGGML_TARGET_NO_AVX512=ON` refuses accidental `GGML_NATIVE=ON` or AVX-512/AMX flags when compiling on an AVX-512 build box for an AVX2+AVX-VNNI host.

## What it does NOT do

- **No NVIDIA, AMD, Apple, or Windows tuning.** Those upstream `llama.cpp` backends sit untouched in `engine/llama/`, and we do not test them here.
- **No prebuilt binaries for every Intel GPU.** You build for your card with oneAPI.
- **No unverified claims.** We do not publish "faster than stock" numbers unless both builds were measured on the exact same cards, model, and prompt.
- **No GitHub Actions CI.** Everything is compiled and tested locally.

## Hardware it was actually tried on

- **GPUs:** 2× Intel Arc Pro B50 (16 GB GDDR6 each, `BMG-G21` / Xe2) on separate PCIe root ports (Gen5 x8 + Gen4 x4, no PCIe P2P).
- **CPU / RAM:** x86_64 with AVX2 + AVX-VNNI (no AVX-512), 64 GB DDR5.
- **Software stack:** Ubuntu 24.04 LTS, Linux `xe` kernel driver, Intel Compute Runtime + Level Zero (`libze_loader`), Intel oneAPI DPC++/C++ Compiler (`icx` / `icpx` `2026.1`).

Single-card B50, B580/B60/B70 (`bmg_g21` / `bmg_g31`), or Alchemist (`acm_g10` / `acm_g11`) GPUs should work by setting `-DGGML_SYCL_DEVICE_ARCH=` to your target (or omitting it for JIT compilation), though only dual B50 has been soak-tested.

---

## Build and first start on clean Ubuntu 24.04

### 1. System packages & Intel GPU runtime

Install standard build tools, the Intel GPU Level Zero runtime, `intel-ocloc` (required for ahead-of-time `bmg_g21` compilation; omit `-DGGML_SYCL_DEVICE_ARCH` if you want JIT without `ocloc`), and the Intel oneAPI Base Toolkit (for `icx` / `icpx` and SYCL/oneMKL/oneDNN):

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake git pkg-config \
  libcurl4-openssl-dev \
  intel-opencl-icd libze-intel-gpu1 libze1 intel-ocloc
```

Install the Intel oneAPI DPC++/C++ Compiler (`intel-oneapi-compiler-dpcpp-cpp`, `intel-oneapi-mkl-devel`, `intel-oneapi-dnnl-devel` from Intel's APT repository, tested with `2026.1`), then load the environment in your shell:

```bash
source /opt/intel/oneapi/setvars.sh
```

Verify Level Zero sees your Arc GPU(s):

```bash
sycl-ls
```

### 2. Clone and build (`llama-server` & `llama-cli`)

```bash
git clone https://github.com/sbstndalton/llama-fork-thing.git
cd llama-fork-thing
```

**Intel Arc SYCL build (AOT for Battlemage `bmg_g21` — change or drop `GGML_SYCL_DEVICE_ARCH` for other Intel GPUs):**

```bash
cmake -S engine/llama -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL=ON \
  -DGGML_SYCL_F16=ON \
  -DGGML_SYCL_DNN=ON \
  -DGGML_SYCL_GRAPH=ON \
  -DGGML_SYCL_TARGET=INTEL \
  -DGGML_SYCL_DEVICE_ARCH=bmg_g21 \
  -DGGML_SYCL_MAX_PARALLEL_LINK_JOBS=4 \
  -DGGML_SYCL_SSD_TIER=OFF \
  -DGGML_NATIVE=OFF \
  -DGGML_SSE42=ON \
  -DGGML_AVX=ON \
  -DGGML_AVX2=ON \
  -DGGML_AVX_VNNI=ON \
  -DGGML_FMA=ON \
  -DGGML_F16C=ON \
  -DGGML_BMI2=ON \
  -DGGML_TARGET_NO_AVX512=ON \
  -DLLAMA_SSD_STORE=OFF \
  -DLLAMA_AE_VERIFY_BATCH=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_OPENSSL=OFF

cmake --build build --target llama-server llama-cli -j "$(nproc)"
```

*(Note: if your CPU supports AVX-512 and you will only run binaries on the same machine, you can drop `-DGGML_TARGET_NO_AVX512=ON` and use `-DGGML_NATIVE=ON`. If you want to test a plain CPU-only build without oneAPI first, run `cmake -S engine/llama -B build-cpu -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF && cmake --build build-cpu --target llama-server -j "$(nproc)"`.)*

### 3. First start

Single GGUF model on localhost:

```bash
./build/bin/llama-server \
  -m /path/to/your-model.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  -ngl 999 \
  -fa on
```

For dual Arc Pro B50 with Qwen4-35B-A3B + DFlash2 speculative decoding, copy and edit [`examples/qwen4-dual-b50.models.ini.example`](examples/qwen4-dual-b50.models.ini.example), validate the parity flags, and start in router mode:

```bash
cp examples/qwen4-dual-b50.models.ini.example models.ini
python3 tools/check-qwen4-settings.py models.ini
./build/bin/llama-server --host 127.0.0.1 --port 8080 --models-preset models.ini
```

Test it:

```bash
curl -s http://127.0.0.1:8080/health
```

---

## Known faults and quirks

See [`DRIVER-FIXES.md`](DRIVER-FIXES.md) for Linux `xe` / Level Zero details (`RLIMIT_MEMLOCK`, Docker seccomp blocking `io_uring`, `systemd-oomd` under 100 GB+ loads, no cross-root-port PCIe P2P on asymmetric dual B50, and runaway spin-kernel recovery).

Engine-specific caveats to know up front:

- **Qwen4 `blk.1.ple_conv1d.weight=CPU`:** keep that tensor on CPU via `--override-tensor` (shown in the example preset) to avoid a slow oneDNN 4×1 conv loop on Xe2.
- **Qwen4 parity flags:** keep `env.GGML_SYCL_DENSE_ESIMD_MAX_COLS = 0`, `prompt-hints = off`, `kv-unified-preempt = false`, and `env.GGML_SYCL_OP_DISABLE = q8_0_wide_ncols` in Qwen4 presets (`tools/check-qwen4-settings.py` checks these).
- **Sparse prefill precision:** `GGML_SYCL_SPARSE_FA_PREFILL=1` + `GGML_SYCL_READ_*` is not bit-for-bit identical to the un-fused path due to FP16 rounding after accumulation (verified within normal greedy/logit tolerance on 60-question long-context evals; turn off if you need strict bit identity).
- **Optional SSD KV spill (`--ssd-kv-dir`):** OFF by default and stores unencrypted KV tensors; only enable on an encrypted filesystem.
