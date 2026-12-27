# Intel Arc Pro B50 (`BMG-G21`) Linux / `xe` Driver & Runtime Notes

Known Linux kernel, container, and Level Zero (`xe` / NEO) behaviors observed during dual Arc Pro B50 (`BMG-G21`, Xe2) development and testing.

## 1. `RLIMIT_MEMLOCK` for `io_uring` Registered Buffers

- **Symptom:** Default `ulimit -l` (`8192 KiB`) causes `IORING_REGISTER_BUFFERS` to fail with `ENOMEM` once more than ~four 2 MiB buffers are registered.
- **Mitigation:** Raise `memlock` to `unlimited` (or `>= 4 GiB`) for `<user>` via `/etc/security/limits.d/`, and pass `--ulimit memlock=-1` when running engine containers.

## 2. Docker Default Seccomp & `io_uring`

- **Symptom:** Docker's default seccomp profile blocks `io_uring_setup`, `io_uring_enter`, and `io_uring_register` inside containers.
- **Behavior:** The SSD storage sink automatically falls back to the `pread` pool (`4.0–4.3 GB/s` `O_DIRECT`) when `io_uring` is unavailable. To test `io_uring` inside containers, supply a custom seccomp profile permitting those three syscalls on engine containers only.

## 3. `systemd-oomd` Under Heavy Page-Cache Pressure

- **Symptom:** Loading very large (`~100 GB+`) models with tight container memory limits can trigger `systemd-oomd` pressure kills on the user slice (`user@1000.service`).
- **Mitigation:** Inspect `journalctl -u systemd-oomd` and `dmesg`; consider setting `ManagedOOMPreference=avoid` (or `ManagedOOMMemoryPressure=`) on the user manager / long-running queue service so transient page-cache pressure during model loads cannot terminate unrelated services.

## 4. Dual-B50 PCIe Peer-to-Peer (P2P) & Cross-Card Visibility

- **No P2P across root ports:** On dual-B50 hosts where each card sits behind a separate root port (e.g., `PCIe Gen5 x8` + `PCIe Gen4 x4`), `zeDeviceCanAccessPeer` returns `0` in both directions and `sharedCrossDeviceAllocCapabilities == 0` even when `CONFIG_PCI_P2PDMA=y` is enabled in the kernel. Enabling direct P2P requires both NEO/`xe` discrete-BMG P2P support and root-complex ACS/P2P TLP forwarding in firmware/BIOS. Until then, cross-card transfers stage through host memory (~26 µs isolated per 20 KB exchange).
- **Host-USM write visibility during an active kernel:** Relaxed system-scope atomic stores to default host USM allocations may stay in the writing GPU's L3 until the kernel completes or flushes. Cross-device signaling probes should use uncached/write-combined host allocations (`ZE_HOST_MEM_ALLOC_FLAG_BIAS_UNCACHED` / `WRITE_COMBINED`) or explicit system-scope fences.

## 5. Long-Running Spin Kernels & `xe` Context Preemption

- **Symptom:** Unbounded GPU spin kernels on the `xe` driver may continue executing after the host process is killed (`SIGKILL`), keeping both GTs in `C0` and blocking subsequent GPU workloads until the kernel exits or the GT resets.
- **Mitigation:** Always bound device-side spin loops (e.g., `<= 1.8 s` with a sticky per-card abort flag) and keep diagnostic probes to a single work-item and `< 1 s` runtime. If a runaway kernel wedges a card, stop active inference containers on that card, check `dmesg` for `xe` engine reset messages, and use debugfs GT reset (`/sys/kernel/debug/dri/<n>/gt0/force_reset`, if exposed by the kernel) as a last resort.
