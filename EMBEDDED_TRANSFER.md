# Embedded MIG Transfer Checklist

MIG qualification transfers as a **test method**, not as a literal profile configuration. Record source evidence, translate resource intent, then re-probe the target rather than assuming equivalent memory or engine layouts.

| Area | RTX PRO 6000 source | Jetson Thor target | Required evidence |
|---|---|---|---|
| Architecture | GB202 Blackwell dGPU | GB10B Blackwell iGPU | Exact `nvidia-smi` identity and software release |
| Instance count | Up to four | Up to two; one compute plus one `+gfx` | `nvidia-smi -L` inventory |
| Memory | Dedicated 96 GB ECC-capable VRAM | Unified CPU/GPU system memory; profiles show `0gb` | Free/total memory from each workload result |
| Quarter profile | `1g.24gb` | `1g.0gb` | Sequential tensor throughput and latency |
| Graphics quarter | `1g.24gb+gfx` | `1g.0gb+gfx` | Graphics validation must be a separate target-native test |
| Full profile | `4g.96gb` | `3g.0gb` | Must run alone on both platforms |
| Power/thermal | Board-level dGPU sensors | Platform/SoC power and thermal controls | Target-native telemetry and platform limits |
| Isolation | Dedicated SM/cache/memory slices | Dedicated compute/cache/bandwidth; unified memory capacity | Concurrent jitter and throughput comparison |

## Required test sequence

1. Read-only platform probe and saved raw inventory.
2. Sequential smoke test on every instance.
3. Compute Sanitizer on each instance where supported.
4. Concurrent test only after sequential success.
5. Confirm each process sees exactly one CUDA device.
6. Compare per-instance throughput, finite-result checks, available memory, parent temperature, and configured/enforced power limits.
7. Repeat after reboot to detect profile/UUID persistence differences; bind production workloads from freshly discovered UUIDs, never hard-coded ones.
8. On Thor, add target-native CPU-memory-pressure and real-time latency tests because unified memory contention is absent from the discrete RTX source.

## Release gates

- Do not deploy solely because both devices are Blackwell.
- Do not translate `24gb` to a fixed Thor allocation; Thor MIG profile names use `0gb` because memory is unified.
- Do not use NCCL as a required MIG acceptance test; NVIDIA documents current MIG limitations.
- Do not enable MIG on IGX-SW 2.0. Its release notes explicitly prohibit it and warn of a dGPU recovery hazard.
- Re-check NVIDIA release notes on the exact target image immediately before configuration.

For safety-critical embedded deployments, this suite provides engineering evidence only. It is not a functional-safety certification, fault-injection campaign, or substitute for the target platform's safety manual and release qualification.
