# Guarded MIG Qualification and Embedded Transfer

This project inventories and tests **already configured** NVIDIA Multi-Instance GPU (MIG) devices on the RTX PRO 6000 Blackwell Workstation Edition, then produces portable evidence for a Thor-class embedded target.

It contains no code that enables/disables MIG, changes display mode, creates/destroys GPU instances, resets a GPU, changes power limits, or reboots the host. Those operations are disruptive administrative maintenance—not test setup—and remain deliberately outside the automated harness.

## Current source-rig status

Read-only inspection on 2026-08-17 found:

- RTX PRO 6000 Blackwell Workstation Edition, 96 GB
- driver 610.57.04 (above NVIDIA's documented R575 minimum)
- vBIOS 98.02.81.00.07 (above NVIDIA's 98.02.55.00.00 minimum)
- a physical display is attached; `display_active` may change with desktop activity
- MIG mode reported as N/A and no MIG profiles exposed

This is consistent with the workstation card's factory graphics-mode prerequisite, but `nvidia-smi display_active` is **not** the persistent graphics/compute mode and the suite does not infer one from it. DisplayModeSelector is not currently installed, so persistent mode is reported as unverified. NVIDIA requires the Workstation/Max-Q card to be switched to compute display mode before MIG is available. On a single-card workstation that disables physical display output. The operator has confirmed SSH access from another machine, which satisfies the access prerequisite, but no mode change was performed while creating this project.

## Build and read-only verification

```bash
cd /home/dylan/projects/mig-testing
make
python3 -m unittest discover -s tests -v
python3 mig_test.py probe --gpu 0 --output results/source-probe.json
```

`probe` collects the exact parent UUID, driver, vBIOS, display/MIG states, live temperature and power sensors, exposed MIG devices, profile-list command results, and explicit qualification blockers. Diagnostic collection works even when the desktop is temporarily busy; the `test` command still requires the full three-sample idle gate. It performs no mutation.

Generate static placement and transfer plans:

```bash
python3 mig_test.py plan \
  --target rtx-pro-6000 \
  --profiles 1g.24gb,1g.24gb,1g.24gb,1g.24gb \
  --software 'CUDA 13.3' \
  --output results/rtx-plan.json

python3 mig_test.py plan \
  --target jetson-thor \
  --profiles 1g.0gb,1g.0gb+gfx \
  --software 'JetPack 7.2' \
  --output results/thor-transfer-plan.json
```

## Guarded workload test

This command works only after an administrator has configured MIG in a maintenance window. It refuses root, a display-active parent, a pending MIG transition, zero instances, more than four instances, existing compute jobs, a parent power limit above 90% of factory rating, unsafe idle readings, or unavailable sensors.

```bash
python3 mig_test.py test \
  --gpu 0 \
  --mode sequential \
  --duration 30 \
  --matrix-size 2048 \
  --sample-interval 0.5
```

Use `--mode concurrent` only after sequential tests pass. Each child receives exactly one `CUDA_VISIBLE_DEVICES=MIG-...` UUID and refuses to run if CUDA exposes anything other than one device. The native workload performs bounded FP16 tensor GEMM, checks finite results, records instance memory/throughput, and terminates automatically if its controller dies.

Parent telemetry is written every 0.2–1.0 seconds. Testing stops at 75 °C, with less than 10 °C driver thermal margin, on a power-limit change, failed limit enforcement, thermal slowdown, hardware power braking, a stopped fan at elevated temperature, the first sensor failure, logging failure, or workload failure. Sensor commands have a dedicated three-second timeout.

## Administrative maintenance boundary

Do not change display or MIG mode while the GPU owns a physical desktop, while CUDA/graphics processes exist, or without verified SSH plus out-of-band recovery. Before any maintenance:

1. Save this probe report and `nvidia-smi -q` output.
2. Confirm SSH reconnect after logout and confirm another display path or console recovery method.
3. Stop the display manager and every GPU client.
4. Confirm the exact PCI device/UUID and current power limit.
5. Use NVIDIA DisplayModeSelector 1.72.0 or newer, obtained from NVIDIA, following its own instructions.
6. Switch only this verified GPU to compute mode and follow the tool/vendor reboot requirements.
7. Re-run `probe`; proceed only if MIG changes from N/A to Disabled and profiles are listed.
8. Have an administrator enable MIG and create a reviewed profile placement using the official MIG guide.

The relevant NVIDIA commands are intentionally not wrapped in automation here. `nvidia-smi -mig`, `nvidia-smi mig -cgi/-cci`, instance destruction, GPU reset, and DisplayModeSelector can terminate contexts or remove display output. Review and enter them interactively during the maintenance window.

## Embedded transfer warning

“Embedded GPU” is not one interchangeable target:

- Jetson Thor with a MIG-capable JetPack release is the transferable integrated-GPU target.
- Thor iGPU supports at most two concurrent instances: one compute and one `+gfx` instance. It uses unified system memory, so profiles report `0gb`; RTX `24gb/48gb/96gb` names cannot be copied directly.
- Jetson/IGX Orin integrated GPUs are not treated as MIG targets by this suite.
- NVIDIA's current IGX-SW 2.0 release notes explicitly say MIG is unsupported for both iGPU and dGPU and warn not to enable MIG on its dGPU. The plan validator blocks `IGX-SW-2.0`.

See [EMBEDDED_TRANSFER.md](EMBEDDED_TRANSFER.md) for the qualification matrix.

## Sources

- [NVIDIA MIG supported GPUs](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-gpus.html)
- [NVIDIA MIG profiles](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/supported-mig-profiles.html)
- [NVIDIA MIG getting started and RTX display-mode prerequisite](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/latest/getting-started-with-mig.html)
- [NVIDIA MIG deployment considerations](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/deployment-considerations.html)
- [NVIDIA JetPack](https://developer.nvidia.com/embedded/jetpack)
- [NVIDIA IGX-SW 2.0 release notes](https://docs.nvidia.com/igx/user-guide/2.0/software-releases/software-release-2-0-thor-notes-pr.html)

No setup or cleanup command in this project uses `rm`.
