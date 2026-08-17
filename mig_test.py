#!/usr/bin/env python3
"""Read-only MIG qualification and guarded workload runner."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

MAX_TEMP_C = 75.0
MIN_TLIMIT_MARGIN_C = 10.0
MAX_IDLE_TEMP_C = 45.0
MAX_IDLE_POWER_W = 100.0
MAX_IDLE_UTILIZATION = 10.0
MAX_DURATION_S = 120.0
MAX_MATRIX = 4096
MAX_INSTANCES = 4
MIN_OUTPUT_FREE = 100 * 1024 * 1024
RTX_PROFILES = {
    "1g.24gb", "1g.24gb+me", "1g.24gb+gfx", "1g.24gb+me.all", "1g.24gb-me",
    "2g.48gb", "2g.48gb+gfx", "2g.48gb+me.all", "2g.48gb-me",
    "4g.96gb", "4g.96gb+gfx",
}
THOR_PROFILES = {
    "1g.0gb", "1g.0gb+me", "1g.0gb+gfx", "2g.0gb", "2g.0gb+gfx",
    "3g.0gb", "3g.0gb+gfx",
}
SENSOR_FIELDS = (
    "timestamp,index,uuid,name,temperature.gpu,temperature.gpu.tlimit,power.draw,"
    "power.limit,power.default_limit,enforced.power.limit,utilization.gpu,memory.used,fan.speed,"
    "clocks_event_reasons.hw_thermal_slowdown,"
    "clocks_event_reasons.hw_power_brake_slowdown,"
    "clocks_event_reasons.sw_thermal_slowdown"
)
SENSOR_COLUMNS = SENSOR_FIELDS.split(",")


class SafetyError(RuntimeError):
    pass


class HardwareGuardrailError(SafetyError):
    pass


@dataclass(frozen=True)
class ParentGPU:
    index: int
    name: str
    uuid: str
    driver: str
    vbios: str
    mig_current: str
    mig_pending: str
    display_active: str
    display_attached: str
    power_limit_w: float
    default_limit_w: float


@dataclass(frozen=True)
class MIGDevice:
    profile: str
    device_index: int
    uuid: str


def run_command(args: Sequence[str], timeout: float = 20, env: Optional[dict[str, str]] = None) -> str:
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                                check=False, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SafetyError(f"command failed: {args[0]}: {exc}") from exc
    if result.returncode != 0:
        raise SafetyError(f"{' '.join(args)} failed: {(result.stderr or result.stdout).strip()}")
    return result.stdout.strip()


def optional_command(args: Sequence[str]) -> dict[str, object]:
    try:
        return {"ok": True, "output": run_command(args)}
    except SafetyError as exc:
        return {"ok": False, "output": str(exc)}


def number(value: str, field: str) -> float:
    if value.strip() in {"", "N/A", "[N/A]", "[Not Supported]"}:
        raise SafetyError(f"required field {field} is unavailable")
    try:
        result = float(value.strip())
    except ValueError as exc:
        raise SafetyError(f"invalid {field}: {value!r}") from exc
    if not math.isfinite(result):
        raise SafetyError(f"non-finite {field}")
    return result


def query_parent(gpu: int) -> ParentGPU:
    fields = ("index,name,uuid,driver_version,vbios_version,mig.mode.current,mig.mode.pending,"
              "display_active,display_attached,power.limit,power.default_limit")
    row = list(csv.reader(run_command([
        "nvidia-smi", f"--id={gpu}", f"--query-gpu={fields}", "--format=csv,noheader,nounits"
    ]).splitlines()))
    if len(row) != 1 or len(row[0]) != 11:
        raise SafetyError("expected exactly one parent GPU")
    values = [item.strip() for item in row[0]]
    if not re.search(r"RTX\s+PRO\s+6000\s+Blackwell", values[1], re.I):
        raise SafetyError(f"unsupported source GPU: {values[1]}")
    if not values[2].startswith("GPU-"):
        raise SafetyError("invalid parent GPU UUID")
    return ParentGPU(int(number(values[0], "index")), values[1], values[2], values[3], values[4],
                     values[5], values[6], values[7], values[8], number(values[9], "power.limit"),
                     number(values[10], "power.default_limit"))


def sensor_row(uuid: str) -> dict[str, str]:
    rows = list(csv.reader(run_command([
        "nvidia-smi", f"--id={uuid}", f"--query-gpu={SENSOR_FIELDS}",
        "--format=csv,noheader,nounits",
    ], timeout=3).splitlines()))
    if len(rows) != 1 or len(rows[0]) != len(SENSOR_COLUMNS):
        raise SafetyError("incomplete parent telemetry")
    return dict(zip(SENSOR_COLUMNS, (item.strip() for item in rows[0])))


def validate_sensor(row: dict[str, str], parent: ParentGPU, under_load: bool) -> None:
    if row["uuid"] != parent.uuid:
        raise HardwareGuardrailError("parent GPU identity changed")
    temp = number(row["temperature.gpu"], "temperature.gpu")
    tlimit = number(row["temperature.gpu.tlimit"], "temperature.gpu.tlimit")
    power_draw = number(row["power.draw"], "power.draw")
    if temp < -10 or power_draw < 0:
        raise HardwareGuardrailError("implausible parent sensor reading")
    if MAX_TEMP_C > temp + tlimit - MIN_TLIMIT_MARGIN_C:
        raise HardwareGuardrailError("75 C cutoff lacks required margin to driver operating threshold")
    if temp >= MAX_TEMP_C:
        raise HardwareGuardrailError(f"GPU reached {temp:g} C safety cutoff")
    requested = number(row["power.limit"], "power.limit")
    enforced = number(row["enforced.power.limit"], "enforced.power.limit")
    if abs(requested - parent.power_limit_w) > 1 or enforced > parent.power_limit_w + 1:
        raise HardwareGuardrailError("parent GPU power limit changed or is not enforced")
    for field in SENSOR_COLUMNS[-3:]:
        if row[field].strip().lower() != "not active":
            raise HardwareGuardrailError(f"unsafe clock event: {field}={row[field]}")
    if temp >= 60 and number(row["fan.speed"], "fan.speed") <= 0:
        raise HardwareGuardrailError("fan reports 0% at elevated temperature")
    if not under_load:
        if temp > MAX_IDLE_TEMP_C:
            raise HardwareGuardrailError(f"idle temperature too high: {temp:g} C")
        if power_draw > MAX_IDLE_POWER_W:
            raise HardwareGuardrailError("idle board power exceeds 100 W")
        if number(row["utilization.gpu"], "utilization.gpu") > MAX_IDLE_UTILIZATION:
            raise HardwareGuardrailError("GPU is not idle")


def list_mig_devices(gpu_index: Optional[int] = None) -> list[MIGDevice]:
    devices = []
    current_gpu: Optional[int] = None
    gpu_pattern = re.compile(r"^GPU\s+(\d+):")
    pattern = re.compile(r"^\s*MIG\s+(.+?)\s+Device\s+(\d+):\s+\(UUID:\s+(MIG-[^)]+)\)")
    for line in run_command(["nvidia-smi", "-L"]).splitlines():
        gpu_match = gpu_pattern.match(line)
        if gpu_match:
            current_gpu = int(gpu_match.group(1))
            continue
        match = pattern.match(line)
        if match and (gpu_index is None or current_gpu == gpu_index):
            devices.append(MIGDevice(match.group(1), int(match.group(2)), match.group(3)))
    return devices


def compute_processes(uuid: str, mig_uuids: Sequence[str] = ()) -> list[dict[str, str]]:
    fields = ("gpu_uuid", "pid", "process_name", "used_memory")
    output = run_command([
        "nvidia-smi", f"--query-compute-apps={','.join(fields)}", "--format=csv,noheader,nounits"
    ])
    if not output:
        return []
    result = []
    selected_uuids = set(mig_uuids)
    for values in csv.reader(output.splitlines()):
        if len(values) != 4:
            raise SafetyError("ambiguous compute process inventory")
        row = dict(zip(fields, (item.strip() for item in values)))
        if row["gpu_uuid"] == uuid or row["gpu_uuid"] in selected_uuids:
            result.append(row)
    return result


def version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part, 16 if any(c in "abcdefABCDEF" for c in part) else 10)
                 for part in text.split("."))


def probe_report(gpu: int) -> dict[str, object]:
    parent = query_parent(gpu)
    sensors = sensor_row(parent.uuid)
    validate_sensor(sensors, parent, under_load=True)
    mig_devices = list_mig_devices(parent.index)
    persistent_mode_unverified = parent.mig_current.lower() not in {"enabled", "disabled"}
    readiness_blockers = []
    if persistent_mode_unverified:
        readiness_blockers.append(
            "persistent graphics/compute display mode is unverified; DisplayModeSelector is required"
        )
    if parent.mig_current.lower() != "enabled" or parent.mig_pending.lower() != "enabled":
        readiness_blockers.append("MIG is not already enabled and stable")
    if parent.power_limit_w > parent.default_limit_w * 0.90 + 1:
        readiness_blockers.append("parent power limit exceeds strict 90% factory ceiling")
    if number(sensors["temperature.gpu"], "temperature.gpu") > MAX_IDLE_TEMP_C:
        readiness_blockers.append("parent temperature exceeds idle gate")
    if number(sensors["power.draw"], "power.draw") > MAX_IDLE_POWER_W:
        readiness_blockers.append("parent power draw exceeds idle gate")
    if number(sensors["utilization.gpu"], "utilization.gpu") > MAX_IDLE_UTILIZATION:
        readiness_blockers.append("parent utilization exceeds idle gate")
    processes = compute_processes(parent.uuid, [item.uuid for item in mig_devices])
    if processes:
        readiness_blockers.append("active compute processes detected")
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parent": asdict(parent),
        "sensor_snapshot": sensors,
        "mig_devices": [asdict(item) for item in mig_devices],
        "gpu_instance_profiles": optional_command(["nvidia-smi", "mig", "-i", str(gpu), "-lgip"]),
        "compute_instance_profiles": optional_command(["nvidia-smi", "mig", "-i", str(gpu), "-lcip"]),
        "minimum_requirements": {
            "driver_at_least_575_51_03": version_tuple(parent.driver) >= version_tuple("575.51.03"),
            "vbios_at_least_98_02_55_00_00": version_tuple(parent.vbios) >= version_tuple("98.02.55.00.00"),
        },
        "persistent_display_mode_unverified": persistent_mode_unverified,
        "qualification_ready": not readiness_blockers,
        "readiness_blockers": readiness_blockers,
        "active_compute_processes": processes,
        "configuration_changes_performed": False,
    }


def validate_transfer_plan(target: str, profiles: Sequence[str], software: str) -> dict[str, object]:
    if not profiles:
        raise SafetyError("at least one profile is required")
    normalized = [item.removeprefix("MIG ").strip() for item in profiles]
    if target == "rtx-pro-6000":
        unknown = set(normalized) - RTX_PROFILES
        units = sum(int(item[0]) for item in normalized)
        if unknown or len(normalized) > 4 or units > 4:
            raise SafetyError(f"invalid RTX PRO 6000 profile placement: {sorted(unknown)}")
        portability = "source-only; translate profiles before deploying to embedded Thor"
    elif target in {"jetson-thor", "igx-thor"}:
        unknown = set(normalized) - THOR_PROFILES
        if unknown:
            raise SafetyError(f"unsupported Thor profiles: {sorted(unknown)}")
        normalized_software = re.sub(r"[\s_-]+", "-", software.strip().lower())
        if "igx" in target and normalized_software.startswith("igx-sw-2.0"):
            raise SafetyError("IGX-SW 2.0 release notes explicitly prohibit MIG; use a supported future release")
        jetpack = re.search(r"jetpack\s*([0-9]+(?:\.[0-9]+)?)", software, re.I)
        if not jetpack or tuple(int(part) for part in jetpack.group(1).split(".")) < (7, 2):
            raise SafetyError("Thor transfer requires an explicitly identified JetPack 7.2 or newer MIG-capable image")
        if len(normalized) > 2:
            raise SafetyError("Thor supports at most two concurrent MIG instances")
        if len(normalized) == 2 and set(normalized) != {"1g.0gb", "1g.0gb+gfx"}:
            raise SafetyError("strict portable Thor pair is 1g.0gb plus 1g.0gb+gfx")
        if any(item.startswith("3g.") for item in normalized) and len(normalized) != 1:
            raise SafetyError("full Thor profile cannot coexist with another instance")
        portability = "Thor uses unified memory; 0gb names do not mean zero usable system memory"
    else:
        raise SafetyError("Orin and generic embedded GPUs are not valid MIG transfer targets")
    return {"target": target, "software": software, "profiles": normalized,
            "portability_note": portability, "configuration_changes_performed": False}


class Monitor(threading.Thread):
    def __init__(self, parent: ParentGPU, path: Path, stop: threading.Event, interval: float):
        super().__init__(daemon=True)
        self.parent, self.path, self.stop_event, self.interval = parent, path, stop, interval
        self.ready = threading.Event()
        self.failure: Optional[str] = None

    def run(self) -> None:
        try:
            with self.path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=SENSOR_COLUMNS)
                writer.writeheader(); handle.flush()
                power_excesses = 0
                while not self.stop_event.is_set():
                    try:
                        row = sensor_row(self.parent.uuid)
                        validate_sensor(row, self.parent, under_load=True)
                        tolerance = max(5.0, self.parent.power_limit_w * 0.05)
                        if number(row["power.draw"], "power.draw") > self.parent.power_limit_w + tolerance:
                            power_excesses += 1
                            if power_excesses >= 2:
                                raise HardwareGuardrailError("sustained parent power draw exceeds guarded ceiling")
                        else:
                            power_excesses = 0
                        writer.writerow(row); handle.flush()
                        self.ready.set()
                    except Exception as exc:
                        self.failure = str(exc); self.stop_event.set(); break
                    self.stop_event.wait(self.interval)
        except Exception as exc:
            self.failure = f"telemetry logger failed: {exc}"; self.stop_event.set()
        finally:
            self.ready.set()


def stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is None:
        process.terminate()
        try: process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait(timeout=2)


def workload_environment(uuid: str) -> dict[str, str]:
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = uuid
    return environment


def validate_workload_result(path: Path) -> dict[str, object]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SafetyError(f"invalid MIG workload result: {exc}") from exc
    required = ("device_name", "visible_device_count", "total_memory_bytes", "iterations",
                "elapsed_seconds", "tflops", "checksum", "finite")
    if not isinstance(result, dict) or any(field not in result for field in required):
        raise SafetyError("MIG workload result is missing required fields")
    if not isinstance(result["device_name"], str) or not result["device_name"].strip():
        raise SafetyError("MIG workload result has no device identity")
    integer_fields = [result[field] for field in
                      ("visible_device_count", "total_memory_bytes", "iterations")]
    measurements = [result[field] for field in ("elapsed_seconds", "tflops", "checksum")]
    if (any(not isinstance(value, int) or isinstance(value, bool) for value in integer_fields)
            or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                   for value in measurements)):
        raise SafetyError("MIG workload result contains non-numeric measurements")
    if result["visible_device_count"] != 1:
        raise SafetyError("MIG workload did not see exactly one CUDA device")
    numeric = [*(float(value) for value in integer_fields[1:]),
               *(float(value) for value in measurements)]
    if not all(math.isfinite(value) for value in numeric) or any(value <= 0 for value in numeric[:4]):
        raise SafetyError("MIG workload result contains invalid measurements")
    if result["finite"] is not True:
        raise SafetyError("MIG workload result failed its finite-value check")
    return result


def require_test_preflight(parent: ParentGPU, devices: Sequence[MIGDevice]) -> None:
    if parent.mig_current.lower() != "enabled" or parent.mig_pending.lower() != "enabled":
        raise SafetyError("MIG must already be enabled and stable; this suite will not enable it")
    if parent.display_active.lower() == "enabled":
        raise SafetyError("compute qualification refuses a display-active parent GPU")
    if not devices or len(devices) > MAX_INSTANCES:
        raise SafetyError("expected 1..4 existing MIG devices")
    if len({item.uuid for item in devices}) != len(devices):
        raise SafetyError("duplicate MIG UUIDs in device inventory")
    if parent.power_limit_w > parent.default_limit_w * 0.90 + 1:
        raise SafetyError("parent power limit must be at most 90% of factory rating")
    if compute_processes(parent.uuid, [item.uuid for item in devices]):
        raise SafetyError("existing compute processes make the GPU non-exclusive")
    for _ in range(3):
        validate_sensor(sensor_row(parent.uuid), parent, under_load=False)
        time.sleep(1)


def run_tests(args: argparse.Namespace) -> Path:
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        raise SafetyError("workload qualification must run unprivileged")
    parent = query_parent(args.gpu)
    devices = list_mig_devices(parent.index)
    require_test_preflight(parent, devices)
    binary = Path(__file__).parent / "workloads" / "mig_smoke"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise SafetyError("run `make` before testing")
    output_root = args.output_dir.resolve()
    existing = output_root
    while not existing.exists(): existing = existing.parent
    if shutil.disk_usage(existing).free < MIN_OUTPUT_FREE:
        raise SafetyError("less than 100 MiB free for results")
    run_dir = output_root / f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"parent": asdict(parent), "devices": [asdict(item) for item in devices],
                "duration_s": args.duration, "matrix_size": args.matrix_size,
                "configuration_changes_performed": False}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    stop = threading.Event(); monitor = Monitor(parent, run_dir / "telemetry.csv", stop, args.sample_interval)
    processes: list[subprocess.Popen[str]] = []
    handles = []
    result_paths: list[Path] = []
    try:
        monitor.start()
        if not monitor.ready.wait(20) or monitor.failure:
            raise SafetyError(monitor.failure or "telemetry did not start")
        if compute_processes(parent.uuid, [item.uuid for item in devices]):
            raise SafetyError("GPU acquired by another compute process before workload launch")
        for position, device in enumerate(devices):
            env = workload_environment(device.uuid)
            point = run_dir / f"instance-{position}"
            point.mkdir(exist_ok=False)
            stdout = (point / "stdout.log").open("w", encoding="utf-8")
            stderr = (point / "stderr.log").open("w", encoding="utf-8")
            handles.extend((stdout, stderr))
            result_path = point / "result.json"
            result_paths.append(result_path)
            process = subprocess.Popen([
                str(binary), "--duration", str(args.duration), "--matrix-size", str(args.matrix_size),
                "--output", str(result_path)
            ], stdout=stdout, stderr=stderr, text=True, env=env, start_new_session=True)
            processes.append(process)
            if args.mode == "sequential":
                while process.poll() is None and not stop.wait(0.25): pass
                if stop.is_set(): stop_process(process)
                if process.wait() != 0: raise SafetyError(f"MIG workload {position} failed")
                validate_workload_result(result_path)
        if args.mode == "concurrent":
            while any(item.poll() is None for item in processes) and not stop.wait(0.25): pass
            if stop.is_set():
                for item in processes: stop_process(item)
            if any(item.wait() != 0 for item in processes): raise SafetyError("concurrent MIG workload failed")
            for result_path in result_paths:
                validate_workload_result(result_path)
        if monitor.failure: raise SafetyError(monitor.failure)
    finally:
        stop.set()
        for process in processes:
            stop_process(process)
        for handle in handles:
            handle.close()
        if monitor.ident is not None: monitor.join(timeout=10)
    if monitor.is_alive():
        raise SafetyError("telemetry monitor did not stop")
    if monitor.failure:
        raise SafetyError(monitor.failure)
    return run_dir


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe"); probe.add_argument("--gpu", type=int, required=True)
    probe.add_argument("--output", type=Path)
    plan = sub.add_parser("plan"); plan.add_argument("--target", required=True,
        choices=("rtx-pro-6000", "jetson-thor", "igx-thor", "orin"))
    plan.add_argument("--profiles", required=True); plan.add_argument("--software", default="unspecified")
    plan.add_argument("--output", type=Path)
    test = sub.add_parser("test"); test.add_argument("--gpu", type=int, required=True)
    test.add_argument("--mode", choices=("sequential", "concurrent"), default="sequential")
    test.add_argument("--duration", type=float, default=30); test.add_argument("--matrix-size", type=int, default=2048)
    test.add_argument("--sample-interval", type=float, default=0.5)
    test.add_argument("--output-dir", type=Path, default=Path("results"))
    return root


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "probe":
            report = probe_report(args.gpu)
        elif args.command == "plan":
            report = validate_transfer_plan(args.target, args.profiles.split(","), args.software)
        else:
            if not 10 <= args.duration <= MAX_DURATION_S or not 256 <= args.matrix_size <= MAX_MATRIX:
                raise SafetyError("duration must be 10..120 seconds and matrix size 256..4096")
            if not 0.2 <= args.sample_interval <= 1.0:
                raise SafetyError("sample interval must be 0.2..1.0 seconds")
            path = run_tests(args); print(f"Results: {path}"); return 0
        text = json.dumps(report, indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text, encoding="utf-8")
        print(text, end="")
        return 0
    except (SafetyError, OSError, KeyboardInterrupt) as exc:
        print(f"SAFE STOP: {exc}", file=sys.stderr); return 2


if __name__ == "__main__":
    raise SystemExit(main())
