from pathlib import Path
import math
import threading
import tempfile
import unittest
from unittest import mock

import mig_test as mig


class MIGSafetyTests(unittest.TestCase):
    def setUp(self):
        self.parent = mig.ParentGPU(
            0, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "GPU-source",
            "610.57.04", "98.02.81.00.07", "Enabled", "Enabled", "Disabled", "Yes", 500, 600,
        )

    def sensor(self, **overrides):
        row = {field: "0" for field in mig.SENSOR_COLUMNS}
        row.update({
            "uuid": self.parent.uuid, "temperature.gpu": "40", "temperature.gpu.tlimit": "53",
            "power.draw": "50", "power.limit": "500", "power.default_limit": "600",
            "enforced.power.limit": "500", "utilization.gpu": "0", "memory.used": "100",
            "fan.speed": "30", "clocks_event_reasons.hw_thermal_slowdown": "Not Active",
            "clocks_event_reasons.hw_power_brake_slowdown": "Not Active",
            "clocks_event_reasons.sw_thermal_slowdown": "Not Active",
        })
        row.update(overrides)
        return row

    def test_rtx_plan_accepts_four_quarter_profiles(self):
        report = mig.validate_transfer_plan("rtx-pro-6000", ["1g.24gb"] * 4, "CUDA 13")
        self.assertEqual(len(report["profiles"]), 4)
        self.assertFalse(report["configuration_changes_performed"])

    def test_rtx_plan_rejects_overcommit(self):
        with self.assertRaises(mig.SafetyError):
            mig.validate_transfer_plan("rtx-pro-6000", ["2g.48gb"] * 3, "CUDA 13")

    def test_thor_allows_only_strict_portable_pair(self):
        report = mig.validate_transfer_plan(
            "jetson-thor", ["1g.0gb", "1g.0gb+gfx"], "JetPack 7.2"
        )
        self.assertIn("unified memory", report["portability_note"])
        with self.assertRaises(mig.SafetyError):
            mig.validate_transfer_plan("jetson-thor", ["2g.0gb", "1g.0gb+gfx"], "JetPack 7.2")

    def test_igx_sw_2_prohibition_is_encoded(self):
        with self.assertRaisesRegex(mig.SafetyError, "explicitly prohibit MIG"):
            mig.validate_transfer_plan("igx-thor", ["1g.0gb"], "IGX-SW-2.0")

    def test_thor_requires_explicit_mig_capable_jetpack(self):
        for software in ("unspecified", "JetPack 7.1"):
            with self.subTest(software=software), self.assertRaisesRegex(mig.SafetyError, "JetPack 7.2"):
                mig.validate_transfer_plan("jetson-thor", ["1g.0gb"], software)

    def test_orin_is_not_assumed_to_support_mig(self):
        with self.assertRaisesRegex(mig.SafetyError, "not valid MIG"):
            mig.validate_transfer_plan("orin", ["1g.0gb"], "JetPack")

    def test_parse_mig_devices(self):
        listing = """GPU 0: Test (UUID: GPU-parent)\n  MIG 1g.24gb Device 0: (UUID: MIG-abcd)\n  MIG 2g.48gb Device 1: (UUID: MIG-efgh)"""
        with mock.patch.object(mig, "run_command", return_value=listing):
            devices = mig.list_mig_devices()
        self.assertEqual([item.profile for item in devices], ["1g.24gb", "2g.48gb"])
        self.assertEqual(devices[0].uuid, "MIG-abcd")

    def test_mig_inventory_is_scoped_to_selected_parent(self):
        listing = """GPU 0: First (UUID: GPU-zero)
  MIG 1g.24gb Device 0: (UUID: MIG-zero)
GPU 1: Second (UUID: GPU-one)
  MIG 2g.48gb Device 0: (UUID: MIG-one)"""
        with mock.patch.object(mig, "run_command", return_value=listing):
            devices = mig.list_mig_devices(1)
        self.assertEqual([item.uuid for item in devices], ["MIG-one"])

    def test_compute_processes_are_scoped_to_selected_parent(self):
        output = """GPU-other, 10, other-parent, 10
MIG-other, 11, other-mig, 10
MIG-selected, 12, selected-mig, 10"""
        with mock.patch.object(mig, "run_command", return_value=output):
            processes = mig.compute_processes("GPU-selected", ["MIG-selected"])
        self.assertEqual([item["pid"] for item in processes], ["12"])

    def test_sensor_rejects_identity_change(self):
        with self.assertRaisesRegex(mig.SafetyError, "identity changed"):
            mig.validate_sensor(self.sensor(uuid="GPU-other"), self.parent, under_load=True)

    def test_sensor_rejects_temperature_cutoff(self):
        with self.assertRaisesRegex(mig.SafetyError, "safety cutoff"):
            mig.validate_sensor(self.sensor(**{"temperature.gpu": "75", "temperature.gpu.tlimit": "18"}),
                                self.parent, under_load=True)

    def test_sensor_rejects_power_limit_change(self):
        with self.assertRaisesRegex(mig.SafetyError, "power limit changed"):
            mig.validate_sensor(self.sensor(**{"power.limit": "550"}), self.parent, under_load=True)

    def test_sensor_rejects_hardware_power_brake(self):
        row = self.sensor(**{"clocks_event_reasons.hw_power_brake_slowdown": "Active"})
        with self.assertRaisesRegex(mig.SafetyError, "unsafe clock event"):
            mig.validate_sensor(row, self.parent, under_load=True)

    def test_preflight_rejects_factory_power(self):
        unsafe = mig.ParentGPU(**{**self.parent.__dict__, "power_limit_w": 600})
        with self.assertRaisesRegex(mig.SafetyError, "90%"):
            mig.require_test_preflight(unsafe, [mig.MIGDevice("1g.24gb", 0, "MIG-a")])

    def test_preflight_never_enables_mig(self):
        disabled = mig.ParentGPU(**{**self.parent.__dict__, "mig_current": "Disabled"})
        with self.assertRaisesRegex(mig.SafetyError, "will not enable"):
            mig.require_test_preflight(disabled, [])

    def test_preflight_rejects_duplicate_mig_uuids(self):
        devices = [mig.MIGDevice("1g.24gb", 0, "MIG-same"),
                   mig.MIGDevice("1g.24gb", 1, "MIG-same")]
        with self.assertRaisesRegex(mig.SafetyError, "duplicate MIG UUIDs"):
            mig.require_test_preflight(self.parent, devices)

    def test_successful_preflight_checks_three_idle_samples(self):
        device = mig.MIGDevice("1g.24gb", 0, "MIG-one")
        with mock.patch.object(mig, "compute_processes", return_value=[]), \
             mock.patch.object(mig, "sensor_row", return_value=self.sensor()) as reader, \
             mock.patch.object(mig.time, "sleep"):
            mig.require_test_preflight(self.parent, [device])
        self.assertEqual(reader.call_count, 3)

    def test_monitor_stops_on_first_sensor_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            stop = threading.Event()
            monitor = mig.Monitor(self.parent, Path(directory) / "telemetry.csv", stop, 0.01)
            with mock.patch.object(mig, "sensor_row", side_effect=mig.SafetyError("offline")) as reader:
                monitor.start(); monitor.join(timeout=1)
            self.assertTrue(stop.is_set())
            self.assertEqual(monitor.failure, "offline")
            self.assertEqual(reader.call_count, 1)

    def test_workload_environment_pins_mig_uuid(self):
        with mock.patch.dict(mig.os.environ, {"CUDA_VISIBLE_DEVICES": "MIG-wrong"}):
            environment = mig.workload_environment("MIG-selected")
        self.assertEqual(environment["CUDA_VISIBLE_DEVICES"], "MIG-selected")

    def test_workload_result_requires_isolation_and_finite_measurements(self):
        valid = {"device_name": self.parent.name, "visible_device_count": 1,
                 "total_memory_bytes": 1024, "iterations": 10, "elapsed_seconds": 1,
                 "tflops": 2, "checksum": 0.5, "finite": True}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text(__import__("json").dumps(valid), encoding="utf-8")
            self.assertEqual(mig.validate_workload_result(path)["visible_device_count"], 1)
            valid["visible_device_count"] = 2
            path.write_text(__import__("json").dumps(valid), encoding="utf-8")
            with self.assertRaisesRegex(mig.SafetyError, "exactly one"):
                mig.validate_workload_result(path)
            valid["visible_device_count"] = True
            path.write_text(__import__("json").dumps(valid), encoding="utf-8")
            with self.assertRaisesRegex(mig.SafetyError, "non-numeric measurements"):
                mig.validate_workload_result(path)

    def test_workload_runner_refuses_root(self):
        args = type("Args", (), {})()
        with mock.patch.object(mig.os, "geteuid", return_value=0), \
             self.assertRaisesRegex(mig.SafetyError, "unprivileged"):
            mig.run_tests(args)

    def test_version_comparison(self):
        self.assertGreaterEqual(mig.version_tuple("610.57.04"), mig.version_tuple("575.51.03"))
        self.assertGreaterEqual(mig.version_tuple("98.02.81.00.07"), mig.version_tuple("98.02.55.00.00"))

    def test_nonfinite_numbers_fail_closed(self):
        for value in ("N/A", str(math.inf), str(math.nan)):
            with self.subTest(value=value), self.assertRaises(mig.SafetyError):
                mig.number(value, "sensor")

    def test_project_contains_no_mig_mutation_invocations(self):
        source = Path(mig.__file__).read_text(encoding="utf-8")
        for forbidden in ('"-mig"', '"-cgi"', '"-cci"', '"-dgi"', '"-dci"'):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
