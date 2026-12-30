"""Unit tests for scripts/check_gpu_env.py."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_gpu_env", ROOT / "scripts/check_gpu_env.py")
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


MACOS_M3_JSON = json.dumps(
    {
        "SPDisplaysDataType": [
            {
                "_name": "Apple M3 Pro",
                "sppci_model": "Apple M3 Pro",
                "spdisplays_vendor": "sppci_vendor_Apple",
                "sppci_cores": "14",
                "spdisplays_mtlgpufamilysupport": "spdisplays_metal4",
            }
        ]
    }
)

MACOS_TEXT = """Graphics/Displays:

    Apple M3 Pro:

      Chipset Model: Apple M3 Pro
      Type: GPU
      Total Number of Cores: 14
      Vendor: Apple (0x106b)
      Metal Support: Metal 3
"""

VULKAN_NVIDIA_T4 = """==========
VULKANINFO
==========

Vulkan Instance Version: 1.3.204

Devices:
========
GPU0:
\tapiVersion         = 1.3.289
\tdriverVersion      = 570.124.06
\tvendorID           = 0x10de
\tdeviceID           = 0x1eb8
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = Tesla T4
\tdriverID           = DRIVER_ID_NVIDIA_PROPRIETARY
\tdriverName         = NVIDIA
\tdriverInfo         = 570.124.06
"""

VULKAN_LLVMPIPE_ONLY = """==========
VULKANINFO
==========

Devices:
========
GPU0:
\tapiVersion         = 1.3.255
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = llvmpipe (LLVM 15.0.7, 256 bits)
\tdriverName         = llvmpipe
\tdriverInfo         = Mesa 23.2.1 (LLVM 15.0.7)
"""

VULKAN_SWIFTSHADER_ONLY = """Devices:
========
GPU0:
\tapiVersion         = 1.3.0
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = SwiftShader Device (Subzero)
"""

WINDOWS_PS_SINGLE = json.dumps(
    {
        "Name": "AMD Radeon RX 7800 XT",
        "DriverVersion": "32.0.11021.1011",
        "AdapterCompatibility": "Advanced Micro Devices, Inc.",
        "Status": "OK",
    }
)

WINDOWS_PS_SOFTWARE = json.dumps(
    [
        {
            "Name": "Microsoft Basic Render Driver",
            "DriverVersion": "10.0.26100.1",
            "AdapterCompatibility": "Microsoft",
            "Status": "OK",
        }
    ]
)

DXDIAG_SAMPLE = """------------------
System Information
------------------
Operating System: Windows 11 Pro

---------------
Display Devices
---------------
           Card name: Intel(R) Arc(TM) Graphics
        Manufacturer: Intel Corporation
      Driver Version: 31.0.101.5592
"""


def fake_runner(responses: dict[tuple[str, ...], tuple[int | None, str, str]]):
    def _run(cmd: list[str], timeout: float = 15.0) -> tuple[int | None, str, str]:
        for prefix, result in responses.items():
            if tuple(cmd[: len(prefix)]) == prefix:
                return result
        return None, "", f"{cmd[0]} not found"

    return _run


class CheckGpuEnvTest(unittest.TestCase):
    def test_macos_metal_json_detection(self):
        runner = fake_runner(
            {
                ("system_profiler", "SPDisplaysDataType", "-json"): (0, MACOS_M3_JSON, ""),
            }
        )
        report = MOD.collect_environment(
            system_override="Darwin",
            release_override="24.0.0",
            machine_override="arm64",
            run_cmd=runner,
        )
        self.assertTrue(report["has_hardware_gpu"])
        self.assertFalse(report["only_software_fallback"])
        self.assertEqual(report["preferred_wgpu_backend"], "metal")
        self.assertTrue(report["apis"]["metal"])
        self.assertEqual(len(report["hardware_gpus"]), 1)
        gpu = report["hardware_gpus"][0]
        self.assertEqual(gpu["name"], "Apple M3 Pro")
        self.assertEqual(gpu["vendor"], "Apple")
        self.assertEqual(gpu["cores"], 14)
        self.assertEqual(gpu["metal_support"], "Metal 4")
        self.assertEqual(report["warnings"], [])

    def test_macos_falls_back_to_text_output(self):
        runner = fake_runner(
            {
                ("system_profiler", "SPDisplaysDataType", "-json"): (0, "{not valid json", ""),
                ("system_profiler", "SPDisplaysDataType"): (0, MACOS_TEXT, ""),
            }
        )
        report = MOD.collect_environment(
            system_override="Darwin",
            release_override="24.0.0",
            machine_override="arm64",
            run_cmd=runner,
        )
        self.assertTrue(report["has_hardware_gpu"])
        self.assertEqual(report["hardware_gpus"][0]["metal_support"], "Metal 3")
        self.assertEqual(report["hardware_gpus"][0]["cores"], 14)

    def test_linux_nvidia_and_hardware_vulkan(self):
        runner = fake_runner(
            {
                ("nvidia-smi",): (0, "Tesla T4, 570.124.06, 15360 MiB\n", ""),
                ("vulkaninfo", "--summary"): (0, VULKAN_NVIDIA_T4, ""),
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            icd = Path(tmpdir) / "nvidia_icd.json"
            icd.write_text("{}", encoding="utf-8")
            report = MOD.collect_environment(
                system_override="Linux",
                release_override="6.1.85",
                machine_override="x86_64",
                run_cmd=runner,
                env={"VK_DRIVER_FILES": "/usr/share/vulkan/icd.d/nvidia_icd.json"},
                icd_dirs=[Path(tmpdir)],
            )
        self.assertTrue(report["has_hardware_gpu"])
        self.assertFalse(report["only_software_fallback"])
        self.assertEqual(report["preferred_wgpu_backend"], "vulkan")
        self.assertTrue(report["apis"]["vulkan"])
        self.assertEqual(report["hardware_gpus"][0]["name"], "Tesla T4")
        self.assertEqual(report["nvidia_gpus"][0]["driver_version"], "570.124.06")
        self.assertEqual(report["warnings"], [])

    def test_linux_software_only_warns(self):
        for label, payload in (
            ("llvmpipe", VULKAN_LLVMPIPE_ONLY),
            ("SwiftShader", VULKAN_SWIFTSHADER_ONLY),
        ):
            with self.subTest(label=label):
                runner = fake_runner({("vulkaninfo", "--summary"): (0, payload, "")})
                report = MOD.collect_environment(
                    system_override="Linux",
                    release_override="6.1.85",
                    machine_override="x86_64",
                    run_cmd=runner,
                    env={},
                    icd_dirs=[],
                )
                self.assertFalse(report["has_hardware_gpu"])
                self.assertTrue(report["only_software_fallback"])
                self.assertTrue(
                    any("software fallback" in w.lower() for w in report["warnings"]),
                    report["warnings"],
                )

    def test_linux_nvidia_vulkan_icd_mismatch_warns(self):
        runner = fake_runner(
            {
                ("nvidia-smi",): (0, "NVIDIA L4, 580.12.01, 23034 MiB\n", ""),
                ("vulkaninfo", "--summary"): (0, VULKAN_LLVMPIPE_ONLY, ""),
            }
        )
        report = MOD.collect_environment(
            system_override="Linux",
            release_override="6.1.85",
            machine_override="x86_64",
            run_cmd=runner,
            env={},
            icd_dirs=[],
        )
        self.assertFalse(report["has_hardware_gpu"])
        self.assertTrue(report["only_software_fallback"])
        self.assertTrue(
            any("nvidia_icd.json" in w for w in report["warnings"]),
            report["warnings"],
        )

    def test_macos_unsupported_metal_not_counted_as_hardware(self):
        payload = json.dumps(
            {
                "SPDisplaysDataType": [
                    {
                        "_name": "Legacy GPU",
                        "sppci_model": "Legacy GPU",
                        "spdisplays_mtlgpufamilysupport": "spdisplays_not_supported",
                    }
                ]
            }
        )
        runner = fake_runner(
            {("system_profiler", "SPDisplaysDataType", "-json"): (0, payload, "")}
        )
        report = MOD.collect_environment(
            system_override="Darwin",
            release_override="24.0.0",
            machine_override="x86_64",
            run_cmd=runner,
        )
        self.assertFalse(report["has_hardware_gpu"])
        self.assertFalse(report["apis"]["metal"])
        self.assertTrue(report["warnings"])

    def test_windows_powershell_hardware_and_software(self):
        hw_runner = fake_runner({("powershell",): (0, WINDOWS_PS_SINGLE, "")})
        hw_report = MOD.collect_environment(
            system_override="Windows",
            release_override="11",
            machine_override="AMD64",
            run_cmd=hw_runner,
        )
        self.assertTrue(hw_report["has_hardware_gpu"])
        self.assertEqual(hw_report["preferred_wgpu_backend"], "dx12")
        self.assertEqual(hw_report["hardware_gpus"][0]["name"], "AMD Radeon RX 7800 XT")
        self.assertTrue(
            all("--locked" in cmd for cmd in hw_report["recommended_commands"]),
            hw_report["recommended_commands"],
        )
        self.assertTrue(
            any("$env:WGPU_BACKEND='dx12'" in cmd for cmd in hw_report["recommended_commands"]),
            hw_report["recommended_commands"],
        )
        self.assertTrue(
            any(" parity " in cmd for cmd in hw_report["recommended_commands"]),
            hw_report["recommended_commands"],
        )
        self.assertTrue(
            any(" render --gpu " in cmd for cmd in hw_report["recommended_commands"]),
            hw_report["recommended_commands"],
        )

        for adapter_name in (
            "Microsoft Basic Render Driver",
            "Microsoft Basic Display Adapter",
            "Microsoft 基本ディスプレイ アダプター",
            "Microsoft 基本显示适配器",
            "Microsoft Hyper-V Video",
            "Microsoft Remote Display Adapter",
            "Microsoft Virtual Machine Bus Video",
            "VMware SVGA 3D",
            "VirtualBox Graphics Adapter (WDDM)",
            "Parsec Virtual Display Adapter",
            "Citrix Indirect Display Adapter",
        ):
            with self.subTest(adapter_name=adapter_name):
                payload = json.dumps(
                    {
                        "Name": adapter_name,
                        "DriverVersion": "10.0.26100.1",
                        "AdapterCompatibility": "Microsoft",
                        "Status": "OK",
                    },
                    ensure_ascii=False,
                )
                sw_runner = fake_runner({("powershell",): (0, payload, "")})
                sw_report = MOD.collect_environment(
                    system_override="Windows",
                    release_override="11",
                    machine_override="AMD64",
                    run_cmd=sw_runner,
                )
                self.assertFalse(sw_report["has_hardware_gpu"])
                self.assertTrue(sw_report["only_software_fallback"])
                self.assertFalse(sw_report["apis"]["dx12"])
                self.assertTrue(sw_report["warnings"])
                with mock.patch.object(MOD, "collect_environment", return_value=sw_report):
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        self.assertEqual(MOD.main(["--require-hardware"]), 1)

    def test_windows_locale_independent_pnp_and_inf_detection(self):
        # Even when Name is garbled or localized to an unlisted language,
        # PNPDeviceID and InfFilename classify basic/virtual adapters as software.
        cases = (
            ("Unknown Localized Display", "ROOT\\BASICDISPLAY\\0000", "basicdisplay.inf"),
            ("Unknown Localized Display", "PCI\\VEN_1234&DEV_1111\\0", "display.inf"),
            ("Garbled ??? Adapter", "VMBUS\\{5620E0C7-8062-4DCE-AEB7-520C7EF76171}\\1", None),
            ("Virtual Indirect Display", "SWD\\DISPLAY\\0001", None),
        )
        for name, pnp_id, inf_name in cases:
            with self.subTest(pnp_id=pnp_id, inf_name=inf_name):
                payload = json.dumps(
                    {
                        "Name": name,
                        "DriverVersion": "10.0.26100.1",
                        "PNPDeviceID": pnp_id,
                        "InfFilename": inf_name,
                        "Status": "OK",
                    }
                )
                captured_cmds = []

                def recording_runner(cmd, timeout=15.0):
                    captured_cmds.append(cmd)
                    if cmd and cmd[0] == "powershell":
                        return 0, payload, ""
                    return None, "", "not found"

                report = MOD.collect_environment(
                    system_override="Windows",
                    release_override="11",
                    machine_override="AMD64",
                    run_cmd=recording_runner,
                )
                self.assertFalse(report["has_hardware_gpu"])
                self.assertTrue(report["only_software_fallback"])
                self.assertTrue(
                    any(
                        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8" in arg
                        for cmd in captured_cmds
                        for arg in cmd
                    ),
                    captured_cmds,
                )

    def test_windows_missing_tools_does_not_hard_fail(self):
        report = MOD.collect_environment(
            system_override="Windows",
            release_override="11",
            machine_override="AMD64",
            run_cmd=fake_runner({}),
        )
        self.assertFalse(report["has_hardware_gpu"])
        self.assertTrue(report["warnings"])

    def test_dxdiag_parser(self):
        gpus = MOD.parse_dxdiag_text(DXDIAG_SAMPLE)
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]["name"], "Intel(R) Arc(TM) Graphics")
        self.assertEqual(gpus[0]["vendor"], "Intel Corporation")
        self.assertEqual(gpus[0]["driver_version"], "31.0.101.5592")
        self.assertFalse(gpus[0]["software"])

    def test_home_paths_are_redacted(self):
        for raw, token in (
            ("/Users" + "/alice/vulkan/icd.json", "alice"),
            ("/Users" + "/Taro Yamada/vulkan/icd.json", "Yamada"),
            ("/Users" + "/Taro Yamada", "Yamada"),
            ("/home" + "/bob/icd.json", "bob"),
            ("C:\\Users" + "\\John Smith\\icd.json", "Smith"),
            ("C:\\Users" + "\\John Smith", "Smith"),
            ("/root/.config/vulkan", "/root"),
        ):
            with self.subTest(raw=raw):
                redacted = MOD.redact_paths(raw)
                self.assertNotIn(token, redacted)
                self.assertIn("<home>", redacted)

    def test_binary_non_dict_json_does_not_crash(self):
        runner = fake_runner({("fake-bin", "info", "--json"): (0, "[]", "")})
        info = MOD.probe_symplect3d_binary("fake-bin", runner)
        self.assertFalse(info["available"])
        self.assertIn("JSON object", info["error"])

    def test_non_utf8_subprocess_output_does_not_crash(self):
        code, stdout, _ = MOD.default_run_command(
            [
                sys.executable,
                "-c",
                "import sys; sys.stdout.buffer.write(b'ok\\xff\\xfe')",
            ]
        )
        self.assertEqual(code, 0)
        self.assertIn("ok", stdout)

    def test_cli_json_and_require_hardware_exit_codes(self):
        sw_report = MOD.collect_environment(
            system_override="Linux",
            release_override="6.1.85",
            machine_override="x86_64",
            run_cmd=fake_runner({("vulkaninfo", "--summary"): (0, VULKAN_LLVMPIPE_ONLY, "")}),
            env={},
            icd_dirs=[],
        )
        with mock.patch.object(MOD, "collect_environment", return_value=sw_report):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                code = MOD.main(["--json", "--require-hardware"])
            self.assertEqual(code, 1)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["schema"], 1)
            self.assertTrue(parsed["only_software_fallback"])

        hw_report = MOD.collect_environment(
            system_override="Darwin",
            release_override="24.0.0",
            machine_override="arm64",
            run_cmd=fake_runner(
                {("system_profiler", "SPDisplaysDataType", "-json"): (0, MACOS_M3_JSON, "")}
            ),
        )
        with mock.patch.object(MOD, "collect_environment", return_value=hw_report):
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                code = MOD.main(["--require-hardware"])
            self.assertEqual(code, 0)
            self.assertIn("Apple M3 Pro", buf.getvalue())
            self.assertIn("Hardware GPU ready : yes", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
