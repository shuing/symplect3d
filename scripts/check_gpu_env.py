#!/usr/bin/env python3
"""Cross-platform GPU environment diagnostic helper for symplect3d.

Checks local OS, Metal / Vulkan / DirectX GPU availability, NVIDIA driver status
(on Linux), and warns if only software rasterizer fallbacks (llvmpipe, lavapipe,
SwiftShader, WARP / Microsoft Basic Render Driver) are present.

Uses only the Python 3.10+ standard library.

Exit codes:
  0  Inspection completed (and at least one hardware GPU found if --require-hardware)
  1  --require-hardware was specified and no hardware GPU was detected
  2  Invalid command-line arguments
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable


SCHEMA_VERSION = 1

SOFTWARE_TOKENS = (
    "llvmpipe",
    "lavapipe",
    "swiftshader",
    "softpipe",
    "microsoft basic render driver",
    "microsoft basic display",
    "microsoft hyper-v video",
    "microsoft remote display",
    "microsoft virtual machine bus video",
    "hyper-v video",
    "remote display adapter",
    "software rasterizer",
    "warp",
    # Localized Windows Basic Display Adapter names (JA / ZH-CN / ZH-TW / KO / FR / ES / DE)
    "基本ディスプレイ",
    "基本显示适配器",
    "基本顯示卡",
    "기본 디스플레이",
    "carte vidéo de base",
    "adaptador de pantalla básico",
    "standardanzeige",
    # Common third-party virtual/indirect display adapters
    "vmware svga",
    "virtualbox graphics",
    "parsec virtual display",
    "citrix indirect display",
    "red hat qxl",
    "qxl controller",
)

SOFTWARE_PNP_PREFIXES = (
    "root\\basicdisplay",
    "root\\display",
    "root\\rdp_",
    "swd\\",
    "vmbus\\",
)

SOFTWARE_INF_FILENAMES = {
    "basicdisplay.inf",
    "display.inf",
    "rdpudd.inf",
    "tsddd.inf",
    "wvmbusvideo.inf",
}

HOME_PATH_RE = re.compile(
    r"(?:[A-Za-z]:)?[\\/]+(?:Users|home)[\\/]+[^\\/\n'\":,;]+"
    r"|(?<![A-Za-z0-9_])/root(?=/|\b)",
    re.IGNORECASE,
)

CommandRunner = Callable[[list[str], float], tuple[int | None, str, str]]


def redact_paths(text: str) -> str:
    """Replace local home directory paths with a generic placeholder."""
    return HOME_PATH_RE.sub("/<home>", text)


def is_software_adapter(
    name: str,
    device_type: str = "",
    *,
    pnp_device_id: str = "",
    inf_filename: str = "",
    video_processor: str = "",
) -> bool:
    """Return True when adapter metadata denotes a CPU, basic, or virtual fallback."""
    lowered_name = (name or "").lower()
    lowered_type = (device_type or "").lower()
    lowered_pnp = (pnp_device_id or "").strip().lower().replace("/", "\\")
    lowered_inf = Path((inf_filename or "").strip()).name.lower()
    lowered_proc = (video_processor or "").lower()

    if "cpu" in lowered_type:
        return True
    if any(lowered_pnp.startswith(prefix) for prefix in SOFTWARE_PNP_PREFIXES):
        return True
    if lowered_inf in SOFTWARE_INF_FILENAMES:
        return True
    return any(
        token in lowered_name or token in lowered_proc for token in SOFTWARE_TOKENS
    )


def default_run_command(cmd: list[str], timeout: float = 15.0) -> tuple[int | None, str, str]:
    """Run an external command without raising on missing binaries or timeouts."""
    if not cmd or shutil.which(cmd[0]) is None:
        return None, "", f"{cmd[0] if cmd else 'command'} not found"
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
        return completed.returncode, completed.stdout, completed.stderr
    except subprocess.TimeoutExpired:
        return -1, "", f"{cmd[0]} timed out after {timeout:.0f}s"
    except OSError as exc:
        return -1, "", redact_paths(str(exc))


def normalize_metal_support(raw: str | None) -> str | None:
    """Normalize macOS Metal family identifiers into readable labels."""
    if not raw:
        return None
    value = raw.strip()
    if not value:
        return None
    lowered = value.lower()
    if lowered in {"spdisplays_not_supported", "not supported", "no", "none"}:
        return None
    match = re.search(r"metal\s*([0-9]+)", lowered)
    if match:
        return f"Metal {match.group(1)}"
    if "metal" in lowered or lowered == "spdisplays_supported":
        return "Metal"
    return value


def normalize_macos_vendor(raw: str | None) -> str | None:
    if not raw:
        return None
    value = raw.strip()
    if value.startswith("sppci_vendor_"):
        return value[len("sppci_vendor_") :]
    return value


def parse_system_profiler_json(raw_json: str) -> list[dict[str, Any]]:
    """Parse `system_profiler SPDisplaysDataType -json` output."""
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        return []
    entries = data.get("SPDisplaysDataType")
    if not isinstance(entries, list):
        return []
    gpus: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        name = str(item.get("sppci_model") or item.get("_name") or "").strip()
        if not name:
            continue
        metal_raw = (
            item.get("spdisplays_mtlgpufamilysupport")
            or item.get("spdisplays_metal")
            or item.get("spdisplays_metalfeaturesetfamily")
        )
        metal_label = normalize_metal_support(str(metal_raw) if metal_raw is not None else None)
        cores_raw = item.get("sppci_cores")
        cores: int | None = None
        if isinstance(cores_raw, int):
            cores = cores_raw
        elif isinstance(cores_raw, str) and cores_raw.strip().isdigit():
            cores = int(cores_raw.strip())
        software = is_software_adapter(name)
        gpus.append(
            {
                "name": name,
                "api": "metal" if metal_label else "unknown",
                "metal_support": metal_label,
                "vendor": normalize_macos_vendor(
                    str(item["spdisplays_vendor"]) if item.get("spdisplays_vendor") else None
                ),
                "cores": cores,
                "software": software,
                "source": "system_profiler",
            }
        )
    return gpus


def parse_system_profiler_text(text: str) -> list[dict[str, Any]]:
    """Fallback parser for plain-text `system_profiler SPDisplaysDataType` output."""
    gpus: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Chipset Model:"):
            if current:
                gpus.append(current)
            name = stripped.split(":", 1)[1].strip()
            current = {
                "name": name,
                "api": "unknown",
                "metal_support": None,
                "vendor": None,
                "cores": None,
                "software": is_software_adapter(name),
                "source": "system_profiler",
            }
        elif current is not None:
            if stripped.startswith("Vendor:"):
                current["vendor"] = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("Total Number of Cores:"):
                val = stripped.split(":", 1)[1].strip()
                if val.isdigit():
                    current["cores"] = int(val)
            elif stripped.startswith("Metal Support:") or stripped.startswith("Metal Family:"):
                label = normalize_metal_support(stripped.split(":", 1)[1].strip())
                current["metal_support"] = label
                if label:
                    current["api"] = "metal"
    if current:
        gpus.append(current)
    return gpus


def parse_nvidia_smi_csv(output: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader`."""
    gpus: list[dict[str, Any]] = []
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [part.strip() for part in line.split(",")]
        if not parts or not parts[0]:
            continue
        gpus.append(
            {
                "name": parts[0],
                "driver_version": parts[1] if len(parts) > 1 else None,
                "memory_total": parts[2] if len(parts) > 2 else None,
                "source": "nvidia-smi",
            }
        )
    return gpus


def parse_vulkaninfo_summary(output: str) -> list[dict[str, Any]]:
    """Parse the `Devices:` section of `vulkaninfo --summary` output."""
    devices: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    in_devices = False
    for raw_line in output.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped == "Devices:":
            in_devices = True
            continue
        if not in_devices:
            if re.match(r"^GPU\d+\s*:", stripped):
                in_devices = True
            else:
                continue
        if re.match(r"^GPU\d+\s*:", stripped):
            if current and current.get("name"):
                devices.append(current)
            current = {
                "name": "",
                "api": "vulkan",
                "device_type": "",
                "api_version": None,
                "driver_name": None,
                "driver_info": None,
                "software": False,
                "source": "vulkaninfo",
            }
            continue
        if current is None:
            continue
        match = re.match(r"^([A-Za-z0-9_]+)\s*=\s*(.+)$", stripped)
        if not match:
            continue
        key, value = match.group(1), match.group(2).strip()
        if key == "deviceName":
            current["name"] = value
        elif key == "deviceType":
            current["device_type"] = value
        elif key == "apiVersion":
            current["api_version"] = value
        elif key == "driverName":
            current["driver_name"] = value
        elif key == "driverInfo":
            current["driver_info"] = value
    if current and current.get("name"):
        devices.append(current)
    for device in devices:
        device["software"] = is_software_adapter(device["name"], device.get("device_type", ""))
    return devices


def parse_windows_powershell_json(raw_json: str) -> list[dict[str, Any]]:
    """Parse JSON from PowerShell `Get-CimInstance Win32_VideoController`."""
    stripped = raw_json.strip()
    if not stripped:
        return []
    parsed = json.loads(stripped)
    items = [parsed] if isinstance(parsed, dict) else parsed if isinstance(parsed, list) else []
    gpus: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        if not name:
            continue
        pnp_device_id = str(item["PNPDeviceID"]).strip() if item.get("PNPDeviceID") else ""
        inf_filename = str(item["InfFilename"]).strip() if item.get("InfFilename") else ""
        video_processor = (
            str(item["VideoProcessor"]).strip() if item.get("VideoProcessor") else ""
        )
        software = is_software_adapter(
            name,
            pnp_device_id=pnp_device_id,
            inf_filename=inf_filename,
            video_processor=video_processor,
        )
        entry: dict[str, Any] = {
            "name": name,
            "api": "dx12",
            "driver_version": str(item["DriverVersion"]).strip()
            if item.get("DriverVersion")
            else None,
            "vendor": str(item["AdapterCompatibility"]).strip()
            if item.get("AdapterCompatibility")
            else None,
            "status": str(item["Status"]).strip() if item.get("Status") else None,
            "software": software,
            "source": "powershell",
        }
        if pnp_device_id:
            entry["pnp_device_id"] = pnp_device_id
        if inf_filename:
            entry["inf_filename"] = inf_filename
        gpus.append(entry)
    return gpus


def parse_dxdiag_text(text: str) -> list[dict[str, Any]]:
    """Parse display adapter entries from `dxdiag /t` text output."""
    gpus: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("Card name:"):
            if current:
                gpus.append(current)
            name = stripped.split(":", 1)[1].strip()
            current = {
                "name": name,
                "api": "dx12",
                "driver_version": None,
                "vendor": None,
                "software": is_software_adapter(name),
                "source": "dxdiag",
            }
        elif current is not None:
            if stripped.startswith("Manufacturer:"):
                current["vendor"] = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("Driver Version:"):
                current["driver_version"] = stripped.split(":", 1)[1].strip()
    if current:
        gpus.append(current)
    return gpus


def discover_vulkan_icds(
    env: dict[str, str] | None = None,
    icd_dirs: list[Path] | None = None,
) -> list[str]:
    """List Vulkan ICD JSON files visible on Linux without leaking home paths."""
    env_map = env if env is not None else dict(os.environ)
    found: list[str] = []
    for var in ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"):
        raw = env_map.get(var, "").strip()
        if not raw:
            continue
        for entry in raw.split(os.pathsep):
            entry = entry.strip()
            if entry:
                found.append(f"{var}:{redact_paths(entry)}")
    dirs = (
        icd_dirs
        if icd_dirs is not None
        else [
            Path("/usr/share/vulkan/icd.d"),
            Path("/etc/vulkan/icd.d"),
            Path("/usr/local/share/vulkan/icd.d"),
        ]
    )
    for directory in dirs:
        if not directory.is_dir():
            continue
        try:
            for item in sorted(directory.glob("*.json")):
                found.append(redact_paths(str(item)))
        except OSError:
            continue
    return found


def probe_symplect3d_binary(
    binary: str,
    run_cmd: CommandRunner,
) -> dict[str, Any]:
    """Optionally query `symplect3d info --json` from a built binary."""
    code, stdout, stderr = run_cmd([binary, "info", "--json"], 15.0)
    if code != 0:
        return {
            "available": False,
            "error": redact_paths((stderr or stdout or "failed to execute binary").strip()),
        }
    try:
        parsed = json.loads(stdout)
    except ValueError as exc:
        return {"available": False, "error": f"invalid JSON from binary: {exc}"}
    if not isinstance(parsed, dict):
        return {"available": False, "error": "expected JSON object from binary"}
    return {
        "available": True,
        "version": parsed.get("version"),
        "gpu_adapters": parsed.get("gpu_adapters"),
    }


def collect_environment(
    *,
    system_override: str | None = None,
    release_override: str | None = None,
    machine_override: str | None = None,
    run_cmd: CommandRunner = default_run_command,
    env: dict[str, str] | None = None,
    icd_dirs: list[Path] | None = None,
    binary: str | None = None,
) -> dict[str, Any]:
    """Inspect the host GPU environment and return a structured report."""
    system = system_override or platform.system()
    release = release_override if release_override is not None else platform.release()
    machine = machine_override or platform.machine()

    adapters: list[dict[str, Any]] = []
    nvidia_gpus: list[dict[str, Any]] = []
    vulkan_icds: list[str] = []
    warnings: list[str] = []
    tools: dict[str, str] = {}

    if system == "Darwin":
        code, stdout, stderr = run_cmd(["system_profiler", "SPDisplaysDataType", "-json"], 15.0)
        macos_gpus: list[dict[str, Any]] = []
        if code == 0 and stdout.strip():
            try:
                macos_gpus = parse_system_profiler_json(stdout)
                tools["system_profiler"] = "ok (json)"
            except ValueError:
                tools["system_profiler"] = "invalid json, trying text"
        if not macos_gpus:
            code_txt, stdout_txt, stderr_txt = run_cmd(
                ["system_profiler", "SPDisplaysDataType"], 15.0
            )
            if code_txt == 0 and stdout_txt.strip():
                macos_gpus = parse_system_profiler_text(stdout_txt)
                tools["system_profiler"] = "ok (text)"
            elif code is None:
                tools["system_profiler"] = "not found"
                warnings.append("system_profiler was not found; could not inspect macOS Metal GPUs.")
            else:
                tools["system_profiler"] = f"error: {redact_paths((stderr_txt or stderr).strip())}"
                warnings.append("system_profiler failed to report display adapters.")
        adapters.extend(macos_gpus)

        vk_code, vk_out, _ = run_cmd(["vulkaninfo", "--summary"], 10.0)
        if vk_code == 0 and vk_out.strip():
            tools["vulkaninfo"] = "ok"
            adapters.extend(parse_vulkaninfo_summary(vk_out))
        else:
            tools["vulkaninfo"] = "not available (optional on macOS; Metal is native)"

    elif system == "Linux":
        vulkan_icds = discover_vulkan_icds(env=env, icd_dirs=icd_dirs)

        nv_code, nv_out, nv_err = run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            10.0,
        )
        if nv_code == 0 and nv_out.strip():
            nvidia_gpus = parse_nvidia_smi_csv(nv_out)
            tools["nvidia-smi"] = f"ok ({len(nvidia_gpus)} GPU(s))"
        elif nv_code is None:
            tools["nvidia-smi"] = "not found"
        else:
            tools["nvidia-smi"] = f"error: {redact_paths(nv_err.strip())}"

        vk_code, vk_out, vk_err = run_cmd(["vulkaninfo", "--summary"], 10.0)
        vulkan_devices: list[dict[str, Any]] = []
        if vk_code == 0 and vk_out.strip():
            vulkan_devices = parse_vulkaninfo_summary(vk_out)
            tools["vulkaninfo"] = f"ok ({len(vulkan_devices)} device(s))"
            adapters.extend(vulkan_devices)
        elif vk_code is None:
            tools["vulkaninfo"] = "not found"
        else:
            tools["vulkaninfo"] = f"error: {redact_paths((vk_err or vk_out).strip())}"

        vk_hardware = [d for d in vulkan_devices if not d["software"]]
        vk_software = [d for d in vulkan_devices if d["software"]]
        if nvidia_gpus and vk_code is None:
            warnings.append(
                "NVIDIA GPU detected via nvidia-smi, but vulkaninfo is not installed. "
                "Install libvulkan1 and vulkan-tools for headless Vulkan verification."
            )
        elif nvidia_gpus and not vk_hardware:
            if vk_software:
                names = ", ".join(d["name"] for d in vk_software)
                warnings.append(
                    f"NVIDIA GPU detected via nvidia-smi, but vulkaninfo only sees software "
                    f"fallback ({names}). Check nvidia_icd.json and VK_DRIVER_FILES / "
                    f"VK_ICD_FILENAMES (common Ubuntu vs NVIDIA 570/580+ loader mismatch)."
                )
            else:
                warnings.append(
                    "NVIDIA GPU detected via nvidia-smi, but vulkaninfo found no Vulkan "
                    "hardware device. Verify libvulkan1 and nvidia_icd.json."
                )
        elif nv_code is None and vk_code is None:
            warnings.append(
                "Neither nvidia-smi nor vulkaninfo is installed; unable to verify Linux GPU drivers."
            )

    elif system == "Windows":
        ps_cmd = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "$OutputEncoding = [System.Text.Encoding]::UTF8; "
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name,DriverVersion,AdapterCompatibility,Status,"
            "PNPDeviceID,InfFilename,VideoProcessor | "
            "ConvertTo-Json -Compress"
        )
        ps_gpus: list[dict[str, Any]] = []
        ps_tool_used = False
        for shell in ("powershell", "pwsh"):
            code, stdout, stderr = run_cmd(
                [shell, "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
                15.0,
            )
            if code is None:
                continue
            ps_tool_used = True
            if code == 0 and stdout.strip():
                try:
                    ps_gpus = parse_windows_powershell_json(stdout)
                    tools[shell] = f"ok ({len(ps_gpus)} adapter(s))"
                    break
                except ValueError:
                    tools[shell] = "invalid json"
            else:
                tools[shell] = f"error: {redact_paths(stderr.strip())}"

        if ps_gpus:
            adapters.extend(ps_gpus)
        else:
            # Best-effort dxdiag fallback without failing hard if unavailable.
            with tempfile.TemporaryDirectory() as tmpdir:
                out_path = Path(tmpdir) / "dxdiag.txt"
                dx_code, _, dx_err = run_cmd(["dxdiag", "/whql:off", "/t", str(out_path)], 20.0)
                if dx_code == 0 and out_path.is_file():
                    try:
                        text = out_path.read_text(encoding="utf-8", errors="replace")
                        dx_gpus = parse_dxdiag_text(text)
                        adapters.extend(dx_gpus)
                        tools["dxdiag"] = f"ok ({len(dx_gpus)} adapter(s))"
                    except OSError as exc:
                        tools["dxdiag"] = f"read error: {redact_paths(str(exc))}"
                elif dx_code is None:
                    tools["dxdiag"] = "not found"
                    if not ps_tool_used:
                        warnings.append(
                            "Neither PowerShell nor dxdiag was available to query Windows GPUs."
                        )
                else:
                    tools["dxdiag"] = f"error: {redact_paths(dx_err.strip())}"
                    warnings.append(
                        "Windows GPU query via PowerShell and dxdiag did not return adapters."
                    )

        vk_code, vk_out, _ = run_cmd(["vulkaninfo", "--summary"], 10.0)
        if vk_code == 0 and vk_out.strip():
            tools["vulkaninfo"] = "ok"
            adapters.extend(parse_vulkaninfo_summary(vk_out))
        else:
            tools["vulkaninfo"] = "not available (optional on Windows; DX12 is native)"

    else:
        vk_code, vk_out, _ = run_cmd(["vulkaninfo", "--summary"], 10.0)
        if vk_code == 0 and vk_out.strip():
            tools["vulkaninfo"] = "ok"
            adapters.extend(parse_vulkaninfo_summary(vk_out))
        else:
            tools["vulkaninfo"] = "not available"
            warnings.append(f"Unsupported OS {system!r} and vulkaninfo is unavailable.")

    hardware_gpus = [
        gpu for gpu in adapters if not gpu.get("software") and gpu.get("api") != "unknown"
    ]
    unsupported_gpus = [
        gpu for gpu in adapters if not gpu.get("software") and gpu.get("api") == "unknown"
    ]
    software_gpus = [gpu for gpu in adapters if gpu.get("software")]
    has_hardware_gpu = bool(hardware_gpus)
    only_software_fallback = (not has_hardware_gpu) and bool(software_gpus)

    if unsupported_gpus and not has_hardware_gpu:
        names = ", ".join(gpu["name"] for gpu in unsupported_gpus)
        warnings.append(
            f"Detected display adapter(s) without supported wgpu API ({names})."
        )
    if only_software_fallback:
        names = ", ".join(gpu["name"] for gpu in software_gpus)
        warnings.append(
            f"Only software fallback or virtual display adapter(s) detected ({names}). "
            "Software rasterizers and basic/virtual display drivers are not valid for "
            "hardware GPU verification or speed."
        )
    elif not has_hardware_gpu and not warnings:
        warnings.append("No hardware GPU adapter was detected.")

    apis = {
        "metal": any(gpu.get("api") == "metal" and not gpu.get("software") for gpu in adapters),
        "vulkan": any(gpu.get("api") == "vulkan" and not gpu.get("software") for gpu in adapters),
        "dx12": any(gpu.get("api") == "dx12" and not gpu.get("software") for gpu in adapters),
    }

    preferred_backend: str | None = None
    if apis["metal"]:
        preferred_backend = "metal"
    elif apis["vulkan"]:
        preferred_backend = "vulkan"
    elif apis["dx12"]:
        preferred_backend = "dx12"
    elif only_software_fallback and any(gpu.get("api") == "vulkan" for gpu in software_gpus):
        preferred_backend = "vulkan (software fallback)"

    recommended_commands = [
        "cargo run --release --locked --features wgpu -- info",
    ]
    if preferred_backend in {"metal", "vulkan", "dx12"}:
        if system == "Windows":
            recommended_commands.extend(
                [
                    f"$env:SYMPLECT3D_REQUIRE_GPU='1'; $env:WGPU_BACKEND='{preferred_backend}'; "
                    "cargo test --locked --features wgpu --test gpu --test gpu_render",
                    f"$env:WGPU_BACKEND='{preferred_backend}'; "
                    "cargo run --release --locked --features wgpu -- parity --json out/parity.json",
                    f"$env:WGPU_BACKEND='{preferred_backend}'; "
                    "cargo run --release --locked --features wgpu -- render --gpu "
                    "--scene shore --width 1920 --height 1080 --samples 4 --out out/preview",
                    f"$env:WGPU_BACKEND='{preferred_backend}'; "
                    "cargo run --release --locked --features wgpu --example gpu_particles -- 100000 30",
                ]
            )
        else:
            recommended_commands.extend(
                [
                    f"SYMPLECT3D_REQUIRE_GPU=1 WGPU_BACKEND={preferred_backend} "
                    "cargo test --locked --features wgpu --test gpu --test gpu_render",
                    f"WGPU_BACKEND={preferred_backend} "
                    "cargo run --release --locked --features wgpu -- parity --json out/parity.json",
                    f"WGPU_BACKEND={preferred_backend} "
                    "cargo run --release --locked --features wgpu -- render --gpu "
                    "--scene shore --width 1920 --height 1080 --samples 4 --out out/preview",
                    f"WGPU_BACKEND={preferred_backend} "
                    "cargo run --release --locked --features wgpu --example gpu_particles -- 100000 30",
                ]
            )
    elif only_software_fallback:
        if system == "Windows":
            recommended_commands.extend(
                [
                    "$env:SYMPLECT3D_REQUIRE_GPU='1'; cargo test --locked --features wgpu --test gpu --test gpu_render",
                    "cargo run --release --locked --features wgpu -- parity --gpu-allow-software "
                    "--width 640 --height 360 --samples 1 --runs 1",
                    "cargo run --release --locked --features wgpu --example gpu_particles -- 20000 20 any",
                ]
            )
        else:
            recommended_commands.extend(
                [
                    "SYMPLECT3D_REQUIRE_GPU=1 cargo test --locked --features wgpu --test gpu --test gpu_render",
                    "WGPU_BACKEND=vulkan cargo run --release --locked --features wgpu -- parity "
                    "--gpu-allow-software --width 640 --height 360 --samples 1 --runs 1",
                    "WGPU_BACKEND=vulkan LP_NUM_THREADS=1 RAYON_NUM_THREADS=1 "
                    "cargo run --release --locked --features wgpu --example gpu_particles -- 20000 20 any",
                ]
            )

    report: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "os": {
            "system": system,
            "release": release,
            "machine": machine,
            "python": platform.python_version(),
        },
        "has_hardware_gpu": has_hardware_gpu,
        "only_software_fallback": only_software_fallback,
        "preferred_wgpu_backend": preferred_backend,
        "apis": apis,
        "hardware_gpus": hardware_gpus,
        "software_gpus": software_gpus,
        "nvidia_gpus": nvidia_gpus,
        "vulkan_icds": vulkan_icds,
        "tools": tools,
        "warnings": warnings,
        "recommended_commands": recommended_commands,
    }
    if binary:
        report["symplect3d_info"] = probe_symplect3d_binary(binary, run_cmd)
    return report


def format_text(report: dict[str, Any]) -> str:
    """Format a human-readable environment summary."""
    os_info = report["os"]
    lines = [
        "symplect3d GPU environment check",
        f"OS                 : {os_info['system']} {os_info['release']} ({os_info['machine']})",
        f"Python             : {os_info['python']}",
        f"Hardware GPU ready : {'yes' if report['has_hardware_gpu'] else 'no'}",
        f"Software-only      : {'yes' if report['only_software_fallback'] else 'no'}",
        f"Preferred backend  : {report['preferred_wgpu_backend'] or 'none'}",
        "APIs detected      : "
        + (
            ", ".join(k for k, v in report["apis"].items() if v)
            or "none (hardware)"
        ),
    ]

    if report["hardware_gpus"]:
        lines.append("Hardware GPUs:")
        for gpu in report["hardware_gpus"]:
            details = [gpu["api"]]
            if gpu.get("metal_support"):
                details.append(gpu["metal_support"])
            if gpu.get("cores"):
                details.append(f"{gpu['cores']} cores")
            if gpu.get("device_type"):
                details.append(gpu["device_type"])
            if gpu.get("driver_version"):
                details.append(f"driver {gpu['driver_version']}")
            if gpu.get("driver_info"):
                details.append(gpu["driver_info"])
            lines.append(f"  - {gpu['name']} ({', '.join(details)}) [{gpu['source']}]")

    if report["software_gpus"]:
        lines.append("Software fallback adapters:")
        for gpu in report["software_gpus"]:
            extra = gpu.get("device_type") or gpu["api"]
            lines.append(f"  - {gpu['name']} ({extra}) [{gpu['source']}]")

    if report["nvidia_gpus"]:
        lines.append("NVIDIA GPUs (nvidia-smi):")
        for gpu in report["nvidia_gpus"]:
            meta = ", ".join(
                part
                for part in (
                    f"driver {gpu['driver_version']}" if gpu.get("driver_version") else None,
                    gpu.get("memory_total"),
                )
                if part
            )
            suffix = f" ({meta})" if meta else ""
            lines.append(f"  - {gpu['name']}{suffix}")

    if report["vulkan_icds"]:
        lines.append("Vulkan ICDs:")
        for icd in report["vulkan_icds"]:
            lines.append(f"  - {icd}")

    if "symplect3d_info" in report:
        info = report["symplect3d_info"]
        if info.get("available"):
            adapters = info.get("gpu_adapters")
            if adapters is None:
                lines.append("symplect3d binary  : built without --features wgpu")
            else:
                names = ", ".join(
                    f"{a['name']} ({a['api']}, {'software' if a['software'] else 'hardware'})"
                    for a in adapters
                )
                lines.append(f"symplect3d binary  : {names or 'none found'}")
        else:
            lines.append(f"symplect3d binary  : unavailable ({info.get('error', 'error')})")

    if report["warnings"]:
        lines.append("Warnings:")
        for warning in report["warnings"]:
            lines.append(f"  ! {warning}")

    lines.append("Recommended commands (--features wgpu):")
    for cmd in report["recommended_commands"]:
        lines.append(f"  $ {cmd}")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect local Metal / Vulkan / DirectX GPU readiness for symplect3d.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the diagnostic summary as JSON.",
    )
    parser.add_argument(
        "--require-hardware",
        action="store_true",
        help="Exit with code 1 if no hardware GPU adapter is detected.",
    )
    parser.add_argument(
        "--binary",
        metavar="PATH",
        help="Optional path to a built symplect3d binary to query via `info --json`.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = collect_environment(binary=args.binary)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_text(report))
    if args.require_hardware and not report["has_hardware_gpu"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
