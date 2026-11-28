"""
Milestone 0 — Environment Verification Script
==============================================
This script checks that every dependency required for the
Office Object Monitoring project is correctly installed and importable.

Run it with:
    py tests/test_milestone0.py          (from project root, venv active)

It does NOT train or run any model. It only checks imports and
prints the version of every package so the setup can be documented.

Output is saved to: outputs/logs/milestone0_env_check.txt
"""

import sys
import platform
import datetime
import importlib
import subprocess
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────
OUTPUT_LOG = Path("outputs/logs/milestone0_env_check.txt")
OUTPUT_LOG.parent.mkdir(parents=True, exist_ok=True)

REQUIRED_PACKAGES = [
    ("cv2",         "opencv-python"),
    ("numpy",       "numpy"),
    ("pandas",      "pandas"),
    ("matplotlib",  "matplotlib"),
    ("PIL",         "Pillow"),
    ("streamlit",   "streamlit"),
    ("ultralytics", "ultralytics"),
    ("torch",       "torch (auto-installed by ultralytics)"),
    ("pytest",      "pytest"),
]

# ── Helpers ───────────────────────────────────────────────────────────────────
def section(title: str) -> str:
    bar = "=" * 60
    return f"\n{bar}\n  {title}\n{bar}"

def check_import(module_name: str, pip_name: str) -> tuple[bool, str]:
    """Try to import a module and read its version. Returns (ok, message)."""
    try:
        mod = importlib.import_module(module_name)
        # Use getattr so we stay in the same scope as the imported module object
        ver = getattr(mod, "__version__", None) or getattr(mod, "version", "unknown")
        return True, f"  ✅  {pip_name:<42} version {ver}"
    except ImportError:
        return False, f"  ❌  {pip_name:<42} NOT FOUND — run: pip install {pip_name}"
    except Exception as exc:  # noqa: BLE001
        return False, f"  ⚠️   {pip_name:<42} import error: {exc}"

# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    lines: list[str] = []

    # ── System information ────────────────────────────────────────────────────
    lines.append(section("SYSTEM INFORMATION"))
    lines.append(f"  Date/time    : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"  OS           : {platform.system()} {platform.release()} {platform.machine()}")
    lines.append(f"  Python path  : {sys.executable}")
    lines.append(f"  Python ver   : {sys.version}")

    # ── CUDA / GPU check ─────────────────────────────────────────────────────
    lines.append(section("GPU / CUDA"))
    try:
        import torch  # noqa: PLC0415
        cuda_available = torch.cuda.is_available()
        lines.append(f"  torch.cuda.is_available() : {cuda_available}")
        if cuda_available:
            lines.append(f"  CUDA device               : {torch.cuda.get_device_name(0)}")
        else:
            lines.append("  Running on CPU only (Intel Iris Xe — expected for this machine).")
            lines.append("  Use yolov8n or yolov8s for acceptable CPU speed.")
    except ImportError:
        lines.append("  torch not yet installed — will be checked in package list below.")

    # ── Package imports ───────────────────────────────────────────────────────
    lines.append(section("PACKAGE IMPORT CHECKS"))
    all_ok = True
    for module_name, pip_name in REQUIRED_PACKAGES:
        ok, msg = check_import(module_name, pip_name)
        lines.append(msg)
        if not ok:
            all_ok = False

    # ── Folder structure check ────────────────────────────────────────────────
    lines.append(section("PROJECT FOLDER STRUCTURE"))
    required_dirs = [
        "configs",
        "data/raw", "data/processed", "data/annotations",
        "src", "tests",
        "outputs/frames", "outputs/event_evidence",
        "outputs/heatmaps", "outputs/logs",
        "experiments/configs", "experiments/results",
        "paper/figures", "paper/tables",
    ]
    required_files = [
        "README.md",
        "requirements.txt",
        ".gitignore",
        "data/README.md",
    ]
    root = Path(".")
    for d in required_dirs:
        exists = (root / d).is_dir()
        icon = "✅" if exists else "❌"
        lines.append(f"  {icon}  dir   {d}")
    for f in required_files:
        exists = (root / f).is_file()
        icon = "✅" if exists else "❌"
        lines.append(f"  {icon}  file  {f}")

    # ── Summary ───────────────────────────────────────────────────────────────
    lines.append(section("SUMMARY"))
    if all_ok:
        lines.append("  ✅  All packages imported successfully.")
        lines.append("  ✅  Milestone 0 PASSED — ready to proceed to Milestone 1.")
    else:
        lines.append("  ❌  Some packages failed. Install missing packages and re-run.")
        lines.append("      Activate venv first:  venv\\Scripts\\activate")
        lines.append("      Then:  pip install -r requirements.txt")

    # ── Print and save ────────────────────────────────────────────────────────
    report = "\n".join(lines)
    print(report)
    OUTPUT_LOG.write_text(report, encoding="utf-8")
    print(f"\n  📄  Report saved to: {OUTPUT_LOG.resolve()}")

if __name__ == "__main__":
    main()
