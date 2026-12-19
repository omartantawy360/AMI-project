"""Environment, dependency, and workspace integrity verification script."""

import os
import platform
import sys
from pathlib import Path


def check_environment() -> bool:
    """Verify system, Python version, dependencies, and directories."""
    print("=" * 65)
    print("AI-Based Acute Myocardial Infarction Detection: Environment Check")
    print("=" * 65)

    # 1. System & Python
    py_ver = sys.version_info
    print(f"OS: {platform.system()} {platform.release()} ({platform.architecture()[0]})")
    print(f"Python Executable: {sys.executable}")
    print(f"Python Version: {py_ver.major}.{py_ver.minor}.{py_ver.micro}")

    if py_ver < (3, 10):
        print("[-] WARNING: Python 3.10+ is strongly recommended.")
    else:
        print("[+] Python version requirement met (>=3.10).")

    # In a virtual environment?
    in_venv = sys.prefix != sys.base_prefix
    if in_venv:
        print(f"[+] Active Virtual Environment: {sys.prefix}")
    else:
        print("[-] NOTE: Running outside a virtual environment.")

    # 2. Key Libraries
    print("\nVerifying Dependencies:")
    required_packages = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("matplotlib", "matplotlib"),
        ("wfdb", "wfdb"),
        ("scikit-learn", "sklearn"),
        ("torch", "torch"),
        ("pyyaml", "yaml"),
        ("pytest", "pytest"),
    ]

    all_pkgs_ok = True
    for pkg_name, import_name in required_packages:
        try:
            mod = __import__(import_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [+] {pkg_name:<16} : {ver}")
        except ImportError:
            print(f"  [-] {pkg_name:<16} : NOT FOUND")
            all_pkgs_ok = False

    # Check PyTorch device
    try:
        import torch
        device_str = "CUDA GPU (" + torch.cuda.get_device_name(0) + ")" if torch.cuda.is_available() else "CPU"
        print(f"\nPyTorch Compute Device: {device_str}")
    except Exception:
        pass

    # 3. Workspace Directory Structure
    print("\nChecking Project Directories:")
    required_dirs = [
        "configs",
        "data/raw",
        "data/processed",
        "data/external",
        "models",
        "reports/figures",
        "reports/metrics",
        "src/ami_detection",
        "tests",
    ]

    root = Path.cwd()
    all_dirs_ok = True
    for d in required_dirs:
        dir_path = root / d
        if dir_path.exists():
            print(f"  [+] {d:<20} : OK")
        else:
            print(f"  [-] {d:<20} : Missing (will create)")
            dir_path.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    if all_pkgs_ok:
        print("[SUCCESS] All core dependencies and directories are ready.")
        print("Next step: Run 'pytest tests' or 'python scripts/inspect_dataset.py --use-mock'")
    else:
        print("[ACTION NEEDED] Some dependencies are missing. Run:")
        print("    uv pip install -r requirements.txt")
    print("=" * 65)

    return all_pkgs_ok


if __name__ == "__main__":
    success = check_environment()
    sys.exit(0 if success else 1)
