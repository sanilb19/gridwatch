"""Repair local macOS XGBoost OpenMP linkage when scikit-learn bundles libomp."""

from __future__ import annotations

import platform
import shutil
import site
import subprocess
import sys
from pathlib import Path


def _import_xgboost_ok() -> bool:
    try:
        import xgboost  # noqa: F401
    except Exception:
        return False
    return True


def _site_packages() -> list[Path]:
    return [Path(path) for path in site.getsitepackages() if Path(path).exists()]


def _first_existing(pattern: str) -> Path | None:
    for root in _site_packages():
        matches = sorted(root.glob(pattern))
        if matches:
            return matches[0]
    return None


def _rpaths(binary: Path) -> str:
    result = subprocess.run(
        ["otool", "-l", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def repair_xgboost_libomp() -> bool:
    if platform.system() != "Darwin":
        return _import_xgboost_ok()
    if _import_xgboost_ok():
        return True

    sklearn_libomp = _first_existing("sklearn/.dylibs/libomp*.dylib")
    xgboost_lib = _first_existing("xgboost/lib/libxgboost.dylib")
    if sklearn_libomp is None or xgboost_lib is None:
        return False

    target_libomp = xgboost_lib.parent / "libomp.dylib"
    shutil.copy2(sklearn_libomp, target_libomp)

    if "@loader_path" not in _rpaths(xgboost_lib):
        subprocess.run(
            ["install_name_tool", "-add_rpath", "@loader_path", str(xgboost_lib)],
            check=True,
        )

    return _import_xgboost_ok()


def main() -> None:
    if repair_xgboost_libomp():
        print("XGBoost OpenMP linkage is ready.")
        return
    print("XGBoost OpenMP repair was not possible; training can still use fallback model.")
    sys.exit(0)


if __name__ == "__main__":
    main()
