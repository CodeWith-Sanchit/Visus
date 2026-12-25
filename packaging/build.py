#!/usr/bin/env python3
"""Build the standalone `visus` executable for the host OS with PyInstaller.

    python3 packaging/build.py
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "packaging" / "visus.spec"


def main():
    if importlib.util.find_spec("PyInstaller") is None:
        print("error: PyInstaller is not installed. Run: pip install pyinstaller", file=sys.stderr)
        return 1
    if not (ROOT / "visus.py").is_file():
        print(f"error: {ROOT / 'visus.py'} not found (the visus command is the build entry point)",
              file=sys.stderr)
        return 1
    cmd = [
        sys.executable, "-m", "PyInstaller", str(SPEC), "--noconfirm",
        "--distpath", "dist", "--workpath", str(Path("build") / "pyinstaller"),
    ]
    rc = subprocess.call(cmd, cwd=ROOT)
    if rc != 0:
        return rc
    out = ROOT / "dist" / ("visus.exe" if sys.platform == "win32" else "visus")
    print(f"Built {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
