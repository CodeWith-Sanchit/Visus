#!/usr/bin/env python3
"""Build stable-diffusion.cpp for this machine and install sd-server into bin/.

Stdlib only.  Usage:
    python3 installer/build_sd_cpp.py [--backend metal|cuda|vulkan|cpu]
                                      [--workdir DIR] [--bin-dir DIR] [--tag TAG]

The build happens in a work directory outside the repository; only the
binaries (sd-server, sd-cli, shared libraries) are copied into bin/.
Files in bin/ ending in .txt (licence notices) are never touched.
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

SD_CPP_TAG = "master-453-4ff2c8c"  # leejet/stable-diffusion.cpp release tag (pin here only)
REPO_URL = "https://github.com/leejet/stable-diffusion.cpp"
BACKENDS = ("metal", "cuda", "vulkan", "cpu")
DEFAULT_BIN_DIR = Path(__file__).resolve().parent.parent / "bin"
LIB_PATTERNS = ("*.dylib", "*.so", "*.so.*", "*.dll")

_HINTS = {
    "Darwin": {
        "git": "git: run `xcode-select --install` (or `brew install git`)",
        "cmake": "cmake: run `brew install cmake`",
        "compiler": "C++ compiler: run `xcode-select --install` (Xcode Command Line Tools)",
    },
    "Linux": {
        "git": "git: run `sudo apt install git` (or dnf/pacman equivalent)",
        "cmake": "cmake: run `sudo apt install cmake` (or dnf/pacman equivalent)",
        "compiler": "C++ compiler: run `sudo apt install build-essential` (or install g++/clang++)",
    },
    "Windows": {
        "git": "git: run `winget install Git.Git`",
        "cmake": "cmake: run `winget install Kitware.CMake`",
        "compiler": "C++ compiler: install Visual Studio Build Tools "
        "(`winget install Microsoft.VisualStudio.2022.BuildTools`, 'Desktop development with C++'), "
        "then run this from a Developer Prompt",
    },
}


def detect_os():
    """Return 'Darwin', 'Linux' or 'Windows' (platform.system() values)."""
    return platform.system()


def _vswhere_exists(exists=os.path.exists):
    for var in ("ProgramFiles(x86)", "ProgramFiles"):
        base = os.environ.get(var)
        if base and exists(os.path.join(
                base, "Microsoft Visual Studio", "Installer", "vswhere.exe")):
            return True
    return False


def _has_compiler(system, which, exists=os.path.exists):
    if system == "Darwin":
        return any(which(c) for c in ("clang", "c++", "gcc"))
    if system == "Windows":
        return bool(which("cl") or which("vswhere") or _vswhere_exists(exists))
    return any(which(c) for c in ("c++", "g++", "clang++"))


def missing_tools(system, which=None):
    """Names of required tools that are absent: subset of git, cmake, compiler."""
    which = which or shutil.which
    missing = []
    if not which("git"):
        missing.append("git")
    if not which("cmake"):
        missing.append("cmake")
    if not _has_compiler(system, which):
        missing.append("compiler")
    return missing


def install_hint(system, tool):
    table = _HINTS.get(system, _HINTS["Linux"])
    return table[tool]


def select_backend(system, machine, which=None, env=None, override=None):
    """Pick metal/cuda/vulkan/cpu.  Raises ValueError for an impossible override."""
    which = which or shutil.which
    env = os.environ if env is None else env
    mac_arm = system == "Darwin" and machine.lower() in ("arm64", "aarch64")
    if override:
        if override not in BACKENDS:
            raise ValueError(f"unknown backend {override!r}; use one of {', '.join(BACKENDS)}")
        if override == "metal" and not mac_arm:
            raise ValueError("the metal backend needs macOS on Apple silicon (arm64)")
        return override
    if mac_arm:
        return "metal"
    if which("nvcc") or env.get("CUDA_PATH"):
        return "cuda"
    if env.get("VULKAN_SDK") or which("glslc") or which("glslangValidator"):
        return "vulkan"
    return "cpu"


def cmake_configure_args(backend, src="src", build="build"):
    args = ["cmake", "-S", str(src), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"]
    if backend != "cpu":
        args.append(f"-DSD_{backend.upper()}=ON")
    return args


def cmake_build_args(build="build"):
    return ["cmake", "--build", str(build), "--config", "Release", "-j"]


def _exe(name, system):
    return name + ".exe" if system == "Windows" else name


def _output_dirs(build_dir, system):
    build_dir = Path(build_dir)
    if system == "Windows":
        return [build_dir / "bin" / "Release", build_dir / "bin"]
    return [build_dir / "bin"]


def find_outputs(build_dir, system):
    """Locate built files.  Returns {'sd-server': Path, 'sd-cli': Path|None, 'libs': [Path]}.

    Raises FileNotFoundError when sd-server is missing.
    """
    for d in _output_dirs(build_dir, system):
        server = d / _exe("sd-server", system)
        if server.is_file():
            cli = d / _exe("sd-cli", system)
            libs = sorted({p for pat in LIB_PATTERNS for p in d.glob(pat) if p.is_file()})
            return {"sd-server": server, "sd-cli": cli if cli.is_file() else None, "libs": libs}
    tried = ", ".join(str(d / _exe("sd-server", system)) for d in _output_dirs(build_dir, system))
    raise FileNotFoundError(f"sd-server not found after build (looked in: {tried})")


def install_targets(bin_dir, system):
    bin_dir = Path(bin_dir)
    return {n: bin_dir / _exe(n, system) for n in ("sd-server", "sd-cli")}


def default_workdir(system=None, env=None):
    system = system or detect_os()
    env = os.environ if env is None else env
    home = Path(env.get("HOME") or env.get("USERPROFILE") or Path.home())
    if system == "Darwin":
        base = home / "Library" / "Caches"
    elif system == "Windows":
        base = Path(env.get("LOCALAPPDATA") or home / "AppData" / "Local")
    else:
        base = Path(env.get("XDG_CACHE_HOME") or home / ".cache")
    return base / "visus" / "stable-diffusion.cpp"


def install_outputs(outputs, bin_dir, system):
    """Copy built files into bin_dir; never writes *.txt.  Returns installed paths."""
    bin_dir = Path(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)
    targets = install_targets(bin_dir, system)
    copies = [(outputs["sd-server"], targets["sd-server"])]
    if outputs.get("sd-cli"):
        copies.append((outputs["sd-cli"], targets["sd-cli"]))
    copies += [(lib, bin_dir / lib.name) for lib in outputs["libs"]]
    done = []
    for src, dst in copies:
        if dst.suffix.lower() == ".txt":
            continue
        shutil.copy2(src, dst)
        done.append(dst)
    return done


def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Build stable-diffusion.cpp and install sd-server into bin/.")
    p.add_argument("--backend", choices=BACKENDS,
                   help="GPU backend (default: detected automatically)")
    p.add_argument("--workdir", type=Path, help="build directory (default: user cache dir)")
    p.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR,
                   help="install destination (default: repo bin/)")
    p.add_argument("--tag", default=SD_CPP_TAG,
                   help=f"stable-diffusion.cpp tag (default: {SD_CPP_TAG})")
    return p.parse_args(argv)


def _clone_is_at_tag(src, tag):
    if not (src / ".git").exists():
        return False
    r = subprocess.run(["git", "-C", str(src), "describe", "--tags", "--exact-match"],
                       capture_output=True, text=True)
    return r.returncode == 0 and r.stdout.strip() == tag


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    system = detect_os()

    missing = missing_tools(system)
    if missing:
        print("Missing required tools:", file=sys.stderr)
        for tool in missing:
            print("  " + install_hint(system, tool), file=sys.stderr)
        return 1

    try:
        backend = select_backend(system, platform.machine(), override=args.backend)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    workdir = args.workdir or default_workdir(system)
    src, build = workdir / "src", workdir / "build"
    print(f"stable-diffusion.cpp {args.tag}, backend: {backend}, workdir: {workdir}")
    try:
        workdir.mkdir(parents=True, exist_ok=True)
        if not _clone_is_at_tag(src, args.tag):
            if src.exists():
                shutil.rmtree(src)
            subprocess.run(["git", "clone", "--recursive", "--branch", args.tag,
                            "--depth", "1", REPO_URL, str(src)], check=True)
        subprocess.run(cmake_configure_args(backend, src, build), check=True)
        subprocess.run(cmake_build_args(build), check=True)
        installed = install_outputs(find_outputs(build, system), args.bin_dir, system)
    except subprocess.CalledProcessError as e:
        print(f"error: command failed ({e.returncode}): {' '.join(map(str, e.cmd))}",
              file=sys.stderr)
        return 1
    except (OSError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    for path in installed:
        print(f"installed {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
