"""Unit tests for installer/build_sd_cpp.py (no cmake, git or network).

    python3 tests/test_build_sd_cpp.py
"""

import contextlib
import importlib.util
import io
import tempfile
from pathlib import Path
from unittest import mock

PATH = Path(__file__).resolve().parent.parent / "installer" / "build_sd_cpp.py"
spec = importlib.util.spec_from_file_location("build_sd_cpp", PATH)
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


def _which(*present):
    return lambda name: f"/usr/bin/{name}" if name in present else None


def test_backend_mac_arm64_metal():
    assert b.select_backend("Darwin", "arm64", _which(), {}) == "metal"


def test_backend_mac_x86_cpu():
    assert b.select_backend("Darwin", "x86_64", _which(), {}) == "cpu"


def test_backend_nvcc_cuda():
    assert b.select_backend("Linux", "x86_64", _which("nvcc"), {}) == "cuda"
    assert b.select_backend("Windows", "AMD64", _which(), {"CUDA_PATH": "C:/cuda"}) == "cuda"


def test_backend_vulkan():
    assert b.select_backend("Linux", "x86_64", _which(), {"VULKAN_SDK": "/vk"}) == "vulkan"
    assert b.select_backend("Linux", "x86_64", _which("glslc"), {}) == "vulkan"
    # CUDA wins over Vulkan
    assert b.select_backend("Linux", "x86_64", _which("nvcc", "glslc"), {}) == "cuda"


def test_backend_cpu_fallback():
    assert b.select_backend("Linux", "x86_64", _which(), {}) == "cpu"


def test_backend_override_wins():
    assert b.select_backend("Darwin", "arm64", _which(), {}, "cpu") == "cpu"
    assert b.select_backend("Linux", "x86_64", _which(), {}, "vulkan") == "vulkan"


def test_backend_invalid_metal_override():
    for system, machine in (("Linux", "x86_64"), ("Darwin", "x86_64"), ("Windows", "AMD64")):
        try:
            b.select_backend(system, machine, _which(), {}, "metal")
        except ValueError as e:
            assert "metal" in str(e)
        else:
            raise AssertionError("metal override should fail on " + system)


def test_cmake_configure_args():
    a = b.cmake_configure_args("metal", "s", "bld")
    assert a[:6] == ["cmake", "-S", "s", "-B", "bld", "-DCMAKE_BUILD_TYPE=Release"]
    assert "-DSD_METAL=ON" in a
    assert "-DSD_CUDA=ON" in b.cmake_configure_args("cuda")
    assert "-DSD_VULKAN=ON" in b.cmake_configure_args("vulkan")
    assert not [x for x in b.cmake_configure_args("cpu") if x.startswith("-DSD_")]


def test_find_outputs_unix_and_windows():
    with tempfile.TemporaryDirectory() as td:
        unix = Path(td) / "u"
        (unix / "bin").mkdir(parents=True)
        for n in ("sd-server", "sd-cli", "libggml.dylib", "libx.so.1", "notes.md"):
            (unix / "bin" / n).write_text("x")
        o = b.find_outputs(unix, "Darwin")
        assert o["sd-server"] == unix / "bin" / "sd-server"
        assert o["sd-cli"] == unix / "bin" / "sd-cli"
        assert [p.name for p in o["libs"]] == ["libggml.dylib", "libx.so.1"]

        win = Path(td) / "w"
        (win / "bin" / "Release").mkdir(parents=True)
        (win / "bin" / "Release" / "sd-server.exe").write_text("x")
        (win / "bin" / "Release" / "ggml.dll").write_text("x")
        o = b.find_outputs(win, "Windows")
        assert o["sd-server"] == win / "bin" / "Release" / "sd-server.exe"
        assert o["sd-cli"] is None and [p.name for p in o["libs"]] == ["ggml.dll"]

        # fallback to build/bin on Windows
        win2 = Path(td) / "w2"
        (win2 / "bin").mkdir(parents=True)
        (win2 / "bin" / "sd-server.exe").write_text("x")
        assert b.find_outputs(win2, "Windows")["sd-server"] == win2 / "bin" / "sd-server.exe"

        try:
            b.find_outputs(Path(td) / "none", "Linux")
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("expected FileNotFoundError")


def test_install_targets():
    assert b.install_targets("bin", "Windows")["sd-server"] == Path("bin/sd-server.exe")
    assert b.install_targets("bin", "Linux")["sd-server"] == Path("bin/sd-server")
    assert b.install_targets("bin", "Darwin")["sd-cli"] == Path("bin/sd-cli")


def test_install_outputs_keeps_txt():
    with tempfile.TemporaryDirectory() as td:
        build, dest = Path(td) / "build", Path(td) / "bin"
        (build / "bin").mkdir(parents=True)
        dest.mkdir()
        (dest / "ggml.txt").write_text("licence")
        for n in ("sd-server", "sd-cli", "libggml.so"):
            (build / "bin" / n).write_text("new")
        done = b.install_outputs(b.find_outputs(build, "Linux"), dest, "Linux")
        assert sorted(p.name for p in done) == ["libggml.so", "sd-cli", "sd-server"]
        assert (dest / "ggml.txt").read_text() == "licence"


def test_missing_tools_and_hints_per_os():
    for system in ("Darwin", "Linux", "Windows"):
        assert b.missing_tools(system, _which()) == ["git", "cmake", "compiler"] \
            or system == "Windows"
        hints = [b.install_hint(system, t) for t in ("git", "cmake", "compiler")]
        assert all(h and "\n" not in h for h in hints)
    assert "xcode-select" in b.install_hint("Darwin", "compiler")
    assert "build-essential" in b.install_hint("Linux", "compiler")
    assert "Build Tools" in b.install_hint("Windows", "compiler")
    assert b.missing_tools("Linux", _which("git", "cmake", "g++")) == []
    assert b.missing_tools("Linux", _which("git", "cmake")) == ["compiler"]
    assert b.missing_tools("Darwin", _which("git", "clang")) == ["cmake"]
    assert b.missing_tools("Windows", _which("git", "cmake", "cl")) == []


def test_main_missing_tools_returns_nonzero_without_subprocess():
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "work"
        err = io.StringIO()
        for system in ("Darwin", "Linux", "Windows"):
            with mock.patch.object(b.subprocess, "run") as run, \
                    mock.patch.object(b, "detect_os", return_value=system), \
                    mock.patch.object(b.shutil, "which", return_value=None), \
                    mock.patch.object(b, "_vswhere_exists", return_value=False), \
                    contextlib.redirect_stderr(err):
                rc = b.main(["--workdir", str(work), "--bin-dir", str(Path(td) / "bin")])
            assert rc != 0
            run.assert_not_called()
        assert not work.exists() and not (Path(td) / "bin").exists()
        assert err.getvalue().count("git:") == 3
        assert err.getvalue().count("cmake:") == 3


def test_main_happy_path_with_mocked_subprocess():
    with tempfile.TemporaryDirectory() as td:
        work, dest = Path(td) / "work", Path(td) / "bin"
        calls = []

        def fake_run(cmd, **kw):
            calls.append(cmd)
            if cmd[:2] == ["cmake", "--build"]:
                (work / "build" / "bin").mkdir(parents=True)
                (work / "build" / "bin" / "sd-server").write_text("x")
            return mock.Mock(returncode=1, stdout="")

        with mock.patch.object(b.subprocess, "run", side_effect=fake_run), \
                mock.patch.object(b, "detect_os", return_value="Linux"), \
                mock.patch.object(b.shutil, "which", return_value="/usr/bin/x"), \
                contextlib.redirect_stdout(io.StringIO()):
            rc = b.main(["--workdir", str(work), "--bin-dir", str(dest),
                         "--backend", "cpu", "--tag", "T"])
        assert rc == 0
        assert (dest / "sd-server").is_file()
        assert calls[0][:5] == ["git", "clone", "--recursive", "--branch", "T"]
        assert calls[1][0] == "cmake" and calls[2][:2] == ["cmake", "--build"]


def test_single_tag_definition():
    assert b.SD_CPP_TAG
    assert PATH.read_text().count("SD_CPP_TAG =") == 1


if __name__ == "__main__":
    for test in (
        test_backend_mac_arm64_metal,
        test_backend_mac_x86_cpu,
        test_backend_nvcc_cuda,
        test_backend_vulkan,
        test_backend_cpu_fallback,
        test_backend_override_wins,
        test_backend_invalid_metal_override,
        test_cmake_configure_args,
        test_find_outputs_unix_and_windows,
        test_install_targets,
        test_install_outputs_keeps_txt,
        test_missing_tools_and_hints_per_os,
        test_main_missing_tools_returns_nonzero_without_subprocess,
        test_main_happy_path_with_mocked_subprocess,
        test_single_tag_definition,
    ):
        test()
        print(f"PASS {test.__name__}")
    print("ALL PASS")
