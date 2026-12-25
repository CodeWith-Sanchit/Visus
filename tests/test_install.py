"""Tests for install.sh (stdlib only, no network):
    python3 tests/test_install.py
Uses a fake release (archive + SHA256SUMS) served through file://.
"""

import hashlib
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INSTALL = ROOT / "install.sh"


def asset_name():
    os_name = {"Darwin": "macos", "Linux": "linux"}[platform.system()]
    m = platform.machine().lower()
    arch = "arm64" if m in ("arm64", "aarch64") else "x86_64"
    return f"visus-{os_name}-{arch}.tar.gz"


def make_release(tmp, marker="v1", checksum=None):
    """Fake release dir: archive with a shell-script 'visus' + SHA256SUMS."""
    rel = Path(tmp) / "release"
    rel.mkdir(exist_ok=True)
    stage = Path(tmp) / "stage"
    stage.mkdir(exist_ok=True)
    exe = stage / "visus"
    exe.write_text(
        "#!/bin/sh\n"
        f"# {marker}\n"
        'if [ "${1:-}" = build-engine ]; then\n'
        '  echo built > "${VISUS_HOME}/build-engine.ran"\n'
        "fi\n"
    )
    exe.chmod(0o755)
    name = asset_name()
    with tarfile.open(rel / name, "w:gz") as tf:
        tf.add(exe, arcname="visus")
    digest = checksum or hashlib.sha256((rel / name).read_bytes()).hexdigest()
    (rel / "SHA256SUMS").write_text(f"{digest}  {name}\n")
    return rel


def run_install(tmp, rel, *args):
    home = Path(tmp) / "home"
    home.mkdir(exist_ok=True)
    env = dict(os.environ)
    env.update(HOME=str(home), VISUS_HOME=str(Path(tmp) / "data"),
               VISUS_RELEASE_BASE=f"file://{rel}", TMPDIR=str(Path(tmp) / "t"))
    (Path(tmp) / "t").mkdir(exist_ok=True)
    return subprocess.run(["sh", str(INSTALL), *args], env=env,
                          capture_output=True, text=True, timeout=60)


def leftovers(tmp):
    return sorted(p.name for p in (Path(tmp) / "t").iterdir())


def test_syntax():
    assert subprocess.run(["sh", "-n", str(INSTALL)]).returncode == 0


def test_fresh_install_prints_summary():
    with tempfile.TemporaryDirectory() as tmp:
        rel = make_release(tmp)
        prefix = Path(tmp) / "p"
        r = run_install(tmp, rel, "--no-build", "--prefix", str(prefix))
        assert r.returncode == 0, r.stderr
        exe = prefix / "bin" / "visus"
        assert exe.is_file() and os.access(exe, os.X_OK)
        assert "visus start" in r.stdout
        assert "flux-2-klein-4b-Q8_0.gguf" in r.stdout and "ae.safetensors" in r.stdout
        assert str(Path(tmp) / "data") in r.stdout
        assert (Path(tmp) / "data" / "models").is_dir()
        assert leftovers(tmp) == [], "temp dir not cleaned up"


def test_upgrade_replaces_exe_and_keeps_user_data():
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "p"
        data = Path(tmp) / "data"
        r = run_install(tmp, make_release(tmp, "v1"), "--no-build", "--prefix", str(prefix))
        assert r.returncode == 0, r.stderr
        sentinels = []
        for d in ("models", "generated", "logs"):
            (data / d).mkdir(parents=True, exist_ok=True)
            f = data / d / "sentinel.txt"
            f.write_text(d)
            sentinels.append((f, d))
        r = run_install(tmp, make_release(tmp, "v2"), "--no-build", "--prefix", str(prefix))
        assert r.returncode == 0, r.stderr
        assert "# v2" in (prefix / "bin" / "visus").read_text()
        for f, d in sentinels:
            assert f.read_text() == d, f"{f} was touched"


def test_checksum_mismatch_aborts_cleanly():
    with tempfile.TemporaryDirectory() as tmp:
        rel = make_release(tmp, checksum="0" * 64)
        prefix = Path(tmp) / "p"
        r = run_install(tmp, rel, "--no-build", "--prefix", str(prefix))
        assert r.returncode != 0
        assert "checksum mismatch" in r.stderr
        assert not (prefix / "bin" / "visus").exists()
        assert leftovers(tmp) == [], "partial download left behind"


def _rewrite_sums(rel, transform):
    sums = rel / "SHA256SUMS"
    sums.write_bytes(transform(sums.read_bytes().decode()).encode())


def test_uppercase_hex_checksum_verifies():
    with tempfile.TemporaryDirectory() as tmp:
        rel = make_release(tmp)
        digest, name = (rel / "SHA256SUMS").read_text().split()
        (rel / "SHA256SUMS").write_text(f"{digest.upper()}  {name}\n")
        prefix = Path(tmp) / "p"
        r = run_install(tmp, rel, "--no-build", "--prefix", str(prefix))
        assert r.returncode == 0, r.stderr
        assert (prefix / "bin" / "visus").is_file()


def test_crlf_checksum_file_verifies():
    with tempfile.TemporaryDirectory() as tmp:
        rel = make_release(tmp)
        _rewrite_sums(rel, lambda t: t.replace("\n", "\r\n"))
        assert b"\r\n" in (rel / "SHA256SUMS").read_bytes()
        prefix = Path(tmp) / "p"
        r = run_install(tmp, rel, "--no-build", "--prefix", str(prefix))
        assert r.returncode == 0, r.stderr
        assert (prefix / "bin" / "visus").is_file()


def test_missing_checksum_entry_aborts():
    with tempfile.TemporaryDirectory() as tmp:
        rel = make_release(tmp)
        (rel / "SHA256SUMS").write_text(f"{'a' * 64}  other-file.tar.gz\n")
        prefix = Path(tmp) / "p"
        r = run_install(tmp, rel, "--no-build", "--prefix", str(prefix))
        assert r.returncode != 0 and "no entry" in r.stderr
        assert not (prefix / "bin" / "visus").exists()


def test_no_build_skips_and_default_runs_build_engine():
    with tempfile.TemporaryDirectory() as tmp:
        rel = make_release(tmp)
        marker = Path(tmp) / "data" / "build-engine.ran"
        r = run_install(tmp, rel, "--no-build", "--prefix", str(Path(tmp) / "p"))
        assert r.returncode == 0, r.stderr
        assert not marker.exists()
        r = run_install(tmp, rel, "--prefix", str(Path(tmp) / "p"))
        assert r.returncode == 0, r.stderr
        assert marker.exists()


def test_build_failure_keeps_install_and_exits_nonzero():
    with tempfile.TemporaryDirectory() as tmp:
        rel = make_release(tmp)
        stage = Path(tmp) / "stage2"
        stage.mkdir()
        exe = stage / "visus"
        exe.write_text('#!/bin/sh\necho "no C++ compiler found" >&2\nexit 3\n')
        exe.chmod(0o755)
        name = asset_name()
        with tarfile.open(rel / name, "w:gz") as tf:
            tf.add(exe, arcname="visus")
        digest = hashlib.sha256((rel / name).read_bytes()).hexdigest()
        (rel / "SHA256SUMS").write_text(f"{digest}  {name}\n")
        prefix = Path(tmp) / "p"
        r = run_install(tmp, rel, "--prefix", str(prefix))
        assert r.returncode != 0
        assert "no C++ compiler found" in r.stderr
        assert (prefix / "bin" / "visus").is_file()


def test_unknown_option_fails():
    with tempfile.TemporaryDirectory() as tmp:
        r = run_install(tmp, make_release(tmp), "--bogus")
        assert r.returncode != 0 and "unknown option" in r.stderr


TESTS = [
    test_syntax,
    test_fresh_install_prints_summary,
    test_upgrade_replaces_exe_and_keeps_user_data,
    test_checksum_mismatch_aborts_cleanly,
    test_uppercase_hex_checksum_verifies,
    test_crlf_checksum_file_verifies,
    test_missing_checksum_entry_aborts,
    test_no_build_skips_and_default_runs_build_engine,
    test_build_failure_keeps_install_and_exits_nonzero,
    test_unknown_option_fails,
]

if __name__ == "__main__":
    if sys.platform == "win32":
        print("SKIP test_install (install.sh is not run on Windows)")
        sys.exit(0)
    for t in TESTS:
        t()
        print(f"PASS {t.__name__}")
    print("ALL PASS")
