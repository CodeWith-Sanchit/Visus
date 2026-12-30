"""Tests for visus.py (start/stop/status CLI): pid file and port logic.

Stdlib only, no real sd-server or proxy:
    python3 tests/test_visus_cli.py
(or run under pytest).
"""

import contextlib
import importlib.util
import io
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

VISUS_PATH = Path(__file__).resolve().parent.parent / "visus.py"
spec = importlib.util.spec_from_file_location("visus", VISUS_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@contextlib.contextmanager
def sandbox(**overrides):
    """Point visus.py's paths at a temp dir and its ports at free ones."""
    names = ["DIR", "LOG_DIR", "PID_FILE", "LOG_FILE", "LOCK_DIR", "PROXY_PORT",
             "CHILD_PORT", "START_WAIT", "STOP_WAIT"]
    saved = {n: getattr(m, n) for n in names}
    saved_popen = m.subprocess.Popen
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        m.DIR = d
        m.LOG_DIR = d / "logs"
        m.PID_FILE = m.LOG_DIR / "visus.pid"
        m.LOG_FILE = m.LOG_DIR / "sd-proxy.log"
        m.LOCK_DIR = m.LOG_DIR / ".start.lock"
        m.PROXY_PORT = free_port()
        m.CHILD_PORT = free_port()
        m.START_WAIT = 0.6
        m.STOP_WAIT = 0.6
        for k, v in overrides.items():
            setattr(m, k, v)
        try:
            yield d
        finally:
            for n, v in saved.items():
                setattr(m, n, v)
            m.subprocess.Popen = saved_popen


def run(fn, *args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = fn(*args)
    return rc, out.getvalue(), err.getvalue()


def dead_pid():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_pid_file_roundtrip_and_clear():
    with sandbox():
        assert m.read_pid() is None
        m.write_pid(4242)
        assert m.PID_FILE.read_text().strip() == "4242"
        assert m.read_pid() == 4242
        m.clear_pid()
        assert not m.PID_FILE.exists()
        m.clear_pid()  # idempotent


def test_garbage_and_stale_pid_count_as_not_running():
    with sandbox():
        m.LOG_DIR.mkdir()
        m.PID_FILE.write_text("not-a-pid\n")
        assert m.running_pid() is None
        assert not m.PID_FILE.exists()
        m.write_pid(dead_pid())
        assert m.running_pid() is None
        assert not m.PID_FILE.exists()
        m.write_pid(os.getpid())
        assert m.running_pid() == os.getpid()
        assert m.PID_FILE.exists()


def test_pid_alive():
    assert m.pid_alive(os.getpid())
    assert not m.pid_alive(dead_pid())
    assert not m.pid_alive(0)
    assert not m.pid_alive(-5)


def test_port_open_true_then_false():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(128)
    port = s.getsockname()[1]
    assert m.port_open(port)
    s.close()
    assert not m.port_open(port)


def test_pids_on_port_finds_this_process():
    if not sys.platform.startswith("linux"):
        return
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(128)
    try:
        assert os.getpid() in m.pids_on_port(s.getsockname()[1])
    finally:
        s.close()
    assert m.pids_on_port(free_port()) == []


def test_start_refuses_when_port_bound():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(128)
    real_pids_on_port = m.pids_on_port
    try:
        with sandbox(PROXY_PORT=s.getsockname()[1]):
            m.pids_on_port = lambda port: []
            def boom(*a, **k):
                raise AssertionError("must not spawn")
            m.subprocess.Popen = boom
            rc, out, err = run(m.cmd_start)
            assert rc == 1
            assert "already in use" in err
            assert "visus.py stop" in out
            assert not m.LOCK_DIR.exists()
    finally:
        m.pids_on_port = real_pids_on_port
        s.close()


def test_start_refuses_when_pid_live():
    with sandbox():
        m.LOG_DIR.mkdir()
        m.write_pid(os.getpid())

        def boom(*a, **k):
            raise AssertionError("must not spawn")
        m.subprocess.Popen = boom
        rc, out, err = run(m.cmd_start)
        assert rc == 1
        assert str(os.getpid()) in err
        assert "visus.py stop" in out


def test_start_reports_failure_with_log_path():
    class FakeProc:
        pid = 2 ** 22 + 7

        def poll(self):
            return None  # alive but never binds

    with sandbox():
        calls = []

        def fake_popen(cmd, **kw):
            calls.append((cmd, kw))
            return FakeProc()
        m.subprocess.Popen = fake_popen
        rc, out, err = run(m.cmd_start)
        assert rc == 1
        assert "failed to start" in err and str(m.LOG_FILE) in err
        assert not m.PID_FILE.exists()
        assert not m.LOCK_DIR.exists()
        cmd, kw = calls[0]
        assert cmd[0] == sys.executable and cmd[1].endswith("sd-proxy.py")
        assert kw["env"]["SD_IDLE_TIMEOUT"]
        assert kw["stdin"] == subprocess.DEVNULL


def test_start_failure_when_child_exits_early():
    class DeadProc:
        pid = 2 ** 22 + 8

        def poll(self):
            return 1

    with sandbox(START_WAIT=30):
        m.subprocess.Popen = lambda cmd, **kw: DeadProc()
        rc, out, err = run(m.cmd_start)
        assert rc == 1 and "failed to start" in err


def test_stop_with_nothing_running():
    with sandbox():
        rc, out, err = run(m.cmd_stop)
        assert rc == 0
        assert "Visus stopped" in out


def test_stop_clears_stale_pid_file():
    with sandbox():
        m.LOG_DIR.mkdir()
        m.write_pid(dead_pid())
        rc, out, err = run(m.cmd_stop)
        assert rc == 0 and not m.PID_FILE.exists()


def test_stop_warns_when_port_stays_busy():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(128)
    real = m.pids_on_port
    try:
        with sandbox(PROXY_PORT=s.getsockname()[1]):
            m.pids_on_port = lambda port: []  # nothing killable found
            rc, out, err = run(m.cmd_stop)
            assert rc == 1
            assert "WARNING" in out and str(m.PROXY_PORT) in out
    finally:
        m.pids_on_port = real
        s.close()


def test_status_idle_sections_and_ports():
    with sandbox():
        (m.DIR / "models").mkdir()
        (m.DIR / "models" / "a.gguf").write_bytes(b"x" * 2048)
        m.LOG_DIR.mkdir()
        m.LOG_FILE.write_text("1\n2\n3\n4\n")
        rc, out, err = run(m.cmd_status, False)
        assert rc == 0
        for h in ("--- processes", "--- ports ---", "--- models ---", "--- last proxy events ---"):
            assert h in out, h
        assert f":{m.PROXY_PORT} -" in out and f":{m.CHILD_PORT} -" in out
        assert "a.gguf" in out
        assert "\n2\n3\n4" in out and "\n1\n" not in out


def test_status_shows_listening():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(128)
    try:
        with sandbox(PROXY_PORT=s.getsockname()[1]):
            rc, out, err = run(m.cmd_status, False)
            assert f":{m.PROXY_PORT} LISTENING" in out
    finally:
        s.close()


def test_probe_failure_prints_message():
    with sandbox():
        rc, out, err = run(m.cmd_status, True)
        assert rc == 0 and "probe failed" in out


def test_main_dispatch_rejects_unknown():
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            m.main(["bogus"])
    except SystemExit as e:
        assert e.code != 0
    else:
        raise AssertionError("expected SystemExit")


if __name__ == "__main__":
    for test in (
        test_pid_file_roundtrip_and_clear,
        test_garbage_and_stale_pid_count_as_not_running,
        test_pid_alive,
        test_port_open_true_then_false,
        test_pids_on_port_finds_this_process,
        test_start_refuses_when_port_bound,
        test_start_refuses_when_pid_live,
        test_start_reports_failure_with_log_path,
        test_start_failure_when_child_exits_early,
        test_stop_with_nothing_running,
        test_stop_clears_stale_pid_file,
        test_stop_warns_when_port_stays_busy,
        test_status_idle_sections_and_ports,
        test_status_shows_listening,
        test_probe_failure_prints_message,
        test_main_dispatch_rejects_unknown,
    ):
        test()
        print(f"PASS {test.__name__}")
    print("ALL PASS")
