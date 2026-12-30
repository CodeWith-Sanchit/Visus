#!/usr/bin/env python3
"""Visus control: start, stop and check the proxy on Linux, macOS and Windows.

    python3 visus.py start            start sd-proxy.py detached (single instance)
    python3 visus.py stop             stop proxy + sd-server, confirm ports are free
    python3 visus.py status [--probe] processes, ports, models, recent events

Stdlib only. No autostart: Visus runs only while you keep it started.
All paths are relative to this script's folder.
"""

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROXY_PORT = 3921
CHILD_PORT = 3922
DIR = Path(__file__).resolve().parent
LOG_DIR = DIR / "logs"
PID_FILE = LOG_DIR / "visus.pid"
LOG_FILE = LOG_DIR / "sd-proxy.log"
LOCK_DIR = LOG_DIR / ".start.lock"
START_WAIT = 5.0   # seconds to wait for the proxy port after spawning
STOP_WAIT = 3.0    # seconds to wait for the ports to free after killing
TERM_GRACE = 5.0   # seconds between SIGTERM and SIGKILL

IS_WIN = os.name == "nt"


# --- helpers ---------------------------------------------------------------

def port_open(port, timeout=0.3):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def read_pid():
    try:
        return int(PID_FILE.read_text().strip())
    except (OSError, ValueError):
        return None


def write_pid(pid):
    PID_FILE.parent.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(f"{pid}\n")


def clear_pid():
    try:
        PID_FILE.unlink()
    except OSError:
        pass


def pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if IS_WIN:
        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True, text=True, timeout=10,
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return False
        return any(line.split()[1:2] == [str(pid)] for line in out.splitlines())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def running_pid():
    """Pid from the pid file if that process is alive; else clean up and None."""
    pid = read_pid()
    if pid is not None and pid_alive(pid):
        return pid
    if PID_FILE.exists():
        clear_pid()
    return None


def _linux_pids_on_port(port):
    inodes = set()
    for name in ("tcp", "tcp6"):
        try:
            lines = Path(f"/proc/net/{name}").read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            f = line.split()
            if len(f) > 9 and f[3] == "0A" and int(f[1].rsplit(":", 1)[1], 16) == port:
                inodes.add(f[9])
    if not inodes:
        return []
    wanted = {f"socket:[{i}]" for i in inodes}
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        fd_dir = f"/proc/{entry}/fd"
        try:
            for fd in os.listdir(fd_dir):
                try:
                    if os.readlink(f"{fd_dir}/{fd}") in wanted:
                        pids.append(int(entry))
                        break
                except OSError:
                    continue
        except OSError:
            continue
    return pids


def _windows_pids_on_port(port):
    try:
        out = subprocess.run(["netstat", "-ano", "-p", "TCP"], capture_output=True,
                             text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    pids = []
    for line in out.splitlines():
        f = line.split()
        if len(f) >= 5 and f[3].upper() == "LISTENING" and f[1].rsplit(":", 1)[-1] == str(port):
            if f[4].isdigit() and int(f[4]) > 0:
                pids.append(int(f[4]))
    return pids


def _lsof_pids_on_port(port):
    # Optional macOS/BSD fallback, only used when lsof happens to be installed.
    if not shutil.which("lsof"):
        return []
    try:
        out = subprocess.run(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(x) for x in out.split() if x.isdigit()]


def pids_on_port(port):
    """Pids of processes listening on a local TCP port (best effort)."""
    if IS_WIN:
        pids = _windows_pids_on_port(port)
    elif sys.platform.startswith("linux") and os.path.isdir("/proc/net"):
        pids = _linux_pids_on_port(port)
    else:
        pids = _lsof_pids_on_port(port)
    return sorted(set(pids))


def wait_gone(pid, seconds):
    end = time.time() + seconds
    while time.time() < end:
        if not pid_alive(pid):
            return True
        time.sleep(0.1)
    return not pid_alive(pid)


def kill_pid(pid):
    """Stop a process (and its children on Windows). Graceful first on POSIX."""
    if pid == os.getpid() or not pid_alive(pid):
        return
    if IS_WIN:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, timeout=15)
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    if not wait_gone(pid, TERM_GRACE):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        wait_gone(pid, 2.0)


def human_size(n):
    for unit in ("B", "K", "M", "G"):
        if n < 1024 or unit == "G":
            return f"{n}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024


def tree_size(path):
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def hr(title):
    print(f"--- {title} ---")


# --- commands --------------------------------------------------------------

def cmd_start():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    # Atomic lock so two start runs racing each other can't both spawn.
    try:
        os.mkdir(LOCK_DIR)
    except OSError:
        print("visus: start already in progress - aborting", file=sys.stderr)
        return 1
    try:
        pid = running_pid()
        if pid is not None:
            print(f"visus: already running (pid {pid}) - refusing to start a second instance",
                  file=sys.stderr)
            print("stop with: visus.py stop")
            return 1
        if port_open(PROXY_PORT):
            owners = pids_on_port(PROXY_PORT)
            who = f" (pid {', '.join(map(str, owners))})" if owners else ""
            print(f"visus: port {PROXY_PORT} already in use{who} - refusing to start a second instance",
                  file=sys.stderr)
            print("stop with: visus.py stop")
            return 1

        env = dict(os.environ)
        env.setdefault("SD_IDLE_TIMEOUT", "60")
        kwargs = {}
        if IS_WIN:
            kwargs["creationflags"] = (subprocess.DETACHED_PROCESS
                                       | subprocess.CREATE_NEW_PROCESS_GROUP)
        else:
            kwargs["start_new_session"] = True
        with open(LOG_FILE, "wb") as log:
            proc = subprocess.Popen(
                [sys.executable, str(DIR / "sd-proxy.py")],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                cwd=str(DIR), **kwargs,
            )
        write_pid(proc.pid)

        # Confirm the proxy actually bound the port before claiming success.
        end = time.time() + START_WAIT
        up = False
        while True:
            if port_open(PROXY_PORT):
                up = True
                break
            if proc.poll() is not None or time.time() >= end:
                break
            time.sleep(0.2)
        if not up:
            print(f"visus proxy failed to start - check: {LOG_FILE}", file=sys.stderr)
            clear_pid()
            return 1
        print(f"visus proxy started (pid {proc.pid}), log: {LOG_FILE}")
        print("stop with: visus.py stop")
        return 0
    finally:
        try:
            os.rmdir(LOCK_DIR)
        except OSError:
            pass


def cmd_stop():
    pid = running_pid()
    if pid is not None:
        kill_pid(pid)
    # Leftovers (e.g. started by the old scripts, or an orphaned sd-server).
    for port in (PROXY_PORT, CHILD_PORT):
        for p in pids_on_port(port):
            kill_pid(p)
    clear_pid()
    end = time.time() + STOP_WAIT
    while port_open(PROXY_PORT) or port_open(CHILD_PORT):
        if time.time() >= end:
            break
        time.sleep(0.2)
    busy = [p for p in (PROXY_PORT, CHILD_PORT) if port_open(p)]
    if busy:
        print(f"WARNING: ports {'/'.join(map(str, busy))} still busy - "
              f"check what is listening on them")
        return 1
    print("Visus stopped (proxy + sd-server down, memory freed)")
    return 0


def cmd_status(probe=False):
    hr("processes (pid)")
    proxy = running_pid()
    if proxy is not None:
        print(f"{proxy}  sd-proxy.py")
    shown = {proxy}
    for label, port in (("sd-proxy.py", PROXY_PORT), ("sd-server", CHILD_PORT)):
        for p in pids_on_port(port):
            if p not in shown:
                shown.add(p)
                print(f"{p}  {label} (port {port})")

    hr("ports")
    for port in (PROXY_PORT, CHILD_PORT):
        print(f":{port} LISTENING" if port_open(port) else f":{port} -")

    hr("models")
    models = DIR / "models"
    if models.is_dir():
        for entry in sorted(models.iterdir()):
            print(f"{entry.name}  {human_size(tree_size(entry))}")

    hr("last proxy events")
    try:
        lines = LOG_FILE.read_text(errors="replace").splitlines()
    except OSError:
        lines = []
    for line in lines[-3:]:
        print(line)

    if probe:
        hr("probe GET /v1/models (checks proxy, does not spawn sd-server)")
        try:
            with urllib.request.urlopen(
                    f"http://127.0.0.1:{PROXY_PORT}/v1/models", timeout=60) as r:
                print(r.read().decode("utf-8", "replace"))
        except Exception:
            print("probe failed")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="visus.py", description="Start, stop and check Visus.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("start", help="start the proxy in the background")
    sub.add_parser("stop", help="stop proxy + sd-server, free memory")
    st = sub.add_parser("status", help="processes, ports, models, recent events")
    st.add_argument("--probe", action="store_true",
                    help="also GET /v1/models from the proxy (does not spawn sd-server)")
    args = ap.parse_args(argv)
    if args.cmd == "start":
        return cmd_start()
    if args.cmd == "stop":
        return cmd_stop()
    return cmd_status(args.probe)


if __name__ == "__main__":
    sys.exit(main())
