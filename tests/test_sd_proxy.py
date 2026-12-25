"""Regression tests for sd-proxy.py's child-process lifecycle.

Stdlib only, no server/GPU/network needed:
    python3 tests/test_sd_proxy.py
(or run under pytest). The reaper test waits two real 10s reaper cycles,
so the full suite takes ~25s.
"""

import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

PROXY_PATH = Path(__file__).resolve().parent.parent / "sd-proxy.py"
spec = importlib.util.spec_from_file_location("sdproxy", PROXY_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class MockProc:
    """Stand-in for subprocess.Popen with controllable wait() behaviour."""

    def __init__(self, fail_first_wait=False):
        self.alive = True
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls = 0
        self.fail_first_wait = fail_first_wait
        self.returncode = None

    def poll(self):
        return None if self.alive else 0

    def terminate(self):
        self.terminate_calls += 1
        self.alive = False

    def kill(self):
        self.kill_calls += 1
        self.alive = False

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self.fail_first_wait and self.wait_calls == 1:
            raise TimeoutError("timed out")
        self.alive = False
        return 0


def _reset():
    m.proc = None
    m.current_profile = None
    m.in_flight = 0
    m.last_use = 0.0


def test_stop_child_kills_and_rewaits():
    # wait() timing out must escalate to kill() and wait again (no zombie).
    _reset()
    p = MockProc(fail_first_wait=True)
    m.proc = p
    m.stop_child()
    assert m.proc is None
    assert p.kill_calls == 1 and p.wait_calls == 2


def test_ensure_child_alive_refreshes_last_use():
    _reset()
    m.proc = MockProc()
    m.current_profile = m.DEFAULT_PROFILE
    assert m.ensure_child() is True
    assert m.last_use > 0
    m.proc = None


def test_ensure_child_readiness_timeout_stops_and_fails():
    # Child that never becomes ready: ensure_child must stop it and
    # return False (not fall through to forwarding). Runs under a fake
    # clock so the 120s deadline passes in a few poll iterations.
    _reset()
    mock_child = MockProc()

    class FailingConn:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args, **kwargs):
            raise OSError("connection refused")

    fake_now = [1000.0]

    def fake_time():
        fake_now[0] += 30.0
        return fake_now[0]

    real_time = time.time
    orig_popen = m.subprocess.Popen
    orig_conn = m.http.client.HTTPConnection
    m.subprocess.Popen = lambda *a, **k: mock_child
    m.http.client.HTTPConnection = FailingConn
    time.time = fake_time
    try:
        result = m.ensure_child()  # holds the lock; calls stop_child() inside
    finally:
        time.time = real_time
        m.subprocess.Popen = orig_popen
        m.http.client.HTTPConnection = orig_conn
    assert result is False
    assert mock_child.terminate_calls == 1
    assert m.proc is None


def test_profile_for():
    assert m.profile_for(None) == "sd-cpp-local"
    assert m.profile_for("sd-zimage") == "sd-zimage"
    assert m.profile_for("visus/sd-flux3") == "sd-flux3"
    assert m.profile_for("flux3-klein") == "sd-flux3"
    assert m.profile_for("z-image-turbo") == "sd-zimage"
    assert m.profile_for("nonsense") == "sd-cpp-local"
    assert m.profile_for(123) == "sd-cpp-local"


def test_profile_cmds():
    expect = {
        "sd-cpp-local": ("flux-2-klein-4b-Q8_0.gguf", "4"),
        "sd-zimage": ("z_image_turbo-Q8_0.gguf", "8"),
        "sd-flux3": ("flux3-image-klein-Q8_0.gguf", "16"),
    }
    for name, (diffusion, steps) in expect.items():
        cmd = m.PROFILES[name]
        assert any(diffusion in part for part in cmd), (name, cmd)
        assert cmd[cmd.index("--steps") + 1] == steps, (name, cmd)
        assert cmd[cmd.index("--cfg-scale") + 1] == "1.0", (name, cmd)


def test_ensure_child_switches_profile():
    _reset()
    old = MockProc()
    m.proc = old
    m.current_profile = "sd-cpp-local"
    spawned = []

    class OkResp:
        def read(self):
            return b"{}"

    class OkConn:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, *args, **kwargs):
            pass

        def getresponse(self):
            return OkResp()

        def close(self):
            pass

    def fake_popen(cmd, **kwargs):
        spawned.append(cmd)
        return MockProc()

    orig_popen = m.subprocess.Popen
    orig_conn = m.http.client.HTTPConnection
    m.subprocess.Popen = fake_popen
    m.http.client.HTTPConnection = OkConn
    try:
        assert m.ensure_child("sd-zimage") is True
    finally:
        m.subprocess.Popen = orig_popen
        m.http.client.HTTPConnection = orig_conn
    assert old.terminate_calls == 1
    assert m.current_profile == "sd-zimage"
    assert m.proc is not None and m.proc.alive
    assert any("z_image_turbo-Q8_0.gguf" in part for part in spawned[0])
    m.proc = None
    m.current_profile = None


def _handler(path):
    h = object.__new__(m.Handler)
    h.headers = {}
    h.rfile = io.BytesIO(b"")
    h.wfile = io.BytesIO()
    h._headers_buffer = []
    h.path = path
    h.requestline = f"GET {path} HTTP/1.1"
    h.command = "GET"
    h.request_version = "HTTP/1.1"
    return h


def test_status_payload_and_ui_routes_never_spawn():
    _reset()
    payload = m.status_payload()
    assert payload["child"]["alive"] is False
    assert payload["child"]["rss_mb"] is None
    assert payload["proxy_pid"] == os.getpid()
    assert {k: v["steps"] for k, v in payload["profiles"].items()} == {
        "sd-cpp-local": 4, "sd-zimage": 8, "sd-flux3": 16}
    assert payload["profiles"]["sd-cpp-local"]["label"] == "FLUX.2 Klein 4B"
    assert payload["profiles"]["sd-zimage"]["label"] == "Z-Image Turbo"
    assert payload["profiles"]["sd-flux3"]["label"] == "FLUX.3 Image Klein"

    def boom(model=None):
        raise AssertionError("UI/status routes must not spawn sd-server")

    real_ensure = m.ensure_child
    m.ensure_child = boom
    try:
        h = _handler("/")
        h.do_GET()
        assert b"<title>Visus" in h.wfile.getvalue()
        h2 = _handler("/api/status")
        h2.do_GET()
        body = h2.wfile.getvalue().split(b"\r\n\r\n", 1)[1]
        assert json.loads(body)["profiles"]["sd-flux3"]["steps"] == 16
    finally:
        m.ensure_child = real_ensure


def test_reaper_spares_inflight_then_stops_idle():
    # Regression: the idle reaper used to kill sd-server mid-generation
    # whenever a request outlived SD_IDLE_TIMEOUT.
    _reset()
    m.IDLE_TIMEOUT = 3
    p = MockProc()
    m.proc = p
    m.last_use = time.time() - 100  # long expired
    m.in_flight = 1
    threading.Thread(target=m.reaper, daemon=True).start()
    try:
        time.sleep(11)  # one reaper cycle
        assert p.terminate_calls == 0 and m.proc is p
        m.in_flight = 0
        time.sleep(11)  # next cycle: now idle-expired, must stop
        assert p.terminate_calls == 1 and m.proc is None
    finally:
        # Neuter the still-running daemon reaper thread for later tests.
        m.IDLE_TIMEOUT = 3600


def test_proxy_failure_path_resets_in_flight():
    # ensure_child failing must still unwind in_flight via the finally.
    _reset()
    h = object.__new__(m.Handler)
    h.headers = {}
    h.rfile = io.BytesIO(b"")
    h.wfile = io.BytesIO()
    h._headers_buffer = []
    h.path = "/v1/models"
    h.requestline = "GET /v1/models HTTP/1.1"
    h.command = "GET"
    h.request_version = "HTTP/1.1"
    real_ensure = m.ensure_child
    m.ensure_child = lambda model=None: False
    try:
        h._proxy("GET")
    finally:
        m.ensure_child = real_ensure
    assert m.in_flight == 0
    assert b"502" in h.wfile.getvalue()


def test_proxy_strips_origin_header():
    # Browser POSTs from ui.html include Origin/Referer for :3921, which
    # sd-server on 127.0.0.1:3922 rejects unless stripped by the proxy.
    _reset()
    h = object.__new__(m.Handler)
    h.headers = {
        "Host": "mac-mini.local:3921",
        "Origin": "http://mac-mini.local:3921",
        "Referer": "http://mac-mini.local:3921/",
        "Content-Type": "application/json",
        "Content-Length": "2",
    }
    h.rfile = io.BytesIO(b"{}")
    h.wfile = io.BytesIO()
    h._headers_buffer = []
    h.path = "/v1/images/generations"
    h.requestline = "POST /v1/images/generations HTTP/1.1"
    h.command = "POST"
    h.request_version = "HTTP/1.1"

    sent_headers = {}

    class OkResp:
        status = 200

        def read(self):
            return b'{"data":[]}'

        def getheaders(self):
            return [("Content-Type", "application/json")]

    class FakeConn:
        def __init__(self, *args, **kwargs):
            pass

        def request(self, method, path, body=None, headers=None):
            sent_headers.update(headers or {})

        def getresponse(self):
            return OkResp()

        def close(self):
            pass

    real_ensure = m.ensure_child
    real_conn = m.http.client.HTTPConnection
    m.ensure_child = lambda model=None: True
    m.http.client.HTTPConnection = FakeConn
    try:
        h._proxy("POST")
    finally:
        m.ensure_child = real_ensure
        m.http.client.HTTPConnection = real_conn
    assert "Origin" not in sent_headers and "origin" not in sent_headers
    assert "Referer" not in sent_headers and "referer" not in sent_headers
    assert sent_headers.get("Content-Type") == "application/json"


def test_extract_requested_model_multipart():
    boundary = "----VisusBoundary123"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="model"\r\n\r\n'
        "sd-zimage\r\n"
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="prompt"\r\n\r\n'
        "make it snowy\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    ct = f"multipart/form-data; boundary={boundary}"
    assert m._extract_requested_model(body, ct) == "sd-zimage"
    assert m._extract_requested_model(b'{"model":"sd-flux3"}', "application/json") == "sd-flux3"
    assert m._extract_requested_model(b"not-json", "text/plain") is None


def test_history_save_list_get_delete_and_clear():
    import base64
    _reset()
    orig_dir = m.HISTORY_DIR
    png_bytes = b"\x89PNG\r\n\x1a\ntest"
    b64 = base64.b64encode(png_bytes).decode()
    with tempfile.TemporaryDirectory() as tmp:
        m.HISTORY_DIR = tmp
        try:
            # Save two models into one grouped run, plus a second standalone run
            run_id = None
            for model in ("sd-cpp-local", "sd-zimage"):
                body = json.dumps({
                    "run_id": run_id,
                    "prompt": "grouped prompt",
                    "model": model,
                    "steps": 8,
                    "b64_json": b64,
                }).encode()
                h = _handler("/api/history")
                h.command = "POST"
                h.headers = {"Content-Length": str(len(body))}
                h.rfile = io.BytesIO(body)
                h.do_POST()
                assert b"201 Created" in h.wfile.getvalue()
                resp = json.loads(h.wfile.getvalue().split(b"\r\n\r\n", 1)[1])
                run_id = resp["run_id"]

            body2 = json.dumps({
                "prompt": "second run",
                "model": "sd-flux3",
                "b64_json": b64,
            }).encode()
            h2 = _handler("/api/history")
            h2.command = "POST"
            h2.headers = {"Content-Length": str(len(body2))}
            h2.rfile = io.BytesIO(body2)
            h2.do_POST()
            assert b"201 Created" in h2.wfile.getvalue()

            # List runs
            h_list = _handler("/api/history")
            h_list.do_GET()
            listed = json.loads(h_list.wfile.getvalue().split(b"\r\n\r\n", 1)[1])["items"]
            assert len(listed) == 2
            grouped = next(r for r in listed if r["id"] == run_id)
            assert len(grouped["items"]) == 2
            assert [i["model_label"] for i in grouped["items"]] == ["FLUX.2 Klein 4B", "Z-Image Turbo"]

            # Fetch PNG bytes via image_url
            h_img = _handler(grouped["items"][0]["image_url"])
            h_img.do_GET()
            assert h_img.wfile.getvalue().split(b"\r\n\r\n", 1)[1] == png_bytes

            # Reject traversal
            h_bad = _handler("/api/history/../etc/passwd")
            h_bad.do_DELETE()
            assert b"404" in h_bad.wfile.getvalue()

            # Delete grouped run -> removes its JSON and both PNGs
            h_del = _handler(f"/api/history/{run_id}")
            h_del.do_DELETE()
            assert b"200" in h_del.wfile.getvalue()
            assert len(m.list_history()) == 1

            # Clear all
            h_clr = _handler("/api/history")
            h_clr.do_DELETE()
            assert json.loads(h_clr.wfile.getvalue().split(b"\r\n\r\n", 1)[1])["cleared"] == 1
            assert m.list_history() == []
        finally:
            m.HISTORY_DIR = orig_dir


def test_postprocess_export_upscale_and_remove_bg():
    import base64
    sample_png = Path(__file__).resolve().parent.parent / "generated" / "20261216-200841-23ac11__0_sd-cpp-local.png"
    if not sample_png.is_file():
        return
    b64 = base64.b64encode(sample_png.read_bytes()).decode()

    # 1. WebP export + 2x upscale
    body = json.dumps({"b64_json": b64, "format": "webp", "quality": 80, "upscale": 2}).encode()
    h = _handler("/api/postprocess")
    h.command = "POST"
    h.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
    h.rfile = io.BytesIO(body)
    h.do_POST()
    raw_resp = h.wfile.getvalue()
    assert b"200 OK" in raw_resp
    res = json.loads(raw_resp.split(b"\r\n\r\n", 1)[1])
    assert res["format"] == "webp"
    assert res["width"] == 256 and res["height"] == 256
    assert res["bytes"] > 0

    # 2. Raw binary download on /api/upscale?raw=1
    body2 = json.dumps({"b64_json": b64}).encode()
    h2 = _handler("/api/upscale?raw=1")
    h2.command = "POST"
    h2.headers = {"Content-Length": str(len(body2)), "Content-Type": "application/json"}
    h2.rfile = io.BytesIO(body2)
    h2.do_POST()
    raw2 = h2.wfile.getvalue()
    assert b"Content-Type: image/png" in raw2
    assert raw2.split(b"\r\n\r\n", 1)[1].startswith(b"\x89PNG")

    # 3. Background removal on portrait (if helper binary is built)
    portrait = Path(__file__).resolve().parent.parent / "generated" / "20261222-144730-8d3e02__0_sd-zimage.png"
    if os.path.isfile(m.BG_REMOVE_BIN) and portrait.is_file():
        b64_p = base64.b64encode(portrait.read_bytes()).decode()
        body3 = json.dumps({"b64_json": b64_p}).encode()
        h3 = _handler("/api/remove-bg")
        h3.command = "POST"
        h3.headers = {"Content-Length": str(len(body3)), "Content-Type": "application/json"}
        h3.rfile = io.BytesIO(body3)
        h3.do_POST()
        assert b"200 OK" in h3.wfile.getvalue()


def test_mcp_initialize_list_and_call():
    import sys
    if str(PROXY_PATH.parent) not in sys.path:
        sys.path.insert(0, str(PROXY_PATH.parent))
    import mcp_server
    # initialize
    init_resp = mcp_server.handle_mcp_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp["result"]["serverInfo"]["name"] == "visus"
    assert "tools" in init_resp["result"]["capabilities"]

    # notification -> None
    assert mcp_server.handle_mcp_rpc({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    # tools/list
    list_resp = mcp_server.handle_mcp_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {
        "visus_status",
        "visus_generate_image",
        "visus_img2img",
        "visus_edit_image",
        "visus_postprocess_image",
        "visus_list_history",
        "visus_delete_history",
        "visus_prune_history",
        "visus_export_pack",
        "visus_unload",
    }.issubset(names)

    # HTTP POST /mcp routing + sd-zimage guard on visus_edit_image
    body = json.dumps({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "visus_edit_image", "arguments": {"prompt": "test", "model": "sd-zimage"}},
    }).encode()
    h = _handler("/mcp")
    h.command = "POST"
    h.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
    h.rfile = io.BytesIO(body)
    h.do_POST()
    out = json.loads(h.wfile.getvalue().split(b"\r\n\r\n", 1)[1])
    assert out["result"]["isError"] is True
    assert "does not support reference-edit" in out["result"]["content"][0]["text"]


def test_unload_endpoint_frees_child_and_respects_inflight():
    _reset()
    # 1. Idle (already stopped) -> 200 unloaded=False
    h0 = _handler("/api/unload")
    h0.command = "POST"
    h0.do_POST()
    res0 = json.loads(h0.wfile.getvalue().split(b"\r\n\r\n", 1)[1])
    assert res0["unloaded"] is False and res0["was_alive"] is False

    # 2. In-flight without force -> 409 and spares child
    p = MockProc()
    m.proc = p
    m.current_profile = "sd-zimage"
    m.in_flight = 1
    h1 = _handler("/api/cleanup")
    h1.command = "POST"
    h1.do_POST()
    assert b"409" in h1.wfile.getvalue()
    assert p.terminate_calls == 0 and m.proc is p

    # 3. Not in-flight -> stops child and returns unloaded=True
    m.in_flight = 0
    h2 = _handler("/api/unload")
    h2.command = "POST"
    h2.do_POST()
    res2 = json.loads(h2.wfile.getvalue().split(b"\r\n\r\n", 1)[1])
    assert res2["unloaded"] is True and res2["previous_profile"] == "sd-zimage"
    assert p.terminate_calls == 1 and m.proc is None


def test_history_prune_and_export_pack():
    import base64
    import zipfile
    _reset()
    orig_dir = m.HISTORY_DIR
    png_bytes = b"\x89PNG\r\n\x1a\ntest"
    b64 = base64.b64encode(png_bytes).decode()
    with tempfile.TemporaryDirectory() as tmp:
        m.HISTORY_DIR = tmp
        try:
            for idx in range(3):
                m.save_history({"prompt": f"p{idx}", "model": "sd-cpp-local", "b64_json": b64})
                time.sleep(0.02)
            assert len(m.list_history()) == 3
            body = json.dumps({"max_runs": 1}).encode()
            h = _handler("/api/history/prune")
            h.command = "POST"
            h.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
            h.rfile = io.BytesIO(body)
            h.do_POST()
            res = json.loads(h.wfile.getvalue().split(b"\r\n\r\n", 1)[1])
            assert res["pruned_runs"] == 2 and res["remaining_runs"] == 1
        finally:
            m.HISTORY_DIR = orig_dir

    sample_png = Path(__file__).resolve().parent.parent / "generated" / "20261216-200841-23ac11__0_sd-cpp-local.png"
    if sample_png.is_file():
        b64_real = base64.b64encode(sample_png.read_bytes()).decode()
        body_pack = json.dumps({"b64_json": b64_real, "presets": ["og", "thumb"]}).encode()
        h_pack = _handler("/api/export-pack?zip=1")
        h_pack.command = "POST"
        h_pack.headers = {"Content-Length": str(len(body_pack)), "Content-Type": "application/json"}
        h_pack.rfile = io.BytesIO(body_pack)
        h_pack.do_POST()
        raw_zip = h_pack.wfile.getvalue()
        assert b"Content-Type: application/zip" in raw_zip
        zbytes = raw_zip.split(b"\r\n\r\n", 1)[1]
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            names = set(zf.namelist())
            assert {"og-1200x630.webp", "thumb-512.webp", "manifest.json"}.issubset(names)


def test_ui_match_reference_size():
    """matchReferenceSize() in ui.html (run with node; skipped if node is missing)."""
    import re
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        print("SKIP test_ui_match_reference_size (no node)")
        return
    html = (PROXY_PATH.parent / "ui.html").read_text()
    fn = re.search(r"function matchReferenceSize\(.*?\n\}\n", html, re.S).group(0)
    script = fn + (
        "const cases = [[1200,800],[800,1200],[300,300],[4000,100],[50,50],[100,4000]];"
        "console.log(JSON.stringify(cases.map(c => matchReferenceSize(c[0], c[1]))));"
    )
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True).stdout
    sizes = json.loads(out)
    assert sizes == ["1024x672", "672x1024", "288x288", "1024x64", "64x64", "64x1024"], sizes
    for sz in sizes:
        for side in map(int, sz.split("x")):
            assert 64 <= side <= 2048 and side % 16 == 0, sz


def _load_proxy(frozen=False, platform=None, env=None, meipass=None):
    """Load a fresh copy of sd-proxy.py under a patched frozen/platform/env state."""
    saved_env = {k: os.environ.get(k) for k in ("VISUS_HOME", "LOCALAPPDATA", "HOME", "USERPROFILE", "SD_HISTORY_DIR")}
    saved_sys = {k: getattr(sys, k, None) for k in ("frozen", "_MEIPASS", "platform")}
    had = {k: hasattr(sys, k) for k in ("frozen", "_MEIPASS")}
    try:
        for k in saved_env:
            os.environ.pop(k, None)
        os.environ.update(env or {})
        if frozen:
            sys.frozen = True
        if meipass:
            sys._MEIPASS = meipass
        if platform:
            sys.platform = platform
        sp = importlib.util.spec_from_file_location("sdproxy_fresh", PROXY_PATH)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        # data_dir() is evaluated lazily too, so capture its value now
        mod._test_data_dir = mod.data_dir()
        return mod
    finally:
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        for k in ("frozen", "_MEIPASS"):
            if had[k]:
                setattr(sys, k, saved_sys[k])
            elif hasattr(sys, k):
                delattr(sys, k)
        sys.platform = saved_sys["platform"]


def test_data_dir_source_run_is_base_dir():
    p = _load_proxy()
    assert p._test_data_dir == p.BASE_DIR == str(PROXY_PATH.parent)
    assert p.RESOURCE_DIR == p.BASE_DIR
    assert p.SD_BIN == os.path.join(p.BASE_DIR, "bin", "sd-server")
    assert p.HISTORY_DIR == os.path.join(p.BASE_DIR, "generated")
    assert p._model_path("x") == os.path.join(p.BASE_DIR, "models", "x")


def test_data_dir_frozen_per_user_paths():
    home = "/fake/home"
    p = _load_proxy(frozen=True, platform="darwin", env={"HOME": home})
    assert p._test_data_dir == os.path.join(home, "Library", "Application Support", "Visus")
    p = _load_proxy(frozen=True, platform="linux", env={"HOME": home})
    assert p._test_data_dir == os.path.join(home, ".local", "share", "visus")
    p = _load_proxy(frozen=True, platform="win32", env={"HOME": home, "LOCALAPPDATA": "/fake/local"})
    assert p._test_data_dir == os.path.join("/fake/local", "Visus")


def test_data_dir_visus_home_override():
    for frozen in (True, False):
        p = _load_proxy(frozen=frozen, platform="linux", env={"VISUS_HOME": "/custom/visus", "HOME": "/fake/home"})
        assert p._test_data_dir == "/custom/visus", frozen


def test_frozen_paths_live_under_data_dir_and_ui_from_resource_dir():
    with tempfile.TemporaryDirectory() as tmp:
        data = os.path.join(tmp, "data")
        res = os.path.join(tmp, "meipass")
        os.makedirs(res)
        with open(os.path.join(res, "ui.html"), "w") as f:
            f.write("<html>bundled-ui</html>")
        p = _load_proxy(frozen=True, platform="linux", env={"VISUS_HOME": data}, meipass=res)
        assert p.RESOURCE_DIR == res
        assert p.SD_BIN == os.path.join(data, "bin", "sd-server")
        assert p.BG_REMOVE_BIN == os.path.join(data, "bin", "visus-bg-remove")
        assert p._model_path("a", "b") == os.path.join(data, "models", "a", "b")
        assert p.HISTORY_DIR == os.path.join(data, "generated")
        assert p.LOG_DIR == os.path.join(data, "logs")
        h = object.__new__(p.Handler)
        h.headers = {}
        h.wfile = io.BytesIO()
        h._headers_buffer = []
        h.path = "/"
        h.requestline = "GET / HTTP/1.1"
        h.command = "GET"
        h.request_version = "HTTP/1.1"
        h.do_GET()
        assert b"bundled-ui" in h.wfile.getvalue()


def test_frozen_history_dir_env_still_wins():
    p = _load_proxy(frozen=True, platform="linux", env={"VISUS_HOME": "/v", "SD_HISTORY_DIR": "/elsewhere"})
    assert p.HISTORY_DIR == "/elsewhere"


if __name__ == "__main__":
    for test in (
        test_stop_child_kills_and_rewaits,
        test_ensure_child_alive_refreshes_last_use,
        test_ensure_child_readiness_timeout_stops_and_fails,
        test_profile_for,
        test_profile_cmds,
        test_ensure_child_switches_profile,
        test_status_payload_and_ui_routes_never_spawn,
        test_reaper_spares_inflight_then_stops_idle,
        test_proxy_failure_path_resets_in_flight,
        test_proxy_strips_origin_header,
        test_extract_requested_model_multipart,
        test_history_save_list_get_delete_and_clear,
        test_postprocess_export_upscale_and_remove_bg,
        test_mcp_initialize_list_and_call,
        test_unload_endpoint_frees_child_and_respects_inflight,
        test_history_prune_and_export_pack,
        test_ui_match_reference_size,
        test_data_dir_source_run_is_base_dir,
        test_data_dir_frozen_per_user_paths,
        test_data_dir_visus_home_override,
        test_frozen_paths_live_under_data_dir_and_ui_from_resource_dir,
        test_frozen_history_dir_env_still_wins,
    ):
        test()
        print(f"PASS {test.__name__}")
    print("ALL PASS")
