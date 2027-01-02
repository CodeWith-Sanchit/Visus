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
    with m.cond:
        m.proc = None
        m.current_profile = None
        m.starting_profile = None
        m.in_flight = 0
        m.last_use = 0.0
        m._pending_switches.clear()
        m._next_ticket = 0
        m._start_gen = 0
        m._last_start_error = ""
        m.cond.notify_all()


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
    orig_missing = m.missing_model_files
    m.subprocess.Popen = lambda *a, **k: mock_child
    m.http.client.HTTPConnection = FailingConn
    m.missing_model_files = lambda p: []
    time.time = fake_time
    try:
        result = m.ensure_child()  # holds the lock; calls stop_child() inside
    finally:
        time.time = real_time
        m.subprocess.Popen = orig_popen
        m.http.client.HTTPConnection = orig_conn
        m.missing_model_files = orig_missing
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
    # Default FLUX.3 text encoder matches README/site/downloader
    assert m._flux3_text_encoder_path({}).endswith("Qwen3VL-4B-Instruct-Q4_K_M.gguf")
    assert m._flux3_text_encoder_path({"SD_FLUX3_TEXT_ENCODER": "custom.gguf"}).endswith(
        os.path.join("text_encoders", "custom.gguf")
    )
    assert m._flux3_text_encoder_path({"SD_FLUX3_TEXT_ENCODER": "/opt/models/te.gguf"}) == "/opt/models/te.gguf"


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
    orig_missing = m.missing_model_files
    m.subprocess.Popen = fake_popen
    m.http.client.HTTPConnection = OkConn
    m.missing_model_files = lambda p: []
    try:
        assert m.ensure_child("sd-zimage") is True
    finally:
        m.subprocess.Popen = orig_popen
        m.http.client.HTTPConnection = orig_conn
        m.missing_model_files = orig_missing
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
        h_logo = _handler("/logo.jpg")
        h_logo.do_GET()
        assert h_logo.wfile.getvalue().startswith(b"HTTP/1.1 200")
        assert b"Content-Type: image/jpeg" in h_logo.wfile.getvalue()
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


def test_resolve_sd_bin():
    with tempfile.TemporaryDirectory() as base:
        bindir = os.path.join(base, "bin")
        rel = os.path.join(bindir, "Release")
        os.makedirs(rel)
        # nothing exists: default path (posix and windows)
        assert m.resolve_sd_bin({}, "linux", base) == os.path.join(bindir, "sd-server")
        assert m.resolve_sd_bin({}, "win32", base) == os.path.join(bindir, "sd-server.exe")
        # bin/Release is checked
        Path(rel, "sd-server.exe").write_text("x")
        assert m.resolve_sd_bin({}, "win32", base) == os.path.join(rel, "sd-server.exe")
        # .exe only on win32
        assert m.resolve_sd_bin({}, "linux", base) == os.path.join(bindir, "sd-server")
        # bin/ wins over bin/Release
        Path(bindir, "sd-server.exe").write_text("x")
        assert m.resolve_sd_bin({}, "win32", base) == os.path.join(bindir, "sd-server.exe")
        Path(bindir, "sd-server").write_text("x")
        assert m.resolve_sd_bin({}, "darwin", base) == os.path.join(bindir, "sd-server")
        # override wins, even if missing
        assert m.resolve_sd_bin({"SD_SERVER_PATH": "/x/custom"}, "linux", base) == "/x/custom"


def _png_bytes(w, h):
    import struct
    import zlib
    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + b"\x00\x00\x00" * w for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _jpeg_bytes(w, h):
    import struct
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, h, w, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


def test_image_dimensions_without_sips():
    orig = m.SIPS_BIN
    m.SIPS_BIN = None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "a.png")
            Path(p).write_bytes(_png_bytes(7, 5))
            assert m._image_dimensions(p) == (7, 5)
            j = os.path.join(tmp, "a.jpg")
            Path(j).write_bytes(_jpeg_bytes(300, 200))
            assert m._image_dimensions(j) == (300, 200)
            junk = os.path.join(tmp, "a.bin")
            Path(junk).write_bytes(b"not an image")
            assert m._image_dimensions(junk) == (None, None)
            assert m._image_dimensions(os.path.join(tmp, "missing")) == (None, None)
    finally:
        m.SIPS_BIN = orig


def test_rss_kb_linux_and_windows():
    import unittest.mock as mock
    status = "Name:\tsd-server\nVmPeak:\t 9000 kB\nVmRSS:\t 2048 kB\nThreads:\t1\n"
    real_open = open

    def fake_open(path, *a, **k):
        if str(path) == "/proc/4242/status":
            return io.StringIO(status)
        return real_open(path, *a, **k)

    with mock.patch("builtins.open", fake_open):
        assert m._rss_kb(4242, "linux") == 2048
    assert m._rss_kb(4242, "win32") is None
    assert m._rss_kb(999999999, "linux") is None


def test_status_features_and_bg_removal_unavailable():
    _reset()
    orig = m.bg_remove_available
    try:
        for val in (False, True):
            m.bg_remove_available = lambda v=val: v
            assert m.status_payload()["features"] == {"remove_bg": val}
        m.bg_remove_available = lambda: False
        try:
            m.postprocess_image(_png_bytes(2, 2), {"remove_bg": True})
            raise AssertionError("expected RuntimeError")
        except RuntimeError as e:
            assert "not available on this platform" in str(e)
        body = json.dumps({"b64_json": __import__("base64").b64encode(_png_bytes(2, 2)).decode()}).encode()
        h = _handler("/api/remove-bg")
        h.command = "POST"
        h.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
        h.rfile = io.BytesIO(body)
        h.do_POST()
        raw = h.wfile.getvalue()
        assert b"400" in raw.split(b"\r\n", 1)[0]
        assert b"not available on this platform" in raw
        assert b"Traceback" not in raw
    finally:
        m.bg_remove_available = orig


def test_env_int_ports():
    saved = {k: os.environ.pop(k, None) for k in ("SD_PORT", "SD_CHILD_PORT")}
    try:
        assert m._env_int("SD_PORT", 3921) == 3921
        assert m._env_int("SD_CHILD_PORT", 3922) == 3922
        os.environ["SD_PORT"] = "4000"
        os.environ["SD_CHILD_PORT"] = "4001"
        assert m._env_int("SD_PORT", 3921) == 4000
        assert m._env_int("SD_CHILD_PORT", 3922) == 4001
        os.environ["SD_PORT"] = "bogus"
        assert m._env_int("SD_PORT", 3921) == 3921
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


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


def test_v1_models_and_unknown_routes_never_spawn():
    _reset()
    def boom(*a, **k):
        raise AssertionError("must not spawn")

    orig_popen = m.subprocess.Popen
    m.subprocess.Popen = boom
    try:
        h = _handler("/v1/models")
        h.do_GET()
        raw = h.wfile.getvalue()
        assert raw.startswith(b"HTTP/1.1 200")
        body = json.loads(raw.split(b"\r\n\r\n", 1)[1])
        assert body["object"] == "list"
        assert [x["id"] for x in body["data"]] == list(m.PROFILES.keys())

        h_one = _handler("/v1/models/sd-flux3")
        h_one.do_GET()
        assert h_one.wfile.getvalue().startswith(b"HTTP/1.1 200")

        h_missing_model = _handler("/v1/models/nope")
        h_missing_model.do_GET()
        assert h_missing_model.wfile.getvalue().startswith(b"HTTP/1.1 404")

        h_unknown_get = _handler("/does-not-exist")
        h_unknown_get.do_GET()
        assert h_unknown_get.wfile.getvalue().startswith(b"HTTP/1.1 404")

        h_unknown_post = _handler("/does-not-exist")
        h_unknown_post.command = "POST"
        h_unknown_post.do_POST()
        assert h_unknown_post.wfile.getvalue().startswith(b"HTTP/1.1 404")
    finally:
        m.subprocess.Popen = orig_popen


def test_omitted_model_uses_loaded_profile():
    _reset()
    p = MockProc()
    m.proc = p
    m.current_profile = "sd-flux3"
    ok, code, err = m._acquire_child(None, count_inflight=True)
    assert ok is True and code == 200 and err is None
    assert m.current_profile == "sd-flux3"
    assert p.terminate_calls == 0
    assert m.in_flight == 1
    m.release_child()
    assert m.in_flight == 0


def test_switch_waits_for_running_job_and_v1_models_stays_safe():
    _reset()
    flux_proc = MockProc()
    z_proc = MockProc()
    spawned = []
    switch_entered = threading.Event()
    switch_done = threading.Event()
    switch_result = {}

    class OkResp:
        def read(self):
            return b"{}"

    class OkConn:
        def __init__(self, *a, **k):
            pass
        def request(self, *a, **k):
            pass
        def getresponse(self):
            return OkResp()
        def close(self):
            pass

    def fake_popen(cmd, **kw):
        spawned.append(cmd)
        return z_proc

    orig_popen = m.subprocess.Popen
    orig_conn = m.http.client.HTTPConnection
    orig_missing = m.missing_model_files
    m.subprocess.Popen = fake_popen
    m.http.client.HTTPConnection = OkConn
    m.missing_model_files = lambda p: []
    try:
        m.proc = flux_proc
        m.current_profile = "sd-flux3"
        # Job 1 starts on sd-flux3
        ok1, _, _ = m._acquire_child("sd-flux3", count_inflight=True)
        assert ok1 and m.in_flight == 1

        # Request GET /v1/models during the running job
        h_models = _handler("/v1/models")
        h_models.do_GET()
        assert h_models.wfile.getvalue().startswith(b"HTTP/1.1 200")
        assert flux_proc.terminate_calls == 0
        assert m.current_profile == "sd-flux3"

        # Another thread tries to switch to sd-zimage while job 1 is running
        def switcher():
            switch_entered.set()
            switch_result["res"] = m._acquire_child("sd-zimage", timeout=5, count_inflight=True)
            switch_done.set()

        t = threading.Thread(target=switcher)
        t.start()
        assert switch_entered.wait(1)
        time.sleep(0.15)
        assert not switch_done.is_set(), "switch must wait for active job"
        assert flux_proc.terminate_calls == 0, "active job must not be killed"

        # Now job 1 finishes -> switch should proceed and succeed
        m.release_child()
        assert switch_done.wait(3)
        assert switch_result["res"] == (True, 200, None)
        assert flux_proc.terminate_calls == 1
        assert m.current_profile == "sd-zimage"
        assert m.in_flight == 1
        m.release_child()
        t.join(timeout=2)
    finally:
        m.subprocess.Popen = orig_popen
        m.http.client.HTTPConnection = orig_conn
        m.missing_model_files = orig_missing


def test_two_concurrent_same_model_requests():
    _reset()
    p = MockProc()
    m.proc = p
    m.current_profile = "sd-cpp-local"
    barrier = threading.Barrier(2)
    barrier2 = threading.Barrier(2)
    results = []

    def worker():
        ok, code, err = m._acquire_child("sd-cpp-local", timeout=2, count_inflight=True)
        if ok:
            barrier.wait(timeout=2)
            with m.lock:
                results.append(m.in_flight)
            barrier2.wait(timeout=2)
            m.release_child()

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=3)
    t2.join(timeout=3)
    assert results == [2, 2], results
    assert p.terminate_calls == 0
    assert m.in_flight == 0


def test_switch_wait_timeout_returns_503():
    _reset()
    p = MockProc()
    m.proc = p
    m.current_profile = "sd-flux3"
    m.in_flight = 1
    ok, code, err = m._acquire_child("sd-zimage", timeout=0.15, count_inflight=True)
    assert ok is False and code == 503
    assert "timed out" in err.lower()
    assert p.terminate_calls == 0
    assert m.in_flight == 1
    with m.cond:
        assert len(m._pending_switches) == 0


def test_forced_unload_during_job_stops_child():
    _reset()
    p = MockProc()
    m.proc = p
    m.current_profile = "sd-flux3"
    m.in_flight = 1

    # Without force -> 409
    h1 = _handler("/api/unload")
    h1.command = "POST"
    h1.do_POST()
    assert h1.wfile.getvalue().startswith(b"HTTP/1.1 409")
    assert p.terminate_calls == 0

    # With force=true -> 200 and stops child
    body = json.dumps({"force": True}).encode()
    h2 = _handler("/api/unload")
    h2.command = "POST"
    h2.headers = {"Content-Length": str(len(body)), "Content-Type": "application/json"}
    h2.rfile = io.BytesIO(body)
    h2.do_POST()
    assert h2.wfile.getvalue().startswith(b"HTTP/1.1 200")
    assert p.terminate_calls == 1
    assert m.proc is None
    assert m.current_profile is None


def test_startup_does_not_block_status_and_failure_cleans_up():
    _reset()
    spawn_started = threading.Event()
    allow_exit = threading.Event()

    class SlowFailProc(MockProc):
        def poll(self):
            if allow_exit.is_set():
                return 1
            return None

    def fake_popen(cmd, **kw):
        spawn_started.set()
        p = SlowFailProc()
        p.returncode = 1
        return p

    class FailingConn:
        def __init__(self, *a, **k):
            pass
        def request(self, *a, **k):
            raise OSError("not ready")

    orig_popen = m.subprocess.Popen
    orig_conn = m.http.client.HTTPConnection
    orig_missing = m.missing_model_files
    m.subprocess.Popen = fake_popen
    m.http.client.HTTPConnection = FailingConn
    m.missing_model_files = lambda p: []
    result = {}
    try:
        def starter():
            result["res"] = m._acquire_child("sd-cpp-local", timeout=5, count_inflight=True)

        t = threading.Thread(target=starter)
        t.start()
        assert spawn_started.wait(2)
        # /api/status must respond immediately while startup is polling
        t0 = time.time()
        h = _handler("/api/status")
        h.do_GET()
        elapsed = time.time() - t0
        assert elapsed < 0.5, f"/api/status blocked for {elapsed}s"
        status_json = json.loads(h.wfile.getvalue().split(b"\r\n\r\n", 1)[1])
        assert status_json["starting_profile"] == "sd-cpp-local"

        # Now let child fail startup
        allow_exit.set()
        t.join(timeout=3)
        assert not t.is_alive()
        assert result["res"][0] is False and result["res"][1] == 502
        assert m.starting_profile is None
        assert m.in_flight == 0
        assert m.proc is None
    finally:
        m.subprocess.Popen = orig_popen
        m.http.client.HTTPConnection = orig_conn
        m.missing_model_files = orig_missing


def test_network_security_host_auth_origin_and_body_limit():
    _reset()
    orig_key = m.API_KEY
    orig_limit = m.MAX_BODY_BYTES
    try:
        # 1. Default host is loopback
        assert m._is_loopback_host("127.0.0.1") is True
        assert m._is_loopback_host("localhost") is True
        assert m._is_loopback_host("::1") is True
        assert m._is_loopback_host("0.0.0.0") is False
        assert m._is_loopback_host("192.168.1.50") is False

        # 2. SD_API_KEY enforced on API and /mcp routes (constant-time), UI stays accessible
        m.API_KEY = "super-secret-key"
        h_ui = _handler("/")
        h_ui.do_GET()
        assert h_ui.wfile.getvalue().startswith(b"HTTP/1.1 200")

        h_no_auth = _handler("/api/status")
        h_no_auth.do_GET()
        assert h_no_auth.wfile.getvalue().startswith(b"HTTP/1.1 401")
        assert b"WWW-Authenticate: Bearer" in h_no_auth.wfile.getvalue()

        h_bad_auth = _handler("/v1/models")
        h_bad_auth.headers = {"Authorization": "Bearer wrong-key"}
        h_bad_auth.do_GET()
        assert h_bad_auth.wfile.getvalue().startswith(b"HTTP/1.1 401")

        h_ok_auth = _handler("/v1/models")
        h_ok_auth.headers = {"Authorization": "Bearer super-secret-key"}
        h_ok_auth.do_GET()
        assert h_ok_auth.wfile.getvalue().startswith(b"HTTP/1.1 200")

        mcp_body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode()
        h_mcp_no = _handler("/mcp")
        h_mcp_no.command = "POST"
        h_mcp_no.headers = {"Content-Length": str(len(mcp_body))}
        h_mcp_no.rfile = io.BytesIO(mcp_body)
        h_mcp_no.do_POST()
        assert h_mcp_no.wfile.getvalue().startswith(b"HTTP/1.1 401")

        h_mcp_ok = _handler("/mcp")
        h_mcp_ok.command = "POST"
        h_mcp_ok.headers = {"Content-Length": str(len(mcp_body)), "Authorization": "Bearer super-secret-key"}
        h_mcp_ok.rfile = io.BytesIO(mcp_body)
        h_mcp_ok.do_POST()
        assert h_mcp_ok.wfile.getvalue().startswith(b"HTTP/1.1 200")

        # 3. Cross-origin state-changing requests rejected with 403
        m.API_KEY = ""
        h_csrf_post = _handler("/api/unload")
        h_csrf_post.command = "POST"
        h_csrf_post.headers = {"Origin": "https://evil.example", "Host": "127.0.0.1:3921"}
        h_csrf_post.do_POST()
        assert h_csrf_post.wfile.getvalue().startswith(b"HTTP/1.1 403")

        h_csrf_del = _handler("/api/history")
        h_csrf_del.command = "DELETE"
        h_csrf_del.headers = {"Origin": "null", "Host": "127.0.0.1:3921"}
        h_csrf_del.do_DELETE()
        assert h_csrf_del.wfile.getvalue().startswith(b"HTTP/1.1 403")

        h_same_origin = _handler("/api/unload")
        h_same_origin.command = "POST"
        h_same_origin.headers = {"Origin": "http://127.0.0.1:3921", "Host": "127.0.0.1:3921"}
        h_same_origin.do_POST()
        assert h_same_origin.wfile.getvalue().startswith(b"HTTP/1.1 200")

        # 4. Request body size limit returns 413
        m.MAX_BODY_BYTES = 16
        big = b"x" * 32
        h_big = _handler("/api/presets")
        h_big.command = "POST"
        h_big.headers = {"Content-Length": str(len(big))}
        h_big.rfile = io.BytesIO(big)
        h_big.do_POST()
        assert h_big.wfile.getvalue().startswith(b"HTTP/1.1 413")
    finally:
        m.API_KEY = orig_key
        m.MAX_BODY_BYTES = orig_limit


def test_missing_model_files_error_names_download_command():
    _reset()
    orig_missing = m.missing_model_files
    m.missing_model_files = lambda p: ["models/diffusion_models/z_image_turbo-Q8_0.gguf"]
    try:
        ok, code, err = m._acquire_child("sd-zimage", timeout=1, count_inflight=True)
        assert ok is False and code == 503
        assert "python3 installer/download_models.py --model sd-zimage" in err
        assert m.in_flight == 0
    finally:
        m.missing_model_files = orig_missing


def test_presets_crud_and_profile_availability():
    _reset()
    payload = m.status_payload()
    for name, p in payload["profiles"].items():
        assert isinstance(p["available"], bool), name
        assert isinstance(p["files"], list) and len(p["files"]) == 3, name
        assert p["license"], name
        assert isinstance(p["supports_edit"], bool), name
    assert payload["profiles"]["sd-zimage"]["supports_edit"] is False

    orig_presets = m.PRESETS_FILE
    with tempfile.TemporaryDirectory() as tmp:
        m.PRESETS_FILE = os.path.join(tmp, "presets.json")
        try:
            body = json.dumps({
                "name": "Product shot",
                "prompt": "matte mug",
                "models": ["sd-flux3"],
                "size": "768x768",
                "variations": 2,
                "overrides": {"sd-flux3": {"steps": 12}},
            }).encode()
            h_post = _handler("/api/presets")
            h_post.command = "POST"
            h_post.headers = {"Content-Length": str(len(body))}
            h_post.rfile = io.BytesIO(body)
            h_post.do_POST()
            raw_post = h_post.wfile.getvalue()
            assert raw_post.startswith(b"HTTP/1.1 201")
            created = json.loads(raw_post.split(b"\r\n\r\n", 1)[1])
            pid = created["id"]
            assert created["name"] == "Product shot"

            h_get = _handler("/api/presets")
            h_get.do_GET()
            listed = json.loads(h_get.wfile.getvalue().split(b"\r\n\r\n", 1)[1])["items"]
            assert len(listed) == 1 and listed[0]["id"] == pid

            h_del = _handler(f"/api/presets/{pid}")
            h_del.command = "DELETE"
            h_del.do_DELETE()
            assert h_del.wfile.getvalue().startswith(b"HTTP/1.1 200")

            h_get2 = _handler("/api/presets")
            h_get2.do_GET()
            assert json.loads(h_get2.wfile.getvalue().split(b"\r\n\r\n", 1)[1])["items"] == []
        finally:
            m.PRESETS_FILE = orig_presets


def test_model_scan_and_config_overrides():
    _reset()
    orig_base = m.BASE_DIR
    orig_cfg = m.MODELS_CONFIG_FILE
    with tempfile.TemporaryDirectory() as tmp:
        models_dir = os.path.join(tmp, "models")
        te_dir = os.path.join(models_dir, "text_encoders")
        diff_dir = os.path.join(models_dir, "diffusion_models")
        vae_dir = os.path.join(models_dir, "vae")
        os.makedirs(te_dir)
        os.makedirs(diff_dir)
        os.makedirs(vae_dir)
        # Seed files including a dotfile that should be ignored
        open(os.path.join(te_dir, ".DS_Store"), "wb").write(b"x")
        open(os.path.join(te_dir, "Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf"), "wb").write(b"0" * 16)
        open(os.path.join(diff_dir, "flux3-image-klein-Q8_0.gguf"), "wb").write(b"0" * 16)
        open(os.path.join(vae_dir, "ae.safetensors"), "wb").write(b"0" * 16)

        m.BASE_DIR = tmp
        m.MODELS_CONFIG_FILE = os.path.join(tmp, "models.json")
        try:
            scanned = m.scan_available_models()
            assert [x["name"] for x in scanned["text_encoder"]] == [
                "Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf"
            ]
            assert [x["name"] for x in scanned["diffusion"]] == ["flux3-image-klein-Q8_0.gguf"]
            assert [x["name"] for x in scanned["vae"]] == ["ae.safetensors"]

            # Reject path traversal
            body_bad = json.dumps({
                "profile": "sd-flux3",
                "role": "text_encoder",
                "filename": "../secret.gguf",
            }).encode()
            h_bad = _handler("/api/models/config")
            h_bad.command = "POST"
            h_bad.headers = {"Content-Length": str(len(body_bad))}
            h_bad.rfile = io.BytesIO(body_bad)
            h_bad.do_POST()
            assert h_bad.wfile.getvalue().startswith(b"HTTP/1.1 400")

            # Compatible variant accepted on sd-flux3
            body_ok = json.dumps({
                "profile": "sd-flux3",
                "role": "text_encoder",
                "filename": "Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf",
            }).encode()
            h_ok = _handler("/api/models/config")
            h_ok.command = "POST"
            h_ok.headers = {"Content-Length": str(len(body_ok))}
            h_ok.rfile = io.BytesIO(body_ok)
            h_ok.do_POST()
            raw_ok = h_ok.wfile.getvalue()
            assert raw_ok.startswith(b"HTTP/1.1 200")
            status = json.loads(raw_ok.split(b"\r\n\r\n", 1)[1])
            flux3_te = next(f for f in status["profiles"]["sd-flux3"]["files"] if f["role"] == "text_encoder")
            assert flux3_te["name"] == "Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf"
            assert flux3_te["overridden"] is True
            assert flux3_te["exists"] is True

            # Incompatible variant rejected on built-in profile (Qwen3-VL is NOT valid for sd-zimage)
            body_incompat = json.dumps({
                "profile": "sd-zimage",
                "role": "text_encoder",
                "filename": "Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf",
            }).encode()
            h_incompat = _handler("/api/models/config")
            h_incompat.command = "POST"
            h_incompat.headers = {"Content-Length": str(len(body_incompat))}
            h_incompat.rfile = io.BytesIO(body_incompat)
            h_incompat.do_POST()
            assert h_incompat.wfile.getvalue().startswith(b"HTTP/1.1 400")

            # compatible_files filters out mismatched architecture
            zimage_te = next(f for f in status["profiles"]["sd-zimage"]["files"] if f["role"] == "text_encoder")
            assert all("VL" not in x["name"] for x in zimage_te["compatible_files"])

            # Create a custom profile combining any downloaded files
            open(os.path.join(diff_dir, "my-custom-model-Q4_K_M.gguf"), "wb").write(b"0" * 16)
            body_cp = json.dumps({
                "id": "my-custom-model",
                "label": "My Custom Model",
                "diffusion": "my-custom-model-Q4_K_M.gguf",
                "text_encoder": "Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf",
                "vae": "ae.safetensors",
                "steps": 12,
                "cfg_scale": 2.5,
                "sampling_method": "euler",
                "supports_edit": True,
                "note": "User downloaded model",
            }).encode()
            h_cp = _handler("/api/models/profiles")
            h_cp.command = "POST"
            h_cp.headers = {"Content-Length": str(len(body_cp))}
            h_cp.rfile = io.BytesIO(body_cp)
            h_cp.do_POST()
            raw_cp = h_cp.wfile.getvalue()
            assert raw_cp.startswith(b"HTTP/1.1 201")
            cp_status = json.loads(raw_cp.split(b"\r\n\r\n", 1)[1])
            assert "my-custom-model" in cp_status["profiles"]
            assert cp_status["profiles"]["my-custom-model"]["custom"] is True
            assert cp_status["profiles"]["my-custom-model"]["available"] is True
            assert m.profile_for("my-custom-model") == "my-custom-model"
            assert any(x["id"] == "my-custom-model" for x in m.models_payload()["data"])
            cp_cmd = m.effective_cmd_for("my-custom-model")
            assert cp_cmd[cp_cmd.index("--steps") + 1] == "12"
            assert cp_cmd[cp_cmd.index("--cfg-scale") + 1] == "2.5"
            assert cp_cmd[cp_cmd.index("--sampling-method") + 1] == "euler"

            # Refuse to overwrite or delete built-in profile
            body_bi = json.dumps({
                "id": "sd-flux3",
                "diffusion": "my-custom-model-Q4_K_M.gguf",
                "text_encoder": "Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf",
                "vae": "ae.safetensors",
            }).encode()
            h_bi = _handler("/api/models/profiles")
            h_bi.command = "POST"
            h_bi.headers = {"Content-Length": str(len(body_bi))}
            h_bi.rfile = io.BytesIO(body_bi)
            h_bi.do_POST()
            assert h_bi.wfile.getvalue().startswith(b"HTTP/1.1 400")

            h_del_bi = _handler("/api/models/profiles/sd-flux3")
            h_del_bi.command = "DELETE"
            h_del_bi.do_DELETE()
            assert h_del_bi.wfile.getvalue().startswith(b"HTTP/1.1 400")

            # Delete custom profile
            h_del_cp = _handler("/api/models/profiles/my-custom-model")
            h_del_cp.command = "DELETE"
            h_del_cp.do_DELETE()
            assert h_del_cp.wfile.getvalue().startswith(b"HTTP/1.1 200")
            assert "my-custom-model" not in m.load_custom_profiles()

            # effective_cmd_for reflects the override
            cmd = m.effective_cmd_for("sd-flux3")
            llm_path = cmd[cmd.index("--llm") + 1]
            assert llm_path.endswith("Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf")

            # GET /api/models/files returns scanned files and overrides
            h_list = _handler("/api/models/files")
            h_list.do_GET()
            raw_list = h_list.wfile.getvalue()
            assert raw_list.startswith(b"HTTP/1.1 200")
            listed = json.loads(raw_list.split(b"\r\n\r\n", 1)[1])
            assert listed["overrides"]["sd-flux3"]["text_encoder"] == "Qwen3-VL-4B-Instruct-Uncensored-AD-Q4_K.gguf"
            assert len(listed["available_files"]["text_encoder"]) == 1

            # Clear override with empty filename
            body_clear = json.dumps({
                "profile": "sd-flux3",
                "role": "text_encoder",
                "filename": "",
            }).encode()
            h_clear = _handler("/api/models/config")
            h_clear.command = "POST"
            h_clear.headers = {"Content-Length": str(len(body_clear))}
            h_clear.rfile = io.BytesIO(body_clear)
            h_clear.do_POST()
            assert h_clear.wfile.getvalue().startswith(b"HTTP/1.1 200")
            assert m.load_model_overrides() == {}
        finally:
            m.BASE_DIR = orig_base
            m.MODELS_CONFIG_FILE = orig_cfg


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
        test_resolve_sd_bin,
        test_image_dimensions_without_sips,
        test_rss_kb_linux_and_windows,
        test_status_features_and_bg_removal_unavailable,
        test_env_int_ports,
        test_ui_match_reference_size,
        test_v1_models_and_unknown_routes_never_spawn,
        test_omitted_model_uses_loaded_profile,
        test_switch_waits_for_running_job_and_v1_models_stays_safe,
        test_two_concurrent_same_model_requests,
        test_switch_wait_timeout_returns_503,
        test_forced_unload_during_job_stops_child,
        test_startup_does_not_block_status_and_failure_cleans_up,
        test_network_security_host_auth_origin_and_body_limit,
        test_missing_model_files_error_names_download_command,
        test_presets_crud_and_profile_availability,
        test_model_scan_and_config_overrides,
    ):
        test()
        print(f"PASS {test.__name__}")
    print("ALL PASS")
