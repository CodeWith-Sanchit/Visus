"""Unit tests for installer/download_models.py (no network, no real models).

    python3 tests/test_download_models.py
"""

import contextlib
import importlib.util
import io
import tempfile
from pathlib import Path
from unittest import mock

PATH = Path(__file__).resolve().parent.parent / "installer" / "download_models.py"
spec = importlib.util.spec_from_file_location("download_models", PATH)
dm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dm)


def test_collect_plan_uses_profiles():
    proxy = dm.load_proxy_module()
    profiles, plan = dm.collect_plan(proxy, "sd-cpp-local")
    assert profiles == ["sd-cpp-local"]
    names = [p["name"] for p in plan]
    assert names == ["flux-2-klein-4b-Q8_0.gguf", "Qwen3-4B-Q4_K_M.gguf", "ae.safetensors"]
    for item in plan:
        assert item["url"] and item["url"].startswith("https://huggingface.co/")
        assert item["size_bytes"] > 100_000_000
        assert item["license"]

    profiles_all, plan_all = dm.collect_plan(proxy, "all")
    assert set(profiles_all) == {"sd-cpp-local", "sd-zimage", "sd-flux3"}
    # Shared ae.safetensors is deduplicated
    assert [p["name"] for p in plan_all].count("ae.safetensors") == 1


def test_download_skips_existing_and_renames_part():
    class FakeResp:
        def __init__(self, data, status=200, content_type="application/octet-stream"):
            self._buf = io.BytesIO(data)
            self.status = status
            self.headers = {"Content-Type": content_type, "Content-Length": str(len(data))}

        def read(self, n=-1):
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "model.gguf"
        payload = b"GGUF" + b"\x00" * 200
        with mock.patch.object(dm.urllib.request, "urlopen", return_value=FakeResp(payload)):
            res = dm.download_file("https://example.test/m.gguf", dest, expected_size=len(payload), min_valid_bytes=64)
        assert res == "downloaded"
        assert dest.is_file() and dest.read_bytes() == payload
        assert not dest.with_name("model.gguf.part").exists()

        # Second call skips existing
        with mock.patch.object(dm.urllib.request, "urlopen", side_effect=AssertionError("must not fetch")):
            res2 = dm.download_file("https://example.test/m.gguf", dest, expected_size=len(payload), min_valid_bytes=64)
        assert res2 == "skipped"


def test_download_resumes_partial_file():
    class FakeResp:
        def __init__(self, data, status=206):
            self._buf = io.BytesIO(data)
            self.status = status
            self.headers = {"Content-Type": "application/octet-stream", "Content-Length": str(len(data))}

        def read(self, n=-1):
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    seen_headers = {}

    def fake_urlopen(req, timeout=60):
        seen_headers.update(dict(req.header_items()))
        return FakeResp(b"WORLD" + b"X" * 100, status=206)

    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "model.gguf"
        part = dest.with_name("model.gguf.part")
        part.write_bytes(b"HELLO")
        with mock.patch.object(dm.urllib.request, "urlopen", side_effect=fake_urlopen):
            res = dm.download_file("https://example.test/m.gguf", dest, expected_size=110, min_valid_bytes=64)
        assert res == "downloaded"
        assert seen_headers.get("Range") == "bytes=5-"
        assert dest.read_bytes().startswith(b"HELLOWORLD")
        assert not part.exists()


def test_download_rejects_html_and_tiny_responses():
    class FakeResp:
        def __init__(self, data, content_type="text/html"):
            self._buf = io.BytesIO(data)
            self.status = 200
            self.headers = {"Content-Type": content_type, "Content-Length": str(len(data))}

        def read(self, n=-1):
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "ae.safetensors"
        # Tiny 401/error body
        with mock.patch.object(dm.urllib.request, "urlopen", return_value=FakeResp(b"Access denied", "text/plain")):
            try:
                dm.download_file("https://example.test/ae.safetensors", dest, min_valid_bytes=1000)
                raise AssertionError("expected RuntimeError for tiny response")
            except RuntimeError as e:
                assert "too small" in str(e)
        assert not dest.exists()

        # Large HTML page
        html = b"<!DOCTYPE html><html><body>Login</body></html>" + b" " * 2000
        with mock.patch.object(dm.urllib.request, "urlopen", return_value=FakeResp(html, "text/html")):
            try:
                dm.download_file("https://example.test/ae.safetensors", dest, min_valid_bytes=100)
                raise AssertionError("expected RuntimeError for html response")
            except RuntimeError as e:
                assert "HTML" in str(e) or "error" in str(e)
        assert not dest.exists()


def test_disk_space_check_fails_cleanly():
    with mock.patch.object(dm, "_free_space_bytes", return_value=100):
        err = io.StringIO()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = dm.main(["--model", "sd-cpp-local", "--dry-run"])
        assert rc == 1
        assert "not enough free disk space" in err.getvalue().lower()


if __name__ == "__main__":
    for test in (
        test_collect_plan_uses_profiles,
        test_download_skips_existing_and_renames_part,
        test_download_resumes_partial_file,
        test_download_rejects_html_and_tiny_responses,
        test_disk_space_check_fails_cleanly,
    ):
        test()
        print(f"PASS {test.__name__}")
    print("ALL PASS")
