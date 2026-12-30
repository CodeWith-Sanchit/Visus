#!/usr/bin/env python3
"""Download Visus model weights from Hugging Face (Python stdlib only).

Reads exact filenames and destination folders from PROFILES in sd-proxy.py so
the downloader and proxy cannot drift.

Usage:
    python3 installer/download_models.py                       # default: sd-cpp-local
    python3 installer/download_models.py --model sd-zimage
    python3 installer/download_models.py --model sd-flux3
    python3 installer/download_models.py --model all
    python3 installer/download_models.py --model all --dry-run
"""

import argparse
import importlib.util
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
PROXY_PATH = BASE_DIR / "sd-proxy.py"

# Verified Hugging Face download URLs (all checked via HTTP HEAD).
# The Black Forest Labs VAE is gated; Comfy-Org mirrors are used instead.
MODEL_SOURCES = {
    "flux-2-klein-4b-Q8_0.gguf": {
        "url": "https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q8_0.gguf",
        "size_bytes": 4_300_000_000,
        "license": "Apache-2.0",
    },
    "Qwen3-4B-Q4_K_M.gguf": {
        "url": "https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf",
        "size_bytes": 2_500_000_000,
        "license": "Apache-2.0",
    },
    "z_image_turbo-Q8_0.gguf": {
        "url": "https://huggingface.co/leejet/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q8_0.gguf",
        "size_bytes": 6_580_000_000,
        "license": "Apache-2.0",
    },
    "Qwen3-4B-Instruct-2507-Q4_K_M.gguf": {
        "url": "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "size_bytes": 2_500_000_000,
        "license": "Apache-2.0",
    },
    "flux3-image-klein-Q8_0.gguf": {
        "url": "https://huggingface.co/leejet/flux-3-image-klein-GGUF/resolve/main/flux3-image-klein-Q8_0.gguf",
        "size_bytes": 6_150_000_000,
        "license": "FLUX Kommunity License (non-commercial restrictions)",
    },
    "Qwen3VL-4B-Instruct-Q4_K_M.gguf": {
        "url": "https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/main/Qwen3VL-4B-Instruct-Q4_K_M.gguf",
        "size_bytes": 2_500_000_000,
        "license": "Apache-2.0",
    },
    "ae.safetensors": {
        "url": "https://huggingface.co/Comfy-Org/Flux-2-Klein-4B/resolve/main/split_files/vae/flux2-vae.safetensors",
        "size_bytes": 336_200_000,
        "license": "Apache-2.0 (Comfy-Org mirror of FLUX.2 VAE)",
    },
    "ae_flux.safetensors": {
        "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors",
        "size_bytes": 335_300_000,
        "license": "FLUX.1-dev / Comfy-Org mirror",
    },
}

MIN_VALID_BYTES = 1_000_000  # reject tiny error pages (< 1 MB)
CHUNK_SIZE = 1024 * 1024
USER_AGENT = "visus-model-downloader/1.0"


def load_proxy_module():
    spec = importlib.util.spec_from_file_location("sd_proxy_meta", PROXY_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fmt_size(num_bytes):
    if num_bytes is None or num_bytes <= 0:
        return "unknown"
    gib = num_bytes / (1024 ** 3)
    if gib >= 0.5:
        return f"{gib:.2f} GiB"
    return f"{num_bytes / (1024 ** 2):.1f} MiB"


def collect_plan(proxy_mod, selected_models):
    """Build ordered, deduplicated list of files required by selected_models."""
    if selected_models == "all":
        profiles = list(proxy_mod.PROFILES.keys())
    else:
        profiles = [selected_models]

    seen = set()
    plan = []
    for profile in profiles:
        cmd = proxy_mod.PROFILES[profile]
        meta = proxy_mod.PROFILE_META.get(profile, {})
        for flag, role in (("--diffusion-model", "diffusion"), ("--llm", "text_encoder"), ("--vae", "vae")):
            if flag not in cmd:
                continue
            idx = cmd.index(flag) + 1
            if idx >= len(cmd):
                continue
            dest = Path(cmd[idx])
            key = str(dest)
            if key in seen:
                continue
            seen.add(key)
            name = dest.name
            src = MODEL_SOURCES.get(name)
            plan.append({
                "profile": profile,
                "profile_license": meta.get("license", ""),
                "role": role,
                "name": name,
                "dest": dest,
                "url": src["url"] if src else None,
                "size_bytes": src["size_bytes"] if src else None,
                "license": src["license"] if src else meta.get("license", "unknown"),
            })
    return profiles, plan


def _looks_like_html_or_error(first_bytes, content_type=""):
    ct = (content_type or "").lower()
    if "text/html" in ct:
        return True
    sample = (first_bytes or b"")[:256].lstrip().lower()
    if sample.startswith((b"<!doctype html", b"<html", b"access to model", b"invalid username")):
        return True
    return False


def _free_space_bytes(path):
    target = path
    while not target.exists() and target.parent != target:
        target = target.parent
    return shutil.disk_usage(target).free


def download_file(url, dest, expected_size=None, min_valid_bytes=MIN_VALID_BYTES):
    """Download url -> dest via temp file with resume and error-page checks."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size >= min_valid_bytes:
        print(f"SKIP  {dest.name} (already present: {_fmt_size(dest.stat().st_size)})")
        return "skipped"

    tmp = dest.with_name(dest.name + ".part")
    resume_from = tmp.stat().st_size if tmp.is_file() else 0

    headers = {"User-Agent": USER_AGENT}
    if resume_from > 0:
        headers["Range"] = f"bytes={resume_from}-"
        print(f"RESUME {dest.name} from {_fmt_size(resume_from)}")
    else:
        print(f"GET   {dest.name} <- {url}")

    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and resume_from > 0:
            # Already fully downloaded in .part
            if resume_from < min_valid_bytes:
                raise RuntimeError(f"partial file too small ({resume_from} bytes) for {dest.name}")
            os.replace(tmp, dest)
            return "downloaded"
        raise RuntimeError(f"HTTP {e.code} downloading {dest.name} from {url}")

    with resp:
        status = getattr(resp, "status", 200)
        content_type = resp.headers.get("Content-Type", "")
        content_len = resp.headers.get("Content-Length")
        mode = "ab" if (resume_from > 0 and status == 206) else "wb"
        if mode == "wb":
            resume_from = 0

        if content_len and content_len.isdigit():
            total_expected = resume_from + int(content_len)
            if total_expected < min_valid_bytes:
                raise RuntimeError(
                    f"response too small ({total_expected} bytes) for {dest.name} — possible error page"
                )
        else:
            total_expected = expected_size

        written = resume_from
        checked_head = False
        last_pct = -1
        with open(tmp, mode) as out:
            while True:
                chunk = resp.read(CHUNK_SIZE)
                if not chunk:
                    break
                if not checked_head:
                    checked_head = True
                    if mode == "wb" and _looks_like_html_or_error(chunk, content_type):
                        raise RuntimeError(
                            f"server returned HTML/error response instead of model weights for {dest.name}"
                        )
                out.write(chunk)
                written += len(chunk)
                if total_expected and total_expected > 0:
                    pct = int((written * 100) / total_expected)
                    if pct >= last_pct + 5 or pct == 100:
                        last_pct = pct
                        print(f"\r      {_fmt_size(written)} / {_fmt_size(total_expected)} ({pct}%)", end="", flush=True)
        if total_expected and total_expected > 0:
            print()

    if written < min_valid_bytes:
        raise RuntimeError(
            f"downloaded file too small ({written} bytes) for {dest.name} — refusing to install"
        )
    # Double-check saved head in case of tiny resumed HTML
    with open(tmp, "rb") as f:
        head = f.read(256)
    if _looks_like_html_or_error(head, ""):
        raise RuntimeError(f"downloaded content looks like HTML/error page for {dest.name}")

    os.replace(tmp, dest)
    print(f"DONE  {dest.name} ({_fmt_size(written)})")
    return "downloaded"


def main(argv=None):
    proxy_mod = load_proxy_module()
    choices = list(proxy_mod.PROFILES.keys()) + ["all"]

    ap = argparse.ArgumentParser(
        prog="download_models.py",
        description="Download Visus model weights defined in sd-proxy.py PROFILES.",
    )
    ap.add_argument(
        "--model",
        choices=choices,
        default=proxy_mod.DEFAULT_PROFILE,
        help=f"Model profile to download (default: {proxy_mod.DEFAULT_PROFILE})",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Show files, sizes, licenses, and disk check without downloading.",
    )
    args = ap.parse_args(argv)

    profiles, plan = collect_plan(proxy_mod, args.model)
    missing_sources = [item for item in plan if not item["url"]]
    if missing_sources:
        for item in missing_sources:
            print(
                f"ERROR: no download URL configured for {item['name']} (from {item['profile']}). "
                "Place it manually in models/ or update MODEL_SOURCES in installer/download_models.py.",
                file=sys.stderr,
            )
        return 1

    print(f"Profiles: {', '.join(profiles)}")
    print("Files:")
    needed_bytes = 0
    for item in plan:
        exists = item["dest"].is_file() and item["dest"].stat().st_size >= MIN_VALID_BYTES
        state = "present" if exists else "download"
        if not exists and item["size_bytes"]:
            needed_bytes += item["size_bytes"]
        rel = os.path.relpath(item["dest"], BASE_DIR)
        print(f"  [{state:8s}] {rel}  ({_fmt_size(item['size_bytes'])})  license: {item['license']}")

    free_bytes = _free_space_bytes(BASE_DIR / "models")
    print(f"Download needed: {_fmt_size(needed_bytes)}  |  Free disk space: {_fmt_size(free_bytes)}")

    if needed_bytes > 0 and free_bytes < needed_bytes:
        print(
            f"ERROR: not enough free disk space (need {_fmt_size(needed_bytes)}, "
            f"have {_fmt_size(free_bytes)}).",
            file=sys.stderr,
        )
        return 1

    if args.dry_run:
        print("Dry run complete.")
        return 0

    for item in plan:
        download_file(item["url"], item["dest"], expected_size=item["size_bytes"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
