#!/usr/bin/env python3
"""On-demand sd-server proxy for the Mac mini.

Listens on 0.0.0.0:3921 (what Bifrost calls). Spawns the real sd-server
on 127.0.0.1:3922 only while requests are flowing, and stops it after
SD_IDLE_TIMEOUT seconds without a request. Idle footprint is this
process alone (~15 MB) instead of sd-server's ~4.4 GB of resident weights.

Lives in a standalone folder alongside bin/, models/ and logs/
(all resolved relative to this file, so the folder can be moved
freely). Started manually with start.sh - deliberately no
autostart/launchd.
"""
import base64
import collections
import hmac
import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from email.parser import BytesParser
from email.policy import default as email_default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_sd_bin(env=None, platform=None, base=None):
    """Locate sd-server: SD_SERVER_PATH, else bin/ or bin/Release/ (.exe on Windows).

    If nothing exists, return the default path so the failure shows at spawn.
    """
    env = os.environ if env is None else env
    platform = sys.platform if platform is None else platform
    base = BASE_DIR if base is None else base
    override = env.get("SD_SERVER_PATH")
    if override:
        return override
    name = "sd-server.exe" if platform == "win32" else "sd-server"
    candidates = [os.path.join(base, "bin", name), os.path.join(base, "bin", "Release", name)]
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return candidates[0]


def _env_int(name, default):
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def _have(path):
    return bool(path) and os.path.isfile(path)


SD_BIN = resolve_sd_bin()
BG_REMOVE_BIN = os.path.join(BASE_DIR, "bin", "visus-bg-remove")
FFMPEG_BIN = shutil.which("ffmpeg")
SIPS_BIN = shutil.which("sips") if sys.platform == "darwin" else None
HISTORY_DIR = os.environ.get("SD_HISTORY_DIR") or os.path.join(BASE_DIR, "generated")
PRESETS_FILE = os.environ.get("SD_PRESETS_FILE") or os.path.join(BASE_DIR, "presets.json")
MODELS_CONFIG_FILE = os.environ.get("SD_MODELS_CONFIG_FILE") or os.path.join(BASE_DIR, "models.json")
HISTORY_MAX_RUNS = int(os.environ.get("SD_HISTORY_MAX_RUNS", "0"))
HISTORY_MAX_MB = int(os.environ.get("SD_HISTORY_MAX_MB", "0"))
PROXY_HOST = os.environ.get("SD_HOST", "0.0.0.0").strip() or "0.0.0.0"
PROXY_PORT = _env_int("SD_PORT", 3921)
CHILD_PORT = _env_int("SD_CHILD_PORT", 3922)
API_KEY = os.environ.get("SD_API_KEY", "")
MAX_BODY_BYTES = _env_int("SD_MAX_BODY_BYTES", 50 * 1024 * 1024)
IDLE_TIMEOUT = int(os.environ.get("SD_IDLE_TIMEOUT", "60"))
WAIT_TIMEOUT = _env_int("SD_WAIT_TIMEOUT", 180)
STARTUP_TIMEOUT = _env_int("SD_STARTUP_TIMEOUT", 120)
def _model_path(*parts):
    return os.path.join(BASE_DIR, "models", *parts)


def _cmd(diffusion, llm, vae, steps, extra=()):
    return [
        SD_BIN,
        "--listen-ip", "127.0.0.1",
        "--listen-port", str(CHILD_PORT),
        "--steps", str(steps),
        "--cfg-scale", "1.0",
        *extra,
        "--diffusion-model", diffusion,
        "--llm", llm,
        "--vae", vae,
    ]


DEFAULT_FLUX3_TEXT_ENCODER = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
FLUX3_TEXT_ENCODER = (
    os.environ.get("SD_FLUX3_TEXT_ENCODER", "").strip() or DEFAULT_FLUX3_TEXT_ENCODER
)


def _flux3_text_encoder_path(env=None):
    env = os.environ if env is None else env
    override = env.get("SD_FLUX3_TEXT_ENCODER", "").strip()
    value = override or DEFAULT_FLUX3_TEXT_ENCODER
    if os.path.isabs(value):
        return value
    return _model_path("text_encoders", value)


# Bifrost-facing model name -> sd-server profile. Only one profile is
# loaded at a time; a request naming another stops the child and
# respawns it with that profile. Unknown/missing names use the default.
PROFILES = {
    "sd-cpp-local": _cmd(
        _model_path("diffusion_models", "flux-2-klein-4b-Q8_0.gguf"),
        _model_path("text_encoders", "Qwen3-4B-Q4_K_M.gguf"),
        _model_path("vae", "ae.safetensors"),
        steps=4,
    ),
    "sd-zimage": _cmd(
        _model_path("diffusion_models", "z_image_turbo-Q8_0.gguf"),
        _model_path("text_encoders", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
        _model_path("vae", "ae_flux.safetensors"),
        steps=8,
    ),
    "sd-flux3": _cmd(
        _model_path("diffusion_models", "flux3-image-klein-Q8_0.gguf"),
        _flux3_text_encoder_path(),
        _model_path("vae", "ae.safetensors"),
        steps=16,
        extra=("--sampling-method", "euler"),
    ),
}
DEFAULT_PROFILE = "sd-cpp-local"
PROFILE_LABELS = {
    "sd-cpp-local": "FLUX.2 Klein 4B",
    "sd-zimage": "Z-Image Turbo",
    "sd-flux3": "FLUX.3 Image Klein",
}
PROFILE_META = {
    "sd-cpp-local": {
        "license": "Apache-2.0",
        "note": "Fastest (~16s warm at 512²)",
        "supports_edit": True,
        "repo": "leejet/FLUX.2-klein-4B-GGUF",
    },
    "sd-zimage": {
        "license": "Apache-2.0",
        "note": "Text rendering & photorealism",
        "supports_edit": False,
        "repo": "leejet/Z-Image-Turbo-GGUF",
    },
    "sd-flux3": {
        "license": "FLUX Kommunity",
        "note": "Highest quality (non-commercial license)",
        "supports_edit": True,
        "repo": "leejet/flux-3-image-klein-GGUF",
    },
}
ALIASES = {
    "z-image-turbo": "sd-zimage",
    "flux3-klein": "sd-flux3",
    "flux-3-image-klein": "sd-flux3",
}


def profile_for(model):
    if not model or not isinstance(model, str):
        return DEFAULT_PROFILE
    name = model.rsplit("/", 1)[-1]  # tolerate a "visus/..." prefix
    if name in PROFILES:
        return name
    if name in load_custom_profiles():
        return name
    return ALIASES.get(name, DEFAULT_PROFILE)

# RLock + Condition: stop_child() is called both with the lock held (reaper,
# unload, same thread) and without it (signal handler). The lock is NEVER held
# while waiting for sd-server startup or for in-flight requests to drain.
lock = threading.RLock()
cond = threading.Condition(lock)
proc = None
current_profile = None
starting_profile = None
last_use = 0.0
in_flight = 0
_pending_switches = collections.deque()  # [(ticket, profile), ...]
_next_ticket = 0
_start_gen = 0
_last_start_error = ""
STARTED_AT = time.time()

# Real sd-server routes proxied after acquiring the engine.
# GET /v1/models (and /v1/models/<id>) are answered locally from PROFILES.
PROXY_GET_PATHS = frozenset({
    "/sdapi/v1/sd-models",
    "/sdapi/v1/options",
    "/sdapi/v1/samplers",
    "/sdapi/v1/schedulers",
    "/sdapi/v1/progress",
    "/sdapi/v1/loras",
    "/sdapi/v1/memory",
    "/api/v1/models",
    "/api/v1/version",
    "/api/v1/options",
})
PROXY_POST_PATHS = frozenset({
    "/v1/images/generations",
    "/v1/images/edits",
    "/v1/images/variations",
    "/sdapi/v1/txt2img",
    "/sdapi/v1/img2img",
    "/sdapi/v1/extra-single-image",
    "/sdapi/v1/options",
    "/sdapi/v1/interrupt",
})


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def child_alive():
    return proc is not None and proc.poll() is None


def _rss_kb(pid, platform=None):
    """Resident set size in KB, or None where it cannot be read (e.g. Windows)."""
    platform = sys.platform if platform is None else platform
    try:
        if platform == "darwin":
            out = subprocess.run(
                ["ps", "-o", "rss=", "-p", str(pid)],
                capture_output=True, text=True, timeout=2,
            )
            return int(out.stdout.strip())
        if platform.startswith("linux"):
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1])
    except Exception:
        return None
    return None


def child_rss_mb():
    if not child_alive() or not getattr(proc, "pid", None):
        return None
    kb = _rss_kb(proc.pid)
    return None if kb is None else round(kb / 1024)


def bg_remove_available():
    """Background removal needs the macOS-only Swift helper (Apple Vision)."""
    return sys.platform == "darwin" and _have(BG_REMOVE_BIN)


MODEL_ROLE_DIRS = {
    "diffusion": "diffusion_models",
    "text_encoder": "text_encoders",
    "vae": "vae",
}
MODEL_ROLE_FLAGS = {
    "diffusion": "--diffusion-model",
    "text_encoder": "--llm",
    "vae": "--vae",
}
MODEL_ROLE_EXTS = {
    "diffusion": (".gguf", ".safetensors", ".ckpt"),
    "text_encoder": (".gguf", ".safetensors"),
    "vae": (".safetensors", ".gguf", ".pt"),
}
PROFILE_COMPAT_RULES = {
    "sd-cpp-local": {
        "diffusion": re.compile(r"(?i)flux[-_.]?2[-_.]?klein"),
        "text_encoder": re.compile(r"(?i)qwen3[-_.]?4b(?!.*vl)"),
        "vae": re.compile(r"(?i)(ae|flux2[-_.]?vae)\.safetensors$"),
    },
    "sd-zimage": {
        "diffusion": re.compile(r"(?i)z[-_.]?image"),
        "text_encoder": re.compile(r"(?i)qwen3[-_.]?4b(?!.*vl)"),
        "vae": re.compile(r"(?i)(ae_flux|ae)\.safetensors$"),
    },
    "sd-flux3": {
        "diffusion": re.compile(r"(?i)flux[-_.]?3[-_.]?image[-_.]?klein"),
        "text_encoder": re.compile(r"(?i)qwen3[-_.]?vl[-_.]?4b"),
        "vae": re.compile(r"(?i)(ae|flux2[-_.]?vae)\.safetensors$"),
    },
}
_SAFE_PROFILE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def _load_models_config_raw():
    """Load models.json into canonical {'overrides': {...}, 'custom_profiles': {...}}."""
    path = _models_config_path()
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return {"overrides": {}, "custom_profiles": {}}
    if not isinstance(raw, dict):
        return {"overrides": {}, "custom_profiles": {}}
    # Tolerate legacy flat {profile: {role: filename}} format.
    if "overrides" in raw or "custom_profiles" in raw:
        ov_raw = raw.get("overrides") if isinstance(raw.get("overrides"), dict) else {}
        cp_raw = raw.get("custom_profiles") if isinstance(raw.get("custom_profiles"), dict) else {}
    else:
        ov_raw = raw
        cp_raw = {}
    return {"overrides": ov_raw, "custom_profiles": cp_raw}


def _write_models_config(overrides, custom_profiles):
    path = _models_config_path()
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"overrides": overrides, "custom_profiles": custom_profiles}, f, indent=2)
    os.replace(tmp, path)


def _validate_bare_model_file(role, filename, require_exists=True):
    if role not in MODEL_ROLE_DIRS:
        raise ValueError(f"unknown role: {role}")
    name = (filename or "").strip() if isinstance(filename, str) else ""
    if not name:
        raise ValueError(f"{role} filename is required")
    if "/" in name or "\\" in name or ".." in name:
        raise ValueError("filename must be a bare name inside the model subfolder")
    if require_exists:
        full = _model_path(MODEL_ROLE_DIRS[role], name)
        if not os.path.isfile(full):
            raise ValueError(f"file not found: models/{MODEL_ROLE_DIRS[role]}/{name}")
    return name


def load_custom_profiles():
    """Return validated {id: profile_dict} from models.json."""
    cp_raw = _load_models_config_raw()["custom_profiles"]
    cleaned = {}
    for pid, spec in cp_raw.items():
        if not isinstance(pid, str) or pid in PROFILES or not _SAFE_PROFILE_ID_RE.match(pid):
            continue
        if not isinstance(spec, dict):
            continue
        try:
            diffusion = _validate_bare_model_file("diffusion", spec.get("diffusion"), require_exists=False)
            text_encoder = _validate_bare_model_file("text_encoder", spec.get("text_encoder"), require_exists=False)
            vae = _validate_bare_model_file("vae", spec.get("vae"), require_exists=False)
        except ValueError:
            continue
        try:
            steps = max(1, min(200, int(spec.get("steps") or 8)))
        except (TypeError, ValueError):
            steps = 8
        try:
            cfg_scale = max(0.0, min(30.0, float(spec.get("cfg_scale") if spec.get("cfg_scale") is not None else 1.0)))
        except (TypeError, ValueError):
            cfg_scale = 1.0
        sampler = str(spec.get("sampling_method") or "").strip()
        if sampler and not re.fullmatch(r"[a-zA-Z0-9_+-]{1,32}", sampler):
            sampler = ""
        cleaned[pid] = {
            "label": str(spec.get("label") or pid).strip()[:80] or pid,
            "diffusion": diffusion,
            "text_encoder": text_encoder,
            "vae": vae,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "sampling_method": sampler,
            "supports_edit": bool(spec.get("supports_edit", False)),
            "note": str(spec.get("note") or "").strip()[:160],
            "license": str(spec.get("license") or "Custom").strip()[:40] or "Custom",
        }
    return cleaned


def save_custom_profile(payload):
    """Create or update a user-defined model profile in models.json."""
    if not isinstance(payload, dict):
        raise ValueError("profile payload must be an object")
    pid = str(payload.get("id") or "").strip().lower()
    if not pid:
        slug = re.sub(r"[^a-z0-9]+", "-", str(payload.get("label") or "").lower()).strip("-")
        pid = slug[:48]
    if not _SAFE_PROFILE_ID_RE.match(pid):
        raise ValueError("profile id must match [a-z0-9][a-z0-9_-]{0,47}")
    if pid in PROFILES:
        raise ValueError(f"cannot overwrite built-in profile: {pid}")
    diffusion = _validate_bare_model_file("diffusion", payload.get("diffusion"), require_exists=True)
    text_encoder = _validate_bare_model_file("text_encoder", payload.get("text_encoder"), require_exists=True)
    vae = _validate_bare_model_file("vae", payload.get("vae"), require_exists=True)
    try:
        steps = int(payload.get("steps") or 8)
    except (TypeError, ValueError):
        raise ValueError("steps must be an integer")
    if not (1 <= steps <= 200):
        raise ValueError("steps must be between 1 and 200")
    try:
        cfg_scale = float(payload.get("cfg_scale") if payload.get("cfg_scale") not in (None, "") else 1.0)
    except (TypeError, ValueError):
        raise ValueError("cfg_scale must be a number")
    if not (0.0 <= cfg_scale <= 30.0):
        raise ValueError("cfg_scale must be between 0 and 30")
    sampler = str(payload.get("sampling_method") or "").strip()
    if sampler and not re.fullmatch(r"[a-zA-Z0-9_+-]{1,32}", sampler):
        raise ValueError("invalid sampling_method")
    label = str(payload.get("label") or pid).strip()[:80] or pid
    entry = {
        "label": label,
        "diffusion": diffusion,
        "text_encoder": text_encoder,
        "vae": vae,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "sampling_method": sampler,
        "supports_edit": bool(payload.get("supports_edit", False)),
        "note": str(payload.get("note") or "").strip()[:160],
        "license": str(payload.get("license") or "Custom").strip()[:40] or "Custom",
    }
    overrides = load_model_overrides()
    custom_profiles = load_custom_profiles()
    custom_profiles[pid] = entry
    _write_models_config(overrides, custom_profiles)
    return pid, entry


def delete_custom_profile(pid):
    if pid in PROFILES:
        raise ValueError(f"cannot delete built-in profile: {pid}")
    overrides = load_model_overrides()
    custom_profiles = load_custom_profiles()
    if pid not in custom_profiles:
        return False
    custom_profiles.pop(pid, None)
    _write_models_config(overrides, custom_profiles)
    return True


def _custom_profile_cmd(spec):
    extra = ("--sampling-method", spec["sampling_method"]) if spec.get("sampling_method") else ()
    cmd = _cmd(
        _model_path("diffusion_models", spec["diffusion"]),
        _model_path("text_encoders", spec["text_encoder"]),
        _model_path("vae", spec["vae"]),
        steps=spec["steps"],
        extra=extra,
    )
    if "cfg_scale" in spec and "--cfg-scale" in cmd:
        cmd[cmd.index("--cfg-scale") + 1] = str(spec["cfg_scale"])
    return cmd


def _all_profile_ids(custom_profiles=None):
    cp = load_custom_profiles() if custom_profiles is None else custom_profiles
    return list(PROFILES.keys()) + [k for k in cp.keys() if k not in PROFILES]


def compatible_files_for(profile, role, scanned=None, default_name=None):
    """Return files on disk compatible with a profile's role slot.

    Built-in profiles are filtered by PROFILE_COMPAT_RULES so incompatible
    architectures cannot be accidentally mixed (while still allowing variants
    like censored vs uncensored encoders or alternate quants). Custom profiles
    can pick any file in the role's subfolder.
    """
    all_scanned = scan_available_models() if scanned is None else scanned
    items = all_scanned.get(role, [])
    rule = (PROFILE_COMPAT_RULES.get(profile) or {}).get(role)
    if rule is None:
        return list(items)
    out = []
    for item in items:
        if rule.search(item["name"]) or (default_name and item["name"] == default_name):
            out.append(item)
    return out


def scan_available_models():
    """Scan models/{diffusion_models,text_encoders,vae} for selectable weights."""
    found = {}
    for role, subdir in MODEL_ROLE_DIRS.items():
        folder = _model_path(subdir)
        exts = MODEL_ROLE_EXTS[role]
        items = []
        if os.path.isdir(folder):
            try:
                names = sorted(os.listdir(folder), key=lambda s: s.lower())
            except OSError:
                names = []
            for name in names:
                if name.startswith(".") or not name.lower().endswith(exts):
                    continue
                full = os.path.join(folder, name)
                if not os.path.isfile(full):
                    continue
                try:
                    size_mb = round(os.path.getsize(full) / (1024 * 1024), 1)
                    rel = os.path.relpath(full, BASE_DIR)
                except (OSError, ValueError):
                    continue
                items.append({
                    "name": name,
                    "path": rel,
                    "size_mb": size_mb,
                })
        found[role] = items
    return found


def _models_config_path():
    return MODELS_CONFIG_FILE


def load_model_overrides():
    """Return {profile: {role: filename}} from models.json (or empty dict)."""
    raw = _load_models_config_raw()["overrides"]
    if not isinstance(raw, dict):
        return {}
    cleaned = {}
    for profile, mapping in raw.items():
        if profile not in PROFILES or not isinstance(mapping, dict):
            continue
        roles = {}
        for role, filename in mapping.items():
            if role not in MODEL_ROLE_DIRS or not isinstance(filename, str):
                continue
            name = filename.strip()
            if not name or "/" in name or "\\" in name or ".." in name:
                continue
            roles[role] = name
        if roles:
            cleaned[profile] = roles
    return cleaned


def _write_model_overrides(data):
    _write_models_config(data, load_custom_profiles())


def save_model_override(profile, role, filename):
    """Persist or clear a compatible (profile, role) filename override on a built-in profile."""
    if profile not in PROFILES:
        raise ValueError(f"overrides only apply to built-in profiles (edit custom profile '{profile}' instead)")
    if role not in MODEL_ROLE_DIRS:
        raise ValueError(f"unknown role: {role}")
    name = (filename or "").strip() if isinstance(filename, str) else ""
    if name:
        name = _validate_bare_model_file(role, name, require_exists=True)
        rule = (PROFILE_COMPAT_RULES.get(profile) or {}).get(role)
        default_cmd = PROFILES[profile]
        flag = MODEL_ROLE_FLAGS[role]
        default_name = os.path.basename(default_cmd[default_cmd.index(flag) + 1]) if flag in default_cmd else ""
        if rule is not None and not rule.search(name) and name != default_name:
            raise ValueError(
                f"'{name}' is not compatible with {profile} ({role}); "
                f"create a custom profile to use arbitrary files"
            )
    data = load_model_overrides()
    if name:
        data.setdefault(profile, {})[role] = name
    else:
        if profile in data:
            data[profile].pop(role, None)
            if not data[profile]:
                data.pop(profile, None)
    _write_model_overrides(data)
    return data


def effective_cmd_for(profile, overrides=None, custom_profiles=None):
    """Return sd-server argv for a built-in or custom profile."""
    if profile in PROFILES:
        base_cmd = list(PROFILES[profile])
        ov = load_model_overrides() if overrides is None else overrides
        prof_ov = ov.get(profile) or {}
        for role, flag in MODEL_ROLE_FLAGS.items():
            name = prof_ov.get(role)
            if not name or flag not in base_cmd:
                continue
            idx = base_cmd.index(flag) + 1
            if idx < len(base_cmd):
                base_cmd[idx] = _model_path(MODEL_ROLE_DIRS[role], name)
        return base_cmd
    cp = load_custom_profiles() if custom_profiles is None else custom_profiles
    if profile in cp:
        return _custom_profile_cmd(cp[profile])
    raise KeyError(f"unknown profile: {profile}")


def _profile_files_info(cmd, default_cmd=None, overrides=None, profile_id=None, scanned=None):
    files = []
    ov = overrides or {}
    for flag, role in (("--diffusion-model", "diffusion"), ("--llm", "text_encoder"), ("--vae", "vae")):
        if flag not in cmd:
            continue
        idx = cmd.index(flag) + 1
        if idx >= len(cmd):
            continue
        full = cmd[idx]
        default_name = os.path.basename(full)
        if default_cmd and flag in default_cmd:
            d_idx = default_cmd.index(flag) + 1
            if d_idx < len(default_cmd):
                default_name = os.path.basename(default_cmd[d_idx])
        exists = os.path.isfile(full)
        size_mb = round(os.path.getsize(full) / (1024 * 1024), 1) if exists else None
        try:
            rel = os.path.relpath(full, BASE_DIR)
        except ValueError:
            rel = os.path.basename(full)
        entry = {
            "role": role,
            "name": os.path.basename(full),
            "default_name": default_name,
            "overridden": bool(ov.get(role)),
            "path": rel,
            "exists": exists,
            "size_mb": size_mb,
        }
        if profile_id is not None:
            entry["compatible_files"] = compatible_files_for(
                profile_id, role, scanned=scanned, default_name=default_name
            )
        files.append(entry)
    return files


def _presets_path():
    return PRESETS_FILE


def load_presets():
    path = _presets_path()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _write_presets(items):
    path = _presets_path()
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2)
    os.replace(tmp, path)


def save_preset(payload):
    if not isinstance(payload, dict):
        raise ValueError("preset payload must be an object")
    name = str(payload.get("name") or "").strip()
    if not name:
        raise ValueError("preset name is required")
    if len(name) > 80:
        name = name[:80]
    valid_profiles = set(_all_profile_ids())
    models = [str(m) for m in (payload.get("models") or []) if m in valid_profiles]
    item = {
        "id": str(payload.get("id") or "") if _SAFE_ID_RE.match(str(payload.get("id") or "")) else uuid.uuid4().hex[:12],
        "name": name,
        "prompt": str(payload.get("prompt") or ""),
        "models": models,
        "size": str(payload.get("size") or "512x512"),
        "variations": int(payload.get("variations") or 1),
        "overrides": payload.get("overrides") if isinstance(payload.get("overrides"), dict) else {},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    items = [p for p in load_presets() if p.get("id") != item["id"]]
    items.insert(0, item)
    _write_presets(items)
    return item


def delete_preset(preset_id):
    if not _SAFE_ID_RE.match(preset_id or ""):
        return False
    items = load_presets()
    kept = [p for p in items if p.get("id") != preset_id]
    if len(kept) == len(items):
        return False
    _write_presets(kept)
    return True


def status_payload():
    overrides = load_model_overrides()
    custom_profiles = load_custom_profiles()
    scanned = scan_available_models()
    profiles_out = {}
    for name, default_cmd in PROFILES.items():
        cmd = effective_cmd_for(name, overrides=overrides, custom_profiles=custom_profiles)
        prof_ov = overrides.get(name, {})
        files = _profile_files_info(cmd, default_cmd=default_cmd, overrides=prof_ov, profile_id=name, scanned=scanned)
        meta = PROFILE_META.get(name, {})
        total_mb = round(sum(f["size_mb"] for f in files if f["size_mb"] is not None), 1)
        profiles_out[name] = {
            "label": PROFILE_LABELS.get(name, name),
            "steps": int(cmd[cmd.index("--steps") + 1]),
            "model": os.path.basename(cmd[cmd.index("--diffusion-model") + 1]),
            "available": bool(files) and all(f["exists"] for f in files),
            "total_mb": total_mb,
            "license": meta.get("license", ""),
            "note": meta.get("note", ""),
            "supports_edit": bool(meta.get("supports_edit", True)),
            "repo": meta.get("repo", ""),
            "builtin": True,
            "custom": False,
            "overrides": prof_ov,
            "files": files,
        }
    for name, spec in custom_profiles.items():
        cmd = _custom_profile_cmd(spec)
        files = _profile_files_info(cmd, default_cmd=cmd, overrides={}, profile_id=name, scanned=scanned)
        total_mb = round(sum(f["size_mb"] for f in files if f["size_mb"] is not None), 1)
        profiles_out[name] = {
            "label": spec["label"],
            "steps": spec["steps"],
            "cfg_scale": spec["cfg_scale"],
            "sampling_method": spec.get("sampling_method", ""),
            "model": spec["diffusion"],
            "available": bool(files) and all(f["exists"] for f in files),
            "total_mb": total_mb,
            "license": spec.get("license", "Custom"),
            "note": spec.get("note", ""),
            "supports_edit": bool(spec.get("supports_edit", False)),
            "repo": "",
            "builtin": False,
            "custom": True,
            "overrides": {},
            "files": files,
            "spec": spec,
        }
    return {
        "proxy_pid": os.getpid(),
        "uptime_s": int(time.time() - STARTED_AT),
        "idle_timeout_s": IDLE_TIMEOUT,
        "in_flight": in_flight,
        "seconds_since_use": int(time.time() - last_use) if last_use else None,
        "current_profile": current_profile,
        "starting_profile": starting_profile,
        "child": {
            "alive": child_alive(),
            "pid": getattr(proc, "pid", None) if proc is not None else None,
            "rss_mb": child_rss_mb(),
        },
        "features": {"remove_bg": bool(bg_remove_available())},
        "available_files": scanned,
        "profiles": profiles_out,
    }


def models_payload():
    """OpenAI-compatible /v1/models response served from built-in + custom profiles."""
    data = []
    for name in PROFILES:
        meta = PROFILE_META.get(name, {})
        data.append({
            "id": name,
            "object": "model",
            "created": int(STARTED_AT),
            "owned_by": "visus",
            "label": PROFILE_LABELS.get(name, name),
            "license": meta.get("license", ""),
            "supports_edit": bool(meta.get("supports_edit", True)),
            "custom": False,
        })
    for name, spec in load_custom_profiles().items():
        data.append({
            "id": name,
            "object": "model",
            "created": int(STARTED_AT),
            "owned_by": "visus",
            "label": spec["label"],
            "license": spec.get("license", "Custom"),
            "supports_edit": bool(spec.get("supports_edit", False)),
            "custom": True,
        })
    return {"object": "list", "data": data}


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _history_paths(item_id):
    if not _SAFE_ID_RE.match(item_id):
        return None, None
    return (
        os.path.join(HISTORY_DIR, f"{item_id}.png"),
        os.path.join(HISTORY_DIR, f"{item_id}.json"),
    )


def _history_image_path(filename):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}\.png", filename):
        return None
    return os.path.join(HISTORY_DIR, filename)


def _normalize_run(meta, item_id):
    """Return a run dict {id, created_at, prompt, size, items} for both grouped and legacy files."""
    if isinstance(meta.get("items"), list):
        items = []
        for entry in meta["items"]:
            if not isinstance(entry, dict):
                continue
            e = dict(entry)
            img_file = e.get("image_file")
            if img_file:
                e["image_url"] = f"/api/history/img/{img_file}"
            items.append(e)
        return {
            "id": meta.get("id") or item_id,
            "created_at": meta.get("created_at") or "",
            "prompt": meta.get("prompt") or "",
            "size": meta.get("size") or "",
            "strength": meta.get("strength"),
            "ref_image_url": f"/api/history/img/{meta['ref_image_file']}" if meta.get("ref_image_file") else None,
            "items": items,
        }
    # Legacy single-image format
    img_path, _ = _history_paths(item_id)
    if not img_path or not os.path.isfile(img_path):
        return None
    entry = dict(meta)
    entry.setdefault("id", item_id)
    entry["image_url"] = f"/api/history/{item_id}/image.png"
    return {
        "id": item_id,
        "created_at": meta.get("created_at") or "",
        "prompt": meta.get("prompt") or "",
        "size": meta.get("size") or "",
        "items": [entry],
    }


def list_history():
    if not os.path.isdir(HISTORY_DIR):
        return []
    runs = []
    for name in sorted(os.listdir(HISTORY_DIR), reverse=True):
        if not name.endswith(".json"):
            continue
        run_id = name[:-5]
        _, meta_path = _history_paths(run_id)
        if not meta_path:
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict):
                run = _normalize_run(meta, run_id)
                if run and run["items"]:
                    runs.append(run)
        except Exception:
            continue
    return runs


def save_history(payload):
    if not isinstance(payload, dict) or not payload.get("b64_json"):
        raise ValueError("missing b64_json")
    img_bytes = base64.b64decode(payload["b64_json"], validate=True)
    os.makedirs(HISTORY_DIR, exist_ok=True)
    run_id = payload.get("run_id")
    if run_id:
        if not _SAFE_ID_RE.match(str(run_id)):
            raise ValueError("invalid run_id")
        run_id = str(run_id)
    else:
        run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    _, meta_path = _history_paths(run_id)

    run = None
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict) and isinstance(existing.get("items"), list):
                run = existing
        except Exception:
            run = None
    if run is None:
        run = {
            "id": run_id,
            "created_at": payload.get("created_at") or time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "prompt": payload.get("prompt") or "",
            "size": payload.get("size") or "",
            "strength": payload.get("strength"),
            "items": [],
        }
        if payload.get("ref_b64_json"):
            ref_bytes = base64.b64decode(payload["ref_b64_json"], validate=True)
            ref_file = f"{run_id}__ref.png"
            ref_path = _history_image_path(ref_file)
            if ref_path:
                with open(ref_path, "wb") as f:
                    f.write(ref_bytes)
                run["ref_image_file"] = ref_file

    model = payload.get("model") or DEFAULT_PROFILE
    safe_model = re.sub(r"[^A-Za-z0-9_-]+", "_", model)
    idx = len(run["items"])
    img_file = f"{run_id}__{idx}_{safe_model}.png"
    img_path = _history_image_path(img_file)
    entry = {
        "model": model,
        "model_label": payload.get("model_label") or PROFILE_LABELS.get(model, model),
        "size": payload.get("size") or run["size"],
        "steps": payload.get("steps"),
        "cfg_scale": payload.get("cfg_scale"),
        "seed": payload.get("seed"),
        "sampling_method": payload.get("sampling_method") or "",
        "scheduler": payload.get("scheduler") or "",
        "negative_prompt": payload.get("negative_prompt") or "",
        "duration_s": payload.get("duration_s"),
        "peak_mb": payload.get("peak_mb"),
        "generation_info": payload.get("generation_info") or "",
        "image_file": img_file,
    }
    with open(img_path, "wb") as f:
        f.write(img_bytes)
    run["items"].append(entry)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=2)
    if HISTORY_MAX_RUNS > 0 or HISTORY_MAX_MB > 0:
        prune_history(
            max_runs=HISTORY_MAX_RUNS or None,
            max_mb=HISTORY_MAX_MB or None,
        )
    return {
        "run_id": run_id,
        "image_url": f"/api/history/img/{img_file}",
    }


def delete_history_item(item_id):
    img_path, meta_path = _history_paths(item_id)
    if not meta_path:
        return False
    removed = False
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict) and isinstance(meta.get("items"), list):
                if meta.get("ref_image_file"):
                    rp = _history_image_path(meta["ref_image_file"])
                    if rp and os.path.exists(rp):
                        os.remove(rp)
                for entry in meta["items"]:
                    p = _history_image_path(entry.get("image_file") or "")
                    if p and os.path.exists(p):
                        os.remove(p)
        except Exception:
            pass
    for p in (img_path, meta_path):
        if os.path.exists(p):
            os.remove(p)
            removed = True
    return removed


def clear_history():
    if not os.path.isdir(HISTORY_DIR):
        return 0
    runs = set()
    for name in os.listdir(HISTORY_DIR):
        if name.endswith(".png") or name.endswith(".json"):
            runs.add(name.rsplit(".", 1)[0].split("__", 1)[0])
            os.remove(os.path.join(HISTORY_DIR, name))
    return len(runs)


def _run_disk_bytes(meta, meta_path):
    total = os.path.getsize(meta_path) if os.path.isfile(meta_path) else 0
    if isinstance(meta, dict):
        if meta.get("ref_image_file"):
            rp = _history_image_path(meta["ref_image_file"])
            if rp and os.path.isfile(rp):
                total += os.path.getsize(rp)
        for entry in (meta.get("items") or []):
            if isinstance(entry, dict) and entry.get("image_file"):
                ip = _history_image_path(entry["image_file"])
                if ip and os.path.isfile(ip):
                    total += os.path.getsize(ip)
    return total


def prune_history(max_runs=None, max_age_days=None, max_mb=None):
    if not os.path.isdir(HISTORY_DIR):
        return {"pruned_runs": 0, "freed_bytes": 0, "remaining_runs": 0, "remaining_mb": 0.0}
    now = time.time()
    max_age_s = float(max_age_days) * 86400.0 if max_age_days and float(max_age_days) > 0 else None
    max_runs_n = int(max_runs) if max_runs is not None and int(max_runs) > 0 else None
    max_bytes = int(float(max_mb) * 1024 * 1024) if max_mb is not None and float(max_mb) > 0 else None

    pruned = 0
    freed = 0
    kept_runs = 0
    kept_bytes = 0

    for name in sorted(os.listdir(HISTORY_DIR), reverse=True):
        if not name.endswith(".json"):
            continue
        run_id = name[:-5]
        _, meta_path = _history_paths(run_id)
        if not meta_path or not os.path.isfile(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            meta = {}
        size_b = _run_disk_bytes(meta, meta_path)
        mtime = os.path.getmtime(meta_path)

        drop = False
        if max_age_s is not None and (now - mtime) > max_age_s:
            drop = True
        if max_runs_n is not None and kept_runs >= max_runs_n:
            drop = True
        if max_bytes is not None and (kept_bytes + size_b) > max_bytes:
            drop = True

        if drop:
            if delete_history_item(run_id):
                pruned += 1
                freed += size_b
        else:
            kept_runs += 1
            kept_bytes += size_b

    return {
        "pruned_runs": pruned,
        "freed_bytes": freed,
        "remaining_runs": kept_runs,
        "remaining_mb": round(kept_bytes / (1024 * 1024), 2),
    }


def _png_jpeg_dimensions(path):
    """Read (width, height) from a PNG or JPEG header; (None, None) otherwise."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
                return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
            if head[:2] == b"\xff\xd8":
                f.seek(2)
                while True:
                    b = f.read(1)
                    if not b:
                        return None, None
                    if b != b"\xff":
                        continue
                    marker = f.read(1)
                    while marker == b"\xff":
                        marker = f.read(1)
                    if not marker:
                        return None, None
                    mk = marker[0]
                    if mk == 0x01 or 0xD0 <= mk <= 0xD9 or mk == 0x00:
                        continue
                    seg = f.read(2)
                    if len(seg) < 2:
                        return None, None
                    length = int.from_bytes(seg, "big")
                    if 0xC0 <= mk <= 0xCF and mk not in (0xC4, 0xC8, 0xCC):
                        data = f.read(5)
                        if len(data) < 5:
                            return None, None
                        return int.from_bytes(data[3:5], "big"), int.from_bytes(data[1:3], "big")
                    f.seek(length - 2, os.SEEK_CUR)
    except Exception:
        pass
    return None, None


def _image_dimensions(path):
    if not _have(SIPS_BIN):
        return _png_jpeg_dimensions(path)
    try:
        out = subprocess.run(
            [SIPS_BIN, "-g", "pixelWidth", "-g", "pixelHeight", path],
            capture_output=True, text=True, timeout=5,
        )
        w = re.search(r"pixelWidth:\s*(\d+)", out.stdout)
        h = re.search(r"pixelHeight:\s*(\d+)", out.stdout)
        return (int(w.group(1)) if w else None, int(h.group(1)) if h else None)
    except Exception:
        return None, None


def _as_bool(val, default=False):
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def postprocess_image(img_bytes, opts):
    if not img_bytes:
        raise ValueError("empty image")
    fmt = str(opts.get("format") or "png").strip().lower()
    if fmt == "jpg":
        fmt = "jpeg"
    if fmt not in ("png", "webp", "jpeg"):
        raise ValueError(f"unsupported format: {fmt}")
    upscale = int(opts.get("upscale") or 1)
    if upscale not in (1, 2, 4):
        raise ValueError("upscale must be 1, 2, or 4")
    target_w = int(opts.get("width") or 0)
    target_h = int(opts.get("height") or 0)
    if target_w < 0 or target_h < 0 or target_w > 4096 or target_h > 4096:
        raise ValueError("width/height out of range (0..4096)")
    quality = max(1, min(100, int(opts.get("quality") or 85)))
    remove_bg = _as_bool(opts.get("remove_bg"), False)
    sharpen = _as_bool(opts.get("sharpen"), upscale > 1 or target_w > 0 or target_h > 0)
    strip_metadata = _as_bool(opts.get("strip_metadata"), True)
    fit = str(opts.get("fit") or "stretch").strip().lower()

    with tempfile.TemporaryDirectory() as tmp:
        cur_path = os.path.join(tmp, "input.img")
        with open(cur_path, "wb") as f:
            f.write(img_bytes)

        if remove_bg:
            if not bg_remove_available():
                raise RuntimeError("background removal is not available on this platform")
            nobg_path = os.path.join(tmp, "nobg.png")
            res = subprocess.run([BG_REMOVE_BIN, cur_path, nobg_path], capture_output=True, text=True, timeout=30)
            if res.returncode != 0 or not os.path.isfile(nobg_path):
                raise RuntimeError((res.stderr or "background removal failed").strip())
            cur_path = nobg_path

        ext = "jpg" if fmt == "jpeg" else fmt
        out_path = os.path.join(tmp, f"output.{ext}")

        if _have(FFMPEG_BIN):
            vf = []
            if target_w > 0 and target_h > 0:
                if fit == "cover":
                    vf.append(f"scale={target_w}:{target_h}:force_original_aspect_ratio=increase:flags=lanczos")
                    vf.append(f"crop={target_w}:{target_h}")
                else:
                    vf.append(f"scale={target_w}:{target_h}:flags=lanczos")
            elif target_w > 0:
                vf.append(f"scale={target_w}:-2:flags=lanczos")
            elif target_h > 0:
                vf.append(f"scale=-2:{target_h}:flags=lanczos")
            elif upscale > 1:
                vf.append(f"scale=iw*{upscale}:ih*{upscale}:flags=lanczos")
            if sharpen and (upscale > 1 or target_w > 0 or target_h > 0):
                vf.append("unsharp=5:5:0.75:5:5:0.0")
            if fmt == "jpeg":
                vf.append("format=rgb24")

            cmd = [FFMPEG_BIN, "-y", "-hide_banner", "-loglevel", "error", "-i", cur_path]
            if vf:
                cmd += ["-vf", ",".join(vf)]
            if strip_metadata:
                cmd += ["-map_metadata", "-1"]
            if fmt == "webp":
                cmd += ["-c:v", "libwebp", "-quality", str(quality)]
            elif fmt == "jpeg":
                qv = max(2, min(31, round(31 - (quality / 100.0) * 29)))
                cmd += ["-c:v", "mjpeg", "-q:v", str(qv)]
            else:
                cmd += ["-c:v", "png"]
            cmd.append(out_path)
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            if res.returncode != 0 or not os.path.isfile(out_path):
                raise RuntimeError((res.stderr or "ffmpeg export failed").strip())
        elif _have(SIPS_BIN) and fmt in ("png", "jpeg"):
            cmd = [SIPS_BIN, "-s", "format", fmt]
            if fmt == "jpeg":
                cmd += ["-s", "formatOptions", str(quality)]
            if target_w > 0 and target_h > 0:
                cmd += ["-z", str(target_h), str(target_w)]
            cmd += [cur_path, "--out", out_path]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if res.returncode != 0 or not os.path.isfile(out_path):
                raise RuntimeError((res.stderr or "sips export failed").strip())
        else:
            raise RuntimeError("ffmpeg is required for image export/upscaling")

        with open(out_path, "rb") as f:
            out_bytes = f.read()
        w, h = _image_dimensions(out_path)
        return {
            "bytes_data": out_bytes,
            "format": fmt,
            "content_type": f"image/{fmt}",
            "bytes": len(out_bytes),
            "width": w,
            "height": h,
        }


EXPORT_PACK_PRESETS = {
    "og": {"name": "og-1200x630", "width": 1200, "height": 630, "format": "webp", "quality": 85},
    "square": {"name": "square-1024", "width": 1024, "height": 1024, "format": "webp", "quality": 85},
    "thumb": {"name": "thumb-512", "width": 512, "height": 512, "format": "webp", "quality": 80},
    "story": {"name": "story-1080x1920", "width": 1080, "height": 1920, "format": "webp", "quality": 85},
}


def export_pack(img_bytes, opts):
    targets = opts.get("targets")
    if not targets:
        preset_names = opts.get("presets") or ["og", "square", "thumb", "story"]
        targets = [dict(EXPORT_PACK_PRESETS[p]) for p in preset_names if p in EXPORT_PACK_PRESETS]
    if not targets:
        raise ValueError("no valid export pack targets")

    remove_bg = _as_bool(opts.get("remove_bg"), False)
    strip_metadata = _as_bool(opts.get("strip_metadata"), True)
    base_bytes = img_bytes
    if remove_bg:
        base_res = postprocess_image(img_bytes, {"remove_bg": True, "format": "png", "strip_metadata": strip_metadata})
        base_bytes = base_res["bytes_data"]

    variants = []
    for idx, t in enumerate(targets):
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(t.get("name") or f"variant-{idx + 1}"))
        res = postprocess_image(base_bytes, {
            "width": t.get("width") or 0,
            "height": t.get("height") or 0,
            "format": t.get("format") or "webp",
            "quality": t.get("quality") or 85,
            "fit": t.get("fit") or "cover",
            "sharpen": t.get("sharpen", True),
            "strip_metadata": strip_metadata,
        })
        variants.append({
            "name": name,
            "format": res["format"],
            "content_type": res["content_type"],
            "width": res["width"],
            "height": res["height"],
            "bytes": res["bytes"],
            "bytes_data": res["bytes_data"],
        })
    return variants


def _resolve_image_from_url(image_url):
    if not isinstance(image_url, str):
        return None
    if image_url.startswith("/api/history/img/"):
        p = _history_image_path(image_url[len("/api/history/img/"):])
        if p and os.path.isfile(p):
            with open(p, "rb") as f:
                return f.read()
    elif image_url.startswith("/api/history/") and image_url.endswith("/image.png"):
        item_id = image_url[len("/api/history/"):-len("/image.png")]
        p, _ = _history_paths(item_id)
        if p and os.path.isfile(p):
            with open(p, "rb") as f:
                return f.read()
    return None


def _parse_postprocess_body(body, content_type):
    if "multipart/form-data" in (content_type or "").lower():
        msg = BytesParser(policy=email_default).parsebytes(
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body
        )
        opts = {}
        img_bytes = None
        for part in msg.iter_parts():
            name = part.get_param("name", header="content-disposition")
            if name in ("image", "image[]"):
                img_bytes = part.get_payload(decode=True)
            elif name:
                opts[name] = part.get_content().strip()
        return img_bytes, opts
    payload = json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError("expected JSON object")
    b64 = payload.get("b64_json")
    if b64:
        if isinstance(b64, str) and "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        img_bytes = base64.b64decode(b64, validate=True)
    elif payload.get("image_url"):
        img_bytes = _resolve_image_from_url(payload["image_url"])
        if img_bytes is None:
            raise ValueError("image_url not found in history")
    else:
        raise ValueError("missing b64_json or image_url")
    return img_bytes, payload


def _terminate_proc(child):
    """Stop a Popen child process safely (portable on Windows)."""
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=5)
    except Exception:
        child.kill()
        try:
            child.wait(timeout=5)
        except Exception:
            pass


def _resolve_target_locked(model):
    """Resolve requested model while holding lock.

    Explicit model names resolve via profile_for(). Omitted/empty model names
    reuse whatever is currently loaded (or starting) and only fall back to
    DEFAULT_PROFILE when nothing is running.
    """
    if isinstance(model, str) and model.strip():
        return profile_for(model)
    if child_alive() and current_profile:
        return current_profile
    if starting_profile:
        return starting_profile
    return DEFAULT_PROFILE


def _remove_ticket_locked(ticket):
    if ticket is None:
        return
    for item in list(_pending_switches):
        if item[0] == ticket:
            _pending_switches.remove(item)
            break


def missing_model_files(profile):
    """Return list of missing model file paths (relative to BASE_DIR) for a profile."""
    if profile not in PROFILES and profile not in load_custom_profiles():
        return []
    cmd = effective_cmd_for(profile)
    missing = []
    for flag in ("--diffusion-model", "--llm", "--vae"):
        if flag not in cmd:
            continue
        idx = cmd.index(flag) + 1
        if idx >= len(cmd):
            continue
        full = cmd[idx]
        if not os.path.isfile(full):
            try:
                missing.append(os.path.relpath(full, BASE_DIR))
            except ValueError:
                missing.append(os.path.basename(full))
    return missing


def _acquire_child(model=None, timeout=None, count_inflight=True):
    """Ensure sd-server is running with the requested profile.

    Waits for in-flight requests on a different profile to drain instead of
    killing them. Prevents starvation via FIFO pending-switch tracking and
    never holds the global lock while spawning or polling readiness.

    Returns (ok, status_code, error_message).
    """
    global proc, last_use, current_profile, starting_profile, in_flight
    global _next_ticket, _start_gen, _last_start_error

    wait_limit = WAIT_TIMEOUT if timeout is None else timeout
    deadline = time.time() + max(0.0, float(wait_limit))
    explicit = isinstance(model, str) and bool(model.strip())
    ticket = None
    observed_gen = None
    waited_for_target = False

    with cond:
        while True:
            target = profile_for(model) if explicit else _resolve_target_locked(None)

            # Another thread is currently starting/switching sd-server.
            if starting_profile is not None:
                if observed_gen is None:
                    observed_gen = _start_gen
                if starting_profile == target:
                    waited_for_target = True
                remaining = deadline - time.time()
                if remaining <= 0:
                    _remove_ticket_locked(ticket)
                    cond.notify_all()
                    return (
                        False,
                        503,
                        f"timed out after {wait_limit}s waiting for sd-server ({starting_profile}) to start",
                    )
                cond.wait(timeout=min(remaining, 0.5))
                continue

            # If we waited for another thread starting our target and it failed,
            # return that failure instead of looping forever.
            if waited_for_target and _start_gen != observed_gen and not (child_alive() and current_profile == target):
                _remove_ticket_locked(ticket)
                cond.notify_all()
                return False, 502, _last_start_error or "sd-server failed to start"

            # Already running the profile we want.
            if child_alive() and current_profile == target:
                # Anti-starvation: if another model is already waiting to switch
                # ahead of us, let it drain and switch before admitting new work.
                if _pending_switches and _pending_switches[0][1] != target:
                    if ticket is None or _pending_switches[0][0] != ticket:
                        remaining = deadline - time.time()
                        if remaining <= 0:
                            _remove_ticket_locked(ticket)
                            cond.notify_all()
                            return (
                                False,
                                503,
                                f"timed out after {wait_limit}s waiting for model switch queue",
                            )
                        cond.wait(timeout=min(remaining, 0.5))
                        continue
                _remove_ticket_locked(ticket)
                if count_inflight:
                    in_flight += 1
                last_use = time.time()
                cond.notify_all()
                return True, 200, None

            # Need to start or switch profile. Wait while active requests drain.
            if in_flight > 0:
                if ticket is None:
                    _next_ticket += 1
                    ticket = _next_ticket
                    _pending_switches.append((ticket, target))
                    cond.notify_all()
                remaining = deadline - time.time()
                if remaining <= 0:
                    _remove_ticket_locked(ticket)
                    cond.notify_all()
                    return (
                        False,
                        503,
                        f"timed out after {wait_limit}s waiting for active {current_profile or 'model'} request(s) to finish before switching to {target}",
                    )
                cond.wait(timeout=min(remaining, 0.5))
                continue

            # No active requests and no startup in progress: honor FIFO order.
            if _pending_switches and _pending_switches[0][0] != ticket:
                if ticket is None:
                    _next_ticket += 1
                    ticket = _next_ticket
                    _pending_switches.append((ticket, target))
                remaining = deadline - time.time()
                if remaining <= 0:
                    _remove_ticket_locked(ticket)
                    cond.notify_all()
                    return (
                        False,
                        503,
                        f"timed out after {wait_limit}s waiting to switch to {target}",
                    )
                cond.wait(timeout=min(remaining, 0.5))
                continue

            # Check required model files exist before stopping an active engine or spawning.
            missing = missing_model_files(target)
            if missing:
                _remove_ticket_locked(ticket)
                cond.notify_all()
                return (
                    False,
                    503,
                    f"missing model file(s) for {target}: {', '.join(missing)}. "
                    f"Download them with: python3 installer/download_models.py --model {target}",
                )

            # Claim the transition and release the lock before stopping/spawning.
            _remove_ticket_locked(ticket)
            old_proc = proc
            old_profile = current_profile
            proc = None
            current_profile = None
            starting_profile = target
            last_use = time.time()
            break

    # Outside lock: stop previous child (if any), spawn new child, poll readiness.
    if old_proc is not None and old_proc.poll() is None:
        log(f"switching sd-server profile {old_profile} -> {target}")
        _terminate_proc(old_proc)

    log(f"spawning sd-server ({target})...")
    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
    new_proc = None
    spawn_err = None
    try:
        out = open(os.path.join(BASE_DIR, "logs", "sd-server.log"), "a")
        try:
            new_proc = subprocess.Popen(
                effective_cmd_for(target), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
            )
        finally:
            out.close()
    except OSError as e:
        spawn_err = f"failed to spawn sd-server: {e}"
        log(spawn_err)

    if new_proc is None:
        with cond:
            starting_profile = None
            _start_gen += 1
            _last_start_error = spawn_err or "sd-server failed to start"
            last_use = time.time()
            cond.notify_all()
        return False, 502, _last_start_error

    with cond:
        # If unload/SIGTERM ran while spawning, terminate immediately.
        if starting_profile != target:
            aborted = True
        else:
            proc = new_proc
            aborted = False
    if aborted:
        _terminate_proc(new_proc)
        with cond:
            cond.notify_all()
        return False, 502, "sd-server stopped during startup"

    ready_deadline = time.time() + STARTUP_TIMEOUT
    ready = False
    err_msg = ""
    while time.time() < ready_deadline:
        with lock:
            if proc is not new_proc or starting_profile != target:
                err_msg = "sd-server stopped during startup"
                break
        if new_proc.poll() is not None:
            err_msg = f"sd-server exited early (rc={new_proc.returncode})"
            log("sd-server exited early rc=", new_proc.returncode)
            break
        try:
            conn = http.client.HTTPConnection("127.0.0.1", CHILD_PORT, timeout=2)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            log("sd-server ready")
            ready = True
            break
        except OSError:
            time.sleep(0.25)

    if not ready:
        if not err_msg:
            err_msg = f"sd-server not ready after {STARTUP_TIMEOUT}s"
            log(f"sd-server not ready after {STARTUP_TIMEOUT}s - stopping it")
        _terminate_proc(new_proc)
        with cond:
            if proc is new_proc:
                proc = None
                current_profile = None
            if starting_profile == target:
                starting_profile = None
            _start_gen += 1
            _last_start_error = err_msg
            last_use = time.time()
            cond.notify_all()
        return False, 502, err_msg

    with cond:
        last_use = time.time()
        if proc is new_proc and starting_profile == target and new_proc.poll() is None:
            current_profile = target
            starting_profile = None
            _start_gen += 1
            _last_start_error = ""
            if count_inflight:
                in_flight += 1
            cond.notify_all()
            return True, 200, None
        if starting_profile == target:
            starting_profile = None
        _start_gen += 1
        _last_start_error = "sd-server stopped during startup"
        cond.notify_all()
        return False, 502, _last_start_error


def release_child():
    global in_flight, last_use
    with cond:
        if in_flight > 0:
            in_flight -= 1
        last_use = time.time()
        cond.notify_all()


def ensure_child(model=None):
    ok, _status, _err = _acquire_child(model, count_inflight=False)
    return ok


def stop_child():
    # Portable on Windows too: only Popen.terminate()/kill()/wait() are used.
    global proc, current_profile, starting_profile, _start_gen, _last_start_error
    with cond:
        child = proc
        proc = None
        current_profile = None
        was_starting = starting_profile is not None
        starting_profile = None
        if was_starting:
            _start_gen += 1
            _last_start_error = "sd-server stopped during startup"
        cond.notify_all()
    if child is not None:
        _terminate_proc(child)


def reaper():
    while True:
        time.sleep(10)
        should_stop = False
        with cond:
            if (
                child_alive()
                and not in_flight
                and starting_profile is None
                and last_use
                and time.time() - last_use > IDLE_TIMEOUT
            ):
                log(f"idle {IDLE_TIMEOUT}s - stopping sd-server")
                should_stop = True
        if should_stop:
            stop_child()


def _extract_requested_model(body, content_type=""):
    if not body:
        return None
    if "multipart/form-data" in (content_type or "").lower():
        m = re.search(rb'name="model"(?:;[^\r\n]*)?\r\n\r\n([^\r\n]+)', body)
        if m:
            return m.group(1).decode("utf-8", errors="ignore").strip()
        return None
    try:
        data = json.loads(body)
        if isinstance(data, dict):
            return data.get("model")
    except ValueError:
        pass
    return None


def _is_loopback_host(host):
    return (host or "").strip().lower() in ("127.0.0.1", "localhost", "::1")


def _extract_bearer_token(headers):
    auth = headers.get("Authorization") or headers.get("authorization") or ""
    if not auth:
        return None
    parts = auth.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def _origin_matches_host(origin, host):
    if not origin:
        return True
    if not host:
        return False
    origin = origin.strip()
    if origin.lower() == "null":
        return False
    try:
        parsed = urlsplit(origin)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False
    return parsed.netloc.lower() == host.strip().lower()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, payload, content_type, status=200, extra_headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send_json(self, status, payload, extra_headers=None):
        self._send(payload, "application/json", status, extra_headers=extra_headers)

    def _check_auth(self):
        """Enforce SD_API_KEY (Bearer token, constant-time compare) when set."""
        expected = API_KEY
        if not expected:
            return True
        provided = _extract_bearer_token(self.headers)
        if provided and hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
            return True
        self._send_json(
            401,
            b'{"error":{"message":"unauthorized: valid Authorization Bearer token required"}}',
            extra_headers={"WWW-Authenticate": "Bearer"},
        )
        return False

    def _check_origin(self):
        """Reject cross-origin state-changing requests based on the Origin header."""
        origin = self.headers.get("Origin") or self.headers.get("origin")
        if not origin:
            return True
        host = self.headers.get("Host") or self.headers.get("host") or ""
        if _origin_matches_host(origin, host):
            return True
        self._send_json(
            403,
            b'{"error":{"message":"forbidden: cross-origin request rejected"}}',
        )
        return False

    def _read_body(self):
        """Read request body up to MAX_BODY_BYTES; return bytes, or None if an error response was sent."""
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return b""
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(400, b'{"error":{"message":"invalid Content-Length"}}')
            return None
        if length < 0:
            self._send_json(400, b'{"error":{"message":"invalid Content-Length"}}')
            return None
        if length > MAX_BODY_BYTES:
            self._send_json(
                413,
                json.dumps({"error": {"message": f"request body too large (limit {MAX_BODY_BYTES} bytes)"}}).encode(),
            )
            return None
        return self.rfile.read(length) if length else b""

    def _proxy(self, method):
        body = self._read_body()
        if body is None:
            return
        body = body if body else None
        requested_model = _extract_requested_model(body, self.headers.get("Content-Type") or "")
        if _acquire_child is not _REAL_ACQUIRE_CHILD:
            ok, status_code, err_msg = _acquire_child(requested_model)
            if not ok:
                self._send_json(status_code, json.dumps({"error": {"message": err_msg or "sd-server failed to start"}}).encode())
                return
            counted = True
        elif ensure_child is not _REAL_ENSURE_CHILD:
            if not ensure_child(requested_model):
                self._send_json(502, b'{"error":{"message":"sd-server failed to start"}}')
                return
            with cond:
                global in_flight, last_use
                in_flight += 1
                last_use = time.time()
            counted = True
        else:
            ok, status_code, err_msg = _acquire_child(requested_model, count_inflight=True)
            if not ok:
                self._send_json(status_code, json.dumps({"error": {"message": err_msg or "sd-server failed to start"}}).encode())
                return
            counted = True
        try:
            conn = http.client.HTTPConnection("127.0.0.1", CHILD_PORT, timeout=900)
            headers = {
                k: v
                for k, v in self.headers.items()
                if k.lower() not in ("host", "content-length", "connection", "origin", "referer")
            }
            try:
                conn.request(method, self.path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in ("transfer-encoding", "connection", "content-length"):
                        self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if method != "HEAD":
                    self.wfile.write(data)
            except Exception as e:
                log("proxy error:", e)
                try:
                    self._send_json(502, b'{"error":{"message":"proxy error"}}')
                except Exception:
                    pass
            finally:
                conn.close()
        finally:
            if counted:
                release_child()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                with open(os.path.join(BASE_DIR, "ui.html"), "rb") as f:
                    self._send(f.read(), "text/html; charset=utf-8")
            except OSError:
                self._send_json(500, b'{"error":{"message":"ui.html missing"}}')
            return
        if path in ("/logo.jpg", "/favicon.ico"):
            try:
                with open(os.path.join(BASE_DIR, "logo.jpg"), "rb") as f:
                    self._send(f.read(), "image/jpeg")
            except OSError:
                self._send_json(404, b'{"error":{"message":"logo.jpg missing"}}')
            return
        if path == "/api/status":
            if not self._check_auth():
                return
            self._send_json(200, json.dumps(status_payload()).encode())
            return
        if path == "/api/models/files":
            if not self._check_auth():
                return
            self._send_json(200, json.dumps({
                "available_files": scan_available_models(),
                "overrides": load_model_overrides(),
                "custom_profiles": load_custom_profiles(),
            }).encode())
            return
        if path == "/api/presets":
            if not self._check_auth():
                return
            self._send_json(200, json.dumps({"items": load_presets()}).encode())
            return
        if path == "/api/history":
            if not self._check_auth():
                return
            self._send_json(200, json.dumps({"items": list_history()}).encode())
            return
        if path.startswith("/api/history/img/"):
            if not self._check_auth():
                return
            filename = path[len("/api/history/img/"):]
            img_path = _history_image_path(filename)
            if not img_path or not os.path.isfile(img_path):
                self._send_json(404, b'{"error":{"message":"image not found"}}')
                return
            with open(img_path, "rb") as f:
                self._send(f.read(), "image/png")
            return
        if path.startswith("/api/history/") and path.endswith("/image.png"):
            if not self._check_auth():
                return
            item_id = path[len("/api/history/"):-len("/image.png")]
            img_path, _ = _history_paths(item_id)
            if not img_path or not os.path.isfile(img_path):
                self._send_json(404, b'{"error":{"message":"image not found"}}')
                return
            with open(img_path, "rb") as f:
                self._send(f.read(), "image/png")
            return
        if path == "/v1/models":
            if not self._check_auth():
                return
            self._send_json(200, json.dumps(models_payload()).encode())
            return
        if path.startswith("/v1/models/"):
            if not self._check_auth():
                return
            model_id = path[len("/v1/models/"):]
            entry = next((x for x in models_payload()["data"] if x["id"] == model_id), None)
            if entry:
                self._send_json(200, json.dumps(entry).encode())
            else:
                self._send_json(404, b'{"error":{"message":"model not found"}}')
            return
        if path in PROXY_GET_PATHS:
            if not self._check_auth():
                return
            self._proxy("GET")
            return
        self._send_json(404, b'{"error":{"message":"not found"}}')

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if not self._check_origin():
            return
        if not self._check_auth():
            return
        if path == "/api/models/profiles":
            body = self._read_body()
            if body is None:
                return
            try:
                payload = json.loads(body) if body else {}
                pid, _ = save_custom_profile(payload)
                reloaded = False
                reload_pending = False
                with lock:
                    if current_profile == pid and child_alive():
                        if in_flight == 0:
                            stop_child()
                            reloaded = True
                        else:
                            reload_pending = True
                resp = status_payload()
                resp["profile_id"] = pid
                resp["reloaded"] = reloaded
                resp["reload_pending"] = reload_pending
                self._send_json(201, json.dumps(resp).encode())
            except Exception as e:
                self._send_json(400, json.dumps({"error": {"message": str(e)}}).encode())
            return
        if path == "/api/models/config":
            body = self._read_body()
            if body is None:
                return
            try:
                payload = json.loads(body) if body else {}
                profile = payload.get("profile")
                role = payload.get("role")
                filename = payload.get("filename", "")
                save_model_override(profile, role, filename)
                reloaded = False
                reload_pending = False
                with lock:
                    if current_profile == profile and child_alive():
                        if in_flight == 0:
                            stop_child()
                            reloaded = True
                        else:
                            reload_pending = True
                resp = status_payload()
                resp["reloaded"] = reloaded
                resp["reload_pending"] = reload_pending
                self._send_json(200, json.dumps(resp).encode())
            except Exception as e:
                self._send_json(400, json.dumps({"error": {"message": str(e)}}).encode())
            return
        if path == "/api/presets":
            body = self._read_body()
            if body is None:
                return
            try:
                payload = json.loads(body) if body else {}
                item = save_preset(payload)
                self._send_json(201, json.dumps(item).encode())
            except Exception as e:
                self._send_json(400, json.dumps({"error": {"message": str(e)}}).encode())
            return
        if path == "/api/history":
            body = self._read_body()
            if body is None:
                return
            try:
                payload = json.loads(body)
                item = save_history(payload)
                self._send_json(201, json.dumps(item).encode())
            except Exception as e:
                self._send_json(400, json.dumps({"error": {"message": str(e)}}).encode())
            return
        if path == "/api/history/prune":
            body = self._read_body()
            if body is None:
                return
            try:
                opts = json.loads(body) if body else {}
                res = prune_history(
                    max_runs=opts.get("max_runs"),
                    max_age_days=opts.get("max_age_days"),
                    max_mb=opts.get("max_mb"),
                )
                self._send_json(200, json.dumps(res).encode())
            except Exception as e:
                self._send_json(400, json.dumps({"error": {"message": str(e)}}).encode())
            return
        if path == "/api/export-pack":
            body = self._read_body()
            if body is None:
                return
            try:
                img_bytes, opts = _parse_postprocess_body(body, self.headers.get("Content-Type") or "")
                variants = export_pack(img_bytes, opts)
                want_zip = _as_bool(opts.get("zip"), False) or (
                    "zip=1" in (self.path.split("?", 1)[1] if "?" in self.path else "")
                )
                if want_zip:
                    import io
                    buf = io.BytesIO()
                    manifest = []
                    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                        for v in variants:
                            ext = "jpg" if v["format"] == "jpeg" else v["format"]
                            fname = f"{v['name']}.{ext}"
                            zf.writestr(fname, v["bytes_data"])
                            manifest.append({
                                "file": fname, "format": v["format"],
                                "width": v["width"], "height": v["height"], "bytes": v["bytes"],
                            })
                        zf.writestr("manifest.json", json.dumps({"variants": manifest}, indent=2))
                    zbytes = buf.getvalue()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Length", str(len(zbytes)))
                    self.send_header("Content-Disposition", 'attachment; filename="visus-pack.zip"')
                    self.end_headers()
                    self.wfile.write(zbytes)
                else:
                    out = {
                        "variants": [
                            {
                                "name": v["name"], "format": v["format"],
                                "content_type": v["content_type"], "width": v["width"],
                                "height": v["height"], "bytes": v["bytes"],
                                "b64_json": base64.b64encode(v["bytes_data"]).decode("ascii"),
                            }
                            for v in variants
                        ]
                    }
                    self._send_json(200, json.dumps(out).encode())
            except Exception as e:
                self._send_json(400, json.dumps({"error": {"message": str(e)}}).encode())
            return
        if path in ("/api/unload", "/api/cleanup"):
            body = self._read_body()
            if body is None:
                return
            force = False
            if body:
                try:
                    data = json.loads(body)
                    if isinstance(data, dict):
                        force = _as_bool(data.get("force"), False)
                except ValueError:
                    pass
            with cond:
                if (in_flight > 0 or starting_profile is not None) and not force:
                    busy = in_flight if in_flight > 0 else 1
                    self._send_json(409, json.dumps({
                        "error": {"message": f"{busy} request(s) in flight; pass force=true to stop anyway"}
                    }).encode())
                    return
                was_alive = child_alive()
                was_starting = starting_profile is not None
                prev_profile = current_profile or starting_profile
                prev_rss = child_rss_mb() if was_alive else 0
            if was_alive or was_starting:
                log(f"manual unload requested ({prev_profile}) - stopping sd-server")
                stop_child()
            self._send_json(200, json.dumps({
                "unloaded": was_alive or was_starting,
                "was_alive": was_alive,
                "previous_profile": prev_profile,
                "freed_rss_mb": prev_rss or 0,
            }).encode())
            return
        if path == "/mcp":
            body = self._read_body()
            if body is None:
                return
            try:
                if BASE_DIR not in sys.path:
                    sys.path.insert(0, BASE_DIR)
                import mcp_server
                msg = json.loads(body)
                resp = mcp_server.handle_mcp_rpc(
                    msg,
                    base_url=f"http://127.0.0.1:{PROXY_PORT}",
                    api_key=API_KEY,
                )
                if resp is None:
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    self._send_json(200, json.dumps(resp).encode())
            except Exception as e:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(e)}}
                self._send_json(400, json.dumps(err).encode())
            return
        if path in ("/api/postprocess", "/api/export", "/api/upscale", "/api/remove-bg"):
            body = self._read_body()
            if body is None:
                return
            try:
                img_bytes, opts = _parse_postprocess_body(body, self.headers.get("Content-Type") or "")
                if path == "/api/upscale" and "upscale" not in opts:
                    opts["upscale"] = 2
                if path == "/api/remove-bg" and "remove_bg" not in opts:
                    opts["remove_bg"] = True
                res = postprocess_image(img_bytes, opts)
                raw = "raw=1" in (self.path.split("?", 1)[1] if "?" in self.path else "")
                if raw:
                    ext = "jpg" if res["format"] == "jpeg" else res["format"]
                    self.send_response(200)
                    self.send_header("Content-Type", res["content_type"])
                    self.send_header("Content-Length", str(res["bytes"]))
                    self.send_header("Content-Disposition", f'attachment; filename="visus-export.{ext}"')
                    self.end_headers()
                    self.wfile.write(res["bytes_data"])
                else:
                    out = {
                        "b64_json": base64.b64encode(res["bytes_data"]).decode("ascii"),
                        "format": res["format"],
                        "content_type": res["content_type"],
                        "bytes": res["bytes"],
                        "width": res["width"],
                        "height": res["height"],
                    }
                    self._send_json(200, json.dumps(out).encode())
            except Exception as e:
                self._send_json(400, json.dumps({"error": {"message": str(e)}}).encode())
            return
        if path in PROXY_POST_PATHS:
            self._proxy("POST")
            return
        self._send_json(404, b'{"error":{"message":"not found"}}')

    def do_DELETE(self):
        path = self.path.split("?", 1)[0]
        if not self._check_origin():
            return
        if not self._check_auth():
            return
        if path == "/api/history":
            cleared = clear_history()
            self._send_json(200, json.dumps({"cleared": cleared}).encode())
            return
        if path.startswith("/api/models/profiles/"):
            pid = path[len("/api/models/profiles/"):]
            try:
                deleted = delete_custom_profile(pid)
                if not deleted:
                    self._send_json(404, b'{"error":{"message":"custom profile not found"}}')
                    return
                with lock:
                    if current_profile == pid and child_alive() and in_flight == 0:
                        stop_child()
                self._send_json(200, json.dumps(status_payload()).encode())
            except ValueError as e:
                self._send_json(400, json.dumps({"error": {"message": str(e)}}).encode())
            return
        if path.startswith("/api/presets/"):
            preset_id = path[len("/api/presets/"):]
            if delete_preset(preset_id):
                self._send_json(200, json.dumps({"deleted": preset_id}).encode())
            else:
                self._send_json(404, b'{"error":{"message":"preset not found"}}')
            return
        if path.startswith("/api/history/"):
            item_id = path[len("/api/history/"):]
            if delete_history_item(item_id):
                self._send_json(200, json.dumps({"deleted": item_id}).encode())
            else:
                self._send_json(404, b'{"error":{"message":"item not found"}}')
            return
        self._send_json(404, b'{"error":{"message":"not found"}}')

    def log_message(self, fmt, *args):
        pass


_REAL_ACQUIRE_CHILD = _acquire_child
_REAL_ENSURE_CHILD = ensure_child


def _handle_term(signum, frame):
    stop_child()
    sys.exit(0)


if __name__ == "__main__":
    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
    signal.signal(signal.SIGTERM, _handle_term)
    signal.signal(signal.SIGINT, _handle_term)
    threading.Thread(target=reaper, daemon=True).start()
    if not _is_loopback_host(PROXY_HOST) and not API_KEY:
        log(f"WARNING: listening on {PROXY_HOST}:{PROXY_PORT} without SD_API_KEY — anyone on the network can generate images or delete history")
    log(f"sd-proxy listening on {PROXY_HOST}:{PROXY_PORT}, idle timeout {IDLE_TIMEOUT}s")
    ThreadingHTTPServer((PROXY_HOST, PROXY_PORT), Handler).serve_forever()
