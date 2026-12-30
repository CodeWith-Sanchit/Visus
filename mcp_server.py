#!/usr/bin/env python3
"""MCP (Model Context Protocol) server for Visus.

Supports two transports with zero external dependencies:
  1. Stdio:  /usr/bin/python3 mcp_server.py
  2. HTTP:   Mounted at POST /mcp inside sd-proxy.py (e.g. http://mac.mini:3921/mcp)

Set VISUS_URL (default http://127.0.0.1:3921) when running stdio against a
running proxy.
"""
import base64
import json
import os
import sys
import urllib.error
import urllib.request
import uuid

DEFAULT_VISUS_URL = os.environ.get("VISUS_URL", "http://127.0.0.1:3921").rstrip("/")
DEFAULT_API_KEY = os.environ.get("SD_API_KEY") or os.environ.get("VISUS_API_KEY") or ""
PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
    {
        "name": "visus_status",
        "description": "Get Visus proxy status, active sd-server profile, memory usage, and available models.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "visus_unload",
        "description": "Stop sd-server immediately to free model RAM/VRAM while keeping the lightweight Visus proxy running.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "force": {"type": "boolean", "default": False, "description": "Stop even if a generation request is in flight."},
            },
        },
    },
    {
        "name": "visus_generate_image",
        "description": "Generate an image from a text prompt using FLUX.2 Klein 4B (sd-cpp-local), Z-Image Turbo (sd-zimage), or FLUX.3 Image Klein (sd-flux3).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Text prompt describing the image."},
                "model": {
                    "type": "string",
                    "enum": ["sd-cpp-local", "sd-zimage", "sd-flux3"],
                    "default": "sd-cpp-local",
                    "description": "Model profile: sd-cpp-local (FLUX.2 Klein 4B), sd-zimage (Z-Image Turbo), sd-flux3 (FLUX.3 Image Klein).",
                },
                "size": {"type": "string", "default": "512x512", "description": "Dimensions as WxH, e.g. 512x512, 1024x768, 1024x576."},
                "steps": {"type": "integer", "minimum": 1, "maximum": 100},
                "cfg_scale": {"type": "number", "minimum": 0, "maximum": 30},
                "seed": {"type": "integer"},
                "sampling_method": {"type": "string"},
                "scheduler": {"type": "string"},
                "negative_prompt": {"type": "string"},
                "save_to_path": {"type": "string", "description": "Optional local file path to write the generated PNG."},
                "save_to_history": {"type": "boolean", "default": True, "description": "Persist the image and metadata in Visus history."},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "visus_img2img",
        "description": "Transform an input image guided by a prompt and denoising_strength (supported by all 3 models). Lower strength (0.35-0.55) preserves more of the input image.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "image_path": {"type": "string", "description": "Local path to the input image."},
                "b64_json": {"type": "string", "description": "Base64-encoded input image (alternative to image_path)."},
                "image_url": {"type": "string", "description": "Visus history image URL, e.g. /api/history/img/... (alternative to image_path)."},
                "model": {"type": "string", "enum": ["sd-cpp-local", "sd-zimage", "sd-flux3"], "default": "sd-cpp-local"},
                "denoising_strength": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5},
                "size": {"type": "string", "default": "512x512"},
                "steps": {"type": "integer", "minimum": 1, "maximum": 100},
                "cfg_scale": {"type": "number", "minimum": 0, "maximum": 30},
                "seed": {"type": "integer"},
                "sampling_method": {"type": "string"},
                "scheduler": {"type": "string"},
                "negative_prompt": {"type": "string"},
                "save_to_path": {"type": "string"},
                "save_to_history": {"type": "boolean", "default": True},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "visus_edit_image",
        "description": "Reference-conditioned image editing (FLUX.2 Klein 4B and FLUX.3 Image Klein only; Z-Image Turbo does not support reference-edit mode).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "image_path": {"type": "string"},
                "b64_json": {"type": "string"},
                "image_url": {"type": "string"},
                "model": {"type": "string", "enum": ["sd-cpp-local", "sd-flux3"], "default": "sd-cpp-local"},
                "size": {"type": "string", "default": "512x512"},
                "steps": {"type": "integer", "minimum": 1, "maximum": 100},
                "cfg_scale": {"type": "number", "minimum": 0, "maximum": 30},
                "seed": {"type": "integer"},
                "sampling_method": {"type": "string"},
                "scheduler": {"type": "string"},
                "negative_prompt": {"type": "string"},
                "save_to_path": {"type": "string"},
                "save_to_history": {"type": "boolean", "default": True},
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "visus_postprocess_image",
        "description": "Post-process an image for production: remove background (Apple Vision), local upscale (2x/4x Lanczos + sharpen), resize, convert format (webp/png/jpeg), and strip metadata.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "b64_json": {"type": "string"},
                "image_url": {"type": "string"},
                "format": {"type": "string", "enum": ["webp", "png", "jpeg"], "default": "webp"},
                "quality": {"type": "integer", "minimum": 1, "maximum": 100, "default": 85},
                "upscale": {"type": "integer", "enum": [1, 2, 4], "default": 1},
                "width": {"type": "integer", "minimum": 16, "maximum": 4096},
                "height": {"type": "integer", "minimum": 16, "maximum": 4096},
                "remove_bg": {"type": "boolean", "default": False},
                "sharpen": {"type": "boolean"},
                "strip_metadata": {"type": "boolean", "default": True},
                "save_to_path": {"type": "string", "description": "Optional local file path to write the exported image."},
            },
        },
    },
    {
        "name": "visus_list_history",
        "description": "List persisted generation runs from Visus history.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
            },
        },
    },
    {
        "name": "visus_delete_history",
        "description": "Delete a single saved run by run_id, or clear all saved history.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "Run ID to delete."},
                "clear_all": {"type": "boolean", "default": False, "description": "Set true to delete all saved runs."},
            },
        },
    },
    {
        "name": "visus_prune_history",
        "description": "Prune old runs from Visus history by max_runs, max_age_days, or max_mb.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "max_runs": {"type": "integer", "minimum": 1},
                "max_age_days": {"type": "number", "minimum": 0},
                "max_mb": {"type": "number", "minimum": 0},
            },
        },
    },
    {
        "name": "visus_export_pack",
        "description": "Export a social/prod pack of multiple sizes (default presets: og 1200x630, square 1024x1024, thumb 512x512, story 1080x1920 in WebP).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string"},
                "b64_json": {"type": "string"},
                "image_url": {"type": "string"},
                "presets": {"type": "array", "items": {"type": "string", "enum": ["og", "square", "thumb", "story"]}},
                "remove_bg": {"type": "boolean", "default": False},
                "strip_metadata": {"type": "boolean", "default": True},
                "save_dir": {"type": "string", "description": "Optional directory to write all exported variant files."},
            },
        },
    },
]


def _auth_headers(api_key=None):
    key = DEFAULT_API_KEY if api_key is None else api_key
    return {"Authorization": f"Bearer {key}"} if key else {}


def _http_json(base_url, method, path, payload=None, timeout=900, api_key=None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    headers.update(_auth_headers(api_key))
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err_body}")


def _http_multipart(base_url, path, fields, files, timeout=900, api_key=None):
    boundary = f"----VisusMCP{uuid.uuid4().hex}"
    chunks = []
    for k, v in fields.items():
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
        )
    for k, filename, content_type, data in files:
        chunks.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {content_type}\r\n\r\n".encode() + data + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode())
    body = b"".join(chunks)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    headers.update(_auth_headers(api_key))
    req = urllib.request.Request(
        f"{base_url}{path}",
        data=body,
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {err_body}")


def _load_input_image(base_url, args, api_key=None):
    if args.get("b64_json"):
        b64 = args["b64_json"]
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        return b64, base64.b64decode(b64, validate=True)
    if args.get("image_path"):
        with open(args["image_path"], "rb") as f:
            raw = f.read()
        return base64.b64encode(raw).decode("ascii"), raw
    if args.get("image_url"):
        url = args["image_url"]
        headers = {}
        if url.startswith("/"):
            url = f"{base_url}{url}"
            headers.update(_auth_headers(api_key))
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        return base64.b64encode(raw).decode("ascii"), raw
    raise ValueError("One of image_path, b64_json, or image_url is required")


def _maybe_save_and_record(base_url, args, b64, meta_extra, api_key=None):
    saved_path = None
    if args.get("save_to_path"):
        out_path = os.path.abspath(args["save_to_path"])
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(base64.b64decode(b64))
        saved_path = out_path
    history_info = None
    if args.get("save_to_history", True):
        try:
            history_info = _http_json(base_url, "POST", "/api/history", {**meta_extra, "b64_json": b64}, timeout=30, api_key=api_key)
        except Exception:
            pass
    return saved_path, history_info


def _call_tool(name, args, base_url, api_key=None):
    args = args or {}
    if name == "visus_status":
        status = _http_json(base_url, "GET", "/api/status", timeout=10, api_key=api_key)
        return {"content": [{"type": "text", "text": json.dumps(status, indent=2)}]}

    if name == "visus_unload":
        res = _http_json(base_url, "POST", "/api/unload", {"force": bool(args.get("force", False))}, timeout=15, api_key=api_key)
        return {"content": [{"type": "text", "text": json.dumps(res, indent=2)}]}

    if name == "visus_generate_image":
        model = args.get("model") or "sd-cpp-local"
        size = args.get("size") or "512x512"
        payload = {"model": model, "prompt": args["prompt"], "size": size, "n": 1}
        for k in ("steps", "cfg_scale", "seed", "sampling_method", "scheduler", "negative_prompt"):
            if args.get(k) is not None:
                payload[k] = args[k]
        res = _http_json(base_url, "POST", "/v1/images/generations", payload, api_key=api_key)
        item = (res.get("data") or [{}])[0]
        b64 = item.get("b64_json")
        if not b64:
            raise RuntimeError("sd-server returned no image")
        saved_path, hist = _maybe_save_and_record(base_url, args, b64, {
            "prompt": args["prompt"], "model": model, "size": size,
            "steps": args.get("steps"), "cfg_scale": args.get("cfg_scale"),
            "seed": args.get("seed"), "sampling_method": args.get("sampling_method") or "",
            "scheduler": args.get("scheduler") or "", "negative_prompt": args.get("negative_prompt") or "",
            "generation_info": item.get("generation_info") or "",
        }, api_key=api_key)
        summary = {"model": model, "size": size, "saved_to_path": saved_path, "history": hist}
        return {"content": [
            {"type": "text", "text": json.dumps(summary, indent=2)},
            {"type": "image", "data": b64, "mimeType": "image/png"},
        ]}

    if name == "visus_img2img":
        b64_in, _ = _load_input_image(base_url, args, api_key=api_key)
        model = args.get("model") or "sd-cpp-local"
        size = args.get("size") or "512x512"
        w, h = (int(x) for x in size.split("x", 1))
        strength = args.get("denoising_strength", 0.5)
        payload = {
            "model": model,
            "init_images": [b64_in],
            "prompt": args["prompt"],
            "negative_prompt": args.get("negative_prompt") or "",
            "denoising_strength": strength,
            "cfg_scale": args.get("cfg_scale", 1.0),
            "seed": args.get("seed", -1),
            "width": w,
            "height": h,
        }
        if args.get("steps") is not None:
            payload["steps"] = args["steps"]
        if args.get("sampling_method"):
            payload["sampler_name"] = args["sampling_method"]
        if args.get("scheduler"):
            payload["scheduler"] = args["scheduler"]
        res = _http_json(base_url, "POST", "/sdapi/v1/img2img", payload, api_key=api_key)
        b64 = (res.get("images") or [None])[0]
        if not b64:
            raise RuntimeError("sd-server returned no image")
        saved_path, hist = _maybe_save_and_record(base_url, args, b64, {
            "prompt": args["prompt"], "model": model, "size": size, "strength": strength,
            "ref_b64_json": b64_in, "steps": args.get("steps"),
            "generation_info": res.get("info") if isinstance(res.get("info"), str) else json.dumps(res.get("info") or {}),
        }, api_key=api_key)
        summary = {"model": model, "size": size, "denoising_strength": strength, "saved_to_path": saved_path, "history": hist}
        return {"content": [
            {"type": "text", "text": json.dumps(summary, indent=2)},
            {"type": "image", "data": b64, "mimeType": "image/png"},
        ]}

    if name == "visus_edit_image":
        model = args.get("model") or "sd-cpp-local"
        if model == "sd-zimage":
            raise ValueError("Z-Image Turbo (sd-zimage) does not support reference-edit mode; use visus_img2img instead.")
        b64_in, raw_in = _load_input_image(base_url, args, api_key=api_key)
        size = args.get("size") or "512x512"
        extra = {k: args[k] for k in ("steps", "cfg_scale", "seed", "sampling_method", "scheduler", "negative_prompt") if args.get(k) is not None}
        prompt = f"{args['prompt']}\n<sd_cpp_extra_args>{json.dumps(extra)}</sd_cpp_extra_args>" if extra else args["prompt"]
        res = _http_multipart(
            base_url, "/v1/images/edits",
            {"model": model, "size": size, "n": "1", "prompt": prompt},
            [("image[]", "input.png", "image/png", raw_in)],
            api_key=api_key,
        )
        item = (res.get("data") or [{}])[0]
        b64 = item.get("b64_json")
        if not b64:
            raise RuntimeError("sd-server returned no image")
        saved_path, hist = _maybe_save_and_record(base_url, args, b64, {
            "prompt": args["prompt"], "model": model, "size": size,
            "ref_b64_json": b64_in, "generation_info": item.get("generation_info") or "",
        }, api_key=api_key)
        summary = {"model": model, "size": size, "saved_to_path": saved_path, "history": hist}
        return {"content": [
            {"type": "text", "text": json.dumps(summary, indent=2)},
            {"type": "image", "data": b64, "mimeType": "image/png"},
        ]}

    if name == "visus_postprocess_image":
        b64_in, _ = _load_input_image(base_url, args, api_key=api_key)
        payload = {"b64_json": b64_in}
        for k in ("format", "quality", "upscale", "width", "height", "remove_bg", "sharpen", "strip_metadata"):
            if args.get(k) is not None:
                payload[k] = args[k]
        res = _http_json(base_url, "POST", "/api/postprocess", payload, timeout=120, api_key=api_key)
        b64 = res["b64_json"]
        saved_path = None
        if args.get("save_to_path"):
            out_path = os.path.abspath(args["save_to_path"])
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "wb") as f:
                f.write(base64.b64decode(b64))
            saved_path = out_path
        meta = {k: res[k] for k in ("format", "content_type", "bytes", "width", "height")}
        meta["saved_to_path"] = saved_path
        return {"content": [
            {"type": "text", "text": json.dumps(meta, indent=2)},
            {"type": "image", "data": b64, "mimeType": res["content_type"]},
        ]}

    if name == "visus_list_history":
        data = _http_json(base_url, "GET", "/api/history", timeout=15, api_key=api_key)
        limit = int(args.get("limit") or 20)
        items = (data.get("items") or [])[:limit]
        return {"content": [{"type": "text", "text": json.dumps({"items": items}, indent=2)}]}

    if name == "visus_delete_history":
        if args.get("clear_all"):
            res = _http_json(base_url, "DELETE", "/api/history", timeout=15, api_key=api_key)
        elif args.get("run_id"):
            res = _http_json(base_url, "DELETE", f"/api/history/{args['run_id']}", timeout=15, api_key=api_key)
        else:
            raise ValueError("Provide run_id or clear_all=true")
        return {"content": [{"type": "text", "text": json.dumps(res, indent=2)}]}

    if name == "visus_prune_history":
        payload = {k: args[k] for k in ("max_runs", "max_age_days", "max_mb") if args.get(k) is not None}
        res = _http_json(base_url, "POST", "/api/history/prune", payload, timeout=30, api_key=api_key)
        return {"content": [{"type": "text", "text": json.dumps(res, indent=2)}]}

    if name == "visus_export_pack":
        b64_in, _ = _load_input_image(base_url, args, api_key=api_key)
        payload = {"b64_json": b64_in}
        for k in ("presets", "remove_bg", "strip_metadata"):
            if args.get(k) is not None:
                payload[k] = args[k]
        res = _http_json(base_url, "POST", "/api/export-pack", payload, timeout=120, api_key=api_key)
        variants = res.get("variants") or []
        saved_files = []
        if args.get("save_dir"):
            out_dir = os.path.abspath(args["save_dir"])
            os.makedirs(out_dir, exist_ok=True)
            for v in variants:
                ext = "jpg" if v["format"] == "jpeg" else v["format"]
                p = os.path.join(out_dir, f"{v['name']}.{ext}")
                with open(p, "wb") as f:
                    f.write(base64.b64decode(v["b64_json"]))
                saved_files.append(p)
        summary = [
            {k: v[k] for k in ("name", "format", "width", "height", "bytes")}
            for v in variants
        ]
        return {"content": [{"type": "text", "text": json.dumps({"variants": summary, "saved_files": saved_files}, indent=2)}]}

    raise ValueError(f"Unknown tool: {name}")


def handle_mcp_rpc(msg, base_url=DEFAULT_VISUS_URL, api_key=None):
    """Handle one JSON-RPC 2.0 MCP message; returns response dict or None for notifications."""
    if not isinstance(msg, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
    method = msg.get("method")
    req_id = msg.get("id")
    if req_id is None:
        return None  # JSON-RPC notification
    try:
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "visus", "version": "1.0.0"},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            params = msg.get("params") or {}
            try:
                result = _call_tool(params.get("name"), params.get("arguments"), base_url, api_key=api_key)
            except Exception as e:
                result = {"content": [{"type": "text", "text": str(e)}], "isError": True}
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as e:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": str(e)}}


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_mcp_rpc(msg, DEFAULT_VISUS_URL)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
