# Visus

[![Website](https://img.shields.io/badge/website-visus.sanchitgupta.com-58a6ff)](https://visus.sanchitgupta.com/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

On-demand local image generation via [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp),
behind a tiny Python stdlib proxy (~15 MB idle) with an OpenAI-compatible API,
built-in browser studio, and MCP server.
(Sibling of [Sonus](https://github.com/CodeWith-Sanchit/sonus) for audio —
Latin *visus* = sight.)

**No daemon, no autostart.** Visus runs only while you keep it started
with `./start.sh` (or `python3 visus.py start`); `./stop.sh` kills it and
frees all memory. A reboot leaves it stopped until you start it again.

## Quick start

```sh
git clone https://github.com/CodeWith-Sanchit/Visus.git
cd Visus

# 1. Build stable-diffusion.cpp (sd-server) for your OS and GPU
python3 installer/build_sd_cpp.py

# 2. Download the default model (sd-cpp-local, ~6.6 GiB)
python3 installer/download_models.py --model sd-cpp-local

# 3. Start the proxy (listens on 0.0.0.0:3921 for LAN access)
./start.sh

# 4. Generate an image
curl -s http://127.0.0.1:3921/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "sd-cpp-local",
    "prompt": "A ceramic espresso cup on warm slate, studio morning light",
    "size": "512x512"
  }' | python3 -c "import sys,json,base64; open('out.png','wb').write(base64.b64decode(json.load(sys.stdin)['data'][0]['b64_json']))"
```

Open `http://127.0.0.1:3921/` in your browser for the Visus Studio UI.
On Windows, run `python visus.py start|stop|status` instead of `./start.sh`.

To download another model (or all three):

```sh
python3 installer/download_models.py --model sd-zimage
python3 installer/download_models.py --model sd-flux3
python3 installer/download_models.py --model all
```

Pass `--dry-run` to preview files, sizes, licenses, and free disk space before downloading.

## How it works

```
Client / Studio UI / MCP ──► sd-proxy.py (:3921) ──► sd-server (127.0.0.1:3922, on demand)
                                (Python stdlib)         stable-diffusion.cpp
```

- **`sd-proxy.py`** listens on `0.0.0.0:3921` by default (LAN-accessible). On the first
  generation request it spawns `sd-server` on `127.0.0.1:3922`; it stops
  `sd-server` after `SD_IDLE_TIMEOUT` seconds (default `60`) without a request.
  Idle footprint: proxy only, ~15 MB. While generating: ~6 GB.
- **Safe model switching:** only one model is loaded at a time. A request for
  a different model waits for active requests on the current model to finish
  before switching (with FIFO queueing to prevent starvation and a wait timeout
  returning `503`). `GET /v1/models` is answered locally from `PROFILES`
  without starting `sd-server`, and unknown routes return `404`.
- **Browser UI (`/`):** served from `ui.html` for live status (`/api/status`),
  multi-model sequential generation, img2img/edits, history, presets, and
  export/upscale tools.
- **MCP server (`/mcp` or `python3 mcp_server.py`):** zero-dependency
  JSON-RPC 2.0 server exposing 10 tools for generation, editing, post-processing,
  history management, and unloading.

## Configuration & security

| Env var | Default | Description |
| --- | --- | --- |
| `SD_HOST` | `0.0.0.0` | Bind address. Defaults to `0.0.0.0` for LAN access; set `SD_HOST=127.0.0.1` to restrict to localhost. |
| `SD_PORT` | `3921` | Proxy listen port. |
| `SD_CHILD_PORT` | `3922` | Internal `sd-server` port on `127.0.0.1`. |
| `SD_API_KEY` | *(unset)* | Optional Bearer token required on `/api/*`, `/v1/*`, `/sdapi/*`, and `/mcp` (`Authorization: Bearer <key>`, constant-time compare). The proxy logs a warning if listening beyond localhost without a key. |
| `SD_IDLE_TIMEOUT` | `60` | Seconds of inactivity before stopping `sd-server`. |
| `SD_WAIT_TIMEOUT` | `180` | Max seconds a request waits for a model switch or startup before returning `503`. |
| `SD_STARTUP_TIMEOUT` | `120` | Max seconds to wait for `sd-server` to become ready. |
| `SD_MAX_BODY_BYTES` | `52428800` | Max request body size (50 MiB; returns `413` above it). |
| `SD_FLUX3_TEXT_ENCODER` | `Qwen3VL-4B-Instruct-Q4_K_M.gguf` | Override the FLUX.3 text encoder filename (relative to `models/text_encoders/`) or absolute path. |
| `SD_SERVER_PATH` | *(auto)* | Override path to the `sd-server` binary. |

State-changing requests (`POST`, `DELETE`) with a mismatched or `null` `Origin`
header are rejected with `403`.

## Layout

```
bin/          sd-server, sd-cli, libs (built by installer/build_sd_cpp.py)
models/
├── diffusion_models/flux-2-klein-4b-Q8_0.gguf         4.0 GiB (leejet/FLUX.2-klein-4B-GGUF)
│                  ├─ z_image_turbo-Q8_0.gguf          6.1 GiB (leejet/Z-Image-Turbo-GGUF)
│                  └─ flux3-image-klein-Q8_0.gguf      5.7 GiB (leejet/flux-3-image-klein-GGUF)
├── text_encoders/Qwen3-4B-Q4_K_M.gguf                 2.3 GiB (unsloth/Qwen3-4B-GGUF)
│                  ├─ Qwen3-4B-Instruct-2507-Q4_K_M.gguf 2.3 GiB (unsloth; Z-Image)
│                  └─ Qwen3VL-4B-Instruct-Q4_K_M.gguf  2.3 GiB (Qwen; FLUX.3)
├── vae/ae.safetensors                                 0.32 GiB (Comfy-Org/Flux-2-Klein-4B mirror)
└──     ae_flux.safetensors                            0.32 GiB (Comfy-Org/z_image_turbo mirror)
logs/         sd-proxy.log (spawn/stop events), sd-server.log (engine)
installer/    build_sd_cpp.py, download_models.py
sd-proxy.py   on-demand proxy (source of truth for model paths/flags)
mcp_server.py zero-dependency MCP server (stdio + /mcp)
ui.html       browser UI served by the proxy at /
visus.py      cross-platform start|stop|status [--probe] (stdlib only)
start.sh      wrapper: exec python3 visus.py start
stop.sh       wrapper: stop proxy + sd-server, free memory now
status.sh     wrapper: processes, ports, models, recent events (--probe)
```

Models (all step-distilled, CFG 1.0, one loaded at a time):
- **`sd-cpp-local`** — FLUX.2 Klein 4B, 4 steps, Apache-2.0. Measured 512² ≈ 16s warm / ~32s cold, 1024² ≈ 65–72s.
- **`sd-zimage`** — Z-Image Turbo 6B, 8 steps, Apache-2.0. Stronger text rendering and photorealism.
- **`sd-flux3`** — FLUX.3 Image Klein 5.6B, 16 steps, FLUX Kommunity License (restricted — check terms before commercial use).

## Operations

```sh
./start.sh                      # start proxy in background (detached)
./stop.sh                       # stop proxy + sd-server, free memory
./status.sh                     # what's running, memory, ports
./status.sh --probe             # check GET /v1/models (does not spawn sd-server)

python3 visus.py start|stop|status [--probe]   # same thing, also on Windows

tail -f logs/sd-proxy.log       # spawn / idle-stop events
tail -f logs/sd-server.log      # engine, sampling progress
curl -s http://127.0.0.1:3921/v1/models
```

Everything resolves paths relative to its own folder, so the folder can be
moved freely without config edits.

## My setup

Visus started as a replacement after Ollama removed its image-generation runner
in v0.32.6 (Aug 2026): the FLUX.2-klein models still list in Ollama, but every
API/CLI call fails with *"image generation models are not currently supported"*.

On my Mac mini (16 GB unified memory), Visus sits behind Bifrost and n8n:

```
n8n workflow ──► Bifrost ──► sd-proxy :3921 ──► sd-server :3922 (on demand)
                              (Mac mini)         stable-diffusion.cpp, Metal GPU
```

- Start with `SD_HOST=0.0.0.0 SD_API_KEY=<secret> ./start.sh` so LAN clients
  such as Bifrost (`http://192.168.1.50:3921`) can reach it.
- Model strings from n8n via Bifrost: `visus/sd-cpp-local`, `visus/sd-zimage`,
  `visus/sd-flux3`.
- Before batch generation on a 16 GB machine, unload resident LLMs
  (`ollama ps` → `ollama stop <model>`, quit LM Studio jobs) so generation
  doesn't swap.
- Measured cold via `sd-cli` at 512² on M4: Z-Image ≈55s / 7.3 GB peak RSS,
  FLUX.3 ≈65s / 6.7 GB peak RSS.

## Troubleshooting

- **`missing model file(s) for ...`** — run the exact command printed in the
  error, e.g. `python3 installer/download_models.py --model sd-cpp-local`.
- **`cannot load component from .../ae.safetensors`** — the Black Forest Labs
  VAE repo is gated (a direct download returns a tiny 401 HTML page). Use
  `installer/download_models.py`, which pulls from the Comfy-Org mirrors and
  rejects HTML/tiny responses. Verify `ls -lh` shows ~336 MB.
- **Generation takes ~140s at 512²** — `--steps 4 --cfg-scale 1.0` got lost
  (recipe default is 20 steps / CFG 7). Check `sd-proxy.py` `PROFILES` and
  `sampling started: steps=` in `logs/sd-server.log`.
- **Connection refused on 3921** — Visus isn't running: `./start.sh`
  (check `logs/sd-proxy.log` if it exits immediately).
- **Binary won't run (dyld errors)** or missing `bin/sd-server` — rebuild for
  this machine: `python3 installer/build_sd_cpp.py`.

## License

Code is licensed under the [MIT License](LICENSE) (Copyright © 2026 Sanchit Gupta).
Model weights are downloaded separately and carry their own licenses — see
[LICENSE](LICENSE) for details. FLUX.3 Image Klein uses the FLUX Kommunity
License, which has commercial-use restrictions.
