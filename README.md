# Visus

On-demand local image generation for the Bifrost gateway, on the Mac mini.
(Sibling of [Sonus](https://github.com/guptasanchit90/sonus) for audio —
Latin *visus* = sight.)

Visus exists because Ollama removed its image-generation runner in
v0.32.6 (Aug 2026): the FLUX.2-klein models still list in Ollama, but every
API/CLI call fails with *"image generation models are not currently
supported"*. Visus runs the same model family via stable-diffusion.cpp
instead, behind a tiny proxy that keeps the mini at ~15 MB when idle.

**No daemon, no autostart.** Visus runs only while you keep it started
with `start.sh`; `stop.sh` kills it and frees all memory. A reboot leaves
it stopped until you start it again.

## Install

Download `visus` from the
[latest release](https://github.com/guptasanchit90/visus/releases/latest):
`visus-macos-arm64.tar.gz`, `visus-linux-x86_64.tar.gz` or
`visus-windows-x86_64.zip`, plus `SHA256SUMS`, the installers and the
licence files. Binaries are unsigned: macOS Gatekeeper and Windows SmartScreen
may warn on first run. Or use the installer, which downloads the right archive,
checks it against `SHA256SUMS` and builds `sd-server` with `visus build-engine`.
No sudo or admin rights; model weights are not downloaded.

```
# macOS / Linux
curl -fsSL https://github.com/guptasanchit90/visus/releases/latest/download/install.sh | sh
# or, from a checkout:  ./install.sh [--version X] [--no-build] [--prefix DIR]

# Windows (PowerShell)
irm https://github.com/guptasanchit90/visus/releases/latest/download/install.ps1 -OutFile install.ps1
.\install.ps1 [-Version X] [-NoBuild] [-Prefix DIR]
```

What is installed where:

- Executable: `~/.local/bin/visus` (Windows: `%LOCALAPPDATA%\Visus\bin\visus.exe`);
  change with `--prefix`. A PATH hint is printed; rc files and the registry are never edited.
- Data folder (logs, models, generated images, `sd-server`): macOS
  `~/Library/Application Support/Visus`, Linux `~/.local/share/visus`,
  Windows `%LOCALAPPDATA%\Visus`. `VISUS_HOME` overrides it.
- Re-running the installer upgrades the executable and rebuilds the engine;
  `models/`, `generated/` and `logs/` are never touched.
- Engine: `--no-build` skips the build. A build needs a C++ compiler and CMake,
  which the installer does not install (it shows what is missing); Visus stays
  installed and `visus build-engine` can be re-run at any time.
- Models: put the files listed under Layout in `<data folder>/models/`
  (the installer ends by listing what is missing).
- `VISUS_RELEASE_BASE` overrides the download base URL (mirrors, tests).

Start it with `visus start`, check it with `visus status`, stop it with
`visus stop` (see Operations). The `visus` commands arrive with #14/#15;
until then use the scripts below.

## How it fits together

```
n8n workflow ──► Bifrost ──► sd-proxy :3921 ──► sd-server :3922 (on demand)
                              (this folder)      stable-diffusion.cpp, Metal GPU
```

- **Bifrost provider `visus`** (custom, OpenAI type, keyless):
  base URL `http://192.168.1.50:3921`. Models: `sd-cpp-local` (default),
  `sd-zimage`, `sd-flux3` — add the extra two to the Bifrost config to use
  them. From n8n, the model strings are **`visus/sd-cpp-local`**,
  **`visus/sd-zimage`**, **`visus/sd-flux3`**. Only one model is loaded at
  a time; requesting a different one respawns sd-server with that profile.
- **`sd-proxy.py`** listens on 3921. On the first request it spawns
  `sd-server` on 127.0.0.1:3922; it stops sd-server after
  `SD_IDLE_TIMEOUT` (60s, set in `start.sh`) without a request.
  Idle footprint: proxy only, ~15 MB. While generating: ~6 GB.
- **Browser UI**: open `http://192.168.1.50:3921/` (served by the proxy from
  `ui.html`) for live status (loaded profile, engine memory, in-flight count;
  also at `/api/status`) and to generate one prompt with several models
  sequentially, each result annotated with start time, duration, steps,
  seed, and peak engine memory. A seed set in a model's Settings gives its
  variations seed, seed+1, and so on.
- **`sd-server`** is stable-diffusion.cpp (prebuilt macOS arm64, Metal),
  started with the loaded profile's steps (4 / 8 / 16) and `--cfg-scale 1.0`
  — critical flags: the recipe default is 20 steps × CFG 7, which takes
  ~140s for a 512² image instead of ~16s.

## Layout

Paths below are relative to the data folder (the repository folder when run
from a checkout without `VISUS_HOME`; see Install for the per-user default).

```
bin/          sd-server, sd-cli, libs (stable-diffusion.cpp release)
models/
├── diffusion_models/flux-2-klein-4b-Q8_0.gguf   4.0 GiB (leejet/FLUX.2-klein-4B-GGUF)
│                  ├─ z_image_turbo-Q8_0.gguf    6.1 GiB (leejet/Z-Image-Turbo-GGUF)
│                  └─ flux3-image-klein-Q8_0.gguf 5.7 GiB (leejet/flux-3-image-klein-GGUF)
├── text_encoders/Qwen3-4B-Q4_K_M.gguf           2.3 GiB (unsloth/Qwen3-4B-GGUF)
│                  ├─ Qwen3-4B-Instruct-2507-Q4_K_M.gguf 2.3 GiB (unsloth; Z-Image)
│                  └─ Qwen3VL-4B-Instruct-Q4_K_M.gguf 2.3 GiB (Qwen; FLUX.3)
├── vae/ae.safetensors                           0.32 GiB (Comfy-Org/Flux-2-Klein-4B;
│                       FLUX.2 VAE — Klein 4B and FLUX.3)
└──     ae_flux.safetensors                      0.32 GiB (Comfy-Org/Z-Image-Turbo;
                        FLUX.1 VAE — Z-Image)
logs/         sd-proxy.log (spawn/stop events), sd-server.log (engine)
sd-proxy.py   on-demand proxy (source of truth for model paths/flags)
ui.html       browser UI served by the proxy at / (status + generate)
start.sh      start the proxy in the background   (visus start)
stop.sh       stop proxy + sd-server, free memory now   (visus stop)
status.sh     processes, ports, models, recent events (--probe to curl)   (visus status)
```

Everything resolves paths relative to its own folder, so this folder can
be moved freely with a plain `mv` — no config edits anywhere (Bifrost
talks to port 3921 only).

Models (all step-distilled, CFG 1.0, one loaded at a time):
`sd-cpp-local` = FLUX.2-klein-4B, 4 steps, Apache-2.0 — measured 512² ≈ 16s
warm / ~32s cold, 1024² ≈ 65–72s (via Bifrost). `sd-zimage` = Z-Image Turbo
6B, 8 steps, Apache-2.0, stronger text rendering/photorealism. `sd-flux3` =
FLUX.3 Image Klein 5.6B, 16 steps, FLUX Kommunity License (restricted —
unlike the two Apache-2.0 models, check terms before commercial use).
Measured cold via sd-cli at 512²: Z-Image ≈55s / 7.3 GB peak RSS, FLUX.3
≈65s / 6.7 GB peak RSS; warm sampling estimated ≈39s / ≈55s respectively.
Q8_0 quants used throughout (faster per step than Q4 at 512² on the M4).

## Operations

With the installed executable (any system):

```sh
visus start                     # start proxy in background
visus stop                      # stop proxy + sd-server, free memory
visus status                    # what's running, memory, ports
visus build-engine              # (re)build sd-server into <data folder>/bin
```

Logs are in `<data folder>/logs/`. From a checkout on the Mac mini the scripts
do the same:

```sh
./start.sh                      # start proxy in background (nohup)
./stop.sh                       # stop proxy + sd-server, free memory
./status.sh                     # what's running, memory, ports
./status.sh --probe             # also curl /v1/models (spawns sd-server)

tail -f logs/sd-proxy.log       # spawn / idle-stop events
tail -f logs/sd-server.log      # engine, sampling progress
curl -s http://127.0.0.1:3921/v1/models
```

The proxy (via nohup) survives the terminal closing, but not a reboot —
restart it with `start.sh` when needed. There is deliberately no
autostart.

Before batch generation, unload LLMs sharing the mini's 16 GB unified
memory (`ollama ps` → `ollama stop <model>`, quit LM Studio jobs) —
concurrent residents make generation swap and crawl.

Tuning knobs:

- Idle timeout: `SD_IDLE_TIMEOUT` (seconds; default 60 in both
  `start.sh` and the proxy itself).
- Steps/CFG/model files: the `PROFILES` dict at the top of `sd-proxy.py`
  (one entry per Bifrost model name; requesting a different model than the
  loaded one stops sd-server and respawns it with that profile).
- Stop button (web UI): cancels the remaining images of a running batch.
  Finished images stay in the card and in history. Stop only abandons the
  browser request; sd-server may finish the current image before going idle,
  and `SD_IDLE_TIMEOUT` still applies.

## Troubleshooting

- **`cannot load component from .../ae.safetensors`** — the VAE download
  is a ~136-byte Hugging Face 401 error page: the Black Forest Labs repo
  is gated. Use the Comfy-Org mirror URL in the layout table above and
  verify `ls -lh` shows ~336 MB.
- **Generation takes ~140s at 512²** — `--steps 4 --cfg-scale 1.0` got
  lost (recipe default is 20 steps / CFG 7). Check `sd-proxy.py` CMD and
  `sampling started: steps=` in `logs/sd-server.log`.
- **Connection refused on 3921** — Visus isn't running: `./start.sh`
  (check `logs/sd-proxy.log` if it exits immediately).
- **Binary won't run (dyld errors)** — prebuilt needs a recent macOS;
  build from source: `cmake -B build -DSD_METAL=ON -DCMAKE_BUILD_TYPE=Release`
  in a stable-diffusion.cpp checkout, copy `build/bin/sd-server` to `bin/`.
- **macOS firewall prompt** for `sd-server` — click Allow (LAN-only is fine;
  sd-server itself should stay bound via the proxy pattern above, never
  exposed beyond the LAN).

## Related

- Bifrost config snapshot: `vol_bifrost/data/config.json`, regenerated by
  `python3 vol_bifrost/generate_bifrost_config.py` from the Software dir.
- Pre-Visus fallback (broken): Ollama `x/flux2-klein` on the mini — see
  Ollama ≥0.32.6 removal note at the top.
