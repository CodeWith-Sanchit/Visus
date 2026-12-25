# Packaging

## Building the executable

One `visus` executable (`visus.exe` on Windows) bundles the proxy, the UI, the
MCP server and the licence notices. PyInstaller builds only for the OS it runs
on, so build on each target system.

```
pip install pyinstaller
python3 packaging/build.py
```

The result is `dist/visus` (`dist\visus.exe`). `build/` and `dist/` are ignored by git.
The entry point is `visus.py`; the build stops with an error if it is missing.

### Where data lives

A frozen app must not write beside the executable. Logs, models, generated
images and `sd-server` live in the data folder:

| System  | Default folder                          |
|---------|-----------------------------------------|
| macOS   | `~/Library/Application Support/Visus`   |
| Linux   | `~/.local/share/visus`                  |
| Windows | `%LOCALAPPDATA%\Visus`                  |

Set `VISUS_HOME` to use another folder (also when running from source). From
source without `VISUS_HOME`, data stays in the repository folder as before.

- `sd-server` (and `visus-bg-remove`): `<data folder>/bin/`
- models: `<data folder>/models/`
- generated images: `<data folder>/generated/` (`SD_HISTORY_DIR` still wins)
- logs: `<data folder>/logs/`

Building stable-diffusion.cpp, signing and installers are not covered here.
