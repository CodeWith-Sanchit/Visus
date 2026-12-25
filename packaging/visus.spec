# PyInstaller spec for the standalone `visus` executable (one file, console app).
# Build with: python3 packaging/build.py
import os

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))


def _p(*parts):
    return os.path.join(ROOT, *parts)


import glob

datas = [
    (_p("sd-proxy.py"), "."),
    (_p("ui.html"), "."),
]
# `visus build-engine` runs this file in-process, so it must be bundled.
_builder = _p("installer", "build_sd_cpp.py")
if os.path.isfile(_builder):
    datas.append((_builder, "installer"))
datas += [(f, "bin") for f in sorted(glob.glob(_p("bin", "*.txt")))]

# mcp_server is imported dynamically by the /mcp handler, and sd-proxy.py is
# loaded by path, so PyInstaller cannot see its imports: list them here.
hiddenimports = [
    "mcp_server",
    "base64", "http.client", "json", "os", "re", "shutil", "signal",
    "subprocess", "sys", "tempfile", "threading", "time", "uuid", "zipfile",
    "email.parser", "email.policy", "http.server",
]

a = Analysis(
    [_p("visus.py")],
    pathex=[ROOT],
    datas=datas,
    hiddenimports=hiddenimports,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="visus",
    console=True,
    upx=False,
)
