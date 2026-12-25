#!/bin/sh
# Install the Visus executable from GitHub Releases and build the engine.
#
#   ./install.sh [--version X] [--no-build] [--prefix DIR]
#
# No sudo needed: installs to <prefix>/bin/visus (default ~/.local) and uses
# the per-user data folder. Never touches models/, generated/ or logs/.
# Environment: VISUS_RELEASE_BASE overrides the download base URL (mirrors,
# tests); VISUS_HOME overrides the data folder.
set -eu

REPO="${VISUS_REPO:-guptasanchit90/visus}"
VERSION=""
BUILD=1
PREFIX="${HOME}/.local"

die() {
    echo "error: $*" >&2
    exit 1
}

usage() {
    cat <<USAGE
Usage: install.sh [--version VERSION] [--no-build] [--prefix DIR]

  --version VERSION  install this release (default: latest)
  --no-build         do not build the engine (sd-server)
  --prefix DIR       install to DIR/bin/visus (default: ~/.local)
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --version)
            [ $# -ge 2 ] || die "--version needs a value"
            VERSION="$2"
            shift 2
            ;;
        --version=*)
            VERSION="${1#--version=}"
            shift
            ;;
        --no-build)
            BUILD=0
            shift
            ;;
        --prefix)
            [ $# -ge 2 ] || die "--prefix needs a value"
            PREFIX="$2"
            shift 2
            ;;
        --prefix=*)
            PREFIX="${1#--prefix=}"
            shift
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            die "unknown option: $1"
            ;;
    esac
done

# --- platform -> visus-<os>-<arch> -------------------------------------------
case "$(uname -s)" in
    Darwin) OS=macos ;;
    Linux) OS=linux ;;
    *) die "unsupported operating system: $(uname -s) (use install.ps1 on Windows)" ;;
esac
case "$(uname -m)" in
    arm64 | aarch64) ARCH=arm64 ;;
    x86_64 | amd64) ARCH=x86_64 ;;
    *) die "unsupported CPU architecture: $(uname -m)" ;;
esac
ASSET="visus-${OS}-${ARCH}.tar.gz"

# --- where to download from ---------------------------------------------------
if [ -n "${VISUS_RELEASE_BASE:-}" ]; then
    BASE="${VISUS_RELEASE_BASE%/}"
elif [ -n "$VERSION" ]; then
    case "$VERSION" in
        v*) TAG="$VERSION" ;;
        *) TAG="v$VERSION" ;;
    esac
    BASE="https://github.com/${REPO}/releases/download/${TAG}"
else
    BASE="https://github.com/${REPO}/releases/latest/download"
fi

# --- per-user data folder (same rules as data_dir() in the frozen app) --------
if [ -n "${VISUS_HOME:-}" ]; then
    DATA="$VISUS_HOME"
elif [ "$OS" = macos ]; then
    DATA="${HOME}/Library/Application Support/Visus"
else
    DATA="${HOME}/.local/share/visus"
fi

fetch() { # fetch URL DEST
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL -o "$2" "$1"
    elif command -v wget >/dev/null 2>&1; then
        wget -q -O "$2" "$1"
    else
        die "need curl or wget to download Visus"
    fi
}

sha256_of() { # sha256_of FILE
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        die "need sha256sum or shasum to verify the download"
    fi
}

TMP="$(mktemp -d "${TMPDIR:-/tmp}/visus-install.XXXXXX")"
cleanup() {
    rm -rf "$TMP"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

echo "Downloading ${ASSET} from ${BASE}"
fetch "${BASE}/${ASSET}" "${TMP}/${ASSET}" || die "could not download ${BASE}/${ASSET}"
fetch "${BASE}/SHA256SUMS" "${TMP}/SHA256SUMS" || die "could not download ${BASE}/SHA256SUMS"

# --- verify (by file name; a missing entry aborts) -----------------------------
EXPECTED="$(tr -d '\r' <"${TMP}/SHA256SUMS" | awk -v f="$ASSET" '{n=$2; sub(/^\*/, "", n); if (n == f) {print tolower($1); exit}}')"
if [ -z "$EXPECTED" ]; then
    rm -f "${TMP}/${ASSET}"
    die "SHA256SUMS has no entry for ${ASSET}; download deleted, nothing installed"
fi
ACTUAL="$(sha256_of "${TMP}/${ASSET}" | tr 'A-F' 'a-f')"
if [ "$ACTUAL" != "$EXPECTED" ]; then
    rm -f "${TMP}/${ASSET}"
    die "checksum mismatch for ${ASSET} (expected ${EXPECTED}, got ${ACTUAL}); download deleted, nothing installed"
fi
echo "Checksum OK"

# --- extract and install -------------------------------------------------------
mkdir -p "${TMP}/x"
tar -xzf "${TMP}/${ASSET}" -C "${TMP}/x" || die "could not extract ${ASSET}"
NEW="$(find "${TMP}/x" -type f -name visus | head -n 1)"
[ -n "$NEW" ] || die "archive ${ASSET} does not contain a 'visus' executable"

BIN_DIR="${PREFIX}/bin"
mkdir -p "$BIN_DIR" "${DATA}/bin" "${DATA}/models"
cp "$NEW" "${BIN_DIR}/.visus.new.$$"
chmod 755 "${BIN_DIR}/.visus.new.$$"
mv -f "${BIN_DIR}/.visus.new.$$" "${BIN_DIR}/visus"
echo "Installed ${BIN_DIR}/visus"

# --- engine ---------------------------------------------------------------------
BUILD_FAILED=0
if [ "$BUILD" -eq 1 ]; then
    echo "Building the engine (sd-server) ..."
    if ! VISUS_HOME="$DATA" "${BIN_DIR}/visus" build-engine; then
        BUILD_FAILED=1
    fi
else
    echo "Skipping the engine build (--no-build); run 'visus build-engine' later."
fi

# --- summary ---------------------------------------------------------------------
cat <<SUMMARY

Visus is installed.
  Executable:  ${BIN_DIR}/visus
  Data folder: ${DATA}
SUMMARY
case ":${PATH}:" in
    *":${BIN_DIR}:"*) ;;
    *) echo "  Add it to your PATH:  export PATH=\"${BIN_DIR}:\$PATH\"" ;;
esac
cat <<SUMMARY

Model files expected under ${DATA}/models/ (not downloaded by this script):
  diffusion_models/flux-2-klein-4b-Q8_0.gguf          leejet/FLUX.2-klein-4B-GGUF
  diffusion_models/z_image_turbo-Q8_0.gguf            leejet/Z-Image-Turbo-GGUF
  diffusion_models/flux3-image-klein-Q8_0.gguf        leejet/flux-3-image-klein-GGUF
  text_encoders/Qwen3-4B-Q4_K_M.gguf                  unsloth/Qwen3-4B-GGUF
  text_encoders/Qwen3-4B-Instruct-2507-Q4_K_M.gguf    unsloth (Z-Image)
  text_encoders/Qwen3VL-4B-Instruct-Q4_K_M.gguf       Qwen (FLUX.3)
  vae/ae.safetensors                                  Comfy-Org/Flux-2-Klein-4B
  vae/ae_flux.safetensors                             Comfy-Org/Z-Image-Turbo

Then start it with:  visus start
SUMMARY

if [ "$BUILD_FAILED" -eq 1 ]; then
    echo >&2
    echo "error: the engine build failed (see the output above). Visus stays installed;" >&2
    echo "fix what it reported (compiler, CMake) and run 'visus build-engine' again." >&2
    exit 1
fi
