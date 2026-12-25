#!/bin/sh
# Thin wrapper: all logic lives in visus.py (cross-platform).
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$DIR/visus.py" status "$@"
