#!/bin/sh
# Start Visus proxy in the background (no autostart, no launchd).
# The proxy spawns sd-server on demand and stops it after
# SD_IDLE_TIMEOUT seconds without a request (default 60s).
# Run from anywhere; all paths are relative to this script's folder.
# Single instance: refuses to start if port 3921 is already in use.
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$DIR/logs"

# Atomic lock so two start.sh runs racing each other can't both spawn.
LOCK="$DIR/logs/.start.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "visus: start.sh already in progress - aborting" >&2
  exit 1
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT INT TERM

if existing=$(lsof -ti tcp:3921 2>/dev/null); then
  echo "visus: port 3921 already in use (pid $existing) - refusing to start a second instance" >&2
  echo "stop with: $DIR/stop.sh"
  exit 1
fi

SD_IDLE_TIMEOUT=${SD_IDLE_TIMEOUT:-60} nohup /usr/bin/python3 "$DIR/sd-proxy.py" \
  > "$DIR/logs/sd-proxy.log" 2>&1 < /dev/null &
pid=$!

# Confirm the proxy actually bound 3921 before claiming success.
n=0
while [ $n -lt 10 ]; do
  [ "$(lsof -ti tcp:3921 2>/dev/null)" = "$pid" ] && break
  sleep 0.5
  n=$((n + 1))
done
if [ "$(lsof -ti tcp:3921 2>/dev/null)" != "$pid" ]; then
  echo "visus proxy failed to start - check: $DIR/logs/sd-proxy.log" >&2
  exit 1
fi
echo "visus proxy started (pid $pid), log: $DIR/logs/sd-proxy.log"
echo "stop with: $DIR/stop.sh"
