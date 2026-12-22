#!/bin/sh
# Visus status: processes, ports, models, recent events.
# Read-only by default (does NOT spawn sd-server). Pass --probe to also
# curl /v1/models through the proxy, which spawns sd-server if idle.
# No launchd: Visus runs only while started via start.sh.
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

hr() { printf '%s\n' "--- $1 ---"; }

hr "processes (pid %mem rss)"
ps aux | grep -E "[s]d-proxy.py|[b]in/sd-server" | awk '{cmd=$11; for(i=12;i<=NF;i++) cmd=cmd" "$i; printf "%s  %s%%  %.0fMB  %s\n", $2, $4, $6/1024, cmd}'

hr "ports"
for p in 3921 3922; do
  if lsof -i :$p -P -n 2>/dev/null | grep -q LISTEN; then
    echo ":$p LISTENING"
  else
    echo ":$p -"
  fi
done

hr "models"
du -sh "$DIR"/models/* 2>/dev/null | awk '{s=$1; sub(/^[[:space:]]*[^[:space:]]+[[:space:]]+/, ""); print $0"  "s}'

hr "last proxy events"
tail -3 "$DIR/logs/sd-proxy.log" 2>/dev/null

if [ "$1" = "--probe" ]; then
  hr "probe GET /v1/models (spawns sd-server if idle)"
  curl -s --max-time 60 http://127.0.0.1:3921/v1/models || echo "probe failed"
  echo
fi
