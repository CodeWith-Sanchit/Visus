#!/bin/sh
# Stop Visus: kill the sd-proxy (3921) and any sd-server child (3922).
# No launchd involved. Frees the ~6 GB of model weights immediately.
kill $(lsof -ti tcp:3921) 2>/dev/null
kill $(lsof -ti tcp:3922) 2>/dev/null
sleep 1
if lsof -i :3921 -P -n 2>/dev/null | grep -q LISTEN || lsof -i :3922 -P -n 2>/dev/null | grep -q LISTEN; then
  echo "WARNING: ports 3921/3922 still busy - check: lsof -i :3921 -i :3922"
else
  echo "Visus stopped (proxy + sd-server down, memory freed)"
fi
