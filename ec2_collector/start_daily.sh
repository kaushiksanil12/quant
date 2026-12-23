#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p logs data

TODAY="$(TZ=Asia/Kolkata date +%F)"
PID_FILE="logs/collector.pid"
LOG_FILE="logs/${TODAY}.log"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Collector already running (PID $(cat "$PID_FILE"))."
  exit 0
fi

# Authenticate in foreground only if ./data/kotak_session.json is missing or expired.
# Kotak Neo JWTs expire daily, so the first run of each trading day asks for a 6-digit TOTP.
source .venv/bin/activate
python3 collect.py --config config.yaml --auth-only
nohup python3 collect.py --config config.yaml --no-prompt >> "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
echo "Started collector (PID $!), logging to $LOG_FILE"
