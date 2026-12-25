#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p logs data

TODAY="$(TZ=Asia/Kolkata date +%F)"
PID_FILE="logs/collector.pid"
LOG_FILE="logs/${TODAY}.log"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "[$(TZ=Asia/Kolkata date '+%F %T %Z')] Collector already running (PID $(cat "$PID_FILE"))." >> "$LOG_FILE"
  exit 0
fi

source .venv/bin/activate

# Non-interactive (cron) passes --no-prompt so missing NEO_TOTP_SECRET fails cleanly instead of hanging.
if [[ -t 0 ]]; then
  python3 collect.py --config config.yaml --auth-only
else
  python3 collect.py --config config.yaml --auth-only --no-prompt >> "$LOG_FILE" 2>&1
fi

nohup python3 collect.py --config config.yaml --no-prompt >> "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
echo "[$(TZ=Asia/Kolkata date '+%F %T %Z')] Started collector v2 (PID $!), logging to $LOG_FILE"
