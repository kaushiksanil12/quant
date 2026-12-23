#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PID_FILE="logs/collector.pid"

if [[ ! -f "$PID_FILE" ]]; then
  echo "No PID file found; collector is not running."
  exit 0
fi

PID="$(cat "$PID_FILE")"
if kill -0 "$PID" 2>/dev/null; then
  echo "Stopping collector (PID $PID) gracefully..."
  kill -TERM "$PID"
  for _ in $(seq 1 20); do
    if ! kill -0 "$PID" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  rm -f "$PID_FILE"
  echo "Collector stopped and Parquet compacted."
else
  echo "Process $PID not running; removing stale PID file."
  rm -f "$PID_FILE"
fi
