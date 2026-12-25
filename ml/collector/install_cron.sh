#!/usr/bin/env bash
set -euo pipefail

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
chmod +x "${BASE_DIR}/start_daily.sh" "${BASE_DIR}/stop_daily.sh" "${BASE_DIR}/upload_to_s3.sh"

MARKER_BEGIN="# BEGIN ec2_collector"
MARKER_END="# END ec2_collector"

EXISTING="$(crontab -l 2>/dev/null || true)"
CLEANED="$(printf '%s\n' "$EXISTING" | awk "/^${MARKER_BEGIN}$/{skip=1;next} /^${MARKER_END}$/{skip=0;next} !skip")"

NEW_BLOCK="$(cat <<EOF
${MARKER_BEGIN}
CRON_TZ=Asia/Kolkata
# Start Kotak Neo L8 v2 collector at 09:10 IST Mon-Fri (auto-TOTP via NEO_TOTP_SECRET)
10 9 * * 1-5 ${BASE_DIR}/start_daily.sh
# Safety-net graceful stop at 15:47 IST Mon-Fri (collect.py also self-stops & writes quality_report.json)
47 15 * * 1-5 ${BASE_DIR}/stop_daily.sh
# Upload verified daily Parquet outputs to private S3 at 16:05 IST Mon-Fri (no-op if QUAT_S3_BUCKET unset)
5 16 * * 1-5 ${BASE_DIR}/upload_to_s3.sh --prune-verified
${MARKER_END}
EOF
)"

printf '%s\n%s\n' "$CLEANED" "$NEW_BLOCK" | sed '/^[[:space:]]*$/N;/^\n$/D' | crontab -
echo "Installed ec2_collector cron jobs (Asia/Kolkata: 09:10 start, 15:47 stop Mon-Fri)."
crontab -l
