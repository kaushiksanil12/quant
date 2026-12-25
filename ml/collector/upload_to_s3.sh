#!/usr/bin/env bash
# Upload completed Kotak v2 daily Parquet outputs from EC2 to a private S3 bucket.
# Auth: prefers an EC2 IAM Instance Profile role (zero static AWS keys on disk).
# Safety: never deletes local files unless --prune-verified is passed AND every
# uploaded object's remote S3 ContentLength matches the local byte size exactly.
set -euo pipefail

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="${BASE_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/s3_upload.log"

log() {
  printf '%s | %s\n' "$(TZ=Asia/Kolkata date '+%Y-%m-%d %H:%M:%S IST')" "$*" | tee -a "${LOG_FILE}"
}

# Load optional non-secret S3 config from .env if not already exported.
if [ -f "${BASE_DIR}/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source <(grep -E '^(QUAT_S3_BUCKET|QUAT_S3_PREFIX|AWS_REGION|DATA_DIR)=' "${BASE_DIR}/.env" || true)
  set +a
fi

DRY_RUN=0
PRUNE_VERIFIED=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --prune-verified) PRUNE_VERIFIED=1 ;;
    *)
      log "ERROR: Unknown argument: ${arg}"
      exit 2
      ;;
  esac
done

BUCKET="${QUAT_S3_BUCKET:-}"
PREFIX="${QUAT_S3_PREFIX:-kotak_ticks/schema=v2}"
PREFIX="${PREFIX#/}"
PREFIX="${PREFIX%/}"
ROOT_DATA_DIR="${DATA_DIR:-${BASE_DIR}/data}"
if [[ "${ROOT_DATA_DIR}" != /* ]]; then
  ROOT_DATA_DIR="${BASE_DIR}/${ROOT_DATA_DIR}"
fi
DAYS_DIR="${ROOT_DATA_DIR}/kotak_ticks/schema=v2"

if [ -z "${BUCKET}" ]; then
  log "SKIP: QUAT_S3_BUCKET is not set; nothing uploaded."
  exit 0
fi

if ! command -v aws >/dev/null 2>&1; then
  log "ERROR: aws CLI not found. Install AWS CLI v2 before enabling S3 uploads."
  exit 1
fi

if [ ! -d "${DAYS_DIR}" ]; then
  log "SKIP: Directory not found: ${DAYS_DIR}"
  exit 0
fi

TODAY_IST="$(TZ=Asia/Kolkata date '+%Y-%m-%d')"
COLLECTOR_RUNNING=0
if pgrep -f 'collect\.py' >/dev/null 2>&1; then
  COLLECTOR_RUNNING=1
fi

AWS_REGION_ARGS=()
if [ -n "${AWS_REGION:-}" ]; then
  AWS_REGION_ARGS=(--region "${AWS_REGION}")
fi

FILES_TO_UPLOAD=("ticks_v2.parquet" "gaps.jsonl" "quality_report.json")
uploaded_days=0
pruned_days=0
skipped_days=0

for day_path in "${DAYS_DIR}"/date=*; do
  [ -d "${day_path}" ] || continue
  day_name="$(basename "${day_path}")"
  day_date="${day_name#date=}"

  if [ "${day_date}" = "${TODAY_IST}" ] && [ "${COLLECTOR_RUNNING}" -eq 1 ]; then
    log "SKIP ${day_name}: collect.py is still running."
    skipped_days=$((skipped_days + 1))
    continue
  fi

  ticks_file="${day_path}/ticks_v2.parquet"
  if [ ! -f "${ticks_file}" ]; then
    log "SKIP ${day_name}: ticks_v2.parquet not found yet."
    skipped_days=$((skipped_days + 1))
    continue
  fi

  if [ ! -f "${day_path}/quality_report.json" ]; then
    log "SKIP ${day_name}: quality_report.json missing; run quality_report.py first."
    skipped_days=$((skipped_days + 1))
    continue
  fi

  all_verified=1
  for fname in "${FILES_TO_UPLOAD[@]}"; do
    local_file="${day_path}/${fname}"
    if [ ! -f "${local_file}" ]; then
      continue
    fi
    local_size="$(stat -c%s "${local_file}")"
    s3_key="${PREFIX}/${day_name}/${fname}"
    s3_uri="s3://${BUCKET}/${s3_key}"

    remote_size="$(aws "${AWS_REGION_ARGS[@]}" s3api head-object \
      --bucket "${BUCKET}" --key "${s3_key}" \
      --query 'ContentLength' --output text 2>/dev/null || echo 'MISSING')"

    if [ "${remote_size}" = "${local_size}" ]; then
      log "VERIFIED ${day_name}/${fname}: already in S3 (${local_size} bytes)."
      continue
    fi

    if [ "${DRY_RUN}" -eq 1 ]; then
      log "DRY-RUN UPLOAD ${local_file} -> ${s3_uri} (${local_size} bytes)"
      all_verified=0
      continue
    fi

    log "UPLOADING ${local_file} -> ${s3_uri} (${local_size} bytes)"
    aws "${AWS_REGION_ARGS[@]}" s3 cp "${local_file}" "${s3_uri}" --only-show-errors

    verify_size="$(aws "${AWS_REGION_ARGS[@]}" s3api head-object \
      --bucket "${BUCKET}" --key "${s3_key}" \
      --query 'ContentLength' --output text 2>/dev/null || echo 'MISSING')"

    if [ "${verify_size}" != "${local_size}" ]; then
      log "ERROR ${day_name}/${fname}: S3 size mismatch (local=${local_size}, remote=${verify_size}). Refusing to prune."
      all_verified=0
    fi
  done

  if [ "${all_verified}" -eq 1 ]; then
    uploaded_days=$((uploaded_days + 1))
    if [ "${PRUNE_VERIFIED}" -eq 1 ] && [ "${DRY_RUN}" -eq 0 ]; then
      rm -f "${day_path}/ticks_v2.parquet"
      rm -rf "${day_path}/parts"
      log "PRUNED ${day_name}: removed local ticks_v2.parquet and parts/ after S3 verification."
      pruned_days=$((pruned_days + 1))
    fi
  fi
done

log "DONE: verified_days=${uploaded_days} pruned_days=${pruned_days} skipped_days=${skipped_days} dry_run=${DRY_RUN}"
