"""Pull verified Kotak v2 daily Parquet outputs from private S3 to local QUAT_DATA_ROOT.

Zero deletion of local data; downloads atomically via ``.tmp`` rename and skips files
whose local byte size already matches S3. Prints a QA summary toward the 125-day target.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TARGET_CLEAN_DAYS = 125
EXPECTED_FILES: tuple[str, ...] = ("ticks_v2.parquet", "gaps.jsonl", "quality_report.json")
_DAY_RE = re.compile(r"^(date=\d{4}-\d{2}-\d{2})/?$")


@dataclass(frozen=True, slots=True)
class S3ObjectInfo:
    """Minimal S3 object listing entry parsed from ``aws s3api list-objects-v2``."""

    key: str
    size: int


@dataclass(frozen=True, slots=True)
class S3SyncSummary:
    """Structured result of a local S3 pull & QA audit."""

    bucket: str
    prefix: str
    local_dir: Path
    days_checked: int
    files_downloaded: int
    files_skipped_matching: int
    qa_pass_days: int
    qa_fail_days: int
    qa_pending_days: int
    day_reports: list[dict[str, Any]]


RunnerFn = Callable[[list[str]], subprocess.CompletedProcess[str]]


def _default_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


def list_s3_objects(
    *,
    bucket: str,
    prefix: str,
    region: str | None = None,
    runner: RunnerFn = _default_runner,
) -> list[S3ObjectInfo]:
    """List objects under ``s3://<bucket>/<prefix>/`` via ``aws s3api list-objects-v2``."""
    clean_prefix = prefix.strip("/") + "/"
    cmd = [
        "aws",
        *(["--region", region] if region else []),
        "s3api",
        "list-objects-v2",
        "--bucket",
        bucket,
        "--prefix",
        clean_prefix,
        "--query",
        "Contents[].{Key:Key,Size:Size}",
        "--output",
        "json",
    ]
    res = runner(cmd)
    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}"
        raise RuntimeError(f"Failed listing s3://{bucket}/{clean_prefix}: {detail}")
    raw = json.loads(res.stdout or "[]")
    if not isinstance(raw, list):
        return []
    out: list[S3ObjectInfo] = []
    for item in raw:
        if isinstance(item, dict) and isinstance(item.get("Key"), str):
            out.append(S3ObjectInfo(key=item["Key"], size=int(item.get("Size", 0))))
    return out


def summarize_local_qa(local_dir: Path, *, target_days: int = TARGET_CLEAN_DAYS) -> dict[str, Any]:
    """Inspect local ``date=*/quality_report.json`` files and count PASS days."""
    reports: list[dict[str, Any]] = []
    pass_days = 0
    fail_days = 0
    pending_days = 0
    if local_dir.is_dir():
        for day_dir in sorted(
            p for p in local_dir.iterdir() if p.is_dir() and _DAY_RE.match(p.name)
        ):
            qa_path = day_dir / "quality_report.json"
            if not qa_path.is_file():
                pending_days += 1
                reports.append({"day": day_dir.name, "status": "PENDING", "reasons": []})
                continue
            try:
                qa = json.loads(qa_path.read_text(encoding="utf-8"))
                status = str(qa.get("status", "UNKNOWN"))
                reasons = [str(r) for r in qa.get("reasons", [])]
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                status = "UNREADABLE"
                reasons = ["invalid_quality_report_json"]
            if status == "PASS":
                pass_days += 1
            else:
                fail_days += 1
            reports.append({"day": day_dir.name, "status": status, "reasons": reasons})
    return {
        "qa_pass_days": pass_days,
        "qa_fail_days": fail_days,
        "qa_pending_days": pending_days,
        "target_clean_days": target_days,
        "remaining_clean_days": max(0, target_days - pass_days),
        "day_reports": reports,
    }


def sync_from_s3(
    *,
    bucket: str,
    prefix: str = "kotak_ticks/schema=v2",
    local_dir: Path,
    region: str | None = None,
    dry_run: bool = False,
    runner: RunnerFn = _default_runner,
) -> S3SyncSummary:
    """Download missing or size-mismatched Kotak v2 daily artifacts from S3."""
    clean_bucket = bucket.strip()
    if not clean_bucket:
        raise ValueError("S3 bucket is required (pass --bucket or set QUAT_S3_BUCKET).")

    clean_prefix = prefix.strip("/")
    objects = list_s3_objects(
        bucket=clean_bucket,
        prefix=clean_prefix,
        region=region,
        runner=runner,
    )
    prefix_head = f"{clean_prefix}/"
    days_seen: set[str] = set()
    downloaded = 0
    skipped = 0

    for obj in sorted(objects, key=lambda o: o.key):
        if not obj.key.startswith(prefix_head):
            continue
        rel = obj.key[len(prefix_head) :]
        parts = rel.split("/")
        if len(parts) != 2:
            continue
        day_name, fname = parts
        if not _DAY_RE.match(day_name) or fname not in EXPECTED_FILES:
            continue
        days_seen.add(day_name)
        dest = local_dir / day_name / fname
        if dest.is_file() and dest.stat().st_size == obj.size:
            skipped += 1
            continue
        if dry_run:
            downloaded += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_dest = dest.with_suffix(dest.suffix + ".tmp")
        cmd = [
            "aws",
            *(["--region", region] if region else []),
            "s3",
            "cp",
            f"s3://{clean_bucket}/{obj.key}",
            str(tmp_dest),
            "--only-show-errors",
        ]
        res = runner(cmd)
        if res.returncode != 0:
            if tmp_dest.exists():
                tmp_dest.unlink()
            detail = res.stderr.strip() or res.stdout.strip() or f"exit {res.returncode}"
            raise RuntimeError(f"Failed downloading s3://{clean_bucket}/{obj.key}: {detail}")
        if not tmp_dest.is_file() or tmp_dest.stat().st_size != obj.size:
            if tmp_dest.exists():
                tmp_dest.unlink()
            raise RuntimeError(f"Size mismatch after downloading {obj.key}")
        tmp_dest.replace(dest)
        downloaded += 1

    qa = summarize_local_qa(local_dir)
    return S3SyncSummary(
        bucket=clean_bucket,
        prefix=clean_prefix,
        local_dir=local_dir,
        days_checked=len(days_seen),
        files_downloaded=downloaded,
        files_skipped_matching=skipped,
        qa_pass_days=int(qa["qa_pass_days"]),
        qa_fail_days=int(qa["qa_fail_days"]),
        qa_pending_days=int(qa["qa_pending_days"]),
        day_reports=list(qa["day_reports"]),
    )


def main(argv: list[str] | None = None) -> int:
    data_root = Path(os.environ.get("QUAT_DATA_ROOT", r"C:\quat_data"))
    parser = argparse.ArgumentParser(
        description="Sync verified Kotak v2 daily Parquet outputs from private S3."
    )
    parser.add_argument("--bucket", default=os.environ.get("QUAT_S3_BUCKET", ""))
    parser.add_argument(
        "--prefix", default=os.environ.get("QUAT_S3_PREFIX", "kotak_ticks/schema=v2")
    )
    parser.add_argument("--region", default=os.environ.get("AWS_REGION", "").strip() or None)
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=data_root / "bronze" / "kotak_ticks" / "schema=v2",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-backfill", action="store_true")
    parser.add_argument("--run-dataset", action="store_true")
    args = parser.parse_args(argv)

    if shutil.which("aws") is None:
        print("ERROR: aws CLI not found on PATH. Install AWS CLI v2 first.")
        return 1

    try:
        summary = sync_from_s3(
            bucket=args.bucket,
            prefix=args.prefix,
            local_dir=args.local_dir,
            region=args.region,
            dry_run=args.dry_run,
        )
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print(
        f"S3 sync ({'DRY-RUN' if args.dry_run else 'OK'}): "
        f"days_in_s3={summary.days_checked} downloaded={summary.files_downloaded} "
        f"skipped={summary.files_skipped_matching}"
    )
    print(
        f"Local QA progress: PASS={summary.qa_pass_days}/{TARGET_CLEAN_DAYS} | "
        f"FAIL={summary.qa_fail_days} | PENDING={summary.qa_pending_days}"
    )
    for item in summary.day_reports:
        reasons = f" ({', '.join(item['reasons'])})" if item["reasons"] else ""
        print(f"  {item['day']}: {item['status']}{reasons}")

    if args.dry_run:
        return 0

    if args.run_backfill:
        rc = subprocess.call([sys.executable, "scripts/backfill_option_candles.py", "--update"])
        if rc != 0:
            return rc
    if args.run_dataset:
        rc = subprocess.call(
            [sys.executable, "scripts/build_intraday_dataset.py", "--require-quality-pass"]
        )
        if rc != 0:
            return rc
    return 0
