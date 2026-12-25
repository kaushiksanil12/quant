"""Unit tests for local S3 sync helper (zero network, mocked aws CLI)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from ml.data_processing.s3_sync import sync_from_s3


def test_sync_from_s3_requires_bucket(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="bucket"):
        sync_from_s3(bucket="   ", local_dir=tmp_path)


def test_sync_from_s3_skips_matching_and_downloads_missing(tmp_path: Path) -> None:
    local_dir = tmp_path / "schema=v2"
    day1 = local_dir / "date=2026-12-23"
    day1.mkdir(parents=True)
    (day1 / "ticks_v2.parquet").write_bytes(b"123456")
    (day1 / "quality_report.json").write_text(
        json.dumps({"status": "FAIL", "reasons": ["gap_seconds_exceeded"]}),
        encoding="utf-8",
    )
    qa1_bytes = (day1 / "quality_report.json").read_bytes()

    day2_payload = {
        "ticks_v2.parquet": b"abcdefghij",
        "gaps.jsonl": b"",
        "quality_report.json": json.dumps({"status": "PASS", "reasons": []}).encode("utf-8"),
    }
    objects = [
        {"Key": "kotak_ticks/schema=v2/date=2026-12-23/ticks_v2.parquet", "Size": 6},
        {
            "Key": "kotak_ticks/schema=v2/date=2026-12-23/quality_report.json",
            "Size": len(qa1_bytes),
        },
        {
            "Key": "kotak_ticks/schema=v2/date=2026-12-24/ticks_v2.parquet",
            "Size": len(day2_payload["ticks_v2.parquet"]),
        },
        {
            "Key": "kotak_ticks/schema=v2/date=2026-12-24/gaps.jsonl",
            "Size": len(day2_payload["gaps.jsonl"]),
        },
        {
            "Key": "kotak_ticks/schema=v2/date=2026-12-24/quality_report.json",
            "Size": len(day2_payload["quality_report.json"]),
        },
        # Ignored non-expected file
        {"Key": "kotak_ticks/schema=v2/date=2026-12-24/extra.tmp", "Size": 5},
    ]
    calls: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "list-objects-v2" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(objects), stderr="")
        if "cp" in cmd:
            uri = cmd[cmd.index("cp") + 1]
            dest = Path(cmd[cmd.index("cp") + 2])
            fname = uri.rsplit("/", 1)[-1]
            dest.write_bytes(day2_payload[fname])
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd}")

    summary = sync_from_s3(
        bucket="my-private-quat-bucket",
        local_dir=local_dir,
        runner=fake_runner,
    )
    assert summary.days_checked == 2
    assert summary.files_skipped_matching == 2
    assert summary.files_downloaded == 3
    assert summary.qa_pass_days == 1
    assert summary.qa_fail_days == 1
    assert summary.qa_pending_days == 0
    assert (local_dir / "date=2026-12-24" / "ticks_v2.parquet").read_bytes() == b"abcdefghij"
    assert not (local_dir / "date=2026-12-24" / "extra.tmp").exists()
    assert len(calls) == 4  # 1 list + 3 downloads


def test_sync_from_s3_dry_run_writes_nothing(tmp_path: Path) -> None:
    objects = [{"Key": "kotak_ticks/schema=v2/date=2026-12-28/ticks_v2.parquet", "Size": 999}]

    def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        assert "list-objects-v2" in cmd
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(objects), stderr="")

    summary = sync_from_s3(
        bucket="my-private-quat-bucket",
        local_dir=tmp_path,
        dry_run=True,
        runner=fake_runner,
    )
    assert summary.files_downloaded == 1
    assert not (tmp_path / "date=2026-12-28").exists()
