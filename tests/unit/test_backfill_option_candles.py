"""Unit tests for scripts/backfill_option_candles.py (--skip-existing, --update, safety)."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "backfill_option_candles.py"


def _load_script_module() -> Any:
    spec = importlib.util.spec_from_file_location("backfill_option_candles_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_fake_ticks(data_root: Path, tokens: list[tuple[str, str, float, str]]) -> None:
    tick_dir = data_root / "bronze" / "kotak_ticks" / "schema=v2" / "date=2026-12-24"
    tick_dir.mkdir(parents=True, exist_ok=True)
    df = pl.DataFrame(
        {
            "instrument_kind": ["OPTION"] * len(tokens),
            "expiry_date": [date(2026, 12, 29)] * len(tokens),
            "instrument_token": [t[0] for t in tokens],
            "trading_symbol": [t[1] for t in tokens],
            "strike_price": [t[2] for t in tokens],
            "option_type": [t[3] for t in tokens],
        }
    )
    df.write_parquet(tick_dir / "ticks_v2.parquet")


def _write_fake_env(data_root: Path) -> Path:
    env_path = data_root / "secrets" / "kotak_neo.env"
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("NEO_CONSUMER_KEY=dummy-key-for-test\n", encoding="utf-8")
    return env_path


def _seed_saved_parquet(
    mod: Any,
    data_root: Path,
    *,
    token: str,
    symbol: str,
    strike: float,
    opt_type: str,
    rows: list[tuple[datetime, float, int]],
) -> Path:
    out_dir = data_root / "bronze" / "kotak_option_candles" / "expiry=2026-12-29"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"token={token}.parquet"
    df = pl.DataFrame(
        [
            {
                "timestamp_ist": ts,
                "trade_date": ts.date(),
                "exchange_segment": "nse_fo",
                "instrument_token": token,
                "trading_symbol": symbol,
                "expiry_date": date(2026, 12, 29),
                "strike_price": strike,
                "option_type": opt_type,
                "interval": "1min",
                "open": px,
                "high": px,
                "low": px,
                "close": px,
                "volume": vol,
                "open_interest": 100,
                "source": "kotak_history",
                "microstructure_usable": False,
                "fetched_at_ist": datetime(2026, 12, 24, 16, 0, 0),
            }
            for ts, px, vol in rows
        ],
        schema=mod.OPTION_CANDLE_SCHEMA,
    )
    df.write_parquet(out_path, compression="zstd")
    return out_path


class _FakeNeoAPI:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, str]] = []

    def historical_data(
        self,
        *,
        neosymbol: str,
        interval: str,
        from_date: str,
        to_date: str,
    ) -> Any:
        call = {
            "neosymbol": neosymbol,
            "interval": interval,
            "from_date": from_date,
            "to_date": to_date,
        }
        self.calls.append(call)
        return self._handler(call)


def test_skip_existing_and_update_mutually_exclusive(tmp_path: Path) -> None:
    mod = _load_script_module()
    with pytest.raises(SystemExit) as exc:
        mod.main(
            [
                "--data-root",
                str(tmp_path),
                "--skip-existing",
                "--update",
            ]
        )
    assert exc.value.code == 2


def test_skip_existing_skips_api_and_includes_in_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script_module()
    _write_fake_ticks(
        tmp_path,
        [
            ("1001", "NIFTY26DEC25500CE", 25500.0, "CE"),
            ("1002", "NIFTY26DEC25500PE", 25500.0, "PE"),
        ],
    )
    env_path = _write_fake_env(tmp_path)
    p1 = _seed_saved_parquet(
        mod,
        tmp_path,
        token="1001",
        symbol="NIFTY26DEC25500CE",
        strike=25500.0,
        opt_type="CE",
        rows=[
            (datetime(2026, 12, 23, 9, 15), 100.0, 50),
            (datetime(2026, 12, 23, 9, 16), 101.0, 0),
        ],
    )
    before_bytes = p1.read_bytes()

    fake = _FakeNeoAPI(
        lambda c: {
            "data": {
                "candles": [
                    ["2026-12-23T09:15:00+05:30", 80.0, 81.0, 79.0, 80.5, 10, 500],
                ]
            }
        }
    )
    monkeypatch.setattr(mod, "NeoAPI", lambda **kw: fake)

    rc = mod.main(
        [
            "--data-root",
            str(tmp_path),
            "--env-file",
            str(env_path),
            "--tick-dates",
            "2026-12-24",
            "--from-date",
            "2026-12-23",
            "--to-date",
            "2026-12-23",
            "--min-spacing-sec",
            "0",
            "--skip-existing",
        ]
    )
    assert rc == 0
    assert p1.read_bytes() == before_bytes
    assert all(c["neosymbol"] == "nse_fo|1002" for c in fake.calls)

    report = json.loads(
        (tmp_path / "bronze" / "kotak_option_candles" / "expiry=2026-12-29" / "report.json")
        .read_text(encoding="utf-8")
    )
    assert report["contracts_skipped_existing"] == 1
    assert report["contracts_with_data"] == 2
    assert report["total_candles"] == 3
    assert report["failed_contract_count"] == 0
    assert report["empty_contract_count"] == 0
    assert report["missing_minutes_per_day"] == [
        {
            "trade_date": "2026-12-23",
            "contracts": 2,
            "candles": 3,
            "expected_minutes": 390,
            "expected_minutes_total": 780,
            "missing_minutes_total": 777,
            "contracts_with_missing": 2,
            "flat_zero_vol_total": 1,
        }
    ]


def test_update_fetches_last_date_inclusive_replaces_old_rows_and_preserves_on_fail_or_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script_module()
    _write_fake_ticks(
        tmp_path,
        [
            ("2001", "NIFTY26DEC25500CE", 25500.0, "CE"),
            ("2002", "NIFTY26DEC25500PE", 25500.0, "PE"),
            ("2003", "NIFTY26DEC25600CE", 25600.0, "CE"),
        ],
    )
    env_path = _write_fake_env(tmp_path)

    _seed_saved_parquet(
        mod,
        tmp_path,
        token="2001",
        symbol="NIFTY26DEC25500CE",
        strike=25500.0,
        opt_type="CE",
        rows=[
            (datetime(2026, 12, 22, 9, 15), 90.0, 20),
            (datetime(2026, 12, 23, 9, 15), 100.0, 30),  # should be replaced
        ],
    )
    p_fail = _seed_saved_parquet(
        mod,
        tmp_path,
        token="2002",
        symbol="NIFTY26DEC25500PE",
        strike=25500.0,
        opt_type="PE",
        rows=[(datetime(2026, 12, 23, 9, 15), 50.0, 15)],
    )
    p_empty = _seed_saved_parquet(
        mod,
        tmp_path,
        token="2003",
        symbol="NIFTY26DEC25600CE",
        strike=25600.0,
        opt_type="CE",
        rows=[(datetime(2026, 12, 23, 9, 15), 40.0, 10)],
    )
    fail_before = p_fail.read_bytes()
    empty_before = p_empty.read_bytes()

    def _handler(call: dict[str, str]) -> Any:
        if call["neosymbol"] == "nse_fo|2001":
            return {
                "data": {
                    "candles": [
                        ["2026-12-23T09:15:00+05:30", 111.0, 112.0, 110.0, 111.5, 99, 777],
                        ["2026-12-24T09:15:00+05:30", 120.0, 121.0, 119.0, 120.5, 44, 888],
                    ]
                }
            }
        if call["neosymbol"] == "nse_fo|2002":
            return {"error": True, "message": "upstream failure"}
        return {"data": {"candles": []}}

    fake = _FakeNeoAPI(_handler)
    monkeypatch.setattr(mod, "NeoAPI", lambda **kw: fake)

    rc = mod.main(
        [
            "--data-root",
            str(tmp_path),
            "--env-file",
            str(env_path),
            "--tick-dates",
            "2026-12-24",
            "--from-date",
            "2026-11-30",
            "--to-date",
            "2026-12-25",
            "--min-spacing-sec",
            "0",
            "--max-retries",
            "0",
            "--update",
        ]
    )
    assert rc == 0

    # Every contract started at its last saved date (2026-12-23), inclusive.
    assert {c["from_date"] for c in fake.calls} == {"2026-12-23"}

    # Updated contract replaced 2026-12-23 09:15 with newer row and kept 12-22 + added 12-24.
    updated_df = pl.read_parquet(
        tmp_path / "bronze" / "kotak_option_candles" / "expiry=2026-12-29" / "token=2001.parquet"
    )
    assert updated_df.height == 3
    by_ts = {r["timestamp_ist"]: r for r in updated_df.to_dicts()}
    assert by_ts[datetime(2026, 12, 22, 9, 15)]["close"] == 90.0
    assert by_ts[datetime(2026, 12, 23, 9, 15)]["close"] == 111.5
    assert by_ts[datetime(2026, 12, 23, 9, 15)]["volume"] == 99
    assert by_ts[datetime(2026, 12, 24, 9, 15)]["close"] == 120.5
    assert set(updated_df["source"].to_list()) == {"kotak_history"}
    assert set(updated_df["microstructure_usable"].to_list()) == {False}

    # Failed and empty responses NEVER overwrote saved files.
    assert p_fail.read_bytes() == fail_before
    assert p_empty.read_bytes() == empty_before

    # No leftover .tmp files.
    assert not list(
        (tmp_path / "bronze" / "kotak_option_candles" / "expiry=2026-12-29").glob("*.tmp")
    )

    report = json.loads(
        (tmp_path / "bronze" / "kotak_option_candles" / "expiry=2026-12-29" / "report.json")
        .read_text(encoding="utf-8")
    )
    assert report["mode"] == "update"
    assert report["failed_contract_count"] == 1
    assert report["failed_contracts"][0]["instrument_token"] == "2002"
    assert report["failed_contracts"][0]["saved_data_preserved"] is True
    assert report["failed_contracts"][0]["status"] == "failed_preserved"

    assert report["empty_contract_count"] == 1
    assert report["empty_contracts"][0]["instrument_token"] == "2003"
    assert report["empty_contracts"][0]["saved_data_preserved"] is True
    assert report["empty_contracts"][0]["status"] == "empty_preserved"


def test_partial_error_on_update_merges_valid_chunk_and_reports_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_script_module()
    _write_fake_ticks(tmp_path, [("3001", "NIFTY26DEC25500CE", 25500.0, "CE")])
    env_path = _write_fake_env(tmp_path)
    _seed_saved_parquet(
        mod,
        tmp_path,
        token="3001",
        symbol="NIFTY26DEC25500CE",
        strike=25500.0,
        opt_type="CE",
        rows=[(datetime(2026, 12, 18, 9, 15), 70.0, 5)],
    )

    def _handler(call: dict[str, str]) -> Any:
        if call["from_date"] == "2026-12-18":
            return {
                "data": {
                    "candles": [
                        ["2026-12-18T09:15:00+05:30", 75.0, 76.0, 74.0, 75.5, 12, 300],
                    ]
                }
            }
        return {"error": True, "message": "boom"}

    fake = _FakeNeoAPI(_handler)
    monkeypatch.setattr(mod, "NeoAPI", lambda **kw: fake)

    rc = mod.main(
        [
            "--data-root",
            str(tmp_path),
            "--env-file",
            str(env_path),
            "--tick-dates",
            "2026-12-24",
            "--from-date",
            "2026-12-01",
            "--to-date",
            "2026-12-25",
            "--chunk-days",
            "5",
            "--min-spacing-sec",
            "0",
            "--max-retries",
            "0",
            "--update",
        ]
    )
    assert rc == 0
    df = pl.read_parquet(
        tmp_path / "bronze" / "kotak_option_candles" / "expiry=2026-12-29" / "token=3001.parquet"
    )
    assert df.height == 1
    assert df["close"][0] == 75.5

    report = json.loads(
        (tmp_path / "bronze" / "kotak_option_candles" / "expiry=2026-12-29" / "report.json")
        .read_text(encoding="utf-8")
    )
    assert report["failed_contract_count"] == 1
    assert report["empty_contract_count"] == 0
    assert report["failed_contracts"][0]["status"] == "updated_partial_error"
    assert report["failed_contracts"][0]["saved_data_preserved"] is False
