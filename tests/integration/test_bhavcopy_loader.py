"""Integration tests for BhavcopyLoader PIT rules, quality gate, cache, runner, & validation."""

from __future__ import annotations

import logging
import math
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from contracts.market_data import ExpiryType, InstrumentType
from data_loading.bhavcopy import BhavcopyLoader
from data_loading.config import load_bhavcopy_config
from data_loading.reference_tables import (
    classify_contract_expiry_type_pit,
    expected_trading_days,
    load_reference_tables,
)
from data_processing import DataQualityGateError, black76_price
from data_processing.service import DataProcessingService
from models.config import load_strategy_config
from models.evaluate import write_oos_forecasts_parquet
from pipelines.backtest_runner import main as runner_main
from pipelines.real_data_validation import (
    main as validate_real_main,
)
from pipelines.real_data_validation import (
    validate_real_data_frame,
)

_UDIFF_HDR = (
    "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,"
    "XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,"
    "ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,"
    "ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,"
    "Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4"
)
_OLD_HDR = (
    "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,"
    "OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,"
    "OPEN_INT,CHG_IN_OI,TIMESTAMP"
)


def _write_test_reference_tables(
    ref_dir: Path,
    *,
    lot_switch_date: date = date(2024, 7, 5),
    expiry_switch_date: date = date(2024, 7, 5),
    extra_holidays: tuple[tuple[date, str], ...] = (),
) -> Path:
    ref_dir.mkdir(parents=True, exist_ok=True)
    lot_prev_end = (lot_switch_date - timedelta(days=1)).isoformat()
    exp_prev_end = (expiry_switch_date - timedelta(days=1)).isoformat()

    (ref_dir / "nifty_lot_sizes.csv").write_text(
        "symbol,effective_from,effective_to,lot_size,is_placeholder,source_note\n"
        f"NIFTY,2019-01-01,{lot_prev_end},75,true,PLACEHOLDER_PRE_SWITCH\n"
        f"NIFTY,{lot_switch_date.isoformat()},,50,true,PLACEHOLDER_POST_SWITCH\n",
        encoding="utf-8",
    )
    (ref_dir / "nifty_expiry_rules.csv").write_text(
        "symbol,effective_from,effective_to,weekly_expiry_weekday,monthly_expiry_weekday,"
        "holiday_shift_rule,is_placeholder,source_note\n"
        f"NIFTY,2019-01-01,{exp_prev_end},THURSDAY,THURSDAY,PREVIOUS_TRADING_DAY,true,PLACEHOLDER\n"
        f"NIFTY,{expiry_switch_date.isoformat()},,TUESDAY,TUESDAY,PREVIOUS_TRADING_DAY,"
        "true,PLACEHOLDER\n",
        encoding="utf-8",
    )
    hol_lines = ["holiday_date,holiday_name,segment,is_placeholder,source_note"]
    for h_d, h_name in extra_holidays:
        hol_lines.append(f"{h_d.isoformat()},{h_name},FO,true,PLACEHOLDER_HOLIDAY")
    (ref_dir / "nse_trading_holidays.csv").write_text(
        "\n".join(hol_lines) + "\n", encoding="utf-8"
    )
    (ref_dir / "risk_free_rates.csv").write_text(
        "effective_from,effective_to,annualized_rate,rate_benchmark,is_placeholder,source_note\n"
        "2019-01-01,,0.065,MIBOR_TBILL_PROXY,true,PLACEHOLDER_RATE\n",
        encoding="utf-8",
    )
    return ref_dir


def _build_valid_option_chain_rows(
    *,
    t_date: date,
    spot: float,
    monthly_expiry: date,
    weekly_expiry: date,
    vol: float = 0.16,
    r: float = 0.065,
    lot_size: int = 50,
    include_fut: bool = True,
) -> list[dict[str, object]]:
    """Construct realistic Black-76 consistent rows for tests."""
    rows: list[dict[str, object]] = []
    t_m = max((monthly_expiry - t_date).days, 1) / 365.0
    fwd_m = spot * math.exp((r - 0.012) * t_m)
    atm_k = round(spot / 50.0) * 50.0

    if include_fut:
        rows.append(
            {
                "inst": "FUTIDX",
                "exp": monthly_expiry,
                "strike": 0.0,
                "opt": "XX",
                "px": round(fwd_m, 2),
                "vol_c": 1200,
                "oi": 80000,
                "oi_chg": 500,
                "lot": lot_size,
                "spot": spot,
            }
        )

    for exp_dt in (weekly_expiry, monthly_expiry):
        if exp_dt < t_date:
            continue
        t_y = max((exp_dt - t_date).days, 1) / 365.0
        fwd = spot * math.exp((r - 0.012) * t_y)
        for k_val in (atm_k - 300.0, atm_k, atm_k + 300.0):
            for opt_tp, is_c in (("CE", True), ("PE", False)):
                px = float(black76_price(fwd, k_val, t_y, r, vol, is_c).item())
                px = max(round(px, 2), 1.0)
                rows.append(
                    {
                        "inst": "OPTIDX",
                        "exp": exp_dt,
                        "strike": k_val,
                        "opt": opt_tp,
                        "px": px,
                        "vol_c": 2000,
                        "oi": 95000,
                        "oi_chg": 250,
                        "lot": lot_size,
                        "spot": spot,
                    }
                )
    return rows


def _write_day_udiff(path: Path, t_date: date, rows: list[dict[str, object]]) -> None:
    lines = [_UDIFF_HDR]
    for idx, r in enumerate(rows):
        exp_val = r["exp"]
        assert isinstance(exp_val, date)
        fin = "IDF" if r["inst"] == "FUTIDX" else "IDO"
        k_str = "" if r["inst"] == "FUTIDX" else str(r["strike"])
        px = float(str(r["px"]))
        turn = px * float(str(r["vol_c"])) * float(str(r["lot"]))
        lines.append(
            f"{t_date.isoformat()},{t_date.isoformat()},FO,NSE,{fin},{1000 + idx},,NIFTY,,"
            f"{exp_val.isoformat()},{exp_val.isoformat()},{k_str},{r['opt']},NIFTYSYM,"
            f"{px},{px + 5.0},{max(0.05, px - 5.0)},{px},{px},{px},"
            f"{r['spot']},{px},{r['oi']},{r['oi_chg']},{r['vol_c']},{turn:.2f},100,F1,"
            f"{r['lot']},,,,,"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_day_old(path: Path, t_date: date, rows: list[dict[str, object]]) -> None:
    lines = [_OLD_HDR]
    td_str = t_date.strftime("%d-%b-%Y").upper()
    for r in rows:
        exp_val = r["exp"]
        assert isinstance(exp_val, date)
        exp_str = exp_val.strftime("%d-%b-%Y").upper()
        px = float(str(r["px"]))
        val_lakhs = (px * float(str(r["vol_c"])) * float(str(r["lot"]))) / 100_000.0
        lines.append(
            f"{r['inst']},NIFTY,{exp_str},{r['strike']},{r['opt']},"
            f"{px},{px + 5.0},{max(0.05, px - 5.0)},{px},{px},{r['vol_c']},{val_lakhs:.4f},"
            f"{r['oi']},{r['oi_chg']},{td_str}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_lot_size_and_expiry_day_change_strictly_at_effective_date(tmp_path: Path) -> None:
    """Lot size and expiry weekday classification change at effective_from, never before."""
    switch_dt = date(2024, 7, 5)
    ref_dir = _write_test_reference_tables(
        tmp_path / "ref",
        lot_switch_date=switch_dt,
        expiry_switch_date=switch_dt,
    )
    bhav_dir = tmp_path / "bhav"
    bhav_dir.mkdir()

    # Include both last-Thursday (2024-07-25) and last-Tuesday (2024-07-30) expiries on both days
    for d in (date(2024, 7, 4), date(2024, 7, 5)):
        rows = _build_valid_option_chain_rows(
            t_date=d,
            spot=24000.0,
            monthly_expiry=date(2024, 7, 25),
            weekly_expiry=date(2024, 7, 30),
        )
        _write_day_udiff(bhav_dir / f"udiff_{d.isoformat()}.csv", d, rows)

    loader = BhavcopyLoader(
        bhavcopy_dir=bhav_dir,
        reference_dir=ref_dir,
        quality_checker=DataProcessingService(),
        warn_on_placeholder_reference=False,
    )
    df = loader.load_eod_chain(date(2024, 7, 4), date(2024, 7, 5))

    day_before = df.filter(pl.col("trade_date") == date(2024, 7, 4))
    day_after = df.filter(pl.col("trade_date") == date(2024, 7, 5))

    assert set(day_before.get_column("lot_size").to_list()) == {75}
    assert set(day_after.get_column("lot_size").to_list()) == {50}

    # On 2024-07-04 (Thursday regime): Jul-25 (Thu) is MONTHLY, Jul-30 (Tue) is WEEKLY
    assert set(
        day_before.filter(
            (pl.col("instrument_type") == "OPTIDX") & (pl.col("expiry_date") == date(2024, 7, 25))
        )["expiry_type"].to_list()
    ) == {ExpiryType.MONTHLY.value}
    assert set(
        day_before.filter(
            (pl.col("instrument_type") == "OPTIDX") & (pl.col("expiry_date") == date(2024, 7, 30))
        )["expiry_type"].to_list()
    ) == {ExpiryType.WEEKLY.value}

    # On 2024-07-05 (Tuesday regime): Jul-30 (Tue) becomes MONTHLY, Jul-25 (Thu) becomes WEEKLY
    assert set(
        day_after.filter(
            (pl.col("instrument_type") == "OPTIDX") & (pl.col("expiry_date") == date(2024, 7, 25))
        )["expiry_type"].to_list()
    ) == {ExpiryType.WEEKLY.value}
    assert set(
        day_after.filter(
            (pl.col("instrument_type") == "OPTIDX") & (pl.col("expiry_date") == date(2024, 7, 30))
        )["expiry_type"].to_list()
    ) == {ExpiryType.MONTHLY.value}


def test_holiday_expiry_shifts_to_previous_trading_day(tmp_path: Path) -> None:
    """When nominal Thursday monthly expiry is a holiday, Wednesday settles as MONTHLY."""
    hol_thursday = date(2024, 7, 25)
    shifted_wed = date(2024, 7, 24)
    ref_dir = _write_test_reference_tables(
        tmp_path / "ref",
        lot_switch_date=date(2025, 1, 1),
        expiry_switch_date=date(2025, 1, 1),
        extra_holidays=((hol_thursday, "TEST_EXPIRY_HOLIDAY"),),
    )
    tables = load_reference_tables(ref_dir, warn_on_placeholder=False)

    assert (
        classify_contract_expiry_type_pit(
            trade_date=date(2024, 7, 10),
            expiry_date=shifted_wed,
            instrument_type=InstrumentType.OPTIDX,
            tables=tables,
        )
        == ExpiryType.MONTHLY
    )
    assert (
        classify_contract_expiry_type_pit(
            trade_date=date(2024, 7, 10),
            expiry_date=date(2024, 7, 18),
            instrument_type=InstrumentType.OPTIDX,
            tables=tables,
        )
        == ExpiryType.WEEKLY
    )


def test_missing_day_quality_gate_anomalies_and_iv_stop(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Detect missing days, duplicate/price/settle/OI/parity anomalies, and halt on IV breach."""
    ref_dir = _write_test_reference_tables(tmp_path / "ref")
    bhav_dir = tmp_path / "bhav_gap"
    bhav_dir.mkdir()

    # Days 2024-07-01..2024-07-05, omitting 2024-07-03 (deleted weekday file)
    present_days = [
        date(2024, 7, 1),
        date(2024, 7, 2),
        date(2024, 7, 4),
        date(2024, 7, 5),
    ]
    for td in present_days:
        rows = _build_valid_option_chain_rows(
            t_date=td,
            spot=24000.0,
            monthly_expiry=date(2024, 7, 25),
            weekly_expiry=date(2024, 7, 11),
        )
        if td == date(2024, 7, 4):
            # Inject duplicate row, zero-vol/zero-settle stale strike, parity break, & neg price
            rows.append(dict(rows[1]))  # Exact duplicate CE
            # Zero-volume & zero-settle strike counted per day
            rows.append(
                {
                    "inst": "OPTIDX",
                    "exp": date(2024, 7, 25),
                    "strike": 25500.0,
                    "opt": "CE",
                    "px": 0.0,
                    "vol_c": 0,
                    "oi": 5000,
                    "oi_chg": 0,
                    "lot": 75,
                    "spot": 24000.0,
                }
            )
            # Liquid 26000 pair with deep under-intrinsic PE (triggers parity + IV + OI jump)
            rows.append(
                {
                    "inst": "OPTIDX",
                    "exp": date(2024, 7, 25),
                    "strike": 26000.0,
                    "opt": "CE",
                    "px": 25.0,
                    "vol_c": 200,
                    "oi": 40000,
                    "oi_chg": 0,
                    "lot": 75,
                    "spot": 24000.0,
                }
            )
            rows.append(
                {
                    "inst": "OPTIDX",
                    "exp": date(2024, 7, 25),
                    "strike": 26000.0,
                    "opt": "PE",
                    "px": 100.0,  # Deep below intrinsic ~1900 -> parity violation & IV fail
                    "vol_c": 200,
                    "oi": 7500000,
                    "oi_chg": 7350000,
                    "lot": 75,
                    "spot": 24000.0,
                }
            )
            # Negative price row -> quarantined & logged explicitly
            rows.append(
                {
                    "inst": "OPTIDX",
                    "exp": date(2024, 7, 25),
                    "strike": 26500.0,
                    "opt": "CE",
                    "px": -5.0,
                    "vol_c": 10,
                    "oi": 500,
                    "oi_chg": 0,
                    "lot": 75,
                    "spot": 24000.0,
                }
            )
        _write_day_udiff(bhav_dir / f"day_{td.isoformat()}.csv", td, rows)

    loader = BhavcopyLoader(
        bhavcopy_dir=bhav_dir,
        reference_dir=ref_dir,
        quality_checker=DataProcessingService(),
        warn_on_placeholder_reference=False,
    )
    with caplog.at_level(logging.INFO):
        df = loader.load_eod_chain(date(2024, 7, 1), date(2024, 7, 5))

    summary = loader.last_coverage_summary
    q_rep = loader.last_quality_report
    assert summary is not None and q_rep is not None
    assert summary.missing_trading_dates == (date(2024, 7, 3),)
    assert q_rep.daily_report_parquet_path is not None and q_rep.daily_report_parquet_path.exists()
    assert q_rep.anomalies_parquet_path is not None and q_rep.anomalies_parquet_path.exists()

    day4 = q_rep.daily_summary_df.filter(pl.col("trade_date") == date(2024, 7, 4)).row(
        0, named=True
    )
    assert day4["duplicate_contract_rows"] >= 1
    assert day4["zero_volume_option_rows"] >= 1
    assert day4["negative_price_rows"] >= 1
    assert day4["oi_jump_outlier_rows"] >= 1
    # Bad PE strike 26000 (price 100 << intrinsic ~1900) violates parity vs FUTIDX & fails IV
    assert day4["parity_violation_rows"] >= 1
    assert day4["iv_solver_failures"] >= 1
    assert df.filter(pl.col("close") < 0.0).height == 0

    # Broken day exceeding max_iv_solver_failure_rate stops the run
    bad_dir = tmp_path / "bhav_iv_fail"
    bad_dir.mkdir()
    bad_rows = [
        {
            "inst": "OPTIDX",
            "exp": date(2024, 7, 25),
            "strike": 24000.0 + i * 100.0,
            "opt": "CE",
            "px": 60000.0,  # Above upper Black-76 bound -> 100% IV failure
            "vol_c": 100,
            "oi": 5000,
            "oi_chg": 0,
            "lot": 75,
            "spot": 24000.0,
        }
        for i in range(6)
    ]
    _write_day_udiff(bad_dir / "bad_day.csv", date(2024, 7, 4), bad_rows)
    bad_loader = BhavcopyLoader(
        bhavcopy_dir=bad_dir,
        reference_dir=ref_dir,
        quality_checker=DataProcessingService(),
        warn_on_placeholder_reference=False,
    )
    with pytest.raises(DataQualityGateError, match="IV solver failure rate exceeded"):
        bad_loader.load_eod_chain(date(2024, 7, 4), date(2024, 7, 4))


def test_truncation_invariance_and_idempotent_resumable_cache_and_duckdb(
    tmp_path: Path,
) -> None:
    """Truncation preserves rows <= cutoff; Parquet cache is idempotent, resumable, & queryable."""
    ref_dir = _write_test_reference_tables(tmp_path / "ref")
    dir_trunc = tmp_path / "arch_trunc"
    dir_full = tmp_path / "arch_full"
    dir_trunc.mkdir()
    dir_full.mkdir()

    all_days = [date(2024, 7, 1) + timedelta(days=i) for i in range(5)]
    cutoff = all_days[2]
    for td in all_days:
        rows = _build_valid_option_chain_rows(
            t_date=td,
            spot=24000.0 + (td - all_days[0]).days * 50.0,
            monthly_expiry=date(2024, 7, 25),
            weekly_expiry=date(2024, 7, 11),
        )
        _write_day_udiff(dir_full / f"d_{td.isoformat()}.csv", td, rows)
        if td <= cutoff:
            _write_day_udiff(dir_trunc / f"d_{td.isoformat()}.csv", td, rows)

    loader_trunc = BhavcopyLoader(
        bhavcopy_dir=dir_trunc,
        reference_dir=ref_dir,
        warn_on_placeholder_reference=False,
    )
    loader_full = BhavcopyLoader(
        bhavcopy_dir=dir_full,
        reference_dir=ref_dir,
        warn_on_placeholder_reference=False,
    )

    df_trunc = loader_trunc.load_eod_chain(all_days[0], cutoff)
    df_full_slice = loader_full.load_eod_chain(all_days[0], cutoff)
    assert_frame_equal(df_trunc, df_full_slice)

    # Idempotent cache: second load reuses Parquet with 0 newly parsed files and equal frame
    assert loader_full.last_coverage_summary is not None
    assert loader_full.last_coverage_summary.served_from_cache is False
    df_second = loader_full.load_eod_chain(all_days[0], cutoff)
    assert loader_full.last_coverage_summary.served_from_cache is True
    assert loader_full.last_coverage_summary.files_parsed_now == 0
    assert_frame_equal(df_full_slice, df_second)

    # Year-partitioned Parquet directory & DuckDB hive SQL query
    assert (loader_full.cache_dir / "year=2024" / "data.parquet").exists()
    duck_df = loader_full.query_cache_duckdb(
        "SELECT year, COUNT(DISTINCT trade_date) AS n_days, COUNT(*) AS n_rows "
        "FROM bhavcopy_eod GROUP BY year"
    )
    assert int(duck_df["n_days"][0]) == 5
    assert int(duck_df["n_rows"][0]) > 0

    # Resumable sync: ingest 2 files first, then resume remaining 3 without re-parsing
    resume_loader = BhavcopyLoader(
        bhavcopy_dir=dir_full,
        reference_dir=ref_dir,
        cache_dir=tmp_path / "resume_cache",
        warn_on_placeholder_reference=False,
    )
    total_f, first_batch = resume_loader.sync_cache(commit_batch_size=2, max_files_to_ingest=2)
    assert total_f == 5 and first_batch == 2
    _, second_batch = resume_loader.sync_cache(commit_batch_size=2)
    assert second_batch == 3


def test_runner_bhavcopy_cli_and_validate_real_data_script(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Runner prints coverage banner (no synthetic warning) and validates real IV/VIX/forwards."""
    bhav_cfg = load_bhavcopy_config()
    strat_cfg = load_strategy_config()
    ref_dir = _write_test_reference_tables(
        tmp_path / "ref",
        lot_switch_date=date(2025, 1, 1),
        expiry_switch_date=date(2025, 1, 1),
    )
    bhav_dir = tmp_path / "bhav_mix"
    bhav_dir.mkdir()

    # Mix OLD (< 2024-07-08 cutover) and UDiFF (>= 2024-07-08 cutover) across valid weekdays
    days = expected_trading_days(date(2024, 7, 1), date(2024, 7, 19), frozenset())
    spot_lines = ["Date,Close"]
    vix_lines = ["Date,Close"]

    for i, td in enumerate(days):
        spot_px = 24000.0 + 35.0 * math.sin(i * 0.4)
        true_vol = 0.16 + 0.02 * math.sin(i * 0.5)
        rows = _build_valid_option_chain_rows(
            t_date=td,
            spot=spot_px,
            monthly_expiry=date(2024, 7, 25),
            weekly_expiry=date(2024, 8, 1),
            vol=true_vol,
        )
        # Drop monthly FUTIDX on the last 3 days so validate_real_data observes >1 forward_source
        if i >= len(days) - 3:
            rows = [r for r in rows if r["inst"] != "FUTIDX"]

        if td < bhav_cfg.udiff_cutover_date:
            _write_day_old(bhav_dir / f"fo_{td.isoformat()}.csv", td, rows)
        else:
            _write_day_udiff(bhav_dir / f"udiff_{td.isoformat()}.csv", td, rows)
        spot_lines.append(f"{td.isoformat()},{spot_px:.2f}")
        vix_lines.append(f"{td.isoformat()},{(true_vol * 100.0) - 0.8:.2f}")

    spot_csv = tmp_path / "spot.csv"
    vix_csv = tmp_path / "vix.csv"
    spot_csv.write_text("\n".join(spot_lines) + "\n", encoding="utf-8")
    vix_csv.write_text("\n".join(vix_lines) + "\n", encoding="utf-8")

    # 1. Verify runner CLI with --data-source bhavcopy (no synthetic warning, coverage printed)
    oos_path = tmp_path / "oos_fcst.parquet"
    oos_df = pl.DataFrame(
        {
            "date": days,
            "rv_forecast": [0.13 for _ in days],
            "fold_id": [0 for _ in days],
        }
    )
    write_oos_forecasts_parquet(oos_df, oos_path)

    out_bt = tmp_path / "bt_out"
    rc = runner_main(
        [
            "--data-source",
            "bhavcopy",
            "--bhavcopy-dir",
            str(bhav_dir),
            "--spot-csv",
            str(spot_csv),
            "--reference-dir",
            str(ref_dir),
            "--oos-forecasts",
            str(oos_path),
            "--output-dir",
            str(out_bt),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "NOT evidence of edge" not in captured.out
    assert "NSE BHAVCOPY DATA COVERAGE:" in captured.out
    assert "first_date=2024-07-01" in captured.out
    assert "last_date=2024-07-19" in captured.out
    assert f"trading_days={len(days)}" in captured.out
    assert (out_bt / "equity_curve.parquet").exists()

    # 2. Verify validate_real_data.py CLI & library checks (VIX corr, missing stress warnings, fwds)
    rep_path = tmp_path / "real_val.md"
    with caplog.at_level(logging.WARNING):
        rc_val = validate_real_main(
            [
                "--bhavcopy-dir",
                str(bhav_dir),
                "--spot-csv",
                str(spot_csv),
                "--vix-csv",
                str(vix_csv),
                "--reference-dir",
                str(ref_dir),
                "--output-report",
                str(rep_path),
            ]
        )
    assert rc_val == 0
    assert rep_path.exists()
    rep_text = rep_path.read_text(encoding="utf-8")
    assert "March 2020" in rep_text and "MISSING WARNING" in rep_text
    assert "2022" in rep_text
    assert "FUTIDX" in rep_text
    assert "PCP_IMPLIED" in rep_text
    assert any("March 2020" in r.message for r in caplog.records)

    loader = BhavcopyLoader(
        bhavcopy_dir=bhav_dir,
        spot_csv_path=spot_csv,
        reference_dir=ref_dir,
        warn_on_placeholder_reference=False,
    )
    chain_df = loader.load_eod_chain(days[0], days[-1])
    vix_df = pl.DataFrame(
        {
            "trade_date": days,
            "india_vix": [15.2 + 2.0 * math.sin(i * 0.5) for i in range(len(days))],
        }
    )
    val_rep = validate_real_data_frame(chain_df, strategy_config=strat_cfg, vix_df=vix_df)
    assert val_rep.atm_vix_comparison is not None
    assert val_rep.atm_vix_comparison.n_matched_days == len(days)
    assert val_rep.atm_vix_comparison.pearson_corr > 0.8
    assert not all(sp.is_covered for sp in val_rep.stress_periods)


def test_contract_series_lot_size_split_spread_and_expiry_day_settle_normalization(
    tmp_path: Path,
) -> None:
    """Verify contract-series lot sizes, split FUTIDX/OPTIDX spreads, and dte==0 settle norm."""
    from data_loading.config import DEFAULT_REFERENCE_DIR, load_bhavcopy_config
    from data_loading.reference_tables import load_reference_tables, resolve_lot_size_for_contract

    # 1. Verify official NIFTY lot-size schedule by (trade_date, expiry_date)
    real_refs = load_reference_tables(DEFAULT_REFERENCE_DIR, warn_on_placeholder=False)
    assert (
        resolve_lot_size_for_contract(
            real_refs,
            "NIFTY",
            trade_date=date(2025, 12, 30),
            expiry_date=date(2025, 12, 30),
        )
        == 75
    )
    assert (
        resolve_lot_size_for_contract(
            real_refs,
            "NIFTY",
            trade_date=date(2025, 12, 30),
            expiry_date=date(2026, 1, 6),
        )
        == 65
    )
    assert (
        resolve_lot_size_for_contract(
            real_refs,
            "NIFTY",
            trade_date=date(2024, 11, 22),
            expiry_date=date(2024, 11, 28),
        )
        == 25
    )
    assert (
        resolve_lot_size_for_contract(
            real_refs,
            "NIFTY",
            trade_date=date(2024, 11, 22),
            expiry_date=date(2025, 1, 30),
        )
        == 25
    )
    assert (
        resolve_lot_size_for_contract(
            real_refs,
            "NIFTY",
            trade_date=date(2024, 11, 22),
            expiry_date=date(2025, 2, 27),
        )
        == 75
    )

    # 2. Verify dte==0 settle normalization (0.0 pre-2020 & spot post-2020) + split proxy spreads
    bhav_dir = tmp_path / "fo_norm"
    bhav_dir.mkdir()
    bhav_cfg = load_bhavcopy_config()

    old_hdr = (
        "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,"
        "CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP\n"
    )
    (bhav_dir / "fo20190620.csv").write_text(
        old_hdr
        + "FUTIDX,NIFTY,27-Jun-2019,0,XX,11840,11860,11820,11845,11845,"
        + "1000,100,50000,0,20-Jun-2019\n"
        + "OPTIDX,NIFTY,20-Jun-2019,11800,CE,30,40,20,31.5,0.0,5000,50,10000,0,20-Jun-2019\n"
        + "OPTIDX,NIFTY,20-Jun-2019,11850,PE,10,20,5,18.0,0.0,5000,50,10000,0,20-Jun-2019\n",
        encoding="utf-8",
    )

    udiff_hdr = ",".join(bhav_cfg.new_format.columns) + "\n"

    def _udiff_line(fin: str, exp: str, k: str, opt: str, cls: str, stl: str, lot: str) -> str:
        vals = [
            "2025-12-30", "2025-12-30", "FO", "NSE", fin, "1", "NA", "NIFTY", "NA",
            exp, exp, k, opt, "NIFTY", cls, cls, cls, cls, cls, cls,
            "26000.0", stl, "50000", "0", "1000", "1000000", "10", "0", lot,
            "", "", "", "", "",
        ]
        return ",".join(vals) + "\n"

    (bhav_dir / "fo20251230.csv").write_text(
        udiff_hdr
        + _udiff_line("IDF", "2025-12-30", "", "", "26000.0", "26000.0", "75")
        + _udiff_line("IDO", "2025-12-30", "25900", "CE", "100.5", "26000.0", "75")
        + _udiff_line("IDO", "2025-12-30", "25900", "PE", "0.1", "26000.0", "75")
        + _udiff_line("IDO", "2026-01-06", "26000", "CE", "210.0", "210.0", "65"),
        encoding="utf-8",
    )

    spot_csv = tmp_path / "spot.csv"
    spot_csv.write_text(
        "Date,Close\n2019-06-20,11831.75\n2025-12-30,26000.00\n", encoding="utf-8"
    )
    loader = BhavcopyLoader(
        bhavcopy_dir=bhav_dir,
        spot_csv_path=spot_csv,
        bhavcopy_config=bhav_cfg,
        reference_dir=DEFAULT_REFERENCE_DIR,
        warn_on_placeholder_reference=False,
    )
    old_df = loader.load_eod_chain(date(2019, 6, 20), date(2019, 6, 20))
    ce_2019 = old_df.filter(
        (pl.col("option_type") == "CE") & (pl.col("strike_price") == 11800.0)
    )
    pe_2019 = old_df.filter(
        (pl.col("option_type") == "PE") & (pl.col("strike_price") == 11850.0)
    )
    assert float(ce_2019.get_column("settle_price")[0]) == pytest.approx(31.75, abs=1e-6)
    assert float(pe_2019.get_column("settle_price")[0]) == pytest.approx(18.25, abs=1e-6)

    new_df = loader.load_eod_chain(date(2025, 12, 30), date(2025, 12, 30))
    fut_2025 = new_df.filter(pl.col("instrument_type") == "FUTIDX")
    fut_spread_bps = (
        (float(fut_2025["ask"][0]) - float(fut_2025["bid"][0]))
        / float(fut_2025["settle_price"][0])
        * 10_000.0
    )
    assert fut_spread_bps < 2.0  # Uses futures spread tier (1 bps placeholder), not 15 bps options

    ce_d0 = new_df.filter(
        (pl.col("expiry_date") == date(2025, 12, 30)) & (pl.col("option_type") == "CE")
    )
    pe_d0 = new_df.filter(
        (pl.col("expiry_date") == date(2025, 12, 30)) & (pl.col("option_type") == "PE")
    )
    jan_ce = new_df.filter(pl.col("expiry_date") == date(2026, 1, 6))
    assert float(ce_d0["settle_price"][0]) == pytest.approx(100.0, abs=1e-6)
    assert float(pe_d0["settle_price"][0]) == pytest.approx(0.0, abs=1e-6)
    assert float(ce_d0["ask"][0]) < 105.0
    assert int(ce_d0["lot_size"][0]) == 75
    assert int(jan_ce["lot_size"][0]) == 65


def test_stale_cache_detection_fails_loudly_and_vix_diff_breakdown(tmp_path: Path) -> None:
    """Verify strict_cache raises StaleCacheError on manifest/data/mtime drift & VIX diff stats."""
    import json
    import os

    from data_loading.bhavcopy import StaleCacheError
    from data_loading.config import load_bhavcopy_config

    bhav_cfg = load_bhavcopy_config()
    strat_cfg = load_strategy_config()
    ref_dir = _write_test_reference_tables(
        tmp_path / "ref",
        lot_switch_date=date(2024, 8, 1),
        expiry_switch_date=date(2024, 8, 1),
    )
    bhav_dir = tmp_path / "arch"
    bhav_dir.mkdir()
    days = [
        date(2024, 7, 1),
        date(2024, 7, 2),
        date(2024, 7, 3),
        date(2024, 7, 4),
        date(2024, 7, 5),
        date(2024, 7, 8),
        date(2024, 7, 9),
        date(2024, 7, 10),
    ]
    vols = [0.14, 0.165, 0.135, 0.18, 0.15, 0.205, 0.17, 0.215]
    spot_lines = ["Date,Close"]
    vix_lines = ["Date,Close"]

    for idx, td in enumerate(days):
        spot_px = 24000.0 + idx * 80.0
        vol_v = vols[idx]
        wk_exp = date(2024, 7, 4) if td <= date(2024, 7, 4) else date(2024, 7, 11)
        rows = _build_valid_option_chain_rows(
            t_date=td,
            spot=spot_px,
            monthly_expiry=date(2024, 7, 25),
            weekly_expiry=wk_exp,
            vol=vol_v,
        )
        _write_day_udiff(bhav_dir / f"udiff_{td.isoformat()}.csv", td, rows)
        spot_lines.append(f"{td.isoformat()},{spot_px:.2f}")
        vix_lines.append(f"{td.isoformat()},{(vol_v * 100.0 + 0.5):.2f}")

    spot_csv = tmp_path / "spot.csv"
    vix_csv = tmp_path / "vix.csv"
    spot_csv.write_text("\n".join(spot_lines) + "\n", encoding="utf-8")
    vix_csv.write_text("\n".join(vix_lines) + "\n", encoding="utf-8")

    loader = BhavcopyLoader(
        bhavcopy_dir=bhav_dir,
        spot_csv_path=spot_csv,
        bhavcopy_config=bhav_cfg,
        reference_dir=ref_dir,
        warn_on_placeholder_reference=False,
    )
    chain_df = loader.load_eod_chain(days[0], days[-1])
    ok, msg = loader.verify_cache_integrity()
    assert ok, msg

    strict_loader = BhavcopyLoader(
        bhavcopy_dir=bhav_dir,
        spot_csv_path=spot_csv,
        bhavcopy_config=bhav_cfg,
        reference_dir=ref_dir,
        warn_on_placeholder_reference=False,
        strict_cache=True,
    )
    assert strict_loader.load_eod_chain(days[0], days[-1]).height == chain_df.height

    # 1. Inject corrupt un-normalized dte==0 OPTIDX settle==spot directly into Parquet partition
    part_path = loader.cache_dir / "year=2024" / "data.parquet"
    orig_part = pl.read_parquet(part_path)
    corrupted_part = orig_part.with_columns(
        pl.when((pl.col("instrument_type") == "OPTIDX") & (pl.col("dte") == 0))
        .then(pl.col("underlying_spot"))
        .otherwise(pl.col("settle_price"))
        .alias("settle_price")
    )
    corrupted_part.write_parquet(part_path, compression="zstd", use_pyarrow=True)
    with pytest.raises(StaleCacheError, match="un-normalized dte==0"):
        strict_loader.load_eod_chain(days[0], days[-1])
    orig_part.write_parquet(part_path, compression="zstd", use_pyarrow=True)

    # 2. Bump source file size/mtime without updating manifest -> strict_cache fails loudly
    f0 = bhav_dir / f"udiff_{days[0].isoformat()}.csv"
    st = f0.stat()
    os.utime(f0, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    with pytest.raises(StaleCacheError, match="modified since cache build"):
        strict_loader.assert_cache_fresh()
    loader.sync_cache()  # auto-refreshes modified file
    loader.assert_cache_fresh()

    # 3. Stale proxy_signature raises StaleCacheError on strict_loader, rebuilds otherwise
    m_path = loader.cache_dir / "_cache_manifest.json"
    m_payload = json.loads(m_path.read_text(encoding="utf-8"))
    m_payload["proxy_signature"]["expiry_settle_normalized_v2"] = False
    m_path.write_text(json.dumps(m_payload), encoding="utf-8")
    with pytest.raises(StaleCacheError, match="proxy_signature"):
        strict_loader.load_eod_chain(days[0], days[-1])

    # Non-strict loader rebuilds cleanly from stale manifest
    rebuilt = loader.load_eod_chain(days[0], days[-1])
    assert rebuilt.height == chain_df.height
    loader.assert_cache_fresh()

    # 4. Verify VIX daily-diff correlation + year/expiry-cycle breakdowns populate cleanly
    from data_loading.bhavcopy import IndiaVixLoader

    vix_df = IndiaVixLoader(bhav_cfg.india_vix).load(vix_csv)
    v_rep = validate_real_data_frame(chain_df, strategy_config=strat_cfg, vix_df=vix_df)
    assert v_rep.atm_vix_comparison is not None
    assert v_rep.atm_vix_comparison.n_diff_days == len(days) - 1
    assert math.isfinite(v_rep.atm_vix_comparison.daily_diff_pearson_corr)
    assert v_rep.yearly_vix_breakdown is not None and v_rep.yearly_vix_breakdown.height >= 1
    assert v_rep.expiry_week_vix_breakdown is not None
    assert "DAILY-DIFF" in v_rep.report_text.upper() or "Daily-Diff" in v_rep.report_text
