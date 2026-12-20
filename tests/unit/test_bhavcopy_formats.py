"""Golden unit tests for OLD vs UDiFF NSE bhavcopy parsing, auto-detection, & spot joins."""

from __future__ import annotations

import zipfile
from datetime import date
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from data_loading.bhavcopy.formats import (
    BhavcopyFormatError,
    BhavcopyFormatKind,
    detect_bhavcopy_format,
    parse_bhavcopy_file,
    read_raw_bhavcopy_table,
)
from data_loading.bhavcopy.loader import BhavcopyLoader
from data_loading.bhavcopy.spot import (
    IndexSpotLoader,
    MissingSpotDataError,
    join_spot_by_trade_date,
)
from data_loading.config import load_bhavcopy_config

# 9 rows representing the exact same contracts (weekly CE/PE, monthly CE/PE, FUTIDX + BANKNIFTY)
_OLD_SAMPLE_CSV = "\n".join(
    [
        (
            "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,"
            "CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP"
        ),
        (
            "FUTIDX,NIFTY,25-JUL-2024,0,XX,24050.0,24150.0,24020.0,"
            "24100.0,24105.0,1500,27118.125,85000,1200,04-JUL-2024"
        ),
        (
            "OPTIDX,NIFTY,11-JUL-2024,24000,CE,220.0,255.0,210.0,"
            "240.0,242.0,3200,1920.0,120000,5000,04-JUL-2024"
        ),
        (
            "OPTIDX,NIFTY,11-JUL-2024,24000,PE,150.0,165.0,130.0,"
            "140.0,142.0,2800,980.0,110000,-3000,04-JUL-2024"
        ),
        (
            "OPTIDX,NIFTY,25-JUL-2024,24000,CE,410.0,440.0,400.0,"
            "425.0,426.0,2100,2231.25,95000,2500,04-JUL-2024"
        ),
        (
            "OPTIDX,NIFTY,25-JUL-2024,24000,PE,335.0,350.0,315.0,"
            "325.0,327.0,1900,1543.75,90000,1800,04-JUL-2024"
        ),
        (
            "OPTIDX,NIFTY,25-JUL-2024,24500,CE,190.0,215.0,185.0,"
            "200.0,201.0,1400,700.0,65000,400,04-JUL-2024"
        ),
        (
            "OPTIDX,NIFTY,25-JUL-2024,23500,PE,195.0,210.0,175.0,"
            "180.0,182.0,1300,585.0,62000,-900,04-JUL-2024"
        ),
        (
            "OPTIDX,NIFTY,25-JUL-2024,25000,CE,70.0,85.0,65.0,"
            "75.0,76.0,900,168.75,45000,300,04-JUL-2024"
        ),
        (
            "OPTIDX,BANKNIFTY,25-JUL-2024,52000,CE,500.0,550.0,480.0,"
            "520.0,520.0,1000,520.0,40000,100,04-JUL-2024"
        ),
        "",
    ]
)

_UDIFF_VALID_CSV = "\n".join(
    [
        (
            "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,"
            "XpryDt,FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,"
            "ClsPric,LastPric,PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,"
            "ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,TtlNbOfTxsExctd,SsnId,NewBrdLotQty,"
            "Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4"
        ),
        (
            "2024-07-04,2024-07-04,FO,NSE,IDF,1,,NIFTY,,2024-07-25,2024-07-25,,XX,NIFTYFUT,"
            "24050.0,24150.0,24020.0,24100.0,24100.0,24000.0,24000.0,24105.0,85000,1200,"
            "1500,2711812500.0,100,F1,25,,,,,"
        ),
        (
            "2024-07-04,2024-07-04,FO,NSE,IDO,2,,NIFTY,,2024-07-11,2024-07-11,24000,CE,NIFTYCE,"
            "220.0,255.0,210.0,240.0,240.0,230.0,24000.0,242.0,120000,5000,"
            "3200,192000000.0,200,F1,25,,,,,"
        ),
        (
            "2024-07-04,2024-07-04,FO,NSE,IDO,3,,NIFTY,,2024-07-11,2024-07-11,24000,PE,NIFTYPE,"
            "150.0,165.0,130.0,140.0,140.0,155.0,24000.0,142.0,110000,-3000,"
            "2800,98000000.0,180,F1,25,,,,,"
        ),
        (
            "2024-07-04,2024-07-04,FO,NSE,IDO,4,,NIFTY,,2024-07-25,2024-07-25,24000,CE,NIFTYCE,"
            "410.0,440.0,400.0,425.0,425.0,405.0,24000.0,426.0,95000,2500,"
            "2100,223125000.0,150,F1,25,,,,,"
        ),
        (
            "2024-07-04,2024-07-04,FO,NSE,IDO,5,,NIFTY,,2024-07-25,2024-07-25,24000,PE,NIFTYPE,"
            "335.0,350.0,315.0,325.0,325.0,340.0,24000.0,327.0,90000,1800,"
            "1900,154375000.0,140,F1,25,,,,,"
        ),
        (
            "2024-07-04,2024-07-04,FO,NSE,IDO,6,,NIFTY,,2024-07-25,2024-07-25,24500,CE,NIFTYCE,"
            "190.0,215.0,185.0,200.0,200.0,195.0,24000.0,201.0,65000,400,"
            "1400,70000000.0,90,F1,25,,,,,"
        ),
        (
            "2024-07-04,2024-07-04,FO,NSE,IDO,7,,NIFTY,,2024-07-25,2024-07-25,23500,PE,NIFTYPE,"
            "195.0,210.0,175.0,180.0,180.0,190.0,24000.0,182.0,62000,-900,"
            "1300,58500000.0,80,F1,25,,,,,"
        ),
        (
            "2024-07-04,2024-07-04,FO,NSE,IDO,8,,NIFTY,,2024-07-25,2024-07-25,25000,CE,NIFTYCE,"
            "70.0,85.0,65.0,75.0,75.0,72.0,24000.0,76.0,45000,300,"
            "900,16875000.0,50,F1,25,,,,,"
        ),
        (
            "2024-07-04,2024-07-04,FO,NSE,IDO,9,,BANKNIFTY,,2024-07-25,2024-07-25,52000,CE,BNK,"
            "500.0,550.0,480.0,520.0,520.0,490.0,52000.0,520.0,40000,100,"
            "1000,52000000.0,60,F1,15,,,,,"
        ),
        "",
    ]
)


def _write_spot_csv(path: Path) -> Path:
    path.write_text("Date,Close\n2024-07-04,24000.0\n", encoding="utf-8")
    return path


def test_format_auto_detection_and_corrupted_header_error(tmp_path: Path) -> None:
    """Auto-detect OLD vs UDiFF from CSV and ZIP headers, and fail loudly on bad headers."""
    cfg = load_bhavcopy_config()

    old_csv = tmp_path / "fo04JUL2024bhav.csv"
    old_csv.write_text(_OLD_SAMPLE_CSV, encoding="utf-8")

    udiff_zip = tmp_path / "BhavCopy_NSE_FO_20240704.zip"
    with zipfile.ZipFile(udiff_zip, "w") as zf:
        zf.writestr("BhavCopy_NSE_FO_20240704.csv", _UDIFF_VALID_CSV)

    old_hdrs, _ = read_raw_bhavcopy_table(old_csv)
    new_hdrs, _ = read_raw_bhavcopy_table(udiff_zip)
    assert detect_bhavcopy_format(old_hdrs, cfg) == BhavcopyFormatKind.OLD
    assert detect_bhavcopy_format(new_hdrs, cfg) == BhavcopyFormatKind.UDIFF

    # Corrupted / unknown column triggers explicit BhavcopyFormatError
    bad_csv = tmp_path / "corrupt.csv"
    bad_csv.write_text(
        _OLD_SAMPLE_CSV.replace("SETTLE_PR", "UNKNOWN_COL"),
        encoding="utf-8",
    )
    bad_hdrs, _ = read_raw_bhavcopy_table(bad_csv)
    with pytest.raises(BhavcopyFormatError, match="UNKNOWN_COL"):
        detect_bhavcopy_format(bad_hdrs, cfg)


def test_old_and_udiff_golden_samples_produce_identical_schema_and_values(
    tmp_path: Path,
) -> None:
    """Golden 9-row files in OLD and UDiFF formats produce bit-identical validated frames."""
    old_dir = tmp_path / "old_dir"
    new_dir = tmp_path / "new_dir"
    old_dir.mkdir()
    new_dir.mkdir()

    (old_dir / "fo04JUL2024bhav.csv").write_text(_OLD_SAMPLE_CSV, encoding="utf-8")
    with zipfile.ZipFile(new_dir / "BhavCopy_NSE_FO_20240704.zip", "w") as zf:
        zf.writestr("BhavCopy_NSE_FO_20240704.csv", _UDIFF_VALID_CSV)

    spot_csv = _write_spot_csv(tmp_path / "nifty_spot.csv")

    loader_old = BhavcopyLoader(
        bhavcopy_dir=old_dir,
        spot_csv_path=spot_csv,
        warn_on_placeholder_reference=False,
    )
    loader_new = BhavcopyLoader(
        bhavcopy_dir=new_dir,
        spot_csv_path=None,  # UDiFF carries UndrlygPric=24000.0 directly
        warn_on_placeholder_reference=False,
    )

    df_old = loader_old.load_eod_chain(date(2024, 7, 4), date(2024, 7, 4))
    df_new = loader_new.load_eod_chain(date(2024, 7, 4), date(2024, 7, 4))

    assert df_old.height == 8  # 8 NIFTY rows; BANKNIFTY row excluded cleanly
    assert_frame_equal(df_old, df_new)
    assert set(df_old.get_column("symbol").to_list()) == {"NIFTY"}


def test_index_spot_loader_fails_loudly_on_missing_date(tmp_path: Path) -> None:
    """Legacy bhavcopy load raises MissingSpotDataError if spot CSV lacks that trade date."""
    cfg = load_bhavcopy_config()
    old_csv = tmp_path / "fo04JUL2024bhav.csv"
    old_csv.write_text(_OLD_SAMPLE_CSV, encoding="utf-8")
    _, parsed = parse_bhavcopy_file(old_csv, cfg)

    spot_csv = tmp_path / "wrong_date_spot.csv"
    spot_csv.write_text("Date,Close\n2024-07-03,23950.0\n", encoding="utf-8")
    spot_df = IndexSpotLoader(cfg.index_spot).load(spot_csv)

    with pytest.raises(MissingSpotDataError, match="2024-07-04"):
        join_spot_by_trade_date(parsed, spot_df)


def test_reference_price_mode_settle_vs_close_config(tmp_path: Path) -> None:
    """SETTLE vs CLOSE reference_price_mode centers proxy quotes on settle vs close."""
    old_dir = tmp_path / "old_dir"
    old_dir.mkdir()
    (old_dir / "fo04JUL2024bhav.csv").write_text(_OLD_SAMPLE_CSV, encoding="utf-8")
    spot_csv = _write_spot_csv(tmp_path / "nifty_spot.csv")

    loader_settle = BhavcopyLoader(
        bhavcopy_dir=old_dir,
        spot_csv_path=spot_csv,
        cache_dir=tmp_path / "cache_settle",
        reference_price_mode="SETTLE",
        warn_on_placeholder_reference=False,
    )
    loader_close = BhavcopyLoader(
        bhavcopy_dir=old_dir,
        spot_csv_path=spot_csv,
        cache_dir=tmp_path / "cache_close",
        reference_price_mode="CLOSE",
        warn_on_placeholder_reference=False,
    )

    df_s = loader_settle.load_eod_chain(date(2024, 7, 4), date(2024, 7, 4))
    df_c = loader_close.load_eod_chain(date(2024, 7, 4), date(2024, 7, 4))

    assert df_s.get_column("close").equals(df_c.get_column("close"))
    assert df_s.get_column("settle_price").equals(df_c.get_column("settle_price"))

    fut_s = df_s.filter(pl.col("instrument_type") == "FUTIDX").row(0, named=True)
    fut_c = df_c.filter(pl.col("instrument_type") == "FUTIDX").row(0, named=True)
    assert 0.5 * (float(fut_s["bid"]) + float(fut_s["ask"])) == pytest.approx(24105.0, abs=0.1)
    assert 0.5 * (float(fut_c["bid"]) + float(fut_c["ask"])) == pytest.approx(24100.0, abs=0.1)
