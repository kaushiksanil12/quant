"""Downloader for public NSE F&O bhavcopy archives, Nifty 50 spot closes, & India VIX."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import io
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from contracts.paths import (
    india_vix_csv_path,
    nifty_spot_csv_path,
    nse_fo_bronze_dir,
    nse_indices_bronze_dir,
    nse_indices_daily_bronze_dir,
)
from data_loading.config import (
    DEFAULT_BHAVCOPY_CONFIG_PATH,
    DEFAULT_REFERENCE_DIR,
    load_bhavcopy_config,
)
from data_loading.reference_tables import (
    expected_trading_days,
    load_reference_tables,
)

logger = logging.getLogger(__name__)

_DEFAULT_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
}
_MISSING_CACHE_FILENAME = "_missing_archive_dates.json"
_CUTOVER_PROBE_WINDOW_DAYS = 14


class NseAccessBlockedError(RuntimeError):
    """Raised when NSE responds with HTTP 403 / WAF / HTML anti-bot gate."""


@dataclass(frozen=True, slots=True)
class DownloadSummary:
    """Counts and diagnostics for a completed archive fetch run."""

    start_date: date
    end_date: date
    bhavcopy_downloaded: int
    bhavcopy_cached: int
    bhavcopy_404_skipped: int
    index_downloaded: int
    index_cached: int
    index_404_skipped: int
    spot_csv_path: Path
    vix_csv_path: Path


def _udiff_url(day: date) -> tuple[str, str]:
    ymd = day.strftime("%Y%m%d")
    name = f"BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
    return f"https://nsearchives.nseindia.com/content/fo/{name}", name


def _legacy_url(day: date) -> tuple[str, str]:
    mon = day.strftime("%b").upper()
    yyyy = day.strftime("%Y")
    ddmmyy = f"{day.strftime('%d')}{mon}{yyyy}"
    name = f"fo{ddmmyy}bhav.csv.zip"
    url = (
        "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/"
        f"{yyyy}/{mon}/{name}"
    )
    return url, name


def _ind_close_url(day: date) -> tuple[str, str]:
    tag = day.strftime("%d%m%Y")
    name = f"ind_close_all_{tag}.csv"
    return f"https://nsearchives.nseindia.com/content/indices/{name}", name


def _pr_zip_url(day: date) -> tuple[str, str]:
    tag = day.strftime("%d%m%y")
    name = f"PR{tag}.zip"
    return f"https://nsearchives.nseindia.com/archives/equities/bhavcopy/pr/{name}", name


def _extract_fo_from_pr_zip(payload: bytes) -> bytes | None:
    """Extract embedded ``fo*.zip`` inside an NSE daily ``PR*.zip`` bundle if present."""
    try:
        with zipfile.ZipFile(io.BytesIO(payload), "r") as zf:
            for member in zf.namelist():
                low = Path(member).name.lower()
                if low.startswith("fo") and low.endswith(".zip"):
                    inner_bytes = zf.read(member)
                    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner_zf:
                        if any(n.lower().endswith(".csv") for n in inner_zf.namelist()):
                            return inner_bytes
    except zipfile.BadZipFile:
        return None
    return None


def _fetch_bytes(
    url: str,
    *,
    timeout_sec: float = 20.0,
    max_retries: int = 3,
) -> tuple[int, bytes]:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers=_DEFAULT_HEADERS, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                status = int(getattr(resp, "status", 200))
                payload = resp.read()
                ctype = str(resp.headers.get("Content-Type", "")).lower()
                if "text/html" in ctype or payload.lstrip()[:15].lower().startswith(
                    b"<!doctype html"
                ):
                    raise NseAccessBlockedError(
                        f"NSE returned an HTML page / anti-bot gate instead of data for {url}."
                    )
                return status, payload
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return 404, b""
            if exc.code in {401, 403, 429}:
                raise NseAccessBlockedError(
                    f"NSE archive access blocked with HTTP {exc.code} for {url}. "
                    "Do not bypass anti-bot controls; download manually in a browser if gated."
                ) from exc
            last_exc = exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc

        if attempt < max_retries:
            time.sleep(0.4 * (attempt + 1))

    if last_exc is not None:
        raise last_exc
    return 500, b""


def _extract_index_rows_from_csv_text(
    raw_text: str,
    *,
    file_date: date,
    source_name: str,
    spot_rows: list[tuple[str, float]],
    vix_rows: list[tuple[str, float]],
) -> None:
    reader = csv.DictReader(io.StringIO(raw_text))
    if not reader.fieldnames:
        return

    norm_fields = {f.strip().lower(): f for f in reader.fieldnames if f is not None}
    name_col = (
        norm_fields.get("index name")
        or norm_fields.get("index")
        or norm_fields.get("security")
    )
    close_col = (
        norm_fields.get("closing index value")
        or norm_fields.get("close")
        or norm_fields.get("close_price")
        or norm_fields.get("closing index")
    )
    if name_col is None or close_col is None:
        logger.warning("Unrecognized index headers in %s: %s", source_name, reader.fieldnames)
        return

    ind_sec_col = norm_fields.get("ind_sec")
    for row in reader:
        if ind_sec_col is not None and (row.get(ind_sec_col) or "").strip().upper() == "N":
            continue
        idx_name = (row.get(name_col) or "").strip().upper()
        close_raw = (row.get(close_col) or "").strip()
        if not close_raw or close_raw == "-":
            continue
        try:
            close_val = float(close_raw)
        except ValueError:
            continue
        if close_val <= 0.0:
            continue
        if idx_name in {"NIFTY 50", "CNX NIFTY", "S&P CNX NIFTY"}:
            spot_rows.append((file_date.isoformat(), close_val))
        elif idx_name == "INDIA VIX":
            vix_rows.append((file_date.isoformat(), close_val))


def _extract_spot_and_vix_from_index_csvs(
    index_dir: Path,
    *,
    spot_out: Path,
    vix_out: Path,
) -> tuple[int, int]:
    """Parse downloaded daily ``ind_close_all_*.csv`` & fallback ``PR*.zip`` into spot/VIX CSVs."""
    spot_rows: list[tuple[str, float]] = []
    vix_rows: list[tuple[str, float]] = []

    for csv_path in sorted(index_dir.glob("ind_close_all_*.csv")):
        stem = csv_path.stem
        tag = stem.removeprefix("ind_close_all_")
        try:
            file_date = date(int(tag[4:8]), int(tag[2:4]), int(tag[0:2]))
        except (ValueError, IndexError):
            logger.warning("Skipping index CSV with unexpected filename %s", csv_path.name)
            continue
        _extract_index_rows_from_csv_text(
            csv_path.read_text(encoding="utf-8", errors="replace"),
            file_date=file_date,
            source_name=csv_path.name,
            spot_rows=spot_rows,
            vix_rows=vix_rows,
        )

    for pr_zip in sorted(index_dir.glob("PR*.zip")):
        tag = pr_zip.stem.removeprefix("PR")
        try:
            yy = int(tag[4:6])
            file_date = date(2000 + yy, int(tag[2:4]), int(tag[0:2]))
        except (ValueError, IndexError):
            continue
        try:
            with zipfile.ZipFile(pr_zip, "r") as zf:
                for member in zf.namelist():
                    low = Path(member).name.lower()
                    if low.startswith("pr") and low.endswith(".csv"):
                        txt = zf.read(member).decode("utf-8", errors="replace")
                        _extract_index_rows_from_csv_text(
                            txt,
                            file_date=file_date,
                            source_name=f"{pr_zip.name}::{member}",
                            spot_rows=spot_rows,
                            vix_rows=vix_rows,
                        )
        except zipfile.BadZipFile:
            logger.warning("Skipping corrupted PR zip %s", pr_zip.name)

    if spot_rows:
        spot_df = (
            pl.DataFrame(
                spot_rows, schema={"Date": pl.String(), "Close": pl.Float64()}, orient="row"
            )
            .unique(subset=["Date"], keep="last")
            .sort("Date")
        )
        spot_out.parent.mkdir(parents=True, exist_ok=True)
        spot_df.write_csv(spot_out)
    if vix_rows:
        vix_df = (
            pl.DataFrame(
                vix_rows, schema={"Date": pl.String(), "Close": pl.Float64()}, orient="row"
            )
            .unique(subset=["Date"], keep="last")
            .sort("Date")
        )
        vix_out.parent.mkdir(parents=True, exist_ok=True)
        vix_df.write_csv(vix_out)

    return len(spot_rows), len(vix_rows)


def _load_missing_cache(cache_path: Path) -> tuple[set[str], set[str]]:
    if not cache_path.exists():
        return set(), set()
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return set(payload.get("fo_404", [])), set(payload.get("ind_404", []))
    except Exception:
        return set(), set()


def _save_missing_cache(cache_path: Path, fo_404: set[str], ind_404: set[str]) -> None:
    tmp = cache_path.with_suffix(".tmp.json")
    tmp.write_text(
        json.dumps(
            {"fo_404": sorted(fo_404), "ind_404": sorted(ind_404)},
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(tmp, cache_path)


def download_nse_archive_range(
    *,
    start_date: date,
    end_date: date,
    raw_dir: Path | None = None,
    bhavcopy_config_path: Path = DEFAULT_BHAVCOPY_CONFIG_PATH,
    reference_dir: Path = DEFAULT_REFERENCE_DIR,
    delay_sec: float = 0.10,
    max_workers: int = 4,
    use_missing_cache: bool = True,
    retry_missing: bool = False,
) -> DownloadSummary:
    """Download public NSE F&O bhavcopy archives & daily index closes cleanly."""
    if end_date < start_date:
        raise ValueError("end_date must be >= start_date.")
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1.")

    cfg = load_bhavcopy_config(bhavcopy_config_path)
    ref_tables = load_reference_tables(reference_dir, warn_on_placeholder=False)
    days = expected_trading_days(start_date, end_date, ref_tables.holidays)

    if raw_dir is None:
        fo_dir = nse_fo_bronze_dir()
        idx_dir = nse_indices_daily_bronze_dir()
        missing_path = nse_indices_bronze_dir() / _MISSING_CACHE_FILENAME
        spot_out = nifty_spot_csv_path()
        vix_out = india_vix_csv_path()
    else:
        fo_dir = raw_dir / "fo"
        idx_dir = raw_dir / "indices"
        missing_path = raw_dir / _MISSING_CACHE_FILENAME
        spot_out = raw_dir / "nifty_spot.csv"
        vix_out = raw_dir / "india_vix.csv"
    fo_dir.mkdir(parents=True, exist_ok=True)
    idx_dir.mkdir(parents=True, exist_ok=True)

    fo_missing_known, ind_missing_known = _load_missing_cache(missing_path)
    fresh_cutoff = end_date - timedelta(days=7)

    lock = threading.Lock()
    new_fo_404: set[str] = set()
    new_ind_404: set[str] = set()
    recovered_fo: set[str] = set()
    recovered_ind: set[str] = set()
    counters = {
        "b_dl": 0,
        "b_cache": 0,
        "b_404": 0,
        "i_dl": 0,
        "i_cache": 0,
        "i_404": 0,
        "done": 0,
    }
    total_days = len(days)

    def _process_day(td: date) -> None:
        iso = td.isoformat()
        near_cutover = abs((td - cfg.udiff_cutover_date).days) <= _CUTOVER_PROBE_WINDOW_DAYS
        if td >= cfg.udiff_cutover_date:
            fo_url, fo_name = _udiff_url(td)
            alt_url, alt_name = _legacy_url(td)
        else:
            fo_url, fo_name = _legacy_url(td)
            alt_url, alt_name = _udiff_url(td)

        fo_path = fo_dir / fo_name
        alt_path = fo_dir / alt_name

        b_state = ""
        if fo_path.exists() or alt_path.exists():
            b_state = "cache"
        elif (
            use_missing_cache
            and not retry_missing
            and td < fresh_cutoff
            and iso in fo_missing_known
        ):
            b_state = "404"
        else:
            status, data = _fetch_bytes(fo_url)
            if status == 200 and data:
                fo_path.write_bytes(data)
                b_state = "dl"
            elif status == 404 and (near_cutover or retry_missing):
                alt_status, alt_data = _fetch_bytes(alt_url)
                if alt_status == 200 and alt_data:
                    alt_path.write_bytes(alt_data)
                    b_state = "dl"
                elif retry_missing:
                    pr_u, _ = _pr_zip_url(td)
                    pr_st, pr_bytes = _fetch_bytes(pr_u)
                    fo_embedded = _extract_fo_from_pr_zip(pr_bytes) if pr_st == 200 else None
                    if fo_embedded is not None:
                        fo_path.write_bytes(fo_embedded)
                        b_state = "dl"
                    else:
                        b_state = "404"
                else:
                    b_state = "404"
            else:
                b_state = "404"
            if delay_sec > 0:
                time.sleep(delay_sec)

        idx_url, idx_name = _ind_close_url(td)
        idx_path = idx_dir / idx_name
        pr_url, pr_name = _pr_zip_url(td)
        pr_path = idx_dir / pr_name
        i_state = ""
        if idx_path.exists() or pr_path.exists():
            i_state = "cache"
        elif (
            use_missing_cache
            and not retry_missing
            and td < fresh_cutoff
            and iso in ind_missing_known
        ):
            i_state = "404"
        else:
            status_i, data_i = _fetch_bytes(idx_url)
            if status_i == 200 and data_i:
                idx_path.write_bytes(data_i)
                i_state = "dl"
            elif retry_missing:
                pr_status, pr_data = _fetch_bytes(pr_url)
                if pr_status == 200 and pr_data:
                    pr_path.write_bytes(pr_data)
                    i_state = "dl"
                else:
                    i_state = "404"
            else:
                i_state = "404"
            if delay_sec > 0:
                time.sleep(delay_sec)

        with lock:
            if b_state == "dl":
                counters["b_dl"] += 1
                recovered_fo.add(iso)
            elif b_state == "cache":
                counters["b_cache"] += 1
                recovered_fo.add(iso)
            else:
                counters["b_404"] += 1
                if td < fresh_cutoff:
                    new_fo_404.add(iso)

            if i_state == "dl":
                counters["i_dl"] += 1
                recovered_ind.add(iso)
            elif i_state == "cache":
                counters["i_cache"] += 1
                recovered_ind.add(iso)
            else:
                counters["i_404"] += 1
                if td < fresh_cutoff:
                    new_ind_404.add(iso)

            counters["done"] += 1
            if counters["done"] % 250 == 0 or counters["done"] == total_days:
                if use_missing_cache and (
                    new_fo_404 or new_ind_404 or recovered_fo or recovered_ind
                ):
                    _save_missing_cache(
                        missing_path,
                        (fo_missing_known - recovered_fo) | new_fo_404,
                        (ind_missing_known - recovered_ind) | new_ind_404,
                    )
                logger.info(
                    "NSE archive progress %d/%d (%s) | FO(dl=%d, cache=%d, 404=%d) | "
                    "IND(dl=%d, cache=%d, 404=%d)",
                    counters["done"],
                    total_days,
                    iso,
                    counters["b_dl"],
                    counters["b_cache"],
                    counters["b_404"],
                    counters["i_dl"],
                    counters["i_cache"],
                    counters["i_404"],
                )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_process_day, td) for td in days]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()

    if use_missing_cache and (new_fo_404 or new_ind_404 or recovered_fo or recovered_ind):
        _save_missing_cache(
            missing_path,
            (fo_missing_known - recovered_fo) | new_fo_404,
            (ind_missing_known - recovered_ind) | new_ind_404,
        )

    n_spot, n_vix = _extract_spot_and_vix_from_index_csvs(
        idx_dir, spot_out=spot_out, vix_out=vix_out
    )
    logger.info(
        "NSE download summary [%s..%s]: FO(dl=%d, cached=%d, 404=%d) | "
        "IND(dl=%d, cached=%d, 404=%d) | spot_rows=%d, vix_rows=%d",
        start_date.isoformat(),
        end_date.isoformat(),
        counters["b_dl"],
        counters["b_cache"],
        counters["b_404"],
        counters["i_dl"],
        counters["i_cache"],
        counters["i_404"],
        n_spot,
        n_vix,
    )
    return DownloadSummary(
        start_date=start_date,
        end_date=end_date,
        bhavcopy_downloaded=counters["b_dl"],
        bhavcopy_cached=counters["b_cache"],
        bhavcopy_404_skipped=counters["b_404"],
        index_downloaded=counters["i_dl"],
        index_cached=counters["i_cache"],
        index_404_skipped=counters["i_404"],
        spot_csv_path=spot_out,
        vix_csv_path=vix_out,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for fetching public NSE F&O bhavcopy & index closes."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Download public NSE F&O bhavcopy archives & daily index closes."
    )
    parser.add_argument("--start-date", type=date.fromisoformat, required=True)
    parser.add_argument("--end-date", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional override root; defaults to QUAT_DATA_ROOT/bronze layout.",
    )
    parser.add_argument("--bhavcopy-config", type=Path, default=DEFAULT_BHAVCOPY_CONFIG_PATH)
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR)
    parser.add_argument("--delay-sec", type=float, default=0.10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--retry-missing",
        action="store_true",
        help="Re-probe missing/404 dates using mirror and PR archive fallbacks.",
    )
    args = parser.parse_args(argv)

    summary = download_nse_archive_range(
        start_date=args.start_date,
        end_date=args.end_date,
        raw_dir=args.raw_dir,
        bhavcopy_config_path=args.bhavcopy_config,
        reference_dir=args.reference_dir,
        delay_sec=args.delay_sec,
        max_workers=args.workers,
        retry_missing=args.retry_missing,
    )
    print(
        f"Downloaded {summary.bhavcopy_downloaded} F&O + {summary.index_downloaded} index files "
        f"(cached={summary.bhavcopy_cached}/{summary.index_cached}, "
        f"404_skipped={summary.bhavcopy_404_skipped}/{summary.index_404_skipped}). "
        f"Spot={summary.spot_csv_path}, VIX={summary.vix_csv_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
