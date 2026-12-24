"""CLI for ingesting live L1 broker bid/ask drops and calibrating slippage spreads."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from backend.broker.spreads.calibrator import calibrate_spreads_pure
from backend.broker.spreads.config import load_spreads_config
from backend.broker.spreads.models import (
    FileDropL1QuoteProvider,
    KiteEnvL1QuoteProvider,
    SpreadSnapshotLogger,
)
from core.contracts.paths import spread_samples_silver_dir

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Ingest live L1 broker bid/ask drops or API quotes, append Parquet, and calibrate."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    cfg = load_spreads_config()
    parser = argparse.ArgumentParser(
        description="Log live NIFTY futures/options L1 bid/ask spreads and calibrate costs."
    )
    parser.add_argument(
        "--provider",
        choices=["csv_json", "kite"],
        default="csv_json",
        help="Quote source adapter ('csv_json' for broker export files, 'kite' for API).",
    )
    parser.add_argument("--import-file", type=Path, default=None)
    parser.add_argument("--kite-symbols", nargs="*", default=[])
    parser.add_argument("--symbol", type=str, default="NIFTY")
    parser.add_argument("--tick-size", type=float, default=0.05)
    parser.add_argument("--store-dir", type=Path, default=spread_samples_silver_dir())
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--strict-calibration", action="store_true")
    parser.add_argument("--min-days", type=int, default=cfg.calibration_thresholds.min_trading_days)
    parser.add_argument(
        "--min-samples",
        type=int,
        default=cfg.calibration_thresholds.min_samples_per_bucket,
    )
    args = parser.parse_args(argv)

    snap_logger = SpreadSnapshotLogger(args.store_dir)
    if args.provider == "csv_json":
        if args.import_file is None:
            if not args.calibrate:
                parser.error("Provide --import-file or --calibrate.")
        else:
            prov = FileDropL1QuoteProvider(args.import_file)
            recs = prov.fetch_snapshots(symbol=args.symbol, tick_size=args.tick_size)
            n_written = snap_logger.append(recs)
            logger.info("Ingested %d L1 quote snapshot(s).", n_written)
    elif args.provider == "kite":
        kite_prov = KiteEnvL1QuoteProvider(trading_symbols=args.kite_symbols)
        recs = kite_prov.fetch_snapshots(symbol=args.symbol, tick_size=args.tick_size)
        n_written = snap_logger.append(recs)
        logger.info("Polled %d L1 quote snapshot(s) via Kite.", n_written)

    if args.calibrate:
        all_df = snap_logger.load_all()
        summary_df, cal = calibrate_spreads_pure(
            all_df,
            min_days=args.min_days,
            min_samples_per_bucket=args.min_samples,
            strict_sufficiency=args.strict_calibration,
            spreads_config=cfg,
        )
        print(summary_df)
        print(json.dumps(cal, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
