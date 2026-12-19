"""Point-in-time reference tables (lot sizes, expiry rules, holidays, risk-free rates)."""

from __future__ import annotations

import calendar
import csv
import logging
import warnings
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum
from pathlib import Path

from data.schemas import ExpiryType, InstrumentType

logger = logging.getLogger(__name__)

DEFAULT_REFERENCE_DIR = Path(__file__).resolve().parent / "reference"

_WEEKDAY_NAME_TO_INT: dict[str, int] = {
    "MONDAY": 0,
    "TUESDAY": 1,
    "WEDNESDAY": 2,
    "THURSDAY": 3,
    "FRIDAY": 4,
    "SATURDAY": 5,
    "SUNDAY": 6,
}


class PlaceholderReferenceWarning(UserWarning):
    """Warning emitted when reference tables contain unverified placeholder rows."""


class ReferenceLookupError(ValueError):
    """Raised when no valid point-in-time reference rule covers a trade date."""


class HolidayShiftRule(StrEnum):
    """Exchange rule when a nominal expiry date falls on a holiday or weekend."""

    PREVIOUS_TRADING_DAY = "PREVIOUS_TRADING_DAY"


@dataclass(frozen=True, slots=True)
class LotSizeRuleRow:
    """Single effective-dated contract multiplier rule."""

    symbol: str
    effective_from: date
    effective_to: date | None
    lot_size: int
    is_placeholder: bool
    source_note: str

    def applies_on(self, symbol: str, as_of_date: date) -> bool:
        if symbol.upper() != self.symbol:
            return False
        if as_of_date < self.effective_from:
            return False
        return not (self.effective_to is not None and as_of_date > self.effective_to)


@dataclass(frozen=True, slots=True)
class ExpiryRuleRow:
    """Effective-dated weekly/monthly expiry weekday and holiday shift policy."""

    symbol: str
    effective_from: date
    effective_to: date | None
    weekly_expiry_weekday: int
    monthly_expiry_weekday: int
    holiday_shift_rule: HolidayShiftRule
    is_placeholder: bool
    source_note: str

    def applies_on(self, symbol: str, as_of_date: date) -> bool:
        if symbol.upper() != self.symbol:
            return False
        if as_of_date < self.effective_from:
            return False
        return not (self.effective_to is not None and as_of_date > self.effective_to)


@dataclass(frozen=True, slots=True)
class HolidayRow:
    """Exchange clearing/trading holiday entry."""

    holiday_date: date
    holiday_name: str
    segment: str
    is_placeholder: bool
    source_note: str


@dataclass(frozen=True, slots=True)
class RiskFreeRateRow:
    """Effective-dated annualized risk-free rate entry (T-bill / MIBOR)."""

    effective_from: date
    effective_to: date | None
    annualized_rate: float
    rate_benchmark: str
    is_placeholder: bool
    source_note: str

    def applies_on(self, as_of_date: date) -> bool:
        if as_of_date < self.effective_from:
            return False
        return not (self.effective_to is not None and as_of_date > self.effective_to)


@dataclass(frozen=True, slots=True)
class ReferenceTables:
    """Validated bundle of point-in-time NSE/RBI reference tables."""

    lot_sizes: tuple[LotSizeRuleRow, ...]
    expiry_rules: tuple[ExpiryRuleRow, ...]
    holidays: frozenset[date]
    holiday_rows: tuple[HolidayRow, ...]
    risk_free_rates: tuple[RiskFreeRateRow, ...]
    has_placeholders: bool


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Reference CSV not found: {path}")
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        raise ValueError(f"Reference CSV is empty: {path}")
    reader = csv.DictReader(lines)
    return [
        {k.strip(): (v or "").strip() for k, v in row.items() if k is not None}
        for row in reader
    ]


def _parse_bool(raw: str) -> bool:
    low = raw.strip().lower()
    if low in {"true", "1", "yes"}:
        return True
    if low in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid boolean flag in reference table: {raw!r}")


def _parse_opt_date(raw: str) -> date | None:
    if not raw.strip():
        return None
    return date.fromisoformat(raw.strip())


def _parse_weekday(raw: str) -> int:
    key = raw.strip().upper()
    if key in _WEEKDAY_NAME_TO_INT:
        return _WEEKDAY_NAME_TO_INT[key]
    if key.isdigit() and 0 <= int(key) <= 6:
        return int(key)
    raise ValueError(f"Invalid expiry weekday {raw!r}.")


def _validate_disjoint_ranges(
    items: list[tuple[str, date, date | None]],
    label: str,
) -> None:
    by_sym: dict[str, list[tuple[date, date | None]]] = {}
    for sym, s_d, e_d in items:
        if e_d is not None and e_d < s_d:
            raise ValueError(f"{label} ({sym}): effective_to {e_d} < effective_from {s_d}.")
        by_sym.setdefault(sym, []).append((s_d, e_d))
    for sym, spans in by_sym.items():
        ordered = sorted(spans, key=lambda x: x[0])
        for i in range(len(ordered) - 1):
            curr_s, curr_e = ordered[i]
            nxt_s, _ = ordered[i + 1]
            if curr_e is None:
                raise ValueError(
                    f"{label} ({sym}): open-ended rule starting {curr_s} precedes {nxt_s}."
                )
            if curr_e >= nxt_s:
                raise ValueError(
                    f"{label} ({sym}): overlapping effective dates ({curr_s}..{curr_e}) "
                    f"and {nxt_s}."
                )


def load_reference_tables(
    reference_dir: Path = DEFAULT_REFERENCE_DIR,
    *,
    warn_on_placeholder: bool = True,
) -> ReferenceTables:
    """Load and validate all CSV reference tables in ``reference_dir``."""
    lot_raw = _read_csv_rows(reference_dir / "nifty_lot_sizes.csv")
    lot_rows = tuple(
        LotSizeRuleRow(
            symbol=r["symbol"].upper(),
            effective_from=date.fromisoformat(r["effective_from"]),
            effective_to=_parse_opt_date(r["effective_to"]),
            lot_size=int(r["lot_size"]),
            is_placeholder=_parse_bool(r["is_placeholder"]),
            source_note=r["source_note"],
        )
        for r in lot_raw
    )
    if any(row.lot_size <= 0 for row in lot_rows):
        raise ValueError("All reference lot sizes must be positive integers.")
    _validate_disjoint_ranges(
        [(r.symbol, r.effective_from, r.effective_to) for r in lot_rows],
        "nifty_lot_sizes",
    )

    exp_raw = _read_csv_rows(reference_dir / "nifty_expiry_rules.csv")
    exp_rows = tuple(
        ExpiryRuleRow(
            symbol=r["symbol"].upper(),
            effective_from=date.fromisoformat(r["effective_from"]),
            effective_to=_parse_opt_date(r["effective_to"]),
            weekly_expiry_weekday=_parse_weekday(r["weekly_expiry_weekday"]),
            monthly_expiry_weekday=_parse_weekday(r["monthly_expiry_weekday"]),
            holiday_shift_rule=HolidayShiftRule(r["holiday_shift_rule"].upper()),
            is_placeholder=_parse_bool(r["is_placeholder"]),
            source_note=r["source_note"],
        )
        for r in exp_raw
    )
    _validate_disjoint_ranges(
        [(r.symbol, r.effective_from, r.effective_to) for r in exp_rows],
        "nifty_expiry_rules",
    )

    hol_raw = _read_csv_rows(reference_dir / "nse_trading_holidays.csv")
    hol_rows = tuple(
        HolidayRow(
            holiday_date=date.fromisoformat(r["holiday_date"]),
            holiday_name=r["holiday_name"],
            segment=r["segment"].upper(),
            is_placeholder=_parse_bool(r["is_placeholder"]),
            source_note=r["source_note"],
        )
        for r in hol_raw
    )
    hol_dates = frozenset(h.holiday_date for h in hol_rows)

    rf_raw = _read_csv_rows(reference_dir / "risk_free_rates.csv")
    rf_rows = tuple(
        RiskFreeRateRow(
            effective_from=date.fromisoformat(r["effective_from"]),
            effective_to=_parse_opt_date(r["effective_to"]),
            annualized_rate=float(r["annualized_rate"]),
            rate_benchmark=r["rate_benchmark"],
            is_placeholder=_parse_bool(r["is_placeholder"]),
            source_note=r["source_note"],
        )
        for r in rf_raw
    )
    _validate_disjoint_ranges(
        [("INR", r.effective_from, r.effective_to) for r in rf_rows],
        "risk_free_rates",
    )

    has_placeholders = any(
        [
            any(r.is_placeholder for r in lot_rows),
            any(r.is_placeholder for r in exp_rows),
            any(r.is_placeholder for r in hol_rows),
            any(r.is_placeholder for r in rf_rows),
        ]
    )
    if has_placeholders and warn_on_placeholder:
        msg = (
            f"Loaded PLACEHOLDER reference table(s) from {reference_dir}. "
            "TODO: Verify NIFTY lot size history, expiry weekday circular shifts, NSE F&O "
            "holiday calendar, and T-bill/MIBOR rates before production research."
        )
        logger.warning(msg)
        warnings.warn(msg, PlaceholderReferenceWarning, stacklevel=2)

    return ReferenceTables(
        lot_sizes=lot_rows,
        expiry_rules=exp_rows,
        holidays=hol_dates,
        holiday_rows=hol_rows,
        risk_free_rates=rf_rows,
        has_placeholders=has_placeholders,
    )


def resolve_lot_size_on_date(
    tables: ReferenceTables,
    symbol: str,
    trade_date: date,
) -> int:
    """Resolve point-in-time contract lot size strictly from rules active on ``trade_date``."""
    sym = symbol.upper()
    matches = [row for row in tables.lot_sizes if row.applies_on(sym, trade_date)]
    if len(matches) != 1:
        raise ReferenceLookupError(
            f"Expected 1 lot-size rule for {sym} on {trade_date.isoformat()}, found {len(matches)}."
        )
    return matches[0].lot_size


def resolve_expiry_rule_on_date(
    tables: ReferenceTables,
    symbol: str,
    trade_date: date,
) -> ExpiryRuleRow:
    """Resolve point-in-time expiry weekday and holiday-shift rule on ``trade_date``."""
    sym = symbol.upper()
    matches = [row for row in tables.expiry_rules if row.applies_on(sym, trade_date)]
    if len(matches) != 1:
        raise ReferenceLookupError(
            f"Expected 1 expiry rule for {sym} on {trade_date.isoformat()}, found {len(matches)}."
        )
    return matches[0]


def resolve_risk_free_rate_on_date(tables: ReferenceTables, trade_date: date) -> float:
    """Resolve point-in-time annualized risk-free rate active on ``trade_date``."""
    matches = [row for row in tables.risk_free_rates if row.applies_on(trade_date)]
    if len(matches) != 1:
        raise ReferenceLookupError(
            f"Expected 1 risk-free rate row on {trade_date.isoformat()}, found {len(matches)}."
        )
    return matches[0].annualized_rate


def is_trading_day(day: date, holidays: frozenset[date]) -> bool:
    """Return True if ``day`` is a Mon-Fri weekday not listed in ``holidays``."""
    return day.weekday() < 5 and day not in holidays


def expected_trading_days(
    start_date: date,
    end_date: date,
    holidays: frozenset[date],
) -> list[date]:
    """Generate ordered weekday sessions in ``[start_date, end_date]`` excluding holidays."""
    if end_date < start_date:
        raise ValueError("end_date must be >= start_date.")
    out: list[date] = []
    curr = start_date
    while curr <= end_date:
        if is_trading_day(curr, holidays):
            out.append(curr)
        curr += timedelta(days=1)
    return out


def shift_nominal_expiry_for_holiday(
    nominal_expiry: date,
    holidays: frozenset[date],
    rule: HolidayShiftRule = HolidayShiftRule.PREVIOUS_TRADING_DAY,
) -> date:
    """Advance/shift nominal expiry onto a valid trading day per ``rule``."""
    if rule != HolidayShiftRule.PREVIOUS_TRADING_DAY:
        raise ValueError(f"Unsupported holiday shift rule: {rule}")
    curr = nominal_expiry
    while not is_trading_day(curr, holidays):
        curr -= timedelta(days=1)
    return curr


def nominal_last_weekday_of_month(year: int, month: int, target_weekday: int) -> date:
    """Compute the final occurrence of ``target_weekday`` (0=Mon..6=Sun) in ``(year, month)``."""
    last_dom = calendar.monthrange(year, month)[1]
    candidate = date(year, month, last_dom)
    offset = (candidate.weekday() - target_weekday) % 7
    return candidate - timedelta(days=offset)


def classify_contract_expiry_type_pit(
    *,
    trade_date: date,
    expiry_date: date,
    instrument_type: InstrumentType,
    tables: ReferenceTables,
    symbol: str = "NIFTY",
) -> ExpiryType:
    """Classify ``WEEKLY`` vs ``MONTHLY`` using point-in-time expiry & holiday rules."""
    if instrument_type == InstrumentType.FUTIDX:
        return ExpiryType.MONTHLY

    rule = resolve_expiry_rule_on_date(tables, symbol, trade_date)
    nom_monthly = nominal_last_weekday_of_month(
        expiry_date.year, expiry_date.month, rule.monthly_expiry_weekday
    )
    eff_monthly = shift_nominal_expiry_for_holiday(
        nom_monthly, tables.holidays, rule.holiday_shift_rule
    )
    return ExpiryType.MONTHLY if expiry_date == eff_monthly else ExpiryType.WEEKLY
