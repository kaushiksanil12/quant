"""Dated NSE F&O market-session calendar (holidays, CAS 2.0, and 15:30 expiry-day close)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from core.contracts.paths import CONFIGS_REFERENCE_DIR

DEFAULT_HOLIDAYS_CSV = CONFIGS_REFERENCE_DIR / "nse_trading_holidays.csv"
DEFAULT_EXPIRY_RULES_CSV = CONFIGS_REFERENCE_DIR / "nifty_expiry_rules.csv"

CAS2_EFFECTIVE_DATE = date(2026, 12, 7)
OPEN_TIME_IST = time(9, 15)
PRE_CAS2_CLOSE_IST = time(15, 30)
CAS2_NON_EXPIRING_CLOSE_IST = time(15, 45)
EXPIRING_INDEX_CLOSE_IST = time(15, 30)

_WEEKDAY_BY_NAME: dict[str, int] = {
    "MONDAY": 0,
    "TUESDAY": 1,
    "WEDNESDAY": 2,
    "THURSDAY": 3,
    "FRIDAY": 4,
    "SATURDAY": 5,
    "SUNDAY": 6,
}


@dataclass(frozen=True, slots=True)
class ExpiryRule:
    """Effective-dated weekly expiry weekday rule."""

    effective_from: date
    effective_to: date | None
    weekly_weekday: int
    holiday_shift_rule: str


@dataclass(frozen=True, slots=True)
class MarketSessionStatus:
    """Resolved NSE F&O session state for a specific IST timestamp."""

    trade_date: date
    is_open: bool
    label: str
    is_holiday: bool
    holiday_name: str | None
    is_weekend: bool
    is_expiry_day: bool
    open_ist: str | None
    close_ist: str | None
    expiring_close_ist: str | None
    reason: str


def _iter_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        return []
    reader = csv.DictReader(lines)
    return [{k.strip(): (v or "").strip() for k, v in row.items() if k} for row in reader]


def load_holidays(
    csv_path: Path = DEFAULT_HOLIDAYS_CSV,
    *,
    extra_holidays: set[date] | None = None,
) -> dict[date, str]:
    """Load dated NSE F&O holidays mapping ``date -> holiday_name``."""
    holidays: dict[date, str] = {}
    for row in _iter_csv_rows(csv_path):
        raw_d = row.get("holiday_date", "")
        if not raw_d:
            continue
        try:
            holidays[date.fromisoformat(raw_d)] = row.get("holiday_name") or "NSE_HOLIDAY"
        except ValueError:
            continue
    if extra_holidays:
        for d in extra_holidays:
            holidays.setdefault(d, "CONFIGURED_HOLIDAY")
    return holidays


def load_expiry_rules(csv_path: Path = DEFAULT_EXPIRY_RULES_CSV) -> list[ExpiryRule]:
    """Load effective-dated NIFTY weekly expiry weekday rules."""
    rules: list[ExpiryRule] = []
    for row in _iter_csv_rows(csv_path):
        if row.get("symbol", "NIFTY").upper() != "NIFTY":
            continue
        raw_from = row.get("effective_from", "")
        raw_to = row.get("effective_to", "")
        wd_name = row.get("weekly_expiry_weekday", "").upper()
        if not raw_from or wd_name not in _WEEKDAY_BY_NAME:
            continue
        rules.append(
            ExpiryRule(
                effective_from=date.fromisoformat(raw_from),
                effective_to=date.fromisoformat(raw_to) if raw_to else None,
                weekly_weekday=_WEEKDAY_BY_NAME[wd_name],
                holiday_shift_rule=row.get("holiday_shift_rule", "PREVIOUS_TRADING_DAY"),
            )
        )
    rules.sort(key=lambda r: r.effective_from)
    return rules


def _is_trading_day(d: date, holidays: dict[date, str]) -> bool:
    return d.weekday() < 5 and d not in holidays


def _active_expiry_rule(d: date, rules: list[ExpiryRule]) -> ExpiryRule | None:
    for rule in rules:
        if d >= rule.effective_from and (rule.effective_to is None or d <= rule.effective_to):
            return rule
    return None


def _shift_previous_trading_day(d: date, holidays: dict[date, str]) -> date:
    cur = d
    while not _is_trading_day(cur, holidays):
        cur -= timedelta(days=1)
    return cur


def is_calendar_expiry_day(
    d: date,
    *,
    holidays: dict[date, str],
    rules: list[ExpiryRule],
) -> bool:
    """Return True if ``d`` is the weekly NIFTY expiry day (including holiday shift)."""
    if not _is_trading_day(d, holidays):
        return False
    rule = _active_expiry_rule(d, rules)
    if rule is None:
        return False
    # Check this week's nominal expiry weekday (Monday=0..Sunday=6).
    week_start = d - timedelta(days=d.weekday())
    nominal = week_start + timedelta(days=rule.weekly_weekday)
    effective_expiry = _shift_previous_trading_day(nominal, holidays)
    return d == effective_expiry


def resolve_market_session_status(
    now_ist: datetime,
    *,
    holidays_csv: Path = DEFAULT_HOLIDAYS_CSV,
    expiry_rules_csv: Path = DEFAULT_EXPIRY_RULES_CSV,
    extra_holidays: set[date] | None = None,
    is_expiry_day_override: bool | None = None,
) -> MarketSessionStatus:
    """Resolve whether NSE F&O is open at ``now_ist`` using dated calendar rules."""
    naive = now_ist.replace(tzinfo=None)
    td = naive.date()
    holidays = load_holidays(holidays_csv, extra_holidays=extra_holidays)
    rules = load_expiry_rules(expiry_rules_csv)

    if td.weekday() >= 5:
        return MarketSessionStatus(
            trade_date=td,
            is_open=False,
            label="WEEKEND",
            is_holiday=False,
            holiday_name=None,
            is_weekend=True,
            is_expiry_day=False,
            open_ist=None,
            close_ist=None,
            expiring_close_ist=None,
            reason=f"weekend:{td.strftime('%A').lower()}",
        )

    if td in holidays:
        name = holidays[td]
        return MarketSessionStatus(
            trade_date=td,
            is_open=False,
            label="HOLIDAY",
            is_holiday=True,
            holiday_name=name,
            is_weekend=False,
            is_expiry_day=False,
            open_ist=None,
            close_ist=None,
            expiring_close_ist=None,
            reason=f"holiday:{name}",
        )

    expiry_day = (
        is_expiry_day_override
        if is_expiry_day_override is not None
        else is_calendar_expiry_day(td, holidays=holidays, rules=rules)
    )
    open_t = OPEN_TIME_IST
    if td < CAS2_EFFECTIVE_DATE:
        close_t = PRE_CAS2_CLOSE_IST
        exp_close_t = PRE_CAS2_CLOSE_IST
    else:
        exp_close_t = EXPIRING_INDEX_CLOSE_IST
        close_t = EXPIRING_INDEX_CLOSE_IST if expiry_day else CAS2_NON_EXPIRING_CLOSE_IST

    open_str = open_t.strftime("%H:%M")
    close_str = close_t.strftime("%H:%M")
    exp_close_str = exp_close_t.strftime("%H:%M")
    cur_t = naive.time()

    if cur_t < open_t:
        return MarketSessionStatus(
            trade_date=td,
            is_open=False,
            label="PRE_OPEN",
            is_holiday=False,
            holiday_name=None,
            is_weekend=False,
            is_expiry_day=expiry_day,
            open_ist=open_str,
            close_ist=close_str,
            expiring_close_ist=exp_close_str,
            reason=f"before_open:{open_str}_ist",
        )

    if cur_t < close_t:
        lbl = "OPEN_EXPIRY" if expiry_day else "OPEN"
        return MarketSessionStatus(
            trade_date=td,
            is_open=True,
            label=lbl,
            is_holiday=False,
            holiday_name=None,
            is_weekend=False,
            is_expiry_day=expiry_day,
            open_ist=open_str,
            close_ist=close_str,
            expiring_close_ist=exp_close_str,
            reason="expiry_session_1530_close" if expiry_day else f"regular_session_{close_str}",
        )

    lbl_closed = "CLOSED_EXPIRY_1530" if expiry_day and td >= CAS2_EFFECTIVE_DATE else "AFTER_CLOSE"
    return MarketSessionStatus(
        trade_date=td,
        is_open=False,
        label=lbl_closed,
        is_holiday=False,
        holiday_name=None,
        is_weekend=False,
        is_expiry_day=expiry_day,
        open_ist=open_str,
        close_ist=close_str,
        expiring_close_ist=exp_close_str,
        reason=f"after_close:{close_str}_ist",
    )


def parse_hhmm(hhmm: str | None) -> time | None:
    if not hhmm or ":" not in hhmm:
        return None
    try:
        h, m = hhmm.split(":", 1)
        return time(int(h), int(m))
    except ValueError:
        return None


def gap_overlaps_market_session(
    gap_start_ist: datetime,
    gap_end_ist: datetime,
    session: MarketSessionStatus,
) -> bool:
    """Return True if a gap overlaps ``[open_ist, close_ist]`` on ``session.trade_date``."""
    open_t = parse_hhmm(session.open_ist)
    close_t = parse_hhmm(session.close_ist)
    if open_t is None or close_t is None:
        return False
    sess_start = datetime.combine(session.trade_date, open_t)
    sess_end = datetime.combine(session.trade_date, close_t)
    g_start = gap_start_ist.replace(tzinfo=None)
    g_end = gap_end_ist.replace(tzinfo=None)
    return g_end > sess_start and g_start < sess_end
