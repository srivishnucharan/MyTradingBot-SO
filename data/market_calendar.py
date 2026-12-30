"""NSE/BSE trading-day calendar: weekends and exchange trading holidays.

`is_trading_day()` is False on Saturday, Sunday and any weekday that NSE lists
as a trading holiday (BSE follows the same equity list).

Holiday dates come from two places, merged:
  1. BUILTIN_HOLIDAYS below (NSE circulars for 2026 and 2027).
  2. A shared text file named by the MARKET_HOLIDAYS_FILE env var
     (default: /market-holidays/nse_holidays.txt): one YYYY-MM-DD date per line, `#` starts a
     comment. On the droplet this is /root/market-holidays/nse_holidays.txt.

Each December NSE publishes next year's list. Add those dates to the shared
file (no rebuild needed: it is re-read when it changes). If a year has no
dates at all, every weekday counts as a trading day and a warning is logged.
"""
from __future__ import annotations

import logging
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Union

log = logging.getLogger(__name__)

IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_HOLIDAYS_FILE = "/market-holidays/nse_holidays.txt"

BUILTIN_HOLIDAYS = frozenset(date.fromisoformat(d) for d in (
    # 2026 (NSE circular FAOP71777, 12 Dec 2025)
    "2026-01-15",  # Maharashtra municipal elections (special, FAOP72262)
    "2026-01-26",  # Republic Day
    "2026-03-03",  # Holi
    "2026-03-26",  # Shri Ram Navami
    "2026-03-31",  # Shri Mahavir Jayanti
    "2026-04-03",  # Good Friday
    "2026-04-14",  # Dr. Baba Saheb Ambedkar Jayanti
    "2026-05-01",  # Maharashtra Day
    "2026-05-28",  # Bakri Id
    "2026-06-26",  # Muharram
    "2026-09-14",  # Ganesh Chaturthi
    "2026-10-02",  # Mahatma Gandhi Jayanti
    "2026-10-20",  # Dussehra
    "2026-11-10",  # Diwali-Balipratipada
    "2026-11-24",  # Prakash Gurpurb Sri Guru Nanak Dev
    "2026-12-25",  # Christmas
    # 2027 (NSE circular FAOP78112, 22 Dec 2026)
    "2027-01-26",  # Republic Day
    "2027-03-10",  # Id-Ul-Fitr (Ramadan Eid)
    "2027-03-22",  # Holi
    "2027-03-26",  # Good Friday
    "2027-04-14",  # Dr. Baba Saheb Ambedkar Jayanti
    "2027-04-15",  # Shri Ram Navami
    "2027-04-19",  # Shri Mahavir Jayanti
    "2027-05-17",  # Bakri Id
    "2027-06-16",  # Muharram
    "2027-10-29",  # Diwali Laxmi Pujan (Muhurat session only)
))

_file_cache: dict = {"path": None, "mtime": None, "dates": frozenset()}
_warned_years: set = set()


def _holidays_file() -> str:
    return os.environ.get("MARKET_HOLIDAYS_FILE") or DEFAULT_HOLIDAYS_FILE


def parse_holidays(text: str) -> frozenset:
    """Dates from the shared-file format: YYYY-MM-DD per line, '#' comments."""
    out = set()
    for line in text.splitlines():
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        try:
            out.add(date.fromisoformat(s[:10]))
        except ValueError:
            log.warning("Ignoring bad holiday line: %r", line)
    return frozenset(out)


def _file_holidays() -> frozenset:
    path = _holidays_file()
    try:
        mtime = Path(path).stat().st_mtime
    except OSError:
        return frozenset()
    if _file_cache["path"] == path and _file_cache["mtime"] == mtime:
        return _file_cache["dates"]
    try:
        dates = parse_holidays(Path(path).read_text())
    except OSError as e:
        log.warning("Could not read holiday file %s: %s", path, e)
        return frozenset()
    _file_cache.update(path=path, mtime=mtime, dates=dates)
    return dates


def holidays() -> frozenset:
    """All known trading holidays (built-in list plus the shared file)."""
    return BUILTIN_HOLIDAYS | _file_holidays()


def _as_date(d: Union[date, datetime, None]) -> date:
    if d is None:
        return datetime.now(IST).date()
    if isinstance(d, datetime):
        return d.date()
    return d


def is_holiday(d: Union[date, datetime, None] = None) -> bool:
    d = _as_date(d)
    hs = holidays()
    if d.year not in {h.year for h in hs} and d.year not in _warned_years:
        _warned_years.add(d.year)
        log.warning("No NSE holiday list for %s: every weekday counts as a "
                    "trading day. Add the dates to %s.", d.year, _holidays_file())
    return d in hs


def is_trading_day(d: Union[date, datetime, None] = None) -> bool:
    """True on Mon-Fri that are not NSE trading holidays. Default: today (IST)."""
    d = _as_date(d)
    return d.weekday() < 5 and not is_holiday(d)


def next_trading_day(d: Union[date, datetime, None] = None) -> date:
    """The first trading day strictly after `d` (default: today, IST)."""
    d = _as_date(d) + timedelta(days=1)
    for _ in range(30):
        if is_trading_day(d):
            return d
        d += timedelta(days=1)
    return d
