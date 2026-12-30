from datetime import date, datetime, timedelta, timezone

import pytest

from data import market_calendar as mc


@pytest.fixture(autouse=True)
def no_shared_file(monkeypatch, tmp_path):
    monkeypatch.setenv("MARKET_HOLIDAYS_FILE", str(tmp_path / "missing.txt"))
    mc._file_cache.update(path=None, mtime=None, dates=frozenset())


def test_weekends_are_not_trading_days():
    assert not mc.is_trading_day(date(2027, 1, 2))   # Saturday
    assert not mc.is_trading_day(date(2027, 1, 3))   # Sunday


def test_nse_holidays_are_not_trading_days():
    assert not mc.is_trading_day(date(2026, 12, 25))  # Christmas, Friday
    assert not mc.is_trading_day(date(2027, 1, 26))   # Republic Day, Tuesday
    assert not mc.is_trading_day(date(2027, 10, 29))  # Diwali (muhurat only)


def test_normal_weekdays_are_trading_days():
    assert mc.is_trading_day(date(2026, 12, 31))
    assert mc.is_trading_day(date(2027, 1, 1))
    assert mc.is_trading_day(datetime(2027, 1, 25, 10, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))))


def test_shared_file_adds_dates(tmp_path, monkeypatch):
    f = tmp_path / "nse_holidays.txt"
    f.write_text("# test\n2028-01-26  # Republic Day\nnot-a-date\n\n")
    monkeypatch.setenv("MARKET_HOLIDAYS_FILE", str(f))
    assert not mc.is_trading_day(date(2028, 1, 26))
    assert mc.is_trading_day(date(2028, 1, 27))
    assert not mc.is_trading_day(date(2027, 1, 26))   # built-in list still applies


def test_next_trading_day_skips_weekend_and_holiday():
    assert mc.next_trading_day(date(2027, 1, 22)) == date(2027, 1, 25)  # Fri -> Mon
    assert mc.next_trading_day(date(2027, 1, 25)) == date(2027, 1, 27)  # skips Jan 26


class _FixedNow(datetime):
    """datetime whose now() is pinned, for the market-hours gate."""
    pinned = None

    @classmethod
    def now(cls, tz=None):
        return cls.pinned.astimezone(tz) if tz else cls.pinned


IST_TZ = timezone(timedelta(hours=5, minutes=30))


@pytest.mark.parametrize("when, expected", [
    (datetime(2027, 1, 26, 10, 0, tzinfo=IST_TZ), False),   # Republic Day, Tuesday
    (datetime(2026, 12, 25, 11, 0, tzinfo=IST_TZ), False),  # Christmas, Friday
    (datetime(2027, 1, 2, 10, 0, tzinfo=IST_TZ), False),    # Saturday
    (datetime(2027, 1, 25, 10, 0, tzinfo=IST_TZ), True),    # normal Monday
    (datetime(2027, 1, 25, 8, 0, tzinfo=IST_TZ), False),    # before 09:15
])
def test_orchestrator_market_gate(monkeypatch, when, expected):
    from types import SimpleNamespace
    from datetime import time as dtime
    import core.orchestrator as orch_mod
    _FixedNow.pinned = when
    monkeypatch.setattr(orch_mod, "datetime", _FixedNow)
    fake = SimpleNamespace(market_open=dtime(9, 15), market_close=dtime(15, 30), cfg={}, _IST=IST_TZ)
    assert orch_mod.Orchestrator._market_open(fake) is expected
