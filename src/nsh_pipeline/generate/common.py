"""Shared helpers for the synthetic data generator."""
from datetime import date, datetime, timedelta

import numpy as np
from faker import Faker


def make_generators(seed: int):
    """Seeded numpy RNG + Faker; the same seed always produces the same data."""
    rng = np.random.default_rng(seed)
    fake = Faker("en_US")
    fake.seed_instance(seed)
    return rng, fake


def oid(prefix: str, n: int) -> str:
    """Fake 24-hex ObjectId string, e.g. oid("a0", 1) -> "a0000...001"."""
    return f"{prefix}{n:0{24 - len(prefix)}d}"


def iso(d: date) -> str:
    """Mongo Date field as an ISO-8601 string."""
    return f"{d.isoformat()}T00:00:00Z"


def iso_dt(dt: datetime) -> str:
    """Mongo Date field with a time of day, as an ISO-8601 UTC string."""
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def mdy(d: date) -> str:
    """M/D/YYYY string without zero padding, as NSH stores birthdates and card dates."""
    return f"{d.month}/{d.day}/{d.year}"


def money_str(amount: float) -> str:
    """Dollar amount as NSH stores it in string fields, e.g. 1250.75 -> "1,250.75"."""
    return f"{amount:,.2f}"


def random_date(rng, start: date, end: date) -> date:
    """Uniform random date between `start` and `end` inclusive."""
    return start + timedelta(days=int(rng.integers(0, (end - start).days + 1)))


def window_start(reference: date, history_months: int | None = None) -> date:
    """First day of member activity.

    None (generator 1.x): the plan year, i.e. 1 January of the reference year.
    An int (generator 2.x): the first day of the month `history_months - 1` months before the reference
    month, so the window holds exactly `history_months` calendar months (36 -> July 2022 .. June 2025).
    """
    if history_months is None:
        return date(reference.year, 1, 1)
    index = reference.year * 12 + reference.month - 1 - (history_months - 1)
    return date(index // 12, index % 12 + 1, 1)


def month_starts(start: date, end: date) -> list[date]:
    """First day of every month from `start`'s month to `end`'s month, inclusive."""
    months, year, month = [], start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.append(date(year, month, 1))
        year, month = year + month // 12, month % 12 + 1
    return months


def active_months(start: date, end: date) -> float:
    """Length of start..end in months (30.44-day months), at least one day."""
    return max((end - start).days + 1, 1) / 30.44

