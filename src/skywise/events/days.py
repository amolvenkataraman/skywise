"""Events by local calendar day: sunrise, sunset, twilights and golden hours; any body's rise,
transit and set.

Days are calendar dates in a time zone: an IANA name ("Asia/Kolkata"), a tzinfo, or None for the
place's local mean time (its longitude / 15 hours from UTC). A range of days is searched in one
pass and each event is filed under the local date it happens on. An event that doesn't happen
(no sunset in a polar summer) is None, and `up_all_day` / `down_all_day` say why.
"""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo

import numpy as np

from skywise.observe.observer import Observer
from skywise.observe.refraction import HORIZON_REFRACTION_DEG

from .horizon import altitude_crossings, culminations, rise_set_threshold

# Twilights, golden and blue hours: the Sun's centre, geometric altitude (degrees)
CIVIL, NAUTICAL, ASTRONOMICAL = -6.0, -12.0, -18.0
GOLDEN_LOW, GOLDEN_HIGH = -4.0, 6.0  # blue hour: civil dusk to golden_low


@dataclass(frozen=True)
class RiseSet:
    date: date
    rise: datetime | None
    transit: datetime | None
    set: datetime | None
    transit_altitude: float | None  # geometric altitude of the centre on the meridian, degrees
    up_all_day: bool
    down_all_day: bool


@dataclass(frozen=True)
class SunDay(RiseSet):
    civil_dawn: datetime | None
    civil_dusk: datetime | None
    nautical_dawn: datetime | None
    nautical_dusk: datetime | None
    astronomical_dawn: datetime | None
    astronomical_dusk: datetime | None
    golden_morning: tuple[datetime, datetime] | None  # centre from -4° to +6°
    golden_evening: tuple[datetime, datetime] | None
    blue_morning: tuple[datetime, datetime] | None  # centre from -6° to -4°
    blue_evening: tuple[datetime, datetime] | None

    @property
    def sunrise(self) -> datetime | None:
        return self.rise

    @property
    def sunset(self) -> datetime | None:
        return self.set

    @property
    def noon(self) -> datetime | None:
        return self.transit

    @property
    def day_length(self) -> timedelta | None:
        if self.rise and self.set and self.set > self.rise:
            return self.set - self.rise
        return timedelta(days=1) if self.up_all_day else (timedelta(0) if self.down_all_day else None)


def zone(tz, observer: Observer) -> tzinfo:
    """A tzinfo from an IANA name, a tzinfo, or None (the observer's local mean time)."""
    if tz is None:
        minutes = round(observer.longitude * 4.0)
        return timezone(timedelta(minutes=minutes), f"LMT{minutes / 60:+.2f}")
    return ZoneInfo(tz) if isinstance(tz, str) else tz


class _Filed:
    """Events filed under the local date they happen on; the first of a kind on a date wins."""

    def __init__(self, tz: tzinfo, days: list[date]):
        self.tz, self.days = tz, set(days)
        self.by_day: dict[date, dict] = {d: {} for d in days}

    def add(self, key: str, time, mask=None) -> None:
        if mask is not None:
            time = time[np.flatnonzero(mask)]
        if np.size(time.tt) == 0:
            return
        for when in time.astimezone(self.tz):
            day = when.date()
            if day in self.days:
                self.by_day[day].setdefault(key, when)


def _local_window(first: date, last: date, tz: tzinfo) -> tuple[datetime, datetime]:
    """A UTC window that covers every local day from `first` to `last`, with a day spare each side."""
    start = datetime.combine(first - timedelta(days=1), time(0), tz).astimezone(timezone.utc)
    end = datetime.combine(last + timedelta(days=2), time(0), tz).astimezone(timezone.utc)
    return start, end


def _days(first: date, last: date) -> list[date]:
    if last < first:
        raise ValueError("the last day is before the first")
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def _search(body, observer, first, last, tz, thresholds, eph):
    """Culminations over the days, and the crossings of each threshold, filed by local date."""
    days = _days(first, last)
    tz = zone(tz, observer)
    culm = culminations(body, observer, *_local_window(first, last, tz), ephemeris=eph)
    filed = _Filed(tz, days)
    found = altitude_crossings(body, observer, culm, list(thresholds.values()), eph)
    for name, crossing in zip(thresholds, found, strict=True):
        filed.add(f"{name}_up", crossing.time, crossing.rising)
        filed.add(f"{name}_down", crossing.time, ~crossing.rising)
    filed.add("transit", culm.time, culm.upper)
    altitude_at = {}
    upper = np.flatnonzero(culm.upper)
    for i, when in zip(upper, culm.time[upper].astimezone(tz), strict=True):
        altitude_at.setdefault(when.date(), float(culm.altitude[i]))
    return days, filed, altitude_at


def rise_set(body: str, first: date, last: date | None, observer: Observer, tz=None, horizon: float = 0.0,
             ephemeris=None, threshold=None) -> list[RiseSet]:
    """Rise, transit and set of `body` on each local day from `first` to `last` (inclusive).

    Rising and setting follow the almanac (`rise_set_threshold`) unless `threshold` gives another
    definition: the centre's geometric altitude in degrees, or `altitude_threshold(...)`.
    """
    threshold = rise_set_threshold(body, horizon) if threshold is None else threshold
    days, filed, altitude_at = _search(body, observer, first, last or first, tz, {"horizon": threshold},
                                       ephemeris)
    out = []
    for d in days:
        e = filed.by_day[d]
        up, down = _all_day(e, altitude_at.get(d), _up_limit(body))
        out.append(RiseSet(d, e.get("horizon_up"), e.get("transit"), e.get("horizon_down"),
                           altitude_at.get(d), up, down))
    return out


def _up_limit(body: str) -> float:
    """Roughly the centre's altitude at rising, to tell a day spent above the horizon from one below
    when the body neither rises nor sets."""
    return -HORIZON_REFRACTION_DEG - (0.27 if body in ("sun", "moon") else 0.0)


def _all_day(events: dict, transit_altitude, limit: float) -> tuple[bool, bool]:
    if "horizon_up" in events or "horizon_down" in events or transit_altitude is None:
        return False, False
    return transit_altitude > limit, transit_altitude <= limit


def sun_days(first: date, last: date | None, observer: Observer, tz=None, horizon: float = 0.0,
             ephemeris=None, threshold=None) -> list[SunDay]:
    """Sunrise, sunset, noon, the three twilights and the golden and blue hours of each local day.
    `threshold` replaces the almanac's sunrise and sunset as in `rise_set`."""
    threshold = rise_set_threshold("sun", horizon) if threshold is None else threshold
    thresholds = {"horizon": threshold, "civil": CIVIL, "nautical": NAUTICAL,
                  "astronomical": ASTRONOMICAL, "golden_low": GOLDEN_LOW, "golden_high": GOLDEN_HIGH}
    days, filed, altitude_at = _search("sun", observer, first, last or first, tz, thresholds, ephemeris)
    out = []
    for d in days:
        e = filed.by_day[d]
        up, down = _all_day(e, altitude_at.get(d), _up_limit("sun"))
        out.append(SunDay(
            d, e.get("horizon_up"), e.get("transit"), e.get("horizon_down"), altitude_at.get(d), up, down,
            civil_dawn=e.get("civil_up"), civil_dusk=e.get("civil_down"),
            nautical_dawn=e.get("nautical_up"), nautical_dusk=e.get("nautical_down"),
            astronomical_dawn=e.get("astronomical_up"), astronomical_dusk=e.get("astronomical_down"),
            golden_morning=_span(e, "golden_low_up", "golden_high_up"),
            golden_evening=_span(e, "golden_high_down", "golden_low_down"),
            blue_morning=_span(e, "civil_up", "golden_low_up"),
            blue_evening=_span(e, "golden_low_down", "civil_down"),
        ))
    return out


def _span(events: dict, start: str, end: str):
    if start in events and end in events and events[end] > events[start]:
        return events[start], events[end]
    return None
