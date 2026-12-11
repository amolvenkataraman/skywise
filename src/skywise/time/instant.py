"""`Time`: one instant or an array of them, and `at()`, which makes one from what a caller has."""

from datetime import date, datetime, timedelta, timezone

import numpy as np

from skywise.constants import SECONDS_PER_DAY

from .scales import TimeScale

J2000_UTC = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
_J2000_NP = np.datetime64("2000-01-01T12:00:00", "us")
_MICROSECOND = timedelta(microseconds=1)


class Time:
    """Instants as TT days from J2000.0: a float for one instant, an array for many.

    Quantities that depend only on the instants (UT1, the Earth's orientation) are computed once
    and kept, so every body observed at the same `Time` shares them.
    """

    __slots__ = ("_cache", "scale", "tt")

    def __init__(self, tt, scale: TimeScale, ut1=None):
        """`ut1` (days from J2000.0) overrides the scale's ΔT, as when UT1 is known from elsewhere."""
        self.tt = np.asarray(tt, dtype=float) if np.ndim(tt) else float(tt)
        self.scale = scale
        self._cache: dict = {}
        if ut1 is not None:
            self._cache["ut1"] = np.asarray(ut1, dtype=float) if np.ndim(ut1) else float(ut1)
            self._cache["delta_t"] = (self.tt - self._cache["ut1"]) * SECONDS_PER_DAY

    @property
    def shape(self) -> tuple:
        return np.shape(self.tt)

    def __len__(self) -> int:
        return len(self.tt)

    def __getitem__(self, index) -> "Time":
        return Time(np.asarray(self.tt)[index], self.scale)

    def __repr__(self) -> str:
        if not self.shape:
            return f"Time({self.utc.isoformat(timespec='seconds')})"
        return f"Time({self.shape[0]} instants)" if len(self.shape) == 1 else f"Time(shape {self.shape})"

    def _cached(self, key, compute):
        if key not in self._cache:
            self._cache[key] = compute()
        return self._cache[key]

    @property
    def ut1(self):
        """UT1 days from J2000.0."""
        return self._cached("ut1", lambda: self.scale.tt_to_ut1(self.tt))

    @property
    def delta_t(self):
        """ΔT = TT − UT1, seconds."""
        return self._cached("delta_t", lambda: self.scale.delta_t(self.tt))

    @property
    def orientation(self):
        """The Earth's orientation (precession, nutation, sidereal time) at these instants."""
        from skywise.frames.earth import orientation

        return self._cached("orientation", lambda: orientation(self.tt, self.ut1))

    @property
    def utc(self):
        """A timezone-aware UTC datetime, or a numpy datetime64[us] array (UTC) for many instants."""
        days = self.scale.tt_to_utc(self.tt)
        if not self.shape:
            return J2000_UTC + timedelta(microseconds=round(float(days) * SECONDS_PER_DAY * 1e6))
        return _J2000_NP + np.round(days * SECONDS_PER_DAY * 1e6).astype("timedelta64[us]")

    def astimezone(self, tz):
        """Aware datetimes in `tz` (a tzinfo): one, or a list for many instants."""
        utc = self.utc
        if not self.shape:
            return utc.astimezone(tz)
        return [_from_datetime64(u).astimezone(tz) for u in np.ravel(utc)]

    def offset(self, days) -> "Time":
        """These instants shifted by `days` (TT)."""
        return Time(np.add(self.tt, days), self.scale)


def at(when, scale: TimeScale | None = None) -> Time:
    """A `Time` from an aware datetime, a sequence of them, numpy datetime64 values (taken as UTC),
    an ISO 8601 string with an offset, or a `Time` (returned as is)."""
    if isinstance(when, Time):
        return when
    if scale is None:
        from skywise.pack import default_pack

        scale = default_pack().timescale
    return Time(scale.utc_to_tt(_utc_days(when)), scale)


def _utc_days(when):
    if isinstance(when, str):
        when = datetime.fromisoformat(when.replace("Z", "+00:00"))
    if isinstance(when, datetime):
        if when.tzinfo is None or when.utcoffset() is None:
            raise ValueError("naive datetime: give it a timezone, e.g. tzinfo=timezone.utc")
        return ((when - J2000_UTC) / _MICROSECOND) / (SECONDS_PER_DAY * 1e6)
    if isinstance(when, date):
        raise TypeError("a date is not an instant: pass a datetime, or use the day-based functions")
    array = np.asarray(when)
    if np.issubdtype(array.dtype, np.datetime64):
        micro = (array.astype("datetime64[us]") - _J2000_NP).astype(np.int64)
        return micro / (SECONDS_PER_DAY * 1e6)
    if array.dtype == object:
        return np.vectorize(_utc_days, otypes=[float])(array)
    raise TypeError(f"cannot read an instant from {type(when).__name__}")


def _from_datetime64(value) -> datetime:
    micro = int((value - _J2000_NP).astype("timedelta64[us]").astype(np.int64))
    return J2000_UTC + timedelta(microseconds=micro)
