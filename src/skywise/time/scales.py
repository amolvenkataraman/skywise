"""Conversions between UTC, TT and UT1, from the pack's leap-second and ΔT tables.

Every time is a count of days from J2000.0 (2000 January 1, 12h) on its own scale. UTC is counted as
if every day had 86,400 seconds, like Python's datetime and POSIX time:

- from 1972, TT = UTC + (TAI − UTC) + 32.184 s, with TAI − UTC from the leap-second table, and
  UT1 = TT − ΔT;
- before 1972, when UTC had no fixed relation to TAI, civil time is taken to be UT1, so
  TT = UTC + ΔT. The two rules meet within 0.1 s at the start of 1972.

ΔT (TT − UT1) is interpolated linearly in the pack's table: measured values up to the pack's date,
then predictions, which grow uncertain by tens of seconds by 2100. No leap seconds are assumed after
the last one in the table.
"""

import numpy as np

from skywise.constants import SECONDS_PER_DAY, TT_MINUS_TAI


class TimeScale:
    """The leap-second and ΔT tables of one pack."""

    def __init__(self, leap_seconds, delta_t):
        """`leap_seconds`: (UTC days from J2000 when each TAI−UTC value starts, value in seconds),
        from 1972 January 1; `delta_t`: (TT days from J2000, ΔT in seconds), evenly spaced or not."""
        starts, values = (np.asarray(a, dtype=float) for a in leap_seconds)
        self._leap_starts, self._leap_values = starts, values
        self._dt_days, self._dt_seconds = (np.asarray(a, dtype=float) for a in delta_t)
        self.first = float(self._dt_days[0])
        self.last = float(self._dt_days[-1])

    def delta_t(self, tt):
        """ΔT = TT − UT1 in seconds, at TT days `tt`."""
        tt = np.asarray(tt, dtype=float)
        if tt.size and (tt.min() < self.first or tt.max() > self.last):
            raise ValueError("time outside the pack's ΔT table")
        return np.interp(tt, self._dt_days, self._dt_seconds)

    def _tt_minus_utc(self, utc):
        """TT − UTC in seconds at UTC days `utc` (UT1 before 1972)."""
        utc = np.asarray(utc, dtype=float)
        index = np.searchsorted(self._leap_starts, utc, side="right") - 1
        leap = self._leap_values[np.clip(index, 0, None)] + TT_MINUS_TAI
        if np.all(index >= 0):
            return leap
        early = self.delta_t(utc + self.delta_t(utc) / SECONDS_PER_DAY)  # UT1 → TT, ΔT changes slowly
        return np.where(index >= 0, leap, early)

    def utc_to_tt(self, utc):
        utc = np.asarray(utc, dtype=float)
        return utc + self._tt_minus_utc(utc) / SECONDS_PER_DAY

    def tt_to_utc(self, tt):
        tt = np.asarray(tt, dtype=float)
        utc = tt - self._tt_minus_utc(tt - 69.184 / SECONDS_PER_DAY) / SECONDS_PER_DAY
        return tt - self._tt_minus_utc(utc) / SECONDS_PER_DAY  # once more, for times near a step

    def tt_to_ut1(self, tt):
        tt = np.asarray(tt, dtype=float)
        return tt - self.delta_t(tt) / SECONDS_PER_DAY
