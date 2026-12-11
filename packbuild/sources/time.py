"""Leap seconds and ΔT (TT − UT1) for the pack, 1949 to 2102.

- Leap seconds: IERS `leap-seconds.list` (public domain).
- 1949–1962: USNO `historic_deltat.data` (McCarthy & Babcock 1986; US government work), half-yearly.
- 1962 on: IERS EOP 20 C04 UT1−UTC (daily), with TAI−UTC from USNO `tai-utc.dat`, which carries
  the 1961–1971 "rubber second" formulas; then USNO `finals2000A.all` (IERS Bulletin A) for the
  last weeks and its year of predictions.
- After that: an extrapolation that continues the last value and the mean rate of the last ten
  years, curving like the long-term tidal parabola of Stephenson, Morrison & Hohenkerk (2016,
  Proc. R. Soc. A 472:20160404, CC BY 4.0): ΔT'' = 65 s per century². Its error grows to tens of
  seconds by 2100 (Huber 2006 gives about 37 s, 1σ, for 80 years).
"""

from datetime import date
from pathlib import Path

import numpy as np

from skywise.constants import J2000_JD, TT_MINUS_TAI

FILES = {
    "leap-seconds.list": "https://hpiers.obspm.fr/iers/bul/bulc/ntp/leap-seconds.list",
    "historic_deltat.data": "https://maia.usno.navy.mil/ser7/historic_deltat.data",
    "eopc04.1962-now": "https://hpiers.obspm.fr/iers/eop/eopc04/eopc04.1962-now",
    "tai-utc.dat": "https://maia.usno.navy.mil/ser7/tai-utc.dat",
    "finals2000A.all": "https://maia.usno.navy.mil/ser7/finals2000A.all",
}
MJD_J2000 = J2000_JD - 2400000.5  # 51544.5
NTP_EPOCH_MJD = 15020.0  # 1900 January 1
SAMPLE_DAYS = 10  # measured ΔT is kept every 10 days: linear interpolation then errs by about 1 ms
FUTURE_SAMPLE_DAYS = 30
TIDAL_CURVATURE = 65.0 / 36525.0**2  # s per day², the second derivative of 32.5 s · (century)²
RATE_YEARS = 10


def leap_seconds(folder: Path) -> tuple[list[list], str]:
    """[[UTC date, TAI−UTC]] from 1972, and the list's expiry date."""
    rows, expires = [], None
    for line in (folder / "leap-seconds.list").read_text().splitlines():
        if line.startswith("#@"):
            expires = _mjd_to_iso(int(line.split()[1]) / 86400.0 + NTP_EPOCH_MJD)
        elif line and not line.startswith("#"):
            seconds, value = line.split()[:2]
            rows.append([_mjd_to_iso(int(seconds) / 86400.0 + NTP_EPOCH_MJD), int(value)])
    return rows, expires


def _tai_minus_utc(folder: Path):
    """f(MJD) -> TAI−UTC in seconds, from tai-utc.dat (offset + (MJD − base) × rate)."""
    starts, offsets, bases, rates = [], [], [], []
    for line in (folder / "tai-utc.dat").read_text().splitlines():
        if "TAI-UTC=" not in line:
            continue
        starts.append(float(line.split("=JD")[1].split()[0]) - 2400000.5)
        tail = line.split("TAI-UTC=")[1].replace("S", " ").replace("X", " ").replace("(MJD -", " ")
        numbers = [float(x.rstrip(".)")) for x in tail.split() if x not in ("+", ")")]
        offsets.append(numbers[0])
        bases.append(numbers[1])
        rates.append(numbers[2])
    starts, offsets, bases, rates = map(np.array, (starts, offsets, bases, rates))

    def tai_utc(mjd):
        i = np.searchsorted(starts, mjd, side="right") - 1
        if np.any(i < 0):
            raise ValueError("tai-utc.dat starts in 1961")
        return offsets[i] + (mjd - bases[i]) * rates[i]

    return tai_utc


def delta_t(folder: Path, end_tt: float) -> tuple[np.ndarray, dict]:
    """(n, 2): TT days from J2000 and ΔT in seconds, from 1949 to `end_tt`."""
    tai_utc = _tai_minus_utc(folder)
    # 1949-1962: USNO's historic table (decimal years, TT − UT1)
    historic = np.loadtxt(folder / "historic_deltat.data", skiprows=2, usecols=(0, 1))
    early = historic[(historic[:, 0] >= 1948.99) & (historic[:, 0] < 1962.0)]
    early_tt = (early[:, 0] - 2000.0) * 365.25  # decimal years as Julian years from J2000
    # 1962 on: C04 daily UT1−UTC at 0h UTC
    c04 = np.loadtxt(folder / "eopc04.1962-now", comments="#", usecols=(4, 7))
    mjd, dut1 = c04[:, 0], c04[:, 1]
    # then Bulletin A (final, then predicted) for the days C04 does not have yet
    finals_mjd, finals_dut1, predicted = _finals(folder)
    observed_until = max(mjd[-1], finals_mjd[~predicted].max())
    after = finals_mjd > mjd[-1]
    mjd = np.concatenate([mjd, finals_mjd[after]])
    dut1 = np.concatenate([dut1, finals_dut1[after]])
    keep = np.arange(0, len(mjd), SAMPLE_DAYS)
    keep = np.union1d(keep, [len(mjd) - 1])
    mjd, dut1 = mjd[keep], dut1[keep]
    leap = tai_utc(mjd) + TT_MINUS_TAI
    measured_dt = leap - dut1
    measured_tt = mjd - MJD_J2000 + leap / 86400.0
    # after the last value: continue its level and recent rate, curving with the tidal parabola
    t0, dt0 = measured_tt[-1], measured_dt[-1]
    recent = measured_tt > t0 - RATE_YEARS * 365.25
    rate = np.polyfit(measured_tt[recent], measured_dt[recent], 1)[0]
    future_tt = np.arange(t0 + FUTURE_SAMPLE_DAYS, end_tt + FUTURE_SAMPLE_DAYS, FUTURE_SAMPLE_DAYS)
    future_dt = dt0 + rate * (future_tt - t0) + 0.5 * TIDAL_CURVATURE * (future_tt - t0) ** 2
    table = np.column_stack([
        np.concatenate([early_tt, measured_tt, future_tt]),
        np.concatenate([early[:, 1], measured_dt, future_dt]),
    ])
    return table, {
        "observed_until": _mjd_to_iso(observed_until),
        "predicted_by_bulletin_a_until": _mjd_to_iso(t0 + MJD_J2000),
        "extrapolation_rate_s_per_year": round(float(rate * 365.25), 4),
    }


def _finals(folder: Path):
    """MJD, UT1−UTC (Bulletin A) and whether each value is a prediction, from finals2000A.all."""
    mjd, dut1, predicted = [], [], []
    for line in (folder / "finals2000A.all").read_text().splitlines():
        if len(line) > 68 and line[57] in "IP":
            mjd.append(float(line[7:15]))
            dut1.append(float(line[58:68]))
            predicted.append(line[57] == "P")
    return np.array(mjd), np.array(dut1), np.array(predicted)


def _mjd_to_iso(mjd: float) -> str:
    return date.fromordinal(int(mjd) + 678576).isoformat()  # MJD 0 is 1858-11-17
