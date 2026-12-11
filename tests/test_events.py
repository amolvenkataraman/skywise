from datetime import date, timedelta

import numpy as np
import pytest

import skywise
from skywise.events.angles import _rates
from skywise.pack import default_pack
from skywise.time import Time
from tests.conftest import utc

MINUTE = timedelta(minutes=1)


def near(a, b, tolerance=MINUTE):
    return abs(a - b) <= tolerance


def test_seasons_2027():
    s = skywise.seasons(2027)  # USNO: Mar 20 20:25, Jun 21 14:11, Sep 23 06:02, Dec 22 02:42 UT
    assert near(s["march equinox"], utc(2027, 3, 20, 20, 25))
    assert near(s["june solstice"], utc(2027, 6, 21, 14, 11))
    assert near(s["september equinox"], utc(2027, 9, 23, 6, 2))
    assert near(s["december solstice"], utc(2027, 12, 22, 2, 42))


def test_moon_phases():
    phases = skywise.moon_phases(utc(2027, 2, 1), utc(2027, 2, 10))
    assert phases[0][1] == "new moon"
    assert near(phases[0][0], utc(2027, 2, 6, 15, 56))  # USNO


def test_makara_sankranti_2027():
    found = skywise.crossings(skywise.longitude("sun", "lahiri"), utc(2027, 1, 10), utc(2027, 1, 20),
                              step=360, offset=270)
    assert len(found) == 1
    assert near(next(iter(found))[0], utc(2027, 1, 14, 15, 40), 2 * MINUTE)


def test_tithis_in_a_year():
    found = skywise.crossings(skywise.elongation(), utc(2027, 1, 1), utc(2028, 1, 1), step=12)
    assert 369 <= len(found) <= 373
    gaps = np.diff(found.time.tt)
    assert gaps.min() > 0.7 and gaps.max() < 1.15  # tithis last 19 to 26.8 hours
    assert set(np.diff(found.k) % 30) == {1}


def test_retrograde_crossings_are_all_found():
    # Mercury is retrograde three times a year, so some degrees are crossed three times
    found = skywise.crossings(skywise.longitude("mercury"), utc(2027, 1, 1), utc(2028, 1, 1), step=1)
    assert (found.direction == -1).sum() > 30
    assert len(found) > 360 + 2 * (found.direction == -1).sum() - 5


def test_ayanamsa():
    assert skywise.ayanamsa("1956-03-21T00:00:00Z") == pytest.approx(23.2502, abs=1e-3)
    assert skywise.ayanamsa("2000-01-01T12:00:00Z", mean=True) == pytest.approx(23.857, abs=1e-3)


def test_longitude_rate_bounds_hold():
    t = Time(np.arange(-18262.0, 36525.0, 0.25), default_pack().timescale)
    for body, (low, high) in _rates().items():
        lon = np.unwrap(np.radians(skywise.observe(body, t).longitude))
        rate = np.degrees(np.diff(lon)) / 0.25
        assert low < rate.min() and rate.max() < high, body


def test_sun_day_waterloo():
    waterloo = skywise.Observer(43.4643, -80.5204, 330)
    day = skywise.sun_days(date(2027, 1, 14), None, waterloo, "America/Toronto")[0]
    # NRC/USNO-style almanac values: sunrise 07:52, sunset 17:10 EST
    assert day.sunrise.strftime("%H:%M") in ("07:52", "07:53")
    assert day.sunset.strftime("%H:%M") in ("17:09", "17:10")
    assert day.civil_dawn < day.sunrise < day.noon < day.sunset < day.civil_dusk
    assert day.golden_evening[0] < day.sunset < day.golden_evening[1]
    assert day.blue_evening[0] == day.golden_evening[1]


def test_a_year_of_days_is_complete():
    delhi = skywise.Observer(28.6139, 77.209)
    year = skywise.sun_days(date(2027, 1, 1), date(2027, 12, 31), delhi, "Asia/Kolkata")
    assert len(year) == 365
    assert all(d.sunrise and d.sunset and d.astronomical_dawn for d in year)


def test_polar_day_and_night():
    tromso = skywise.Observer(69.6492, 18.9553)
    summer = skywise.sun_days(date(2027, 6, 21), None, tromso, "Europe/Oslo")[0]
    winter = skywise.sun_days(date(2027, 12, 21), None, tromso, "Europe/Oslo")[0]
    assert summer.sunrise is None and summer.up_all_day and summer.day_length == timedelta(days=1)
    assert winter.sunrise is None and winter.down_all_day and winter.civil_dawn is not None


def test_moon_misses_a_rise_each_month():
    delhi = skywise.Observer(28.6139, 77.209)
    days = skywise.rise_set("moon", date(2027, 1, 1), date(2027, 1, 31), delhi, "Asia/Kolkata")
    assert sum(d.rise is None for d in days) == 1
    assert sum(d.set is None for d in days) == 1
