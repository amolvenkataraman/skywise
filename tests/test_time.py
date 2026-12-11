from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from skywise import at
from tests.conftest import utc


@pytest.mark.parametrize("when, delta_t, tolerance", [
    (utc(1950, 1, 1), 29.15, 0.1),      # USNO historic
    (utc(1962, 1, 1), 33.99, 0.02),
    (utc(2000, 1, 1), 63.83, 0.01),     # IERS C04
    (utc(2017, 1, 1), 68.59, 0.01),
])
def test_delta_t(when, delta_t, tolerance):
    assert abs(at(when).delta_t - delta_t) < tolerance


def test_delta_t_extrapolation_stays_plausible():
    assert 66 < at(utc(2050, 1, 1)).delta_t < 80
    assert 70 < at(utc(2100, 1, 1)).delta_t < 110


def test_leap_second_offsets():
    t = at(utc(2017, 1, 1))  # TAI - UTC = 37 s from 2017
    assert abs((t.tt - at(utc(2016, 12, 31)).tt - 1) * 86400 - 1) < 1e-6
    assert abs(t.utc.timestamp() - utc(2017, 1, 1).timestamp()) < 1e-5


def test_utc_round_trip_scalar_and_array():
    when = datetime(2027, 3, 20, 20, 25, 1, 123456, tzinfo=timezone.utc)
    assert at(when).utc == when
    stamps = np.datetime64("1972-06-30T23:00", "us") + np.arange(5) * np.timedelta64(7, "D")
    assert (at(stamps).utc == stamps).all()


def test_iso_strings_and_zones():
    a = at("2027-01-14T10:00:00+05:30")
    b = at(utc(2027, 1, 14, 4, 30))
    assert a.tt == b.tt
    assert at("2027-01-14T04:30:00Z").tt == b.tt
    assert a.astimezone(timezone(timedelta(hours=1))).hour == 5


def test_naive_and_date_are_rejected():
    with pytest.raises(ValueError):
        at(datetime(2027, 1, 1))
    with pytest.raises(TypeError):
        at(date(2027, 1, 1))
