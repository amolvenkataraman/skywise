"""Sky events against published values: NASA eclipse and transit catalogues (eclipse.gsfc.nasa.gov,
F. Espenak) and the IMO Meteor Shower Calendar 2026 (www.imo.net). NASA lists eclipse instants in
TD with a predicted ΔT, so those are compared in TT."""

from datetime import timedelta

import numpy as np
import pytest

import skywise
from skywise.events.search import extrema
from tests.conftest import utc

MINUTE = timedelta(minutes=1)
DALLAS = skywise.Observer(32.7767, -96.7970, elevation=140)


def near(a, b, tolerance=MINUTE):
    return abs(a - b) <= tolerance


def one(start, end, kind, observer=None):
    (event,) = skywise.sky_events(start, end, observer, kinds=[kind])
    return event


def off_by(event_time, td):
    """Seconds between an event (UTC) and a TD instant printed as (y, m, d, h, min, s)."""
    j2000 = utc(2000, 1, 1, 12)
    return abs(float(skywise.at(event_time).tt) * 86400.0 - (utc(*td) - j2000).total_seconds())


@pytest.mark.parametrize("start, title, td, gamma, penumbral, umbral, minutes", [
    # LEcat5/LE2001-2100.html: TD of greatest eclipse, gamma, magnitudes, durations (pen, par, total)
    ((2025, 3, 10), "Total lunar eclipse", (2025, 3, 14, 6, 59, 56), 0.3484, 2.2595, 1.1784,
     (362.6, 218.3, 65.4)),
    ((2026, 2, 25), "Total lunar eclipse", (2026, 3, 3, 11, 34, 52), -0.3765, 2.1838, 1.1507,
     (338.6, 207.2, 58.3)),
    ((2026, 8, 20), "Partial lunar eclipse", (2026, 8, 28, 4, 14, 4), 0.4964, 1.9645, 0.9299, (337.8, 198.1)),
])
def test_lunar_eclipses_match_nasa(start, title, td, gamma, penumbral, umbral, minutes):
    first = utc(*start)
    e = one(first, first + timedelta(days=14), "eclipse")
    assert e.title == title
    assert off_by(e.time, td) < 10  # NASA's TD instant
    assert e.details["gamma"] == pytest.approx(gamma, abs=2e-4)
    assert e.details["penumbral_magnitude"] == pytest.approx(penumbral, abs=3e-4)
    assert e.details["umbral_magnitude"] == pytest.approx(umbral, abs=3e-4)
    for phase, expected in zip(("penumbral", "partial", "total"), minutes, strict=False):
        begin, end = e.details[phase]
        assert (end - begin).total_seconds() / 60 == pytest.approx(expected, abs=0.25)


@pytest.mark.parametrize("start, title, td, gamma, magnitude", [
    # SEbeselm pages: instant of greatest eclipse (TDT), gamma, eclipse magnitude
    ((2024, 4, 1), "Total solar eclipse", (2024, 4, 8, 18, 18, 29), 0.3431, 1.0566),
    ((2026, 8, 5), "Total solar eclipse", (2026, 8, 12, 17, 47, 5), 0.8978, 1.0386),
])
def test_solar_eclipses_match_nasa(start, title, td, gamma, magnitude):
    first = utc(*start)
    e = one(first, first + timedelta(days=14), "eclipse")
    assert e.title == title
    assert off_by(e.time, td) < 10
    assert e.details["gamma"] == pytest.approx(gamma, abs=2e-4)
    assert e.details["magnitude"] == pytest.approx(magnitude, abs=2e-4)


def test_solar_eclipse_from_dallas():
    # NASA science.nasa.gov city table (CDT): partial 12:23, totality 1:40-1:44, maximum 1:42, ends 3:02;
    # timeanddate.com: totality 3 min 52 s, magnitude 1.015
    e = one(utc(2024, 4, 1), utc(2024, 4, 15), "eclipse", DALLAS)
    assert e.visible and e.details["local"] == "total"
    assert e.details["local_magnitude"] == pytest.approx(1.015, abs=6e-4)
    assert near(e.start, utc(2024, 4, 8, 17, 23)) and near(e.end, utc(2024, 4, 8, 20, 2))
    assert near(e.details["local_maximum"], utc(2024, 4, 8, 18, 42))
    begin, end = e.details["central"]
    assert near(begin, utc(2024, 4, 8, 18, 40)) and near(end, utc(2024, 4, 8, 18, 44))
    assert (end - begin).total_seconds() == pytest.approx(232, abs=1.5)


@pytest.mark.parametrize("start, planet, contacts, separation", [
    # transit/catalog/MercuryCatalog.html and VenusCatalog.html: contacts I, II, greatest, III, IV (UT)
    ((2019, 11, 8), "Mercury", [(2019, 11, 11, 12, 35), (2019, 11, 11, 12, 37), (2019, 11, 11, 15, 20),
                                (2019, 11, 11, 18, 2), (2019, 11, 11, 18, 4)], 75.9),
    ((2012, 6, 2), "Venus", [(2012, 6, 5, 22, 9), (2012, 6, 5, 22, 27), (2012, 6, 6, 1, 29),
                             (2012, 6, 6, 4, 32), (2012, 6, 6, 4, 49)], 554.4),
])
def test_transits_match_nasa(start, planet, contacts, separation):
    first = utc(*start)
    e = one(first, first + timedelta(days=8), "transit")
    assert planet in e.title
    found = [e.start, e.details["interior"][0], e.time, e.details["interior"][1], e.end]
    for got, expected in zip(found, contacts, strict=True):
        assert near(got, utc(*expected))
    assert e.details["minimum_separation_arcsec"] == pytest.approx(separation, abs=0.15)


def test_meteor_peaks_match_imo_2026():
    # IMO Meteor Shower Calendar 2026: Lyrids April 22 19:40 UT; Geminids near December 14 14:00 UT
    events = {e.title.split(" peak")[0]: e for e in skywise.sky_events(utc(2026, 1, 1), utc(2027, 1, 1),
                                                                        kinds=["meteor shower"])}
    assert near(events["Lyrids"].time, utc(2026, 4, 22, 19, 40), 5 * MINUTE)
    assert near(events["Geminids"].time, utc(2026, 12, 14, 14, 0), 30 * MINUTE)
    assert len(events) == 13


def test_a_year_of_events():
    events = skywise.sky_events(utc(2024, 1, 1), utc(2025, 1, 1), DALLAS)
    kinds = {e.kind for e in events}
    assert kinds >= {"eclipse", "occultation", "conjunction", "opposition", "elongation", "supermoon",
                     "meteor shower", "perihelion", "aphelion", "season"}
    assert [e.time for e in events] == sorted(e.time for e in events)
    assert all(e.visible is not None for e in events if e.kind not in ("perihelion", "aphelion", "season"))
    for e in events:
        if e.kind == "opposition":  # opposite the Sun in longitude, so nearly opposite in the sky
            assert skywise.observe(e.bodies[0], e.time).elongation > 176


def test_blue_moon_and_apsides():
    blue = skywise.sky_events(utc(2023, 8, 1), utc(2023, 9, 1), kinds=["blue moon"])
    assert len(blue) == 1 and near(blue[0].time, utc(2023, 8, 31, 1, 36), 2 * MINUTE)  # USNO full moon
    (perihelion,) = skywise.sky_events(utc(2025, 1, 1), utc(2025, 2, 1), kinds=["perihelion"])
    assert near(perihelion.time, utc(2025, 1, 4, 13, 28), 30 * MINUTE)  # USNO: Jan 4 13h


def test_sky_alarm():
    # the Moon covered Venus over the US in daylight on 2024 April 7 (about 16:16-16:46 UT at Dallas)
    alarm = skywise.sky_alarm(DALLAS, utc(2024, 4, 7, 12), hours=8)
    assert [e.kind for e in alarm] == ["occultation"]
    eclipse = skywise.sky_alarm(DALLAS, utc(2024, 4, 8, 12), hours=12)
    assert "Total solar eclipse" in [e.title for e in eclipse]


def test_extrema():
    times, values = extrema(lambda x: np.cos(np.asarray(x)), 0.5, 20, 0.5)
    assert times == pytest.approx([np.pi, 3 * np.pi, 5 * np.pi], abs=1e-6)
    assert values == pytest.approx([-1, -1, -1])
    times, _ = extrema(lambda x: np.cos(np.asarray(x)), 0.5, 20, 0.5, maximum=True)
    assert times == pytest.approx([2 * np.pi, 4 * np.pi, 6 * np.pi], abs=1e-6)
    assert extrema(np.sin, 0, 3, 0.5, limit=-2)[0].size == 0


def test_unknown_kind():
    with pytest.raises(ValueError):
        skywise.sky_events(utc(2024, 1, 1), utc(2024, 2, 1), kinds=["aurora"])
