import numpy as np
import pytest

from skywise import BODIES, Observer, observe
from skywise.pack import default_pack
from skywise.time import Time

ARCSEC = 1 / 3600


def _rows(positions, body):
    rows = [r for r in positions["rows"] if r["body"] == body]
    scale = default_pack().timescale
    t = Time(np.array([r["tt"] for r in rows]), scale, ut1=np.array([r["ut1"] for r in rows]))
    return rows, t


def _diff(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 180) % 360 - 180)


@pytest.mark.parametrize("body", [b for b in BODIES if b != "earth"])
def test_positions_match_reference_vectors(positions, body):
    rows, t = _rows(positions, body)
    place = Observer(**{**positions["place"]}, refraction=False)
    geo = observe(body, t)
    top = observe(body, t, place)
    col = lambda key: np.array([r[key] for r in rows])  # noqa: E731
    assert (_diff(geo.ra, col("ra")) * np.cos(np.radians(col("dec")))).max() < 0.002 * ARCSEC
    assert _diff(geo.dec, col("dec")).max() < 0.002 * ARCSEC
    assert np.abs(geo.distance - col("distance_au")).max() < 5e-9  # the pack's fitting tolerance, au
    assert _diff(geo.apparent_dec, col("apparent_dec")).max() < 0.005 * ARCSEC
    assert _diff(geo.longitude, col("longitude")).max() < 0.005 * ARCSEC
    assert _diff(geo.latitude, col("latitude")).max() < 0.005 * ARCSEC
    assert _diff(top.altitude, col("altitude")).max() < 0.15 * ARCSEC
    assert (_diff(top.azimuth, col("azimuth")) * np.cos(np.radians(col("altitude")))).max() < 0.15 * ARCSEC


def test_scalar_and_array_agree(positions):
    _, t = _rows(positions, "mars")
    many = observe("mars", t).longitude
    assert isinstance(observe("mars", t[3]).longitude, float)
    assert observe("mars", t[3]).longitude == pytest.approx(many[3], abs=1e-12)


def test_moon_is_about_a_quarter_degree_across():
    p = observe("moon", "2027-01-01T00:00:00Z")
    assert 0.49 < p.angular_diameter < 0.57
    assert 0 <= p.illuminated_fraction <= 1


def test_refraction_lifts_low_objects():
    place = Observer(13.08, 80.27)
    airless = Observer(13.08, 80.27, refraction=False)
    when = "2027-01-14T01:20:00Z"  # just after sunrise in Chennai
    lifted = observe("sun", when, place).altitude - observe("sun", when, airless).altitude
    assert 0.2 < lifted < 0.7
