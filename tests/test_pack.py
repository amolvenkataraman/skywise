import numpy as np
import pytest

from skywise import default_pack
from skywise.ephemeris import default_ephemeris


def test_bundled_pack_verifies():
    assert default_pack().verify() == []


def test_chebyshev_rate_matches_finite_difference():
    table = default_pack().table("ephemeris-moon")
    t = np.array([100.3, 9000.77])
    _, rate = table(t, rate=True)
    h = 1e-3
    numeric = (table(t + h) - table(t - h)) / (2 * h)
    assert np.allclose(rate, numeric, rtol=1e-6, atol=1e-12)


def test_chebyshev_scalar_and_array_paths_agree():
    table = default_pack().table("ephemeris-mercury")
    t = np.linspace(-18000, 36000, 7)
    many, many_rate = table(t, rate=True)
    for i, ti in enumerate(t):
        one, one_rate = table(float(ti), rate=True)
        assert np.allclose(one, many[i], rtol=0, atol=1e-15)
        assert np.allclose(one_rate, many_rate[i], rtol=0, atol=1e-15)


def test_outside_the_pack_is_an_error():
    with pytest.raises(ValueError):
        default_ephemeris().barycentric("mars", 60000.0)


def test_table_requires_chebyshev_format():
    with pytest.raises(ValueError):
        default_pack().table("delta-t")

