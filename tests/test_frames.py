import erfa
import numpy as np

from skywise.constants import J2000_JD
from skywise.frames.earth import earth_rotation_angle, orientation

MAS = np.radians(1 / 3.6e6)


def _erfa_2000b(tt):
    """ERFA's own IAU 2006 precession with IAU 2000B nutation: the model skywise implements."""
    gamb, phib, psib, epsa = erfa.pfw06(J2000_JD, tt)
    dpsi, deps = erfa.nut00b(J2000_JD, tt)
    return erfa.fw2m(gamb, phib, psib + dpsi, epsa + deps), dpsi


def test_orientation_matches_erfa():
    rng = np.random.default_rng(1)
    tt = rng.uniform(-18262, 36525, 50)
    ut1 = tt - 70 / 86400
    o = orientation(tt, ut1)
    for i in range(len(tt)):
        npb, dpsi = _erfa_2000b(tt[i])
        assert np.abs(o.npb[i] - npb).max() < 1e-6 * MAS
        assert abs(o.dpsi[i] - dpsi) < 1e-6 * MAS
        assert np.abs(o.npb[i] - erfa.pnm06a(J2000_JD, tt[i])).max() < 1.5 * MAS  # full IAU 2000A
        gast = erfa.gst06(J2000_JD, ut1[i], J2000_JD, tt[i], npb)
        assert abs((o.gast[i] - gast + np.pi) % (2 * np.pi) - np.pi) < 0.05 * MAS


def test_earth_rotation_angle():
    for ut1 in (-10000.25, 0.0, 9131.7):
        assert abs(earth_rotation_angle(ut1) - erfa.era00(J2000_JD, ut1)) < 1e-12
