"""JPL DE440 (public domain; Park et al. 2021, AJ 161:105), read through Skyfield at build time only.

Positions are geometric (no light time) in ICRF axes, in au, as functions of TT days from J2000.0:
the runtime applies light time, deflection and aberration itself.
"""

from functools import cache
from pathlib import Path

import numpy as np

from skywise.constants import J2000_JD

FILE = "de440s.bsp"
URL = "https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/de440s.bsp"
EARTH_MOON_MASS_RATIO = 81.3005682214972154  # DE440's EMRAT (Park et al. 2021, table 5)


@cache
def _kernel(path: str):
    from skyfield.api import load

    return load.timescale(builtin=True), load(path)


def position(center: str, target: str, path: Path):
    """f(t) -> (len(t), 3): `target` from `center` ("ssb" or "earth") at TT days t from J2000.0."""
    ts, kernel = _kernel(str(path))
    body = kernel[target] if center == "ssb" else kernel[target] - kernel[center]

    def at(t):
        return body.at(ts.tt_jd(J2000_JD + np.asarray(t))).position.au.T

    return at
