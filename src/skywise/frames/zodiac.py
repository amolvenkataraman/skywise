"""Sidereal zodiacs: ayanamsas, the angle between the tropical and a sidereal zero point.

A zodiac is defined in `ayanamsas.json` by its value at an epoch. The zero point is fixed among the
stars, so the mean ayanamsa grows with the general precession in longitude (IAU 2006, p_A); adding
the nutation in longitude gives the true ayanamsa, which turns apparent (tropical, of-date)
longitudes into sidereal ones.
"""

import json
from datetime import datetime
from functools import cache
from pathlib import Path

import numpy as np

from skywise.constants import ARCSEC, DAYS_PER_CENTURY

from .earth import coefficients, nutation, polynomial


@cache
def _zodiacs() -> dict:
    return json.loads(Path(__file__).with_name("ayanamsas.json").read_text())["zodiacs"]


def zodiacs() -> dict[str, str]:
    """Known sidereal zodiacs: id -> name."""
    return {key: z["name"] for key, z in _zodiacs().items()}


def _general_precession(tt):
    """IAU 2006 general precession in longitude from J2000, radians."""
    return polynomial(coefficients()["general_precession_arcsec"], np.asarray(tt) / DAYS_PER_CENTURY) * ARCSEC


@cache
def _epoch(zodiac: str) -> tuple[float, float]:
    """(TT days from J2000 of the epoch, mean ayanamsa there in radians)."""
    try:
        z = _zodiacs()[zodiac]
    except KeyError:
        raise ValueError(f"unknown zodiac {zodiac!r}; known: {', '.join(_zodiacs())}") from None
    epoch = datetime.fromisoformat(z["epoch_tt"])
    days = (epoch - datetime(2000, 1, 1, 12)).total_seconds() / 86400.0
    value = np.radians(z["degrees"])
    if z["true_at_epoch"]:
        value -= float(nutation(days)[0])
    return days, value


def mean_ayanamsa(tt, zodiac: str = "lahiri"):
    """The mean ayanamsa (without nutation) at TT days `tt`, radians."""
    epoch, value = _epoch(zodiac)
    return value + _general_precession(tt) - _general_precession(epoch)


def true_ayanamsa(tt, zodiac: str = "lahiri", dpsi=None):
    """The true ayanamsa (mean plus nutation in longitude), radians; pass Δψ if already known."""
    if dpsi is None:
        dpsi = nutation(tt)[0]
    return mean_ayanamsa(tt, zodiac) + dpsi

