"""The Earth's orientation: IAU 2006 precession, IAU 2000B nutation and sidereal time.

Precession uses the Fukushima-Williams angles (Hilton et al. 2006), the mean obliquity is IAU 2006,
and nutation is IAU 2000B (McCarthy & Luzum 2003): 77 luni-solar terms plus fixed offsets for the
planetary terms, within about 1 milliarcsecond of IAU 2000A. Sidereal time is IAU 2006 GMST plus the
equation of the equinoxes. The coefficients are in `iau.json`, generated from ERFA's sources.

Times are days from J2000.0: `tt` for the dynamical angles and `ut1` for the Earth's rotation.
"""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from skywise.constants import ARCSEC, DAYS_PER_CENTURY, TAU

from .rotation import rotation


@cache
def coefficients() -> dict:
    return json.loads((Path(__file__).with_name("iau.json")).read_text())


def polynomial(coeffs, centuries):
    total = np.zeros_like(centuries)
    for c in reversed(coeffs):
        total = total * centuries + c
    return total


def mean_obliquity(tt):
    """Mean obliquity of the ecliptic (IAU 2006), radians."""
    return polynomial(coefficients()["mean_obliquity_arcsec"], np.asarray(tt) / DAYS_PER_CENTURY) * ARCSEC


@cache
def _nutation_model():
    """The IAU 2000B series as arrays: fundamental arguments (5, 2) in arcsec, the 77 multipliers
    (77, 5), the amplitude rows (6, 77) in radians, and the fixed offsets in radians."""
    model = coefficients()["nutation_2000b"]
    terms = np.array(model["terms"])
    amplitudes = terms[:, 5:11].T * (ARCSEC * 1e-7)  # the terms are in 0.1 microarcsecond
    return (np.array(model["arguments"]), np.ascontiguousarray(terms[:, :5]), amplitudes,
            np.array(model["offsets_mas"]) * ARCSEC * 1e-3)


def nutation(tt):
    """(Δψ, Δε): nutation in longitude and obliquity (IAU 2000B), radians."""
    base, multipliers, amplitudes, offsets = _nutation_model()
    t = np.asarray(tt, dtype=float) / DAYS_PER_CENTURY
    tn = t.ravel()
    fundamental = ((base[:, 0, None] + base[:, 1, None] * tn) % 1296000.0) * ARCSEC  # (5, n)
    argument = multipliers @ fundamental  # (77, n)
    s, c = np.sin(argument), np.cos(argument)
    ps, pts, pc, ec, etc, es = amplitudes  # Δψ: (A + A't) sin + A'' cos; Δε: (B + B't) cos + B'' sin
    dpsi = ps @ s + tn * (pts @ s) + pc @ c + offsets[0]
    deps = ec @ c + tn * (etc @ c) + es @ s + offsets[1]
    return dpsi.reshape(t.shape), deps.reshape(t.shape)


def earth_rotation_angle(ut1):
    """The Earth rotation angle (IAU 2000), radians in [0, 2π)."""
    ut1 = np.asarray(ut1, dtype=float)
    c0, c1 = coefficients()["earth_rotation_turns"]
    whole = np.floor(ut1)
    return TAU * (((ut1 - whole) + c0 + c1 * ut1) % 1.0)


@dataclass(frozen=True, slots=True)
class Orientation:
    """The Earth's orientation at a set of instants, computed once and shared by every body."""

    dpsi: np.ndarray  # nutation in longitude, radians
    deps: np.ndarray  # nutation in obliquity, radians
    mean_obliquity: np.ndarray  # radians
    npb: np.ndarray  # (..., 3, 3): GCRS to the true equator and equinox of date
    gast: np.ndarray  # Greenwich apparent sidereal time, radians

    @property
    def true_obliquity(self) -> np.ndarray:
        return self.mean_obliquity + self.deps


def orientation(tt, ut1) -> Orientation:
    """Precession-nutation and sidereal time at TT `tt` and UT1 `ut1` (days from J2000.0)."""
    tt = np.asarray(tt, dtype=float)
    t = tt / DAYS_PER_CENTURY
    fw = coefficients()["fukushima_williams_arcsec"]
    gamb, phib, psib = (polynomial(fw[k], t) * ARCSEC for k in ("gamb", "phib", "psib"))
    epsa = mean_obliquity(tt)
    dpsi, deps = nutation(tt)
    # fw2m: R1(-(εA + Δε)) R3(-(ψ̄ + Δψ)) R1(φ̄) R3(γ̄)
    npb = (
        rotation(0, -(epsa + deps))
        @ rotation(2, -(psib + dpsi))
        @ rotation(0, phib)
        @ rotation(2, gamb)
    )
    gast = (_gmst(ut1, tt) + dpsi * np.cos(epsa) + _equinox_complement(t)) % TAU
    return Orientation(dpsi, deps, epsa, npb, gast)


def _gmst(ut1, tt):
    """Greenwich mean sidereal time (IAU 2006), radians."""
    t = np.asarray(tt, dtype=float) / DAYS_PER_CENTURY
    return earth_rotation_angle(ut1) + polynomial(coefficients()["gmst_minus_era_arcsec"], t) * ARCSEC


def _equinox_complement(centuries):
    """The complementary terms of the equation of the equinoxes above 0.05 mas (IAU 2000)."""
    node_arcsec = coefficients()["nutation_2000b"]["arguments"][4]
    node = ((node_arcsec[0] + node_arcsec[1] * centuries) % 1296000.0) * ARCSEC
    total = np.zeros_like(node)
    for k, s, c in coefficients()["equinox_complement_arcsec"]["terms"]:
        total = total + s * np.sin(k * node) + c * np.cos(k * node)
    return total * ARCSEC
