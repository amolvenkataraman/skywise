"""Transits, risings, settings and any altitude a body crosses, seen from a place.

Culminations come first: the instants the hour angle passes 0 (upper, on the meridian) and 180°
(lower). Between a lower and the next upper culmination a body's altitude rises, and between an
upper and the next lower one it falls, so each altitude is crossed at most once in each half and is
found by refining a bracket. Every half is searched at once, and one set of culminations serves
every altitude asked for (sunrise, the three twilights, golden and blue hours).

Rising and setting follow the almanac convention: the upper limb of the Sun or Moon touches the
horizon, lifted by 34′ of refraction, so the centre's geometric altitude is -(34′ + semidiameter),
with the Sun's semidiameter taken as 16′; for a planet the centre is used. `altitude_threshold`
builds other definitions (the centre, the true limb, no refraction, a raised horizon). Twilights
are the centre's geometric altitude at -6°, -12°, -18°.
"""

from dataclasses import dataclass

import numpy as np

from skywise.ephemeris import default_ephemeris
from skywise.observe.observer import Observer
from skywise.observe.position import Position
from skywise.observe.refraction import HORIZON_REFRACTION_DEG
from skywise.time import Time, at

from .search import crossings, refine

_HOUR_ANGLE_RATE = 362.0  # degrees/day: no body's hour angle turns faster than this
LIMBS = {"upper": 1.0, "center": 0.0, "lower": -1.0}
SUN_SEMIDIAMETER_DEG = 16.0 / 60.0  # the almanac's conventional value for sunrise and sunset


@dataclass(frozen=True)
class Culminations:
    time: Time
    upper: np.ndarray  # True on the meridian above the pole, False below
    altitude: np.ndarray  # geometric altitude of the centre, degrees


def culminations(body: str, observer: Observer, start, end, ephemeris=None) -> Culminations:
    """Every upper and lower culmination of `body` between `start` and `end`."""
    eph = ephemeris or default_ephemeris()
    first, last = at(start), at(end)
    scale = first.scale

    def hour_angle(tt):
        return np.asarray(Position(body, Time(tt, scale), observer, eph).hour_angle)

    times, k, _ = crossings(hour_angle, first.tt, last.tt, 180.0, _HOUR_ANGLE_RATE)
    time = Time(times, scale)
    altitude = np.atleast_1d(Position(body, time, observer, eph).geometric_altitude)
    return Culminations(time, k == 0, altitude)


def altitude_threshold(limb: str = "center", refraction: float = 0.0, horizon: float = 0.0):
    """f(Position) -> the centre's geometric altitude at which the chosen limb, lifted by
    `refraction` degrees, sits at `horizon` degrees."""
    if limb not in LIMBS:
        raise ValueError(f"limb must be one of {', '.join(LIMBS)}")
    sign = LIMBS[limb]

    def threshold(position: Position):
        h = horizon - refraction
        if sign:
            h = h - sign * np.asarray(position.angular_diameter) / 2.0
        return h

    return threshold


def rise_set_threshold(body: str, horizon: float = 0.0):
    """The almanac's rising and setting (USNO, Astronomical Almanac): with 34′ of refraction, the
    Sun's upper limb taking its semidiameter as 16′ (so its centre at -50′), the Moon's upper limb at
    its actual topocentric semidiameter, and a planet's centre."""
    if body == "sun":
        return horizon - HORIZON_REFRACTION_DEG - SUN_SEMIDIAMETER_DEG
    limb = "upper" if body == "moon" else "center"
    return altitude_threshold(limb, HORIZON_REFRACTION_DEG, horizon)


@dataclass(frozen=True)
class AltitudeCrossings:
    time: Time
    rising: np.ndarray  # True going up, False going down


def altitude_crossings(body: str, observer: Observer, culm: Culminations, thresholds, ephemeris=None
                       ) -> list[AltitudeCrossings]:
    """When the centre's geometric altitude crosses each of `thresholds` (degrees, or
    f(Position) -> degrees) in each half between consecutive culminations `culm`.

    All thresholds are refined together, so sunrise, sunset and the twilights cost one search.
    """
    eph = ephemeris or default_ephemeris()
    scale = culm.time.scale
    tt = np.atleast_1d(culm.time.tt)
    if len(tt) < 2:
        return [AltitudeCrossings(Time(np.empty(0), scale), np.empty(0, dtype=bool)) for _ in thresholds]

    def excess(times, which):
        position = Position(body, Time(times, scale), observer, eph)
        altitude = np.atleast_1d(position.geometric_altitude)
        limit = np.empty_like(altitude)
        for j, threshold in enumerate(thresholds):
            mine = which == j
            if mine.any():
                value = threshold(position) if callable(threshold) else threshold
                limit[mine] = np.broadcast_to(value, altitude.shape)[mine]
        return altitude - limit

    n = len(thresholds)
    ends = excess(np.tile(tt, n), np.repeat(np.arange(n), len(tt))).reshape(n, len(tt))
    a, b = np.broadcast_to(tt[:-1], (n, len(tt) - 1)), np.broadcast_to(tt[1:], (n, len(tt) - 1))
    fa, fb = ends[:, :-1], ends[:, 1:]
    has = fa * fb < 0
    which = np.nonzero(has)[0]
    roots = refine(lambda t, i: excess(t, which[i]), a[has], b[has], fa[has], fb[has])
    rising = np.broadcast_to(~culm.upper[:-1], has.shape)[has]  # a half from a lower culmination rises
    return [AltitudeCrossings(Time(roots[which == j], scale), rising[which == j]) for j in range(n)]
