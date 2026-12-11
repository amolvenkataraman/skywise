"""Angles that change with time, and the instants they cross given values.

An `Angle` is a function of time in degrees with known bounds on its rate. Ecliptic longitudes, in
the tropical zodiac or a sidereal one, are the building blocks, and angles add and subtract:

    elongation = longitude("moon") - longitude("sun")          # 12° steps are tithis
    yoga = longitude("sun", "lahiri") + longitude("moon", "lahiri")

`crossings()` finds every instant an angle passes a multiple of a step, all at once, so the 371
tithis of a year cost one vectorised search.
"""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from skywise.ephemeris import default_ephemeris
from skywise.frames.zodiac import true_ayanamsa
from skywise.time import Time, at

from .search import crossings as _crossings


@dataclass(frozen=True)
class Angle:
    """`function(Time) -> degrees` with its rate bounded by `min_rate`..`max_rate` (degrees/day)."""

    name: str
    function: object
    min_rate: float
    max_rate: float

    def __call__(self, when) -> float | np.ndarray:
        """The angle in [0, 360) at `when` (anything `skywise.at` takes)."""
        value = np.asarray(self.function(at(when))) % 360.0
        return float(value) if value.ndim == 0 else value

    def __add__(self, other: "Angle") -> "Angle":
        return Angle(f"{self.name} + {other.name}", lambda t: self.function(t) + other.function(t),
                     self.min_rate + other.min_rate, self.max_rate + other.max_rate)

    def __sub__(self, other: "Angle") -> "Angle":
        return Angle(f"{self.name} - {other.name}", lambda t: self.function(t) - other.function(t),
                     self.min_rate - other.max_rate, self.max_rate - other.min_rate)

    @property
    def monotonic(self) -> bool:
        return self.min_rate > 0.0


@cache
def _rates() -> dict:
    path = Path(__file__).resolve().parent.parent / "ephemeris" / "bodies.json"
    return json.loads(path.read_text())["longitude_rate_deg_per_day"]


def longitude(body: str, zodiac: str | None = None, ephemeris=None, equinox: str = "date") -> Angle:
    """The body's geocentric ecliptic longitude: apparent, tropical (true equinox of date); sidereal
    in `zodiac` (for example "lahiri"); or with `equinox="j2000"`, astrometric on the J2000 ecliptic
    (the frame of meteor-shower solar longitudes and many catalogues)."""
    from skywise.frames.earth import mean_obliquity
    from skywise.observe.position import Position

    eph = ephemeris or default_ephemeris()

    def tropical(t: Time):
        return Position(body, t, None, eph).longitude

    def sidereal(t: Time):
        return tropical(t) - np.degrees(true_ayanamsa(t.tt, zodiac, t.orientation.dpsi))

    def j2000(t: Time):
        x, y, z = np.moveaxis(Position(body, t, None, eph).vector, -1, 0)
        e = float(mean_obliquity(0.0))
        return np.degrees(np.arctan2(y * np.cos(e) + z * np.sin(e), x)) % 360.0

    if equinox not in ("date", "j2000") or (equinox == "j2000" and zodiac):
        raise ValueError('equinox is "date" or "j2000" (tropical only)')
    low, high = _rates()[body]
    name = body if zodiac is None else f"{body} ({zodiac})"
    function = j2000 if equinox == "j2000" else tropical if zodiac is None else sidereal
    return Angle(name, function, low, high)


@dataclass(frozen=True)
class Crossings:
    """Instants an angle crossed offset + k·step: `time`, step number `k` and `direction` (±1)."""

    time: Time
    k: np.ndarray
    direction: np.ndarray

    def __len__(self) -> int:
        return len(self.k)

    def __iter__(self):
        """(UTC datetime, k, direction) for each crossing, in time order."""
        for i in range(len(self.k)):
            yield self.time[i].utc, int(self.k[i]), int(self.direction[i])


def crossings(angle: Angle, start, end, step: float = 360.0, offset: float = 0.0) -> Crossings:
    """Every instant from `start` to `end` that `angle` crosses offset + k·step degrees.

    A step of 360 finds when the angle passes `offset`; steps up to 180 find all their multiples.
    """
    first, last = at(start), at(end)
    scale = first.scale
    if step >= 360.0:
        step, only = 180.0, 0
    else:
        only = None

    def value(tt):
        return np.asarray(angle.function(Time(tt, scale)))

    times, k, direction = _crossings(value, first.tt, last.tt, step, max(abs(angle.min_rate), angle.max_rate),
                                     offset, angle.monotonic)
    if only is not None:
        keep = k == only
        times, k, direction = times[keep], k[keep] * 0, direction[keep]
    return Crossings(Time(times, scale), k, direction)
