"""`observe()` and `Position`: one body at one or many instants, from the Earth's centre or a place.

The steps follow the IAU/IERS conventions as ERFA implements them:

1. astrometric: the vector from the observer to the body, light time applied (ICRS/GCRS axes);
2. apparent: bent by the Sun's gravity and shifted by aberration (the observer's velocity);
3. of date: rotated to the true equator and equinox of date (IAU 2006/2000B), and from there to the
   ecliptic of date or, with the sidereal time, to the local horizon.

Every angle is in degrees and every distance in au. Results are floats for one instant and arrays for
many; each coordinate is computed only when first asked for.
"""

import json
from functools import cache, cached_property
from pathlib import Path

import numpy as np

from skywise.constants import AU_KM, LIGHT_AU_PER_DAY, SUN_SCHWARZSCHILD_AU
from skywise.ephemeris import default_ephemeris
from skywise.frames.rotation import apply, rotation, spherical, unit
from skywise.time import Time, at

from .observer import Observer
from .refraction import refraction

_DEFLECTION_FLOOR = 1e-6  # ERFA's limit on q·(q + e), so a body right behind the Sun stays finite


def observe(body: str, when, observer: Observer | None = None, ephemeris=None) -> "Position":
    """Where `body` is at `when` (see `skywise.at`) seen from `observer`, or the Earth's centre."""
    return Position(body, at(when), observer, ephemeris or default_ephemeris())


class Position:
    def __init__(self, body: str, time: Time, observer: Observer | None, ephemeris):
        self.body, self.time, self.observer, self.ephemeris = body, time, observer, ephemeris

    def __repr__(self) -> str:
        if self.observer is None:
            where = "the geocentre"
        else:
            where = f"{self.observer.latitude:g}, {self.observer.longitude:g}"
        return f"Position({self.body}, {self.time!r}, from {where})"

    # -- vectors ---------------------------------------------------------------------------------

    @cached_property
    def _origin(self):
        """The observer's barycentric position and velocity."""
        earth, velocity = self.ephemeris.barycentric("earth", self.time.tt, rate=True)
        if self.observer is None:
            return earth, velocity
        r, v = self.observer.geocentric(self.time)
        return earth + r, velocity + v

    @cached_property
    def _light(self):
        return self.ephemeris.light_time(self.body, self.time.tt, self._origin[0])

    @cached_property
    def _sun(self):
        """The Sun's barycentric position at the observation."""
        return self.ephemeris.barycentric("sun", self.time.tt)

    @property
    def vector(self) -> np.ndarray:
        """Astrometric vector from the observer to the body, au (ICRS axes)."""
        return self._light[0]

    @cached_property
    def _apparent(self) -> np.ndarray:
        """Unit vector of the apparent direction, GCRS axes (ERFA's ld and ab)."""
        origin, velocity = self._origin
        p = unit(self.vector)
        observer_from_sun = origin - self._sun
        sun_distance = np.linalg.norm(observer_from_sun, axis=-1, keepdims=True)
        e = observer_from_sun / sun_distance
        if self.body != "sun":
            q = unit(self._light[1] - self._sun)
            denominator = np.maximum(np.sum(q * (q + e), axis=-1, keepdims=True), _DEFLECTION_FLOOR)
            w = SUN_SCHWARZSCHILD_AU / sun_distance / denominator
            p = p + w * np.cross(p, np.cross(e, q))
        v = velocity / LIGHT_AU_PER_DAY
        bm1 = np.sqrt(1.0 - np.sum(v * v, axis=-1, keepdims=True))
        pdv = np.sum(p * v, axis=-1, keepdims=True)
        w1 = 1.0 + pdv / (1.0 + bm1)
        p = p * bm1 + w1 * v + (SUN_SCHWARZSCHILD_AU / sun_distance) * (v - pdv * p)
        return unit(p)

    @property
    def direction(self) -> np.ndarray:
        """Unit vector of the apparent direction (aberration and deflection applied), GCRS axes."""
        return self._apparent

    def separation(self, other: "Position"):
        """Apparent angle between this body and `other` seen from the same place, degrees."""
        return _degrees(_angle(self._apparent, other._apparent))

    @cached_property
    def _of_date(self) -> np.ndarray:
        """Unit vector of the apparent direction, true equator and equinox of date."""
        return apply(self.time.orientation.npb, self._apparent)

    @cached_property
    def _horizon(self) -> np.ndarray:
        """Unit vector of the apparent direction in the local east, north, up axes."""
        if self.observer is None:
            raise ValueError("altitude and azimuth need an observer: observe(body, when, Observer(...))")
        earth_fixed = apply(rotation(2, self.time.orientation.gast), self._of_date)
        return earth_fixed @ self.observer.local_axes().T

    # -- coordinates -----------------------------------------------------------------------------

    @property
    def distance(self):
        """Distance at the time the light left, au."""
        return _out(np.linalg.norm(self.vector, axis=-1))

    @property
    def distance_km(self):
        return _out(np.linalg.norm(self.vector, axis=-1) * AU_KM)

    @property
    def light_time(self):
        """Light travel time, days."""
        return _out(self._light[2])

    @cached_property
    def _radec(self):
        return spherical(self.vector)

    @property
    def ra(self):
        """Astrometric right ascension (ICRS, the frame of J2000 star catalogues), degrees."""
        return _degrees(self._radec[0])

    @property
    def dec(self):
        """Astrometric declination (ICRS), degrees."""
        return _degrees(self._radec[1])

    @cached_property
    def _apparent_radec(self):
        return spherical(self._of_date)

    @property
    def apparent_ra(self):
        """Apparent right ascension on the true equator and equinox of date ("JNow"), degrees."""
        return _degrees(self._apparent_radec[0])

    @property
    def apparent_dec(self):
        """Apparent declination, true equator of date, degrees."""
        return _degrees(self._apparent_radec[1])

    @cached_property
    def _ecliptic(self):
        return spherical(apply(rotation(0, self.time.orientation.true_obliquity), self._of_date))

    @property
    def longitude(self):
        """Apparent ecliptic longitude, true equinox and ecliptic of date (tropical), degrees."""
        return _degrees(self._ecliptic[0])

    @property
    def latitude(self):
        """Apparent ecliptic latitude, ecliptic of date, degrees."""
        return _degrees(self._ecliptic[1])

    @property
    def hour_angle(self):
        """Local apparent hour angle, degrees west of the meridian, in [-180, 180)."""
        if self.observer is None:
            raise ValueError("an hour angle needs an observer")
        ha = self.time.orientation.gast + np.radians(self.observer.longitude) - self._apparent_radec[0]
        return _out((np.degrees(ha) + 180.0) % 360.0 - 180.0)

    @property
    def geometric_altitude(self):
        """Altitude of the centre above the horizon without refraction, degrees."""
        return _out(np.degrees(np.arcsin(np.clip(self._horizon[..., 2], -1.0, 1.0))))

    @property
    def altitude(self):
        """Apparent altitude of the centre, refracted per the observer's air, degrees."""
        h = np.degrees(np.arcsin(np.clip(self._horizon[..., 2], -1.0, 1.0)))
        if self.observer.refraction:
            h = h + refraction(h, self.observer.pressure, self.observer.temperature)
        return _out(h)

    @property
    def azimuth(self):
        """Azimuth, degrees clockwise from north."""
        return _out(np.degrees(np.arctan2(self._horizon[..., 0], self._horizon[..., 1])) % 360.0)

    # -- appearance ------------------------------------------------------------------------------

    @property
    def angular_diameter(self):
        """Apparent diameter of the disc, degrees."""
        radius = _radius_km(self.body) / AU_KM
        return _out(np.degrees(2.0 * np.arcsin(radius / np.linalg.norm(self.vector, axis=-1))))

    @cached_property
    def _sun_vector(self):
        return self.ephemeris.light_time("sun", self.time.tt, self._origin[0])[0]

    @property
    def elongation(self):
        """Angle from the Sun as seen by the observer, degrees."""
        return _out(np.degrees(_angle(self.vector, self._sun_vector)))

    @property
    def phase_angle(self):
        """Sun-body-observer angle, degrees: 0 is full, 180 new."""
        if self.body == "sun":
            raise ValueError("the Sun has no phase")
        sun_at_body = self.ephemeris.barycentric("sun", self.time.tt - self._light[2])
        return _out(np.degrees(_angle(sun_at_body - self._light[1], -self.vector)))

    @property
    def illuminated_fraction(self):
        """Fraction of the disc lit by the Sun, 0 to 1."""
        return _out((1.0 + np.cos(np.radians(self.phase_angle))) / 2.0)


def _angle(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))


def _out(x):
    return float(x) if np.ndim(x) == 0 else x


def _degrees(radians):
    return _out(np.degrees(radians))


@cache
def _radii() -> dict:
    path = Path(__file__).resolve().parent.parent / "ephemeris" / "bodies.json"
    return json.loads(path.read_text())["radius_km"]


def _radius_km(body: str) -> float:
    return _radii()[body]
