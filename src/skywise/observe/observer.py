"""A place on the Earth (WGS 84), and its position and velocity in space at given instants."""

from dataclasses import dataclass

import numpy as np

from skywise.constants import AU_KM, EARTH_EQUATORIAL_KM, EARTH_FLATTENING, EARTH_TURNS_PER_UT1_DAY, TAU
from skywise.frames.rotation import apply_inverse, rotation

_SPIN = TAU * EARTH_TURNS_PER_UT1_DAY  # radians per day


@dataclass(frozen=True, slots=True)
class Observer:
    """A place: geodetic latitude and longitude in degrees (east positive), height in metres above
    the WGS 84 ellipsoid. Pressure (hPa) and temperature (°C) set the refraction of apparent
    altitudes; `refraction=False` gives airless altitudes."""

    latitude: float
    longitude: float
    elevation: float = 0.0
    pressure: float = 1010.0
    temperature: float = 10.0
    refraction: bool = True

    def __post_init__(self):
        if not -90.0 <= self.latitude <= 90.0:
            raise ValueError(f"latitude {self.latitude} is outside -90..90")
        if not -180.0 <= self.longitude <= 360.0:
            raise ValueError(f"longitude {self.longitude} is outside -180..360")

    @property
    def terrestrial(self) -> np.ndarray:
        """The place in the Earth-fixed frame, au."""
        phi, lam = np.radians(self.latitude), np.radians(self.longitude)
        e2 = EARTH_FLATTENING * (2.0 - EARTH_FLATTENING)
        n = EARTH_EQUATORIAL_KM / np.sqrt(1.0 - e2 * np.sin(phi) ** 2)
        h = self.elevation / 1000.0
        return np.array([
            (n + h) * np.cos(phi) * np.cos(lam),
            (n + h) * np.cos(phi) * np.sin(lam),
            (n * (1.0 - e2) + h) * np.sin(phi),
        ]) / AU_KM

    def local_axes(self) -> np.ndarray:
        """Rows east, north, up of the local horizon, in the Earth-fixed frame."""
        phi, lam = np.radians(self.latitude), np.radians(self.longitude)
        return np.array([
            [-np.sin(lam), np.cos(lam), 0.0],
            [-np.sin(phi) * np.cos(lam), -np.sin(phi) * np.sin(lam), np.cos(phi)],
            [np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)],
        ])

    def geocentric(self, time):
        """(position, velocity) from the Earth's centre in GCRS axes (au, au/day) at `time`,
        ignoring polar motion (under 0.5" of the place's direction)."""
        o = time.orientation
        spin = rotation(2, -o.gast)  # Earth-fixed to the true equator and equinox of date
        r = spin @ self.terrestrial
        v = _SPIN * np.stack([-r[..., 1], r[..., 0], np.zeros_like(r[..., 0])], axis=-1)
        return apply_inverse(o.npb, r), apply_inverse(o.npb, v)
