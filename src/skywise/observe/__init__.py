"""Where a body appears: from the ephemeris' vectors to astrometric, apparent, ecliptic and horizon
coordinates, as seen from the Earth's centre or from a place on it."""

from .observer import Observer
from .position import Position, observe

__all__ = ["Observer", "Position", "observe"]
