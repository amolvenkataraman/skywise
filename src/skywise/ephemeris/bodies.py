"""Barycentric positions of every body, and light-time-corrected vectors between them.

The pack holds, like JPL's own files: the Sun and each planet (Mars outwards as system barycentres)
relative to the solar system barycentre, the Earth-Moon barycentre (EMB), and the Moon relative to
the Earth. The Earth and the Moon are placed from the EMB with the ephemeris' Earth/Moon mass ratio.
Positions are in au, ICRF axes; rates in au per day; times are TT days from J2000.0.
"""

import numpy as np

from skywise.constants import LIGHT_AU_PER_DAY

PLANETS = ("mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto")
BODIES = ("sun", "moon", "earth", *PLANETS)


class Ephemeris:
    def __init__(self, pack):
        self.pack = pack
        self.earth_moon_ratio = float(pack.constants["earth_moon_mass_ratio"])
        self._tables: dict = {}
        self.start = max(self._table(n).start for n in ("emb", "moon", "sun"))
        self.end = min(self._table(n).end for n in ("emb", "moon", "sun"))

    def _table(self, name):
        if name not in self._tables:
            self._tables[name] = self.pack.table(f"ephemeris-{name}")
        return self._tables[name]

    def barycentric(self, body: str, tt, rate: bool = False):
        """The body's position from the solar system barycentre (and its velocity, with `rate`)."""
        if body not in BODIES:
            raise ValueError(f"unknown body {body!r}; known: {', '.join(BODIES)}")
        if body not in ("earth", "moon"):
            return self._table(body)(tt, rate)
        emb, moon = self._table("emb")(tt, rate), self._table("moon")(tt, rate)
        if not rate:
            return _split(emb, moon, body, self.earth_moon_ratio)
        return (
            _split(emb[0], moon[0], body, self.earth_moon_ratio),
            _split(emb[1], moon[1], body, self.earth_moon_ratio),
        )

    def geocentric_moon(self, tt, rate: bool = False):
        """The Moon from the Earth's centre (geometric, no light time)."""
        return self._table("moon")(tt, rate)

    def light_time(self, body: str, tt, origin: np.ndarray):
        """(vector, body position, light time in days): from barycentric `origin` (..., 3) at TT
        `tt` to where `body` was when the light now reaching `origin` left it.

        The delay comes from the body's position and velocity at `tt` (two fixed-point steps on the
        linear motion, good to microseconds), and the body is then placed once at `tt` minus it.
        """
        tt = np.asarray(tt, dtype=float)
        position, velocity = self.barycentric(body, tt, rate=True)
        offset = position - origin
        delay = np.linalg.norm(offset, axis=-1) / LIGHT_AU_PER_DAY
        delay = np.linalg.norm(offset - velocity * delay[..., None], axis=-1) / LIGHT_AU_PER_DAY
        source = self.barycentric(body, tt - delay)
        vector = source - origin
        return vector, source, np.linalg.norm(vector, axis=-1) / LIGHT_AU_PER_DAY


def _split(emb, moon, body, ratio):
    """The Earth or the Moon (barycentric) from the EMB and the geocentric Moon."""
    earth = emb - moon / (1.0 + ratio)
    return earth if body == "earth" else earth + moon


_default: Ephemeris | None = None


def default_ephemeris() -> Ephemeris:
    global _default
    if _default is None:
        from skywise.pack import default_pack

        _default = Ephemeris(default_pack())
    return _default


def reset_default() -> None:
    global _default
    _default = None
