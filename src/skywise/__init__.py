"""skywise: offline astronomy from a small data pack, 1950-2100.

    import skywise
    from datetime import date, datetime, timezone

    waterloo = skywise.Observer(43.4643, -80.5204, elevation=330)
    day = skywise.sun_days(date(2027, 1, 14), None, waterloo, "America/Toronto")[0]
    day.sunrise, day.sunset, day.golden_evening

    mars = skywise.observe("mars", datetime(2027, 2, 19, 4, tzinfo=timezone.utc), waterloo)
    mars.ra, mars.dec, mars.altitude, mars.azimuth

    tithis = skywise.crossings(skywise.elongation(), start, end, step=12)
    sankrantis = skywise.crossings(skywise.longitude("sun", "lahiri"), start, end, step=30)

    for event in skywise.sky_events(start, end, waterloo):   # eclipses, conjunctions, meteors...
        print(event)
"""

from .ephemeris import BODIES, PLANETS
from .events.angles import Angle, Crossings, crossings, longitude
from .events.days import RiseSet, SunDay, rise_set, sun_days
from .events.horizon import altitude_crossings, altitude_threshold, culminations, rise_set_threshold
from .events.phases import PHASES, SEASONS, elongation, moon_phases, seasons
from .events.sky import KINDS, SkyEvent, sky_alarm, sky_events
from .frames.zodiac import zodiacs
from .observe import Observer, Position, observe
from .pack import default_pack, use_pack
from .time import Time, at

__version__ = "0.1.0a1"


def ayanamsa(when, zodiac: str = "lahiri", mean: bool = False):
    """The ayanamsa of `zodiac` at `when`, degrees: true (with nutation) unless `mean`."""
    import numpy as np

    from .frames.zodiac import mean_ayanamsa, true_ayanamsa

    t = at(when)
    value = mean_ayanamsa(t.tt, zodiac) if mean else true_ayanamsa(t.tt, zodiac, t.orientation.dpsi)
    value = np.degrees(value)
    return float(value) if np.ndim(value) == 0 else value


__all__ = [
    "BODIES", "KINDS", "PHASES", "PLANETS", "SEASONS", "Angle", "Crossings", "Observer", "Position",
    "RiseSet", "SkyEvent", "SunDay", "Time", "altitude_crossings", "altitude_threshold", "at", "ayanamsa",
    "crossings", "culminations", "default_pack", "elongation", "longitude", "moon_phases", "observe",
    "rise_set", "rise_set_threshold", "seasons", "sky_alarm", "sky_events", "sun_days", "use_pack",
    "zodiacs",
]
