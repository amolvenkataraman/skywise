"""Moon phases, equinoxes and solstices: crossings of the elongation and the Sun's longitude."""

from datetime import datetime, timezone

from .angles import crossings, longitude

PHASES = ("new moon", "first quarter", "full moon", "last quarter")
SEASONS = ("march equinox", "june solstice", "september equinox", "december solstice")


def elongation(ephemeris=None):
    """The Moon's apparent geocentric longitude minus the Sun's: 0 at new moon, 180 at full."""
    return longitude("moon", ephemeris=ephemeris) - longitude("sun", ephemeris=ephemeris)


def moon_phases(start, end, ephemeris=None) -> list[tuple[datetime, str]]:
    """Every principal phase from `start` to `end`, as (UTC datetime, phase name)."""
    found = crossings(elongation(ephemeris), start, end, step=90.0)
    return [(when, PHASES[k]) for when, k, _ in found]


def seasons(year: int, ephemeris=None) -> dict[str, datetime]:
    """The equinoxes and solstices of `year` (UTC): the Sun's apparent longitude at 0, 90, 180, 270."""
    found = crossings(longitude("sun", ephemeris=ephemeris), datetime(year, 1, 1, tzinfo=timezone.utc),
                      datetime(year + 1, 1, 1, tzinfo=timezone.utc), step=90.0)
    return {SEASONS[k]: when for when, k, _ in found}
