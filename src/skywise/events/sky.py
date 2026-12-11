"""Is there a cool sky thing going on? Eclipses, transits, conjunctions and occultations,
oppositions, greatest elongations, supermoons and blue moons, meteor-shower peaks, perihelion and
aphelion, equinoxes and solstices, and whether each can be seen from a place.

    skywise.sky_events(start, end, observer)   # everything in a range, in time order
    skywise.sky_alarm(observer)                # what is worth going outside for in the next day

Every search reuses the same two primitives (crossings of an angle, extrema of a function), so a
year of events at a place takes about a second.
"""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cache
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

from skywise.constants import AU_KM, EARTH_EQUATORIAL_KM
from skywise.ephemeris import default_ephemeris
from skywise.frames.rotation import apply, rotation
from skywise.observe.position import Position, _radius_km
from skywise.time import Time, at

from .angles import crossings, longitude
from .phases import SEASONS, elongation
from .search import extrema, refine

HERE = Path(__file__).parent
EARTH_RADIUS_AU = EARTH_EQUATORIAL_KM / AU_KM


@cache
def _config() -> dict:
    return json.loads((HERE / "sky.json").read_text())


@cache
def _showers() -> dict:
    return json.loads((HERE / "meteors.json").read_text())


@dataclass(frozen=True)
class SkyEvent:
    """A sky event: `time` is its peak (greatest eclipse, conjunction, maximum), UTC."""

    time: datetime
    kind: str
    title: str
    bodies: tuple[str, ...] = ()
    details: dict = field(default_factory=dict)
    visible: bool | None = None  # from the observer; None without one
    best: datetime | None = None  # a good moment to look, if visible
    start: datetime | None = None
    end: datetime | None = None

    def __str__(self) -> str:
        seen = {True: "  [visible]", False: "  [not visible from here]", None: ""}[self.visible]
        return f"{self.time:%Y-%m-%d %H:%M} UTC  {self.title}{seen}"


KINDS = ("eclipse", "transit", "occultation", "conjunction", "opposition", "elongation", "supermoon",
         "blue moon", "meteor shower", "perihelion", "aphelion", "season")


def sky_events(start, end, observer=None, kinds=None, ephemeris=None) -> list[SkyEvent]:
    """Every sky event from `start` to `end`, in time order; with an `observer`, each says whether
    it can be seen from there (and solar eclipses and occultations are computed for that place)."""
    first, last = at(start), at(end)
    finder = _Finder(first.tt, last.tt, first.scale, observer, ephemeris or default_ephemeris())
    wanted = KINDS if kinds is None else tuple(kinds)
    unknown = set(wanted) - set(KINDS)
    if unknown:
        raise ValueError(f"unknown kinds {sorted(unknown)}; known: {', '.join(KINDS)}")
    found = [event for kind in wanted for event in finder.find(kind)]
    return sorted((e for e in found if first.tt <= finder.tt(e.time) < last.tt), key=lambda e: e.time)


def sky_alarm(observer, when=None, hours: float = 24.0, ephemeris=None) -> list[SkyEvent]:
    """Weeee Ooooo: the visible sky events worth going outside for in the `hours` after `when` (now
    by default). After xkcd 2979, "Sky Alarm"."""
    now = at(when if when is not None else datetime.now(timezone.utc))
    soon = now.offset(hours / 24.0)
    events = sky_events(now.offset(-2.0), soon.offset(2.0), observer, ephemeris=ephemeris)
    t0, t1 = now.utc, soon.utc
    return [e for e in events if e.visible and e.kind not in ("perihelion", "aphelion")
            and ((e.best and t0 <= e.best <= t1) or (e.start and e.end and e.start <= t1 and e.end >= t0))]


class _Finder:
    def __init__(self, start: float, end: float, scale, observer, ephemeris):
        self.start, self.end, self.scale = start - 1.0, end + 1.0, scale
        self.observer, self.eph = observer, ephemeris
        self.cfg = _config()
        self._phases = self._approaches = None

    # -- plumbing --------------------------------------------------------------------------------

    def time(self, tt) -> Time:
        return Time(np.asarray(tt, dtype=float), self.scale)

    def utc(self, tt) -> datetime:
        return self.time(float(tt)).utc

    def tt(self, when: datetime) -> float:
        return float(at(when, self.scale).tt)

    def pos(self, body: str, tt, observer=None) -> Position:
        return Position(body, self.time(tt), observer, self.eph)

    def aligned(self, a: str, b: str, offset: float = 0.0) -> np.ndarray:
        """TT instants when body `a` is `offset` degrees east of body `b` in ecliptic longitude."""
        difference = longitude(a, ephemeris=self.eph) - longitude(b, ephemeris=self.eph)
        found = crossings(difference, self.utc(self.start), self.utc(self.end), step=360.0, offset=offset)
        return np.atleast_1d(found.time.tt)

    def find(self, kind: str) -> list[SkyEvent]:
        return getattr(self, "_" + kind.replace(" ", "_"))()

    def phases(self):
        """(times, k) of new (0), first quarter (1), full (2) and last quarter (3) moons."""
        if self._phases is None:
            found = crossings(elongation(self.eph), self.utc(self.start - 1), self.utc(self.end + 1), 90.0)
            self._phases = (np.atleast_1d(found.time.tt), np.asarray(found.k))
        return self._phases

    def moons(self, k: int, near_node: bool = False) -> np.ndarray:
        """New (k=0) or full (k=2) moons; `near_node` keeps only those close enough to the ecliptic
        for an eclipse."""
        t, phase = self.phases()
        t = t[phase == k]
        if near_node and t.size:
            latitude = np.abs(np.atleast_1d(self.pos("moon", t).latitude))
            t = t[latitude < self.cfg["eclipses"]["latitude_screen_degrees"]]
        return t

    def view(self, bodies, tt: float, night: bool = True, above: float | None = None, span=None):
        """(visible, best moment): the bodies all above `above` degrees while the Sun is down
        (`night`), within the configured hours of `tt` or inside `span` (start, end)."""
        if self.observer is None:
            return None, None
        v = self.cfg["visibility"]
        step = v["step_minutes"] / 1440.0
        a, b = span if span is not None else (tt - v["hours"] / 24.0, tt + v["hours"] / 24.0)
        grid = np.arange(a, b + step / 2, step)
        if grid.size == 0:
            grid = np.array([tt])
        lowest = np.full(grid.shape, np.inf)
        for body in bodies:
            if isinstance(body, str):
                altitude = np.atleast_1d(self.pos(body, grid, self.observer).altitude)
            else:
                altitude = self.altitude_of(body, grid)
            lowest = np.minimum(lowest, altitude)
        ok = lowest > (v["above"] if above is None else above)
        if night:
            ok &= np.atleast_1d(self.pos("sun", grid, self.observer).altitude) < v["sun_below"]
        if not ok.any():
            return False, None
        best = np.flatnonzero(ok)[np.argmax(lowest[ok])]
        return True, self.utc(grid[best])

    def altitude_of(self, radec, grid) -> np.ndarray:
        """Altitude of a fixed ICRS direction (RA, Dec degrees), without refraction."""
        ra, dec = np.radians(radec)
        u = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
        t = self.time(grid)
        of_date = apply(t.orientation.npb, np.broadcast_to(u, (*np.shape(grid), 3)))
        local = apply(rotation(2, t.orientation.gast), of_date) @ self.observer.local_axes().T
        return np.degrees(np.arcsin(np.clip(local[..., 2], -1, 1)))

    @staticmethod
    def contacts(gap, levels, peak: float, reach: float):
        """For each row of `levels(t)` (an array of shape (L, n) for n instants), the (before,
        after) instants within `reach` days of `peak` where gap(t) equals it, or None where gap
        never gets below it. All brackets are refined together."""
        ends = np.array([peak - reach, peak, peak + reach])
        diff = np.asarray(gap(ends)) - np.asarray(levels(ends))  # (L, 3)
        count = diff.shape[0]
        a = np.repeat(ends[:2][None], count, 0).ravel()
        b = np.repeat(ends[1:][None], count, 0).ravel()
        fa, fb = diff[:, :2].ravel(), diff[:, 1:].ravel()
        ok = fa * fb < 0
        row = np.repeat(np.arange(count), 2)[ok]

        def f(t, i):
            return np.asarray(gap(t)) - np.asarray(levels(t))[row[i], np.arange(t.size)]

        roots = np.full(a.shape, np.nan)
        if ok.any():
            roots[ok] = refine(f, a[ok], b[ok], fa[ok], fb[ok])
        pairs = roots.reshape(count, 2)
        return [None if np.isnan(p).any() else (float(p[0]), float(p[1])) for p in pairs]

    # -- the Moon --------------------------------------------------------------------------------

    def _supermoon(self):
        out = []
        for t in self.moons(2):
            km = self.pos("moon", t).distance_km
            if km < self.cfg["supermoon_max_km"]:
                seen, best = self.view(["moon"], t)
                out.append(SkyEvent(self.utc(t), "supermoon", f"Supermoon, {km:,.0f} km away", ("moon",),
                                    {"distance_km": round(km)}, seen, best))
        return out

    def _blue_moon(self):
        """The second full moon in a calendar month (UTC)."""
        full = [self.utc(t) for t in self.moons(2)]
        out = []
        for previous, this in pairwise(full):
            if (previous.year, previous.month) == (this.year, this.month):
                seen, best = self.view(["moon"], self.tt(this))
                out.append(SkyEvent(this, "blue moon", "Blue moon (second full moon this month)", ("moon",),
                                    visible=seen, best=best))
        return out

    # -- eclipses and transits -------------------------------------------------------------------

    def _eclipse(self):
        return self._lunar_eclipses() + self._solar_eclipses()

    def _lunar_eclipses(self):
        e = self.cfg["eclipses"]
        enlarge = e["oblateness_factor"] * (1.0 + e["shadow_enlargement"])

        def gap(t):  # the Moon's angle from the centre of Earth's shadow, degrees
            moon, sun = self.pos("moon", t), self.pos("sun", t)
            return np.degrees(np.arccos(np.clip(-np.sum(moon.direction * sun.direction, axis=-1), -1, 1)))

        def radii(t):  # (penumbra, umbra, Moon) angular radii, degrees
            dm = np.atleast_1d(self.pos("moon", t).distance)
            ds = np.atleast_1d(self.pos("sun", t).distance)
            pm, ps = np.arcsin(EARTH_RADIUS_AU / dm), np.arcsin(EARTH_RADIUS_AU / ds)
            ss = np.arcsin(_radius_km("sun") / AU_KM / ds)
            sm = np.arcsin(e["moon_k"] * EARTH_RADIUS_AU / dm)
            return np.degrees(enlarge * pm + ps + ss), np.degrees(enlarge * pm + ps - ss), np.degrees(sm)

        out = []
        for full in self.moons(2, near_node=True):
            times, values = extrema(gap, full - 0.25, full + 0.25, 0.02)
            if times.size == 0:
                continue
            t, g = float(times[0]), float(values[0])
            pen, umb, moon = (float(x[0]) for x in radii(np.array([t])))
            penumbral, umbral = (pen + moon - g) / (2 * moon), (umb + moon - g) / (2 * moon)
            if penumbral <= 0:
                continue
            kind = "Total" if umbral >= 1 else "Partial" if umbral > 0 else "Penumbral"

            def levels(x):
                pen, umb, moon = radii(x)
                return np.stack([pen + moon, umb + moon, umb - moon])

            phases = self.contacts(gap, levels, t, 0.3)
            details = {"umbral_magnitude": round(umbral, 4), "penumbral_magnitude": round(penumbral, 4),
                       "gamma": round(float(self._lunar_gamma(t, g)), 4)}
            for name, pair in zip(("penumbral", "partial", "total"), phases, strict=True):
                if pair:
                    details[name] = (self.utc(pair[0]), self.utc(pair[1]))
            deepest = next(p for p in reversed(phases) if p)
            seen, best = self.view(["moon"], t, night=False, above=0.0, span=deepest)
            out.append(SkyEvent(self.utc(t), "eclipse", f"{kind} lunar eclipse", ("moon",), details, seen,
                                best, self.utc(phases[0][0]), self.utc(phases[0][1])))
        return out

    def _lunar_gamma(self, t: float, gap_degrees: float) -> float:
        moon = self.pos("moon", t)
        sign = 1.0 if moon.latitude >= 0 else -1.0
        return sign * moon.distance * np.sin(np.radians(gap_degrees)) / EARTH_RADIUS_AU

    def _solar_eclipses(self):
        e = self.cfg["eclipses"]

        def axis(t):  # (Moon from Earth's centre, unit vector of the shadow axis), au
            moon, sun = self.pos("moon", t), self.pos("sun", t)
            m = moon.direction * np.linalg.norm(moon.vector, axis=-1)[..., None]
            s = sun.direction * np.linalg.norm(sun.vector, axis=-1)[..., None]
            u = (m - s) / np.linalg.norm(m - s, axis=-1)[..., None]
            return m, s, u

        def gamma(t):  # distance of the shadow axis from Earth's centre, Earth radii
            m, _, u = axis(t)
            perpendicular = m - np.sum(m * u, axis=-1)[..., None] * u
            return np.linalg.norm(perpendicular, axis=-1) / EARTH_RADIUS_AU

        out = []
        for new in self.moons(0, near_node=True):
            times, values = extrema(gamma, new - 0.25, new + 0.25, 0.02)
            if times.size == 0:
                continue
            t, g = float(times[0]), float(values[0])
            m, s, u = axis(t)
            z = -float(np.dot(m, u)) / EARTH_RADIUS_AU
            distance = float(np.linalg.norm(m - s)) / EARTH_RADIUS_AU
            sun_r = _radius_km("sun") / AU_KM / EARTH_RADIUS_AU
            f1 = np.arcsin((sun_r + e["moon_k"]) / distance)
            f2 = np.arcsin((sun_r - e["moon_k_total"]) / distance)
            l1 = z * np.tan(f1) + e["moon_k"] / np.cos(f1)
            l2 = z * np.tan(f2) - e["moon_k_total"] / np.cos(f2)
            if g >= 1.0 + l1:
                continue
            if g < 1.0:
                zeta = np.sqrt(1.0 - g * g)
                big, small = l1 - zeta * np.tan(f1), l2 - zeta * np.tan(f2)
                kind, magnitude = ("Total" if small < 0 else "Annular"), (big - small) / (big + small)
            else:
                kind, magnitude = "Partial", (l1 - g) / (l1 + l2)
            perpendicular = m - np.dot(m, u) * u
            signed = g if perpendicular[2] >= 0 else -g
            details = {"gamma": round(float(signed), 4), "magnitude": round(float(magnitude), 4)}
            seen, best, extra = self._local_solar(t) if self.observer else (None, None, {})
            out.append(SkyEvent(self.utc(t), "eclipse", f"{kind} solar eclipse", ("sun", "moon"),
                                {**details, **extra}, seen, best, extra.get("start"), extra.get("end")))
        return out

    def _local_solar(self, t: float):
        """Local circumstances: (visible, maximum, details) for the observer."""
        e = self.cfg["eclipses"]
        obs = self.observer

        def sep(x):
            return np.atleast_1d(self.pos("moon", x, obs).separation(self.pos("sun", x, obs)))

        def radius(body, k=None):
            def r(x):
                d = np.atleast_1d(self.pos(body, x, obs).distance)
                size = _radius_km("sun") / AU_KM if body == "sun" else k * EARTH_RADIUS_AU
                return np.degrees(np.arcsin(size / d))
            return r

        sun, moon = radius("sun"), radius("moon", e["moon_k"])
        moon_total = radius("moon", e["moon_k_total"])
        times, values = extrema(sep, t - 0.2, t + 0.2, 0.005)
        if times.size == 0:
            return False, None, {"local": "none"}
        tm, sm = float(times[0]), float(values[0])
        rs, rm, rt = (float(f(np.array([tm]))[0]) for f in (sun, moon, moon_total))
        if sm >= rs + rm:
            return False, None, {"local": "none"}
        def levels(x):
            return np.stack([sun(x) + moon(x), np.abs(moon_total(x) - sun(x))])

        outer, inner = self.contacts(sep, levels, tm, 0.2)
        local = "total" if sm < rt - rs else "annular" if sm < rs - rt else "partial"
        extra = {"local": local, "local_magnitude": round((rs + rm - sm) / (2 * rs), 4),
                 "local_maximum": self.utc(tm), "sun_altitude": round(self.pos("sun", tm, obs).altitude, 1)}
        if outer:
            extra["start"], extra["end"] = self.utc(outer[0]), self.utc(outer[1])
        if inner and local != "partial":
            extra["central"] = (self.utc(inner[0]), self.utc(inner[1]))
        seen, best = self.view(["sun"], tm, night=False, above=0.0, span=outer or (tm, tm))
        return seen, best, extra

    def _transit(self):
        out = []
        for planet in ("mercury", "venus"):
            for t in self.aligned(planet, "sun"):
                if self.pos(planet, t).distance > self.pos("sun", t).distance:
                    continue  # superior conjunction, behind the Sun

                def sep(x, planet=planet):
                    return np.atleast_1d(self.pos(planet, x).separation(self.pos("sun", x)))

                def radii(x, planet=planet):
                    return (np.atleast_1d(self.pos("sun", x).angular_diameter) / 2,
                            np.atleast_1d(self.pos(planet, x).angular_diameter) / 2)

                times, values = extrema(sep, t - 0.5, t + 0.5, 0.02)
                if times.size == 0:
                    continue
                tm, sm = float(times[0]), float(values[0])
                rs, rp = (float(r[0]) for r in radii(np.array([tm])))
                if sm >= rs + rp:
                    continue

                def levels(x, radii=radii):
                    sun_r, planet_r = radii(x)
                    return np.stack([sun_r + planet_r, sun_r - planet_r])

                outer, inner = self.contacts(sep, levels, tm, 0.5)
                seen, best = self.view(["sun"], tm, night=False, above=0.0, span=outer)
                details = {"minimum_separation_arcsec": round(sm * 3600, 1)}
                if inner:
                    details["interior"] = (self.utc(inner[0]), self.utc(inner[1]))
                out.append(SkyEvent(self.utc(tm), "transit", f"Transit of {planet.title()} across the Sun",
                                    (planet, "sun"), details, seen, best, self.utc(outer[0]),
                                    self.utc(outer[1])))
        return out

    # -- planets ---------------------------------------------------------------------------------

    def _conjunction(self):
        return [e for e in self._close_approaches() if e.kind == "conjunction"]

    def _occultation(self):
        return [e for e in self._close_approaches() if e.kind == "occultation"]

    def _close_approaches(self):
        """Conjunctions in longitude closer than the configured limit; with an observer, those
        where the Moon covers the planet are occultations instead."""
        if self._approaches is None:
            self._approaches = self._find_close_approaches()
        return self._approaches

    def _find_close_approaches(self):
        out = []
        limit = self.cfg["conjunction_max_degrees"]
        pairs = [(a, b, limit["planets"]) for a, b in combinations(self.cfg["bright_planets"], 2)]
        pairs += [("moon", p, limit["moon"]) for p in self.cfg["bright_planets"]]
        for a, b, most in pairs:
            for t in self.aligned(a, b):
                pa, pb = self.pos(a, t), self.pos(b, t)
                separation = pa.separation(pb)
                if separation > most:
                    continue
                close = separation < self.cfg["occultation_screen_degrees"]
                if a == "moon" and self.observer is not None and close:
                    hidden = self._occults(b, t)
                    if hidden:
                        out.append(hidden)
                        continue
                seen, best = self.view([a, b], t)
                from_sun = min(pa.elongation, pb.elongation)
                title = f"{_name(a)} and {_name(b)} {separation:.1f}° apart"
                out.append(SkyEvent(self.utc(t), "conjunction", title, (a, b),
                                    {"separation": round(separation, 2), "elongation": round(from_sun, 1)},
                                    seen, best))
        return out

    def _occults(self, planet: str, t: float) -> SkyEvent | None:
        """The Moon covering a planet as seen from the observer, near conjunction `t`."""
        obs = self.observer

        def sep(x):
            return np.atleast_1d(self.pos("moon", x, obs).separation(self.pos(planet, x, obs)))

        def limb(x):
            return np.atleast_1d(self.pos("moon", x, obs).angular_diameter) / 2

        times, values = extrema(sep, t - 0.3, t + 0.3, 0.005, limit=0.3)
        if times.size == 0 or values[0] >= limb(times[:1])[0]:
            return None
        tm = float(times[0])
        (pair,) = self.contacts(sep, lambda x: limb(x)[None], tm, 0.3)
        if pair is None:
            return None
        daylight = planet in ("venus", "jupiter")  # bright enough to follow in a daytime sky
        seen, best = self.view(["moon"], tm, night=not daylight, span=pair)
        start, end = self.utc(pair[0]), self.utc(pair[1])
        return SkyEvent(self.utc(tm), "occultation", f"The Moon covers {planet.title()}", ("moon", planet),
                        {"disappears": start, "reappears": end}, seen, best, start, end)

    def _opposition(self):
        out = []
        for planet in self.cfg["outer_planets"]:
            for t in self.aligned(planet, "sun", offset=180.0):
                p = self.pos(planet, t)
                seen, best = self.view([planet], t)
                details = {"distance_au": round(p.distance, 4),
                           "angular_diameter_arcsec": round(p.angular_diameter * 3600, 1)}
                out.append(SkyEvent(self.utc(t), "opposition", f"{planet.title()} at opposition", (planet,),
                                    details, seen, best))
        return out

    def _elongation(self):
        out = []
        for planet in ("mercury", "venus"):
            def angle(x, planet=planet):
                return np.atleast_1d(self.pos(planet, x).elongation)

            times, values = extrema(angle, self.start, self.end, 2.0, maximum=True)
            for t, value in zip(times, values, strict=True):
                east = (self.pos(planet, t).longitude - self.pos("sun", t).longitude) % 360 < 180
                side, sky = ("eastern", "evening") if east else ("western", "morning")
                seen, best = self.view([planet], t)
                title = f"{planet.title()} at greatest {side} elongation, {value:.1f}° from the Sun ({sky})"
                out.append(SkyEvent(self.utc(t), "elongation", title, (planet,),
                                    {"elongation": round(float(value), 2), "sky": sky}, seen, best))
        return out

    # -- the Sun and the year --------------------------------------------------------------------

    def _apsis(self, maximum: bool):
        def distance(x):
            return np.atleast_1d(self.pos("sun", x).distance)

        times, values = extrema(distance, self.start, self.end, 5.0, maximum=maximum)
        kind = "aphelion" if maximum else "perihelion"
        return [SkyEvent(self.utc(t), kind, f"Earth at {kind}, {d:.6f} au from the Sun", ("sun",),
                         {"distance_au": round(float(d), 7)}) for t, d in zip(times, values, strict=True)]

    def _perihelion(self):
        return self._apsis(False)

    def _aphelion(self):
        return self._apsis(True)

    def _season(self):
        sun = longitude("sun", ephemeris=self.eph)
        found = crossings(sun, self.utc(self.start), self.utc(self.end), 90.0)
        return [SkyEvent(when, "season", SEASONS[k].capitalize(), ("sun",)) for when, k, _ in found]

    def _meteor_shower(self):
        out = []
        sun = longitude("sun", ephemeris=self.eph, equinox="j2000")
        for shower in _showers()["showers"]:
            found = crossings(sun, self.utc(self.start), self.utc(self.end), step=360.0,
                              offset=shower["peak_longitude"])
            for t in np.atleast_1d(found.time.tt):
                moon = self.pos("moon", t)
                lit = round(moon.illuminated_fraction, 2)
                details = {"zhr": shower["zhr"], "radiant": tuple(shower["radiant"]),
                           "speed_km_s": shower["speed"], "moon_illuminated": lit}
                if "note" in shower:
                    details["note"] = shower["note"]
                seen, best = self.view([tuple(shower["radiant"])], t, above=self.cfg["radiant_above"])
                title = f"{shower['name']} peak (ZHR {shower['zhr']}, Moon {lit:.0%} lit)"
                out.append(SkyEvent(self.utc(t), "meteor shower", title, (), details, seen, best))
        return out


def _name(body: str) -> str:
    return "The Moon" if body == "moon" else body.title()
