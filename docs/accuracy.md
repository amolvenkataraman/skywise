# Accuracy

Everything is checked against independent implementations of the same standards. The tests in
`tests/` run on every change. The tuning and cross-check scripts in the (unshipped) workspace were
run when the pack was built.

## Positions

The reference is Skyfield (MIT) with DE440 and full IAU 2000A nutation, at 300 random instants
from 1975 to 2025. `tests/vectors/positions.json` freezes 400 of these comparisons with UT1 pinned,
so that ΔT does not enter.

| Quantity | Worst difference | Limited by |
|---|---|---|
| Astrometric RA/Dec | 0.6 mas | Pack fit (Venus) |
| Apparent RA/Dec, ecliptic longitude/latitude | 2.3 mas | IAU 2000B vs 2000A nutation (≤ 1 mas), fit |
| Topocentric altitude/azimuth, airless | 0.03″ / 0.08″ | Polar motion, ignored (≤ 0.3″ on the ground) |
| Distance | 5e-9 au | Pack fit |

Against ERFA itself, the precession–nutation matrix matches to 1e-8 mas, Δψ exactly, and
Greenwich apparent sidereal time to 0.014 mas.

Over 1950–2100, altitudes from skywise and Skyfield differ by up to a few arcminutes in the far
past and future. This is not a position error: the two libraries use different ΔT predictions,
and ΔT turns the Earth. See ΔT below.

## Events

| Event | Reference | Worst difference |
|---|---|---|
| Sunrise/sunset (almanac definition) | Skyfield `find_risings/settings`, all of 2026, 5 places from 34°S to 64°N | 0.21 s |
| Moonrise/moonset | Same | 0.23 s |
| Jupiter rise/set | Same | 0.21 s |
| Equinoxes and solstices, 1955/2027/2099 | Swiss Ephemeris (local check, not shipped) | 0.9 s |
| Tithi ends | Swiss Ephemeris | 2.9 s |
| Lahiri sankrantis | Swiss Ephemeris | 4.4 s |
| Lahiri ayanamsa, 1950–2100 | Swiss Ephemeris | 0.14″, constant |

Published USNO times for 2027 (seasons, the new moon of 2027-02-06 15:56 UT) agree to the
minute, which is the precision they are printed at.

## Sky events

Eclipses and transits are compared with Fred Espenak's NASA catalogues (eclipse.gsfc.nasa.gov),
which print instants in TD with a predicted ΔT, so those are compared in TT. The eclipse
conventions are NASA's: Danjon's enlargement of Earth's shadow (radius + 1/85, oblateness factor
0.99834) and the Moon's radius k = 0.2725076 Earth radii (0.272281 for the total phase of solar
eclipses).

| Event | Reference | Worst difference |
|---|---|---|
| Lunar eclipses 2025-03-14, 2026-03-03, 2026-08-28: greatest eclipse | NASA LE2001–2100 catalogue (TD) | 1 s |
| Their gamma, penumbral and umbral magnitudes | Same | 0.0001 |
| Their penumbral, partial and total durations | Same | 0.1 min |
| Solar eclipses 2024-04-08, 2026-08-12: greatest eclipse, gamma, magnitude | NASA Besselian elements pages | 1 s; 0.0001; 0.0001 |
| 2024-04-08 at Dallas: contacts and maximum; totality 3 min 52 s, magnitude 1.015 | NASA city table (to the minute); timeanddate.com | within the minute; 0.6 s; 0.0003 |
| Transits of Mercury 2019-11-11 and Venus 2012-06-06: five contacts, minimum separation | NASA transit catalogue | within the minute printed; 0.0″ |
| Meteor-shower peaks (solar longitude, J2000) | IMO calendar 2026 (Lyrids 2026-04-22 19:40 UT) | 2.5 min |

Greatest solar eclipse is the instant the shadow axis passes closest to Earth's centre, and
Earth is taken as a sphere of equatorial radius for gamma and magnitude, as in the canon. Local
circumstances use the observer's true position on the WGS84 ellipsoid.

Root searches stop at 1e-8 days (under a millisecond), so all of the differences above come from
the underlying models.

## ΔT

ΔT (TT − UT1) is known from observation up to the pack date, and IERS predictions extend that by
about a year. Beyond that it has to be extrapolated. skywise keeps the last value and the recent
10-year rate, then adds the long-term curvature of Stephenson, Morrison & Hohenkerk (2016),
which gives about 87 s in 2100. Other predictions differ by tens of seconds by 2100.

An error of ΔT seconds moves every rise, set and transit by the same number of seconds. It moves
a planet's apparent altitude by up to 15″ per second of ΔT. Positions in RA/Dec and the ecliptic,
and every crossing in longitude (seasons, phases, tithis, sankrantis), use TT and are not
affected.

Rebuilding the pack each year (`python -m packbuild pack`) refreshes the observed part.

## Not modelled

- Polar motion: at most 0.3″ in altitude.
- The difference between IAU 2000A and 2000B nutation: at most 1 mas.
- Atmospheric refraction is a model. Real refraction near the horizon varies by several
  arcminutes, which moves sunrise by up to a minute or so. The almanac's convention is used so
  that times match published tables.
