<!-- header:start -->
<div align="center">

<img alt="skywise: Offline astronomy, 1950–2100: sun times, telescope pointing, eclipses, calendars." src="https://raw.githubusercontent.com/amolvenkataraman/skywise/main/.github/assets/banner.svg" width="100%">

![python: 3.10+](https://img.shields.io/badge/python-3.10%2B-0f6f68?labelColor=15181c&color=0f6f68)
[![licence: Apache-2.0 OR MIT](https://img.shields.io/badge/licence-Apache--2.0%20OR%20MIT-0f6f68?labelColor=15181c&color=0f6f68)](https://github.com/amolvenkataraman/skywise#licence)
[![ephemeris: JPL DE440](https://img.shields.io/badge/ephemeris-JPL%20DE440-0f6f68?labelColor=15181c&color=0f6f68)](https://github.com/amolvenkataraman/skywise#data)

[Status](#status) · [Quick start](#quick-start) · [Cool sky things](#is-there-a-cool-sky-thing-going-on) · [What it does](#what-it-does) · [Data](#data) · [Licence](#licence)

</div>

<a href="https://haiscale.amolven.com/A1/"><img alt="HAI Scale A1, Mostly automated. Most of the code was written by AI coding agents. I directed the design, reviewed the changes and had it tested against JPL, NASA, USNO and IMO reference values. Not for navigation. Never look at the Sun without eye protection, even in an eclipse. Provided as is, with no warranty." src="https://raw.githubusercontent.com/amolvenkataraman/skywise/main/.github/assets/hai.svg" width="100%"></a>
<!-- header:end -->

Offline astronomy for 1950–2100. Sunrise and sunset anywhere, where to point a telescope, moon
phases, equinoxes and solstices, eclipses and other cool sky things, and the sidereal longitudes
that Indian calendars are built on.
It ships with a 3.2 MB data pack fitted to NASA JPL's DE440 ephemeris, and depends only on numpy.

**TL;DR:** astronomy libraries tend to be accurate but heavy (a 30–120 MB ephemeris file and a
large toolkit), or light but rough (textbook series good to an arcminute or two). The calendar
libraries that do it well are GPL or AGPL, so a commercial product can't use them. skywise is a
small permissively licensed library with a small permissively licensed pack. It matches
JPL-plus-IAU-standards pipelines to a few milliarcseconds and rise/set times to a fraction of a
second.

## Status

> [!WARNING]
> **Early alpha** (0.1.0a1). It works, but the API may still change.
>
> **Works today:**
> - apparent, astrometric and topocentric positions of the Sun, Moon and planets (RA/Dec,
>   ecliptic, altitude/azimuth with refraction, distance, angular size, phase);
> - rise, transit and set of any body;
> - sun days: sunrise, sunset, noon, civil/nautical/astronomical twilight, golden and blue hours,
>   polar day and night;
> - moon phases, equinoxes and solstices;
> - sidereal zodiacs (Lahiri);
> - a generic search for when any angle crosses given values: tithis, sankrantis, nakshatras,
>   conjunctions, retrograde crossings;
> - sky events: eclipses with local circumstances, transits, occultations, conjunctions,
>   oppositions, greatest elongations, supermoons, blue moons, meteor-shower peaks, perihelion and
>   aphelion, and whether each can be seen from a place.
>
> **Not yet:** stars and constellations, more ayanamsas, planetary moons, CLI.

## By the numbers

Measured on a 2019 laptop (Intel i7-9750H, one thread, Python 3.12, numpy 2.5), pack 2026.12.

| | |
|---|---|
| Import, then first position (loads the pack) | 0.08 s + 6 ms |
| One position (Mars, altitude/azimuth) | 0.6 ms |
| Many positions (100k Moon altitude/azimuth) | 0.39 s, about 250,000 positions/s |
| One day's sunrise, sunset, twilights, golden/blue hours | 13 ms |
| A year of those, one place | 0.24 s |
| A year of moonrises and moonsets | 0.12 s |
| A year of tithis (370 instants) | 43 ms |
| A year of sankrantis | 10 ms |
| A year's equinoxes and solstices | 4 ms |
| A year of sky events at one place (about 65) | 1.1 s |
| `sky_alarm` for the next day and a half | 0.07 s |

**Accuracy** (details in [docs/accuracy.md](https://github.com/amolvenkataraman/skywise/blob/main/docs/accuracy.md)):

| | Compared with | Worst difference |
|---|---|---|
| Astrometric RA/Dec, all bodies | Skyfield + DE440 | 0.6 mas |
| Apparent RA/Dec, ecliptic longitude | Skyfield + DE440 + IAU 2000A | 2.3 mas |
| Topocentric altitude/azimuth | Skyfield, same UT1 | 0.08″ |
| Precession-nutation matrix, sidereal time | ERFA (IAU 2006/2000B) | 1e-8 mas, 0.014 mas |
| Sunrise/sunset, moonrise/set, Jupiter rise/set | Skyfield almanac, 2026, 5 places | 0.23 s |
| Equinoxes and solstices; tithi ends | Swiss Ephemeris (local check only) | 0.9 s; 2.9 s |
| Lahiri sankrantis | Swiss Ephemeris (local check only) | 4.4 s |
| Eclipses: greatest eclipse, gamma, magnitudes, phase durations | NASA eclipse catalogues, 5 eclipses 2024–2026 | 1 s (in TD); 0.0002; 0.0002; 0.1 min |
| 2024 eclipse at Dallas: contacts; length of totality | NASA city table; timeanddate.com | within the minute printed; 0.6 s |
| Transits of Mercury 2019 and Venus 2012 | NASA transit catalogue | contacts within the minute printed; separation 0.0″ |
| Meteor-shower peaks | IMO calendar 2026 | 3 min (Lyrids, printed to the minute) |

## Quick start

```python
from datetime import date, datetime, timezone
import skywise

waterloo = skywise.Observer(43.4643, -80.5204, elevation=330)

day = skywise.sun_days(date(2027, 1, 14), None, waterloo, "America/Toronto")[0]
day.sunrise, day.sunset, day.civil_dusk, day.golden_evening, day.day_length

mars = skywise.observe("mars", datetime(2027, 2, 19, 4, tzinfo=timezone.utc), waterloo)
mars.altitude, mars.azimuth        # degrees, refracted
mars.apparent_ra, mars.apparent_dec  # true equator and equinox of date
mars.ra, mars.dec                  # astrometric (ICRS / J2000), for catalogue-based mounts

skywise.seasons(2027)              # {"march equinox": datetime(...), ...}
skywise.moon_phases(start, end)    # [(datetime, "full moon"), ...]

# Any angle, any step: 12° of elongation are tithis, 30° of sidereal solar longitude are sankrantis
for when, k, direction in skywise.crossings(skywise.elongation(), start, end, step=12):
    ...
sidereal_sun = skywise.longitude("sun", "lahiri")
skywise.crossings(sidereal_sun, start, end, step=30)
skywise.crossings(skywise.longitude("moon", "lahiri"), start, end, step=360 / 27)  # nakshatras
```

Every function takes arrays as well as single values. Instants are aware datetimes, ISO strings
or numpy `datetime64` (UTC); naive datetimes are refused. Day functions take an IANA time zone,
or none for the place's local mean time.

## Is there a cool sky thing going on?

<p align="center">
  <a href="https://xkcd.com/2979/"><img src="https://imgs.xkcd.com/comics/sky_alarm.png"
    alt="xkcd 2979, Sky Alarm: a device on a stool flashes and wails 'Weeee Ooooo! There's a cool
    space thing happening! Go outside and look up!' Caption: I want this device."
    title="During the day it also activates for neat clouds and pretty sunsets."></a>
</p>

<p align="center"><i><a href="https://xkcd.com/2979/">xkcd 2979, "Sky Alarm"</a> by Randall Munroe,
<a href="https://creativecommons.org/licenses/by-nc/2.5/">CC BY-NC 2.5</a>. Linked from xkcd.com,
not bundled.</i></p>

So we built the software half of it:

```python
for event in skywise.sky_alarm(waterloo):     # the next 24 hours, visible from here only
    print(event)
# 2026-12-14 13:41 UTC  Geminids peak (ZHR 150, Moon 25% lit)  [visible]
event.best                                     # a good moment to look: radiant high, sky dark

for event in skywise.sky_events(start, end, waterloo):   # everything in a range
    print(event)
# 2027-02-06 15:59 UTC  Annular solar eclipse  [not visible from here]
# 2027-02-11 00:28 UTC  Jupiter at opposition  [visible]
# 2027-02-19 15:50 UTC  Mars at opposition  [visible]
# 2027-02-20 23:12 UTC  Penumbral lunar eclipse  [visible]
# 2027-08-02 10:06 UTC  Total solar eclipse  [not visible from here]
```

| Kind | What you get |
|---|---|
| `eclipse` | Lunar: penumbral, partial and total phases, magnitudes, gamma (Danjon's shadow, as NASA). Solar: type, gamma and magnitude, and for the observer the local type, magnitude, first and last contact and totality or annularity. |
| `transit` | Mercury or Venus crossing the Sun: four contacts and the closest approach. |
| `occultation` | The Moon covering a bright planet as seen from the observer. |
| `conjunction` | Two bright planets, or the Moon and a planet, within 2°. |
| `opposition` | Mars to Neptune opposite the Sun: closest and brightest. |
| `elongation` | Mercury and Venus at their greatest distance from the Sun. |
| `supermoon`, `blue moon` | A full moon closer than 360,000 km; a second full moon in a month. |
| `meteor shower` | The 13 major annual showers' peaks, with the Moon's phase (IMO data). |
| `perihelion`, `aphelion`, `season` | Earth's closest and farthest from the Sun; equinoxes and solstices. |

`kinds=[...]` limits the search. Visibility means the bodies stand at least 5° up while the Sun
is 6° below the horizon (eclipses and transits: while they are up at all; meteor radiants: 20°
up). The thresholds are in `events/sky.json`. "Cool" is whatever you filter for.

Not offline-predictable, so not here: aurorae (they need live space weather), new comets, novae
and satellite passes (orbits change week to week). Neat clouds and pretty sunsets, per the comic's
hover text, are also out of scope.

## What it does

- **Positions.** Light time, gravitational deflection by the Sun, relativistic aberration, IAU
  2006 precession, IAU 2000B nutation, Earth rotation angle and sidereal time, WGS84 observer,
  diurnal aberration, and Sæmundsson refraction adjustable for pressure and temperature.
- **Time.** UTC with every leap second since 1972; before 1972, civil time is taken as UT1. ΔT
  comes from IERS and USNO observations up to the pack date and Bulletin A predictions for about
  a year after. Beyond that it is extrapolated to roughly 87 s in 2100, using the long-term
  curvature from Stephenson, Morrison & Hohenkerk (2016). ΔT is the main uncertainty for
  rise/set times decades ahead: about ±1 minute by 2100.
- **Events.** One search engine. Angles with bounded rates are sampled so that no crossing can
  be missed, then refined in brackets (Illinois regula falsi), all events at once. Rise and set
  are bracketed between culminations, so polar days, a skipped moonrise and grazing cases come
  out right without special handling.
- **Conventions.**
  - Sunrise and sunset follow the almanac: upper limb, 34′ refraction, 16′ semidiameter.
  - `altitude_threshold(limb=..., refraction=...)` builds any other convention, for example the
    centre of the disc with no refraction, a traditional Hindu sunrise.
  - Twilights use the Sun's centre at −6°, −12° and −18°; golden hour runs from −4° to +6°.

## Data

The pack is bundled in the wheel (`src/skywise/_pack`) and checked against its manifest
(`skywise.default_pack().verify()`). `$SKYWISE_PACK` or `skywise.use_pack(folder)` points at
another pack. Its format and the Chebyshev table layout are in
[docs/pack-format.md](https://github.com/amolvenkataraman/skywise/blob/main/docs/pack-format.md), so a reader in another language needs only the
manifest and the `.npy` files.

| Source | Use | Terms |
|---|---|---|
| JPL DE440 (`de440s.bsp`) | Sun, Moon, planets | US Government work; credit NASA/JPL-Caltech |
| IERS leap-seconds.list | UTC | Public domain |
| IERS EOP 20 C04, Bulletin A | ΔT 1962 onwards | Free with citation |
| USNO historic ΔT, tai-utc.dat | ΔT before 1962 | US Government work |
| Stephenson, Morrison & Hohenkerk 2016 | ΔT extrapolation | CC BY 4.0 |
| ERFA (from IAU SOFA) | Model coefficients in `frames/iau.json` | BSD-3-Clause (see NOTICE) |
| IMO Meteor Shower Calendar 2026 | Shower peaks and radiants in `events/meteors.json` | Free use with credit |
| NASA eclipse canon (Espenak & Meeus) | Eclipse conventions in `events/sky.json` | Method only; US Government work |

No GPL, AGPL, share-alike or non-commercial data is shipped. `packbuild/` rebuilds the pack from
the sources (`python -m packbuild pack --version 2026.12 --sources ...`). Each table is fitted,
then checked against the kernel at random instants, and the build fails if any table exceeds its
tolerance.

## Licence

Apache-2.0 OR MIT, at your option. The data notices are in `NOTICE` and
`src/skywise/_pack/ATTRIBUTION.md`.
