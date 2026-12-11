# Code structure

```
src/skywise/
  __init__.py        public API
  constants.py       physical and conventional constants
  pack/              Pack: manifest, checksums, arrays, the time scale; default/use_pack
  ephemeris/         ChebyshevTable; Ephemeris: barycentric, geocentric and light-time vectors
  time/              TimeScale (UTC, TT, UT1, ΔT); Time (instants, cached UT1 and orientation); at()
  frames/            rotations; IAU precession, nutation and sidereal time (earth.py); zodiacs
  observe/           Observer (WGS84); refraction; observe() -> Position
  events/            search.py (root and crossing engine); angles.py (Angle, crossings);
                     horizon.py (culminations, altitude crossings); days.py (rise_set, sun_days);
                     phases.py (moon phases, seasons); sky.py (sky_events, sky_alarm:
                     eclipses, transits, conjunctions, meteor showers...) with sky.json and
                     meteors.json
  _pack/             the bundled data pack
packbuild/           builds the pack from the sources; regenerates iau.json and test vectors
tests/               pytest; tests/vectors holds frozen Skyfield reference positions
```

## Rules

- **One pipeline.** Each position goes through the same steps: barycentric vectors, light time,
  deflection and aberration, then precession–nutation, then rotation to the horizon. `Position`
  computes each step only when asked and caches it, so `observe(...).ra` does none of the work
  needed for azimuth.
- **Arrays first.** Every function takes arrays and keeps the components on the last axis. A
  single instant goes through the same code. Searches evaluate all their open brackets in one call.
- **Shared per instant.** A `Time` caches UT1, ΔT and the Earth's orientation, so observing ten
  bodies at one `Time` computes nutation once.
- **One search engine.** Every event is a crossing of an angle (`search.crossings`), an extremum
  of a function (`search.extrema`, for closest approaches), or a root inside a known bracket
  (`search.refine`). Sampling steps come from rate bounds stored as data, so no event can be
  stepped over.
- **Data, not code.** Coefficients, radii, rate bounds and zodiac definitions are JSON files with
  their sources. The pack is generated, and every file records where it came from.
- **No hidden network.** Nothing is downloaded at runtime.
