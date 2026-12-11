# Sky pack format

A sky pack is a folder containing `manifest.json` (the -wise manifest spec 1.0), `ATTRIBUTION.md`
and the data files the manifest lists. Every file entry gives its path, size, sha256, format,
time coverage, sources, licence and attribution. Readers check the checksums (`Pack.verify()`)
and use only what the manifest describes.

```
manifest.json
ATTRIBUTION.md
ephemeris/{emb,moon,sun,mercury,venus,mars,jupiter,saturn,uranus,neptune,pluto}.npy
time/leap-seconds.json
time/delta-t.npy
```

`constants.earth_moon_mass_ratio` in the manifest is DE440's EMRAT. It is needed to split the
Earth–Moon barycentre (EMB) into the Earth and the Moon.

## Chebyshev tables

`format.kind == "chebyshev"`. The file is a little-endian float64 `.npy` array with shape
`(spans, components, terms)`. Span `i` covers TT days `start + i·span` to `start + (i+1)·span`
from J2000.0 (JD 2451545.0 TT); `start` and `span` are given in `format`. Within a span:

```
x     = 2·(t − span_start)/span − 1                      # in [−1, 1]
value = Σ_k coeffs[i, c, k] · T_k(x)                       # T_0 = 1, T_1 = x, T_k = 2x·T_{k−1} − T_{k−2}
rate  = (2/span) · Σ_k coeffs[i, c, k] · T'_k(x)           # per day
```

All components are positions in au on the ICRF axes, which is the layout JPL uses. Each table's
`center` gives its origin:

| Table | Origin | Body |
|---|---|---|
| `emb` | Solar-system barycentre (SSB) | Earth–Moon barycentre |
| `moon` | Earth | Moon (geocentric) |
| `sun`, `mercury`, `venus` | SSB | the body |
| `mars` … `pluto` | SSB | the planet's system barycentre |

Combining them:

```
earth = emb − moon / (1 + EMRAT)
moon_from_ssb = earth + moon
```

`tolerance_au` is the build's limit and `worst_error_au` the largest vector error the build
measured against the kernel, sampled at 12 random instants per span.

| Table | Span (days) | Terms | Worst error |
|---|---|---|---|
| emb | 128 | 15 | 1.1e-9 au (160 m) |
| moon | 16 | 20 | 4.4e-12 au (0.7 m) |
| sun | 128 | 13 | 1.7e-9 au |
| mercury | 32 | 19 | 6.4e-10 au |
| venus, mars | 128 | 15, 11 | ≤ 1.8e-9 au |
| jupiter … pluto | 512 | 11 … 6 | ≤ 1.4e-7 au |

Errors are set so each body's geocentric direction is good to well under a milliarcsecond.

## Time

- `time/leap-seconds.json`: `table` holds `[utc_date, tai_minus_utc_seconds]` rows starting in 1972; `expires` is the date after which a new leap second could have been announced.
- `time/delta-t.npy`: shape `(n, 2)`, with columns TT days from J2000.0 and ΔT = TT − UT1 in seconds. It is sampled daily from 1949 to 2102 and read by linear interpolation. `format` records where each part of the series comes from: observed until `observed_until`, IERS Bulletin A predictions until `predicted_by_bulletin_a_until`, and extrapolated after that.

UTC → TT:
- From 1972: TT = UTC + (TAI − UTC) + 32.184 s.
- Before 1972: TT = UTC + ΔT. Civil time before 1972 is taken as UT1, which is within 0.1 s of the broadcast UTC of the time.

## Model coefficients

These ship in the code, not the pack, because they are fixed standards:
- `frames/iau.json`: IAU 2006 precession, mean obliquity, general precession, GMST, ERA, and IAU 2000B nutation. Extracted from ERFA by `python -m packbuild iau`.
- `frames/ayanamsas.json`: sidereal zodiacs.
- `ephemeris/bodies.json`: radii and longitude-rate bounds.
