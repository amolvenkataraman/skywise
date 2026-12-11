"""Test vectors: reference answers from Skyfield (MIT) on JPL DE440 with IAU 2000A, for any reader of
the pack (Python, Rust, JS) to check itself against.

    python -m packbuild vectors --sources ../workspace/sources

Instants are given in TT and UT1 (days from J2000.0), so a reader's own ΔT handling doesn't enter.
"""

import json
from pathlib import Path

import numpy as np

from skywise.constants import J2000_JD

from .sources import de440

TARGET = Path(__file__).resolve().parent.parent / "tests" / "vectors" / "positions.json"
BODIES = {"sun": "sun", "moon": "moon", "mercury": "mercury", "venus": "venus", "mars": "mars barycenter",
          "jupiter": "jupiter barycenter", "saturn": "saturn barycenter", "uranus": "uranus barycenter",
          "neptune": "neptune barycenter", "pluto": "pluto barycenter"}
PLACE = {"latitude": 13.0827, "longitude": 80.2707, "elevation": 6.0}  # Chennai


def write_vectors(sources: Path, count: int = 40) -> Path:
    from skyfield.api import load, wgs84

    kernel = load(str(sources / de440.FILE))
    rng = np.random.default_rng(2026)
    tt = np.sort(rng.uniform(-18262.0, 36524.0, count)).round(6)
    ts = load.timescale(builtin=True)
    t = ts.tt_jd(J2000_JD + tt)
    ut1 = t.ut1 - J2000_JD  # Skyfield's own ΔT: readers take UT1 from the vector, not their ΔT table
    earth = kernel["earth"]
    place = earth + wgs84.latlon(PLACE["latitude"], PLACE["longitude"], elevation_m=PLACE["elevation"])
    rows = []
    for name, target in BODIES.items():
        astrometric = earth.at(t).observe(kernel[target])
        ra, dec, distance = astrometric.radec()
        apparent = astrometric.apparent()
        lat, lon, _ = apparent.ecliptic_latlon(epoch="date")
        ara, adec, _ = apparent.radec(epoch="date")
        alt, az, _ = place.at(t).observe(kernel[target]).apparent().altaz()
        for i in range(count):
            rows.append({
                "body": name, "tt": float(tt[i]), "ut1": float(ut1[i]),
                "ra": ra._degrees[i], "dec": dec.degrees[i], "distance_au": distance.au[i],
                "apparent_ra": ara._degrees[i], "apparent_dec": adec.degrees[i],
                "longitude": lon.degrees[i], "latitude": lat.degrees[i],
                "altitude": alt.degrees[i], "azimuth": az.degrees[i],
            })
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps({
        "doc": "Reference positions from Skyfield 1.55 on JPL DE440s with IAU 2000A nutation. Degrees "
        "and au. `altitude`/`azimuth` are airless, for the place below, with UT1 as given. Tolerances: "
        "astrometric 0.002″, apparent 0.005″ (IAU 2000B nutation in skywise), horizon 0.15″ (polar "
        "motion ignored in skywise).",
        "place": PLACE,
        "rows": rows,
    }, indent=0) + "\n")
    return TARGET
