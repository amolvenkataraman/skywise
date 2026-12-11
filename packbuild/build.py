"""Build a sky pack: fit every ephemeris table, check it against DE440, and write the time tables,
the manifest and ATTRIBUTION.md.

    python -m packbuild pack --version 2026.12 --sources ../workspace/sources --out dist
    python -m packbuild iau --sources ../workspace/sources/erfa

Every table is checked against its source over the whole range before it is written; a table that
misses its tolerance stops the build.
"""

import json
import math
import shutil
from datetime import date
from pathlib import Path

import numpy as np

from skywise.constants import J2000_JD

from .chebyshev import fit, worst_error
from .manifest import file_entry, write_manifest
from .sources import de440, erfa
from .sources import time as time_source

TABLES = json.loads(Path(__file__).with_name("tables.json").read_text())
_CHECK_SAMPLES = 12  # random times per span for the tolerance check


def tt_days(iso: str) -> float:
    """TT days from J2000.0 at 0h of a calendar date (the start and end of the pack)."""
    return date.fromisoformat(iso).toordinal() + 1721424.5 - J2000_JD


def build_pack(version: str, sources: Path, out: Path, log=print) -> Path:
    folder = out / f"sky-{version}"
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "ephemeris").mkdir(parents=True)
    (folder / "time").mkdir()
    start, end = tt_days(TABLES["start"]), tt_days(TABLES["end"])
    coverage = [TABLES["start"], TABLES["end"]]
    kernel = sources / de440.FILE
    _check_mass_ratio(kernel)
    files = []
    for name, spec in TABLES["tables"].items():
        f = de440.position(spec["center"], spec["target"], kernel)
        spans = math.ceil((end - start) / spec["span"])
        table = fit(f, start, spec["span"], spans, spec["terms"])
        error = worst_error(table, f, _CHECK_SAMPLES)
        log(f"{name:8} {spans:5} spans × {spec['terms']:2} terms  worst {error:.2e} au "
            f"(tolerance {spec['tolerance_au']:.1e})")
        if error > spec["tolerance_au"]:
            raise RuntimeError(f"{name}: {error:.2e} au exceeds the tolerance {spec['tolerance_au']:.1e} au")
        path = f"ephemeris/{name}.npy"
        np.save(folder / path, table.coeffs.astype("<f8"))
        center = "the solar system barycentre" if spec["center"] == "ssb" else "the Earth's centre"
        files.append(file_entry(
            folder, path, f"ephemeris-{name}",
            f"{spec['target'].title()} from {center}: geometric position, ICRF axes, au",
            {"kind": "chebyshev", "spec": "docs/pack-format.md#chebyshev-tables", "start": start,
             "span": spec["span"], "argument": "TT days from J2000.0", "components": ["x", "y", "z"],
             "units": "au", "frame": "ICRF", "center": spec["center"], "dtype": "<f8",
             "tolerance_au": spec["tolerance_au"], "worst_error_au": float(f"{error:.3e}")},
            coverage, ["jpl-de440"]))
    leap, expires = time_source.leap_seconds(sources / "time")
    (folder / "time" / "leap-seconds.json").write_text(json.dumps(
        {"doc": "UTC date from which each TAI−UTC value (seconds) applies", "expires": expires,
         "table": leap}, indent=1) + "\n")
    files.append(file_entry(
        folder, "time/leap-seconds.json", "leap-seconds", "TAI−UTC from 1972, from IERS Bulletin C",
        {"kind": "json"}, [leap[0][0], expires], ["iers-leap-seconds"]))
    table, info = time_source.delta_t(sources / "time", end)
    np.save(folder / "time" / "delta-t.npy", table.astype("<f8"))
    log(f"ΔT: {len(table)} rows; {info}")
    files.append(file_entry(
        folder, "time/delta-t.npy", "delta-t",
        "ΔT = TT − UT1 in seconds against TT days from J2000.0: measured to "
        f"{info['observed_until']}, IERS predictions to {info['predicted_by_bulletin_a_until']}, "
        "extrapolated after that",
        {"kind": "npy", "columns": ["tt_days_from_j2000", "delta_t_seconds"], "dtype": "<f8", **info},
        coverage, ["usno-historic-deltat", "iers-eop-c04", "usno-tai-utc", "iers-bulletin-a", "smh-2016"]))
    write_manifest(folder, version, files, {"earth_moon_mass_ratio": de440.EARTH_MOON_MASS_RATIO})
    return folder


def _check_mass_ratio(kernel: Path) -> None:
    """The Earth/Moon mass ratio must be the one the kernel was built with."""
    t = np.linspace(-18000.0, 36000.0, 25)
    emb = de440.position("ssb", "earth barycenter", kernel)(t)
    earth = de440.position("ssb", "earth", kernel)(t)
    moon = de440.position("earth", "moon", kernel)(t)
    measured = 1.0 / (np.sum((emb - earth) * moon) / np.sum(moon * moon)) - 1.0
    if abs(measured / de440.EARTH_MOON_MASS_RATIO - 1.0) > 1e-9:
        expected = de440.EARTH_MOON_MASS_RATIO
        raise RuntimeError(f"the kernel's Earth/Moon mass ratio is {measured}, not {expected}")


def write_iau(erfa_sources: Path, target: Path) -> None:
    """skywise/frames/iau.json from ERFA's C sources."""
    target.write_text(json.dumps(erfa.coefficients(erfa_sources), indent=1) + "\n")
