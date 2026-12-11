"""IAU model coefficients read from ERFA's C sources (BSD-3, derived from IAU SOFA).

The runtime evaluates precession (IAU 2006, Fukushima-Williams angles), the mean obliquity, Greenwich
mean sidereal time (IAU 2006), the Earth rotation angle (IAU 2000) and nutation (IAU 2000B) from
`skywise/frames/iau.json`. This module writes that file straight from ERFA's own source files, so
no coefficient is typed by hand, and the tests compare the runtime with pyerfa.
"""

import re
from pathlib import Path

NUMBER = r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?"


def _text(folder: Path, name: str) -> str:
    return (folder / name).read_text()


def _horner(text: str, anchor: str) -> list[float]:
    """The coefficients of a Horner chain `( c0 + ( c1 + ... ) * t)` after `anchor`, constant first."""
    start = text.index(anchor) + len(anchor)
    end = text.index("ERFA_DAS2R", start)
    return [float(x) for x in re.findall(r"\(\s*(" + NUMBER + r")", text[start:end])]


def _nutation_2000b(text: str) -> dict:
    row = r"\{\s*" + r",\s*".join([r"(-?\d+)"] * 5 + [f"({NUMBER})"] * 6) + r"\s*\}"
    terms = [[int(v) for v in m[:5]] + [float(v) for v in m[5:]] for m in re.findall(row, text)]
    if len(terms) != 77:
        raise ValueError(f"expected the 77 IAU 2000B terms, found {len(terms)}")
    arguments = re.findall(r"fmod\((" + NUMBER + r") \+ \((" + NUMBER + r")\) \* t", text)
    offsets = dict(re.findall(r"(DPPLAN|DEPLAN) = +(" + NUMBER + r") \* ERFA_DMAS2R", text))
    return {
        "doc": "Luni-solar terms: multipliers of l, l', F, D, Om; then longitude sin, t*sin, cos and "
        "obliquity cos, t*cos, sin coefficients in units of 0.1 microarcsecond. Arguments: "
        "arcseconds at J2000 and per Julian century. Offsets replace the planetary terms (mas).",
        "arguments": [[float(a), float(b)] for a, b in arguments],
        "terms": terms,
        "offsets_mas": [float(offsets["DPPLAN"]), float(offsets["DEPLAN"])],
    }


def _equinox_complement(text: str) -> list[list[float]]:
    """The two terms of the equation of the equinoxes' complementary series above 0.05 mas."""
    rows = re.findall(r"\{\{\s*0,\s*0,\s*0,\s*0,\s*([12]),\s*0,\s*0,\s*0\},\s*(" + NUMBER + r"),\s*("
                      + NUMBER + r")\s*\}", text)
    return [[int(k), float(s), float(c)] for k, s, c in rows[:2]]


def coefficients(folder: Path) -> dict:
    pfw06, era00 = _text(folder, "pfw06.c"), _text(folder, "era00.c")
    era = [float(x) for x in re.findall(r"(" + NUMBER + r")\s*\n?\s*\+ (" + NUMBER + r") \* t", era00)[0]]
    return {
        "generated": "by packbuild.sources.erfa from ERFA (liberfa/erfa, BSD-3); do not edit",
        "fukushima_williams_arcsec": {
            name: _horner(pfw06, f"*{name} =") for name in ("gamb", "phib", "psib")
        },
        "mean_obliquity_arcsec": _horner(_text(folder, "obl06.c"), "eps0 ="),
        "general_precession_arcsec": [0.0, *_horner(_text(folder, "p06e.c"), "*pa =")],
        "gmst_minus_era_arcsec": _horner(_text(folder, "gmst06.c"), "eraEra00(uta, utb) +"),
        "earth_rotation_turns": era,
        "nutation_2000b": _nutation_2000b(_text(folder, "nut00b.c")),
        "equinox_complement_arcsec": {
            "doc": "Terms k*Om: sine and cosine coefficients in arcseconds",
            "terms": _equinox_complement(_text(folder, "eect00.c")),
        },
    }
