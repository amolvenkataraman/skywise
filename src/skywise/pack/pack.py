"""Reading a pack: its manifest, its files (memory-mapped), and checking them against their hashes."""

import hashlib
import json
import os
from datetime import date
from functools import cached_property
from pathlib import Path

import numpy as np

from skywise.constants import J2000_JD
from skywise.ephemeris.chebyshev import ChebyshevTable
from skywise.time.scales import TimeScale

MANIFEST_SPECS = ("1.0",)
BUNDLED = Path(__file__).resolve().parent.parent / "_pack"
_ORDINAL_TO_J2000 = 1721424.5 - J2000_JD  # proleptic Gregorian ordinal to days from J2000 (0h)


class Pack:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / "manifest.json").read_text())
        if self.manifest.get("manifest_spec") not in MANIFEST_SPECS:
            raise ValueError(f"{self.folder}: unknown manifest spec {self.manifest.get('manifest_spec')!r}")
        if self.manifest.get("library") != "skywise":
            raise ValueError(f"{self.folder} is not a skywise pack")
        self._files = {f["id"]: f for f in self.manifest["files"]}

    def __repr__(self) -> str:
        return f"Pack({self.manifest['pack_version']}, {self.folder})"

    @property
    def version(self) -> str:
        return self.manifest["pack_version"]

    @property
    def constants(self) -> dict:
        return self.manifest["constants"]

    def entry(self, file_id: str) -> dict:
        return self._files[file_id]

    def path(self, file_id: str) -> Path:
        return self.folder / self._files[file_id]["path"]

    def array(self, file_id: str) -> np.ndarray:
        """A .npy file, read into memory (a sky pack's arrays are small; reading beats mapping)."""
        return np.load(self.path(file_id))

    def table(self, file_id: str) -> ChebyshevTable:
        """A Chebyshev table; its start and span are in the file's manifest entry."""
        fmt = self._files[file_id]["format"]
        if fmt["kind"] != "chebyshev":
            raise ValueError(f"{file_id} is a {fmt['kind']} file, not a Chebyshev table")
        return ChebyshevTable(float(fmt["start"]), float(fmt["span"]), self.array(file_id))

    @cached_property
    def timescale(self) -> TimeScale:
        leap = json.loads(self.path("leap-seconds").read_text())["table"]
        starts = [date.fromisoformat(day).toordinal() + _ORDINAL_TO_J2000 for day, _ in leap]
        return TimeScale((starts, [value for _, value in leap]), self.array("delta-t").T)

    def verify(self) -> list[str]:
        """The ids of files whose size or SHA-256 differs from the manifest (empty when all is well)."""
        bad = []
        for f in self.manifest["files"]:
            data = (self.folder / f["path"]).read_bytes()
            if len(data) != f["bytes"] or hashlib.sha256(data).hexdigest() != f["sha256"]:
                bad.append(f["id"])
        return bad


_current: Pack | None = None


def default_pack() -> Pack:
    """The pack in use: `use_pack()`'s, else `$SKYWISE_PACK`, else the one bundled with skywise."""
    global _current
    if _current is None:
        _current = Pack(os.environ.get("SKYWISE_PACK") or BUNDLED)
    return _current


def use_pack(folder) -> Pack:
    """Use the pack in `folder` from now on, for every call that doesn't name a pack."""
    global _current
    _current = Pack(folder)
    from skywise.ephemeris import reset_default

    reset_default()
    return _current
