"""The pack manifest (the -wise manifest spec 1.0) and the attribution generated from it."""

import hashlib
import json
from datetime import date
from pathlib import Path

MANIFEST_SPEC = "1.0"
SOURCES = json.loads((Path(__file__).with_name("sources") / "registry.json").read_text())["sources"]


def source(source_id: str) -> dict:
    s = SOURCES[source_id]
    return {k: s[k] for k in ("name", "url", "licence", "retrieved", "attribution")}


def file_entry(folder: Path, path: str, file_id: str, describes: str, fmt: dict, time: list[str],
               source_ids: list[str]) -> dict:
    data = (folder / path).read_bytes()
    licences = sorted({SOURCES[s]["licence"] for s in source_ids})
    return {
        "id": file_id,
        "path": path,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "format": fmt,
        "describes": describes,
        "coverage": {"regions": None, "bbox": None, "time": time, "quality": "high"},
        "sources": [source(s) for s in source_ids],
        "licence": licences[0] if len(licences) == 1 else " AND ".join(licences),
        "attribution": " ".join(SOURCES[s]["attribution"] for s in source_ids if SOURCES[s]["attribution"]),
        "share_alike": any(SOURCES[s]["share_alike"] for s in source_ids),
        "depends_on": [],
        "replaces": None,
    }


def write_manifest(folder: Path, version: str, files: list[dict], constants: dict) -> dict:
    manifest = {
        "family": "wise",
        "library": "skywise",
        "pack_version": version,
        "manifest_spec": MANIFEST_SPEC,
        "generated": date.today().isoformat(),
        "bundles": [{"id": "sky-core", "files": [f["id"] for f in files]}],
        "constants": constants,
        "files": files,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    (folder / "ATTRIBUTION.md").write_text(attribution(manifest))
    return manifest


def attribution(manifest: dict) -> str:
    """ATTRIBUTION.md, generated: every source once, with its licence and required notice."""
    lines = [
        f"# Attribution: skywise pack {manifest['pack_version']}",
        "",
        "Generated from manifest.json; do not edit by hand.",
        "",
    ]
    seen = {}
    for f in manifest["files"]:
        for s in f["sources"]:
            seen.setdefault(s["name"], (s, []))[1].append(f["path"])
    for name, (s, paths) in seen.items():
        lines += [f"## {name}", "", f"- Source: {s['url']}", f"- Licence: {s['licence']}",
                  f"- Retrieved: {s['retrieved']}", f"- Files: {', '.join(paths)}"]
        if s["attribution"]:
            lines.append(f"- Notice: {s['attribution']}")
        lines.append("")
    return "\n".join(lines)
