"""Sky packs: versioned, checksummed data files described by a manifest (the -wise manifest spec 1.0).

A pack is a folder holding `manifest.json` and the files it lists. skywise ships one inside the
package, so it works offline from install; `SKYWISE_PACK` or `use_pack()` points it at another.
"""

from .pack import Pack, default_pack, use_pack

__all__ = ["Pack", "default_pack", "use_pack"]
