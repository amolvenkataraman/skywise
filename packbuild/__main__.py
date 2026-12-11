import argparse
from pathlib import Path

from .build import build_pack, write_iau
from .vectors import write_vectors

IAU_JSON = Path(__file__).resolve().parent.parent / "src" / "skywise" / "frames" / "iau.json"


def main() -> None:
    parser = argparse.ArgumentParser(prog="packbuild", description="Build skywise's data.")
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack", help="build a sky pack")
    pack.add_argument("--version", required=True, help="CalVer, YYYY.MM[.N]")
    pack.add_argument("--sources", type=Path, required=True, help="folder with de440s.bsp and time/")
    pack.add_argument("--out", type=Path, default=Path("dist"))
    iau = commands.add_parser("iau", help="regenerate skywise/frames/iau.json from ERFA's C sources")
    iau.add_argument("--sources", type=Path, required=True, help="folder with ERFA's .c files")
    vectors = commands.add_parser("vectors", help="regenerate tests/vectors/positions.json from Skyfield")
    vectors.add_argument("--sources", type=Path, required=True, help="folder with de440s.bsp")
    args = parser.parse_args()
    if args.command == "pack":
        print(build_pack(args.version, args.sources, args.out))
    elif args.command == "vectors":
        print(write_vectors(args.sources))
    else:
        write_iau(args.sources, IAU_JSON)
        print(IAU_JSON)


main()
