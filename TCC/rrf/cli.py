import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .anonymize import anonymize_replay
from .errors import ReplayError
from .verify import inspect_replay


def info(path: Path) -> dict[str, Any]:
    return inspect_replay(path, include_chunks=True)


def main() -> int:
    parser = argparse.ArgumentParser(prog="rrf")
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("info", "Print metadata, players, chunk and record counts"),
                            ("verify", "Decode every record and check complete chunk consumption; write no files")):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("file", type=Path)
    anon = subparsers.add_parser("anonymize", help="Rewrite a replay with players renamed playerN and fresh uuids")
    anon.add_argument("file", type=Path)
    anon.add_argument("--out", type=Path, default=Path("anonymized"),
                      help="Output directory (default: anonymized)")
    args = parser.parse_args()
    try:
        if args.command == "anonymize":
            dst = args.out / args.file.name
            result = {"output": str(dst), "players": anonymize_replay(args.file, dst)}
        else:
            result = info(args.file) if args.command == "info" else inspect_replay(args.file)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except ReplayError as exc:
        print(json.dumps(exc.details, ensure_ascii=False), file=sys.stderr)
        return 1
    return 0
