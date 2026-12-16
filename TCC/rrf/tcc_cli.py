import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .dataset import Dataset
from .errors import ReplayError
from .terminal import clean, details, table


COMMANDS = [
    ("TCC ingest <file|directory> [...]", "Recursively verify and index replays; originals stay in place"),
    ("TCC list players --target 20", "Replay file counts per player and collection gaps"),
    ("TCC check [file|directory ...]", "Refresh sources and report duplicate files or repeated player recordings"),
    ("TCC fix [file|directory ...]", "Refresh sources and delete exact duplicate files, keeping one copy"),
    ("TCC list issues", "Failed or missing source files"),
    ("TCC show player NAME_OR_UUID", "Aliases, coverage, and that player's replays"),
    ("TCC show replay MATCH_OR_SHA", "Full indexed metadata, paths, players, and warnings"),
    ("TCC stats", "Replay file totals and player collection progress"),
]


def non_negative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return number


def common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", type=Path, default=argparse.SUPPRESS, help="Collection database (default: ./data/tcc.sqlite3)")
    parser.add_argument("--json", dest="as_json", action="store_true", default=argparse.SUPPRESS, help="Machine-readable JSON without styling/progress")
    parser.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS, help="Disable terminal colors")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="TCC", description="Replay collection tools for individual-player behavior research.",
                                     epilog="Start: TCC ingest replays   |   TCC list players   |   TCC check")
    parser.set_defaults(db=Path("data/tcc.sqlite3"), as_json=False, no_color=False)
    parser.add_argument("--version", action="version", version=__version__)
    common(parser)
    commands = parser.add_subparsers(dest="command")
    subparsers: dict[tuple[str, ...], argparse.ArgumentParser] = {}
    for name in ("ingest", "list", "show", "stats", "check", "fix"):
        sub = commands.add_parser(name, help=dict((usage.split()[1], text) for usage, text in COMMANDS).get(name, name.title()))
        common(sub)
        subparsers[(name,)] = sub
    ingest = subparsers[("ingest",)]
    ingest.add_argument("paths", nargs="*", type=Path,
        help="Files or directories; directories are scanned recursively (default: ./replays)")
    ingest.add_argument("--force", action="store_true", help="Reverify even when source hash and decoder version match")
    subparsers[("check",)].add_argument("paths", nargs="*", type=Path,
        help="Refresh these paths before checking the entire collection; default: refresh all indexed source paths")
    fix_parser = subparsers[("fix",)]
    fix_parser.add_argument("paths", nargs="*", type=Path,
        help="Refresh these paths before deduplicating the entire collection; default: no refresh, dedupe indexed hashes directly")
    fix_parser.add_argument("--refresh", action="store_true", help="Re-hash all indexed source paths before deduplicating")
    fix_parser.add_argument("--dry-run", action="store_true", help="Report what would be deleted without deleting")
    listing = subparsers[("list",)].add_subparsers(dest="resource", required=True)
    showing = subparsers[("show",)].add_subparsers(dest="resource", required=True)
    for name in ("players", "issues"):
        sub = listing.add_parser(name)
        common(sub)
        sub.add_argument("--limit", type=non_negative, default=0, help="Maximum displayed rows (default: all)")
        subparsers[("list", name)] = sub
    players = subparsers[("list", "players")]
    players.add_argument("--search", default="", help="Filter nickname, alias, or UUID")
    players.add_argument("--target", type=non_negative, default=20, help="Desired replay files per player (planning target, not a sufficiency claim)")
    players.add_argument("--below-target", action="store_true", help="Only players below the target")
    players.add_argument("--sort", choices=("needed", "replays", "name"), default="needed")
    for name in ("player", "replay"):
        sub = showing.add_parser(name)
        common(sub)
        sub.add_argument("query", help="Nickname/UUID for player, match id/SHA-256 prefix for replay")
        subparsers[("show", name)] = sub
    for key in (("stats",), ("show", "player")):
        subparsers[key].add_argument("--target", type=non_negative, default=20)
    return parser


def normalize_commands(argv: list[str]) -> list[str]:
    result = argv.copy()
    position = 0
    while position < len(result) and result[position].startswith("-"):
        position += 2 if result[position] == "--db" else 1
    if position < len(result):
        result[position] = result[position].casefold()
        if result[position] in {"list", "show"}:
            position += 1
            while position < len(result) and result[position].startswith("-"):
                position += 2 if result[position] == "--db" else 1
            if position < len(result):
                result[position] = result[position].casefold()
    return result


def render_replays(rows: list[dict[str, Any]], no_color: bool) -> None:
    table("Indexed replays", ("Match", "Players", "Files", "Records", "Overworld seed", "SHA-256"),
          [(row["match_id"], ", ".join(player["nickname"] for player in row["players"]), len(row["paths"]),
            f"{row['record_count']:,}", row["seeds"][0], row["sha256"][:12]) for row in rows], no_color)


def ingest_with_progress(dataset: Dataset, args: argparse.Namespace) -> dict[str, Any]:
    if args.as_json or not sys.stderr.isatty():
        return dataset.ingest(args.paths, force=args.force)
    try:
        from rich.console import Console
        from rich.text import Text
    except ImportError:
        return dataset.ingest(args.paths, force=args.force)
    with Console(stderr=True, no_color=args.no_color).status("Discovering and verifying replays...") as spinner:
        count = 0
        def progress(path: Path, status: str) -> None:
            nonlocal count
            count += 1
            spinner.update(Text(clean(f"Processed {count}: {path.name} [{status}]")))
        return dataset.ingest(args.paths, force=args.force, progress=progress)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(normalize_commands(list(sys.argv[1:] if argv is None else argv)))
    if args.command is None:
        if args.as_json:
            print(json.dumps({"commands": [{"usage": usage, "description": description} for usage, description in COMMANDS]}))
        else:
            table("TCC | Replay research collection", ("Command", "Purpose"), COMMANDS, args.no_color)
            print("\nStart: TCC ingest replays\nThen:  TCC list players --target 20\n\nUse --json for scripts. Use --db PATH to keep separate collections.")
        return 0
    try:
        with Dataset(args.db) as dataset:
            if args.command == "ingest":
                if not args.paths:
                    args.paths = [Path("replays")]
                result = ingest_with_progress(dataset, args)
                if args.as_json:
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    details("Ingestion complete", {key: value for key, value in result.items() if key != "errors"}, args.no_color)
                    for error in result["errors"]:
                        print(clean(f"{error.get('file', '')}: {error['message']}"), file=sys.stderr)
                    print("Next: TCC list players  |  TCC list issues")
                return 1 if result["failed"] else 0
            if args.command == "check":
                paths = args.paths or [Path(row[0]) for row in dataset.connection.execute("SELECT path FROM sources ORDER BY path")]
                refresh_args = argparse.Namespace(paths=paths, force=False, as_json=args.as_json, no_color=args.no_color)
                refreshed = ingest_with_progress(dataset, refresh_args)
                result = dataset.check()
                result["refresh"] = refreshed
                if refreshed["failed"]:
                    result["status"] = "issues"
                if args.as_json:
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    details("Replay duplicate check", {"status": result["status"], "checked_files": result["checked_files"],
                        "duplicate_file_groups": len(result["duplicate_files"]),
                        "repeated_recording_groups": len(result["repeated_recordings"]),
                        "source_issues": len(result["source_issues"]), "stale_files": result["stale_files"]}, args.no_color)
                    for group in result["duplicate_files"]:
                        details("Identical replay files", group, args.no_color)
                    for group in result["repeated_recordings"]:
                        details("Repeated player recording", group, args.no_color)
                    for error in refreshed["errors"]:
                        print(clean(f"{error.get('file', '')}: {error['message']}"), file=sys.stderr)
                    print("Same-seed matches are allowed. No files were removed. Player lists count files; resolve reported duplicates separately.")
                    if result["status"] == "empty":
                        print("No indexed replays. Use TCC check <directory> or TCC ingest <directory>.")
                return 1 if result["status"] == "issues" else 0
            if args.command == "fix":
                if args.paths or args.refresh:
                    paths = args.paths or [Path(row[0]) for row in dataset.connection.execute("SELECT path FROM sources ORDER BY path")]
                    refresh_args = argparse.Namespace(paths=paths, force=False, as_json=args.as_json, no_color=args.no_color)
                    refreshed = ingest_with_progress(dataset, refresh_args)
                else:
                    refreshed = None
                result = dataset.fix(dry_run=args.dry_run)
                result["refresh"] = refreshed
                if refreshed and refreshed["failed"]:
                    result["status"] = "issues"
                if args.as_json:
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    details("Replay duplicate fix", {"status": result["status"], "dry_run": result["dry_run"],
                        "duplicate_groups": result["duplicate_groups"], "removed_files": result["removed_files"]}, args.no_color)
                    for group in result["kept"]:
                        details("Kept one copy", group, args.no_color)
                    for error in result["errors"] + (refreshed["errors"] if refreshed else []):
                        print(clean(f"{error.get('file', '')}: {error['message']}"), file=sys.stderr)
                    if args.dry_run:
                        print("Dry run: no files were deleted. Re-run without --dry-run to remove duplicates.")
                    else:
                        print("Exact duplicate files were deleted and unindexed. Repeated player recordings were not touched.")
                return 1 if result["status"] == "issues" else 0
            if args.command == "stats":
                result = dataset.stats(target=args.target)
                if args.as_json:
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                else:
                    details("Collection overview", result, args.no_color)
                return 0
            if args.command == "show":
                if args.resource == "player":
                    player = dataset.player(args.query, target=args.target)
                    result = {**player, "replays_detail": dataset.replays(player=player["uuid"])}
                    if not args.as_json:
                        details("Player coverage", player, args.no_color)
                        render_replays(result["replays_detail"], args.no_color)
                else:
                    matches = [row for row in dataset.replays() if row["match_id"] == args.query or row["sha256"].startswith(args.query.casefold())]
                    if len(matches) != 1:
                        raise ReplayError("replay_lookup", "No unique replay match; use the full source SHA-256")
                    result = matches[0]
                    if not args.as_json:
                        details("Replay details", result, args.no_color)
                if args.as_json:
                    print(json.dumps(result, ensure_ascii=False, indent=2))
                return 0
            if args.resource == "players":
                rows = dataset.players(search=args.search, target=args.target, sort=args.sort)
                if args.below_target:
                    rows = [row for row in rows if row["needed"]]
            else:
                rows = dataset.failures()
            total = len(rows)
            shown = rows[:args.limit] if args.limit else rows
            if args.as_json:
                print(json.dumps({"total": total, "shown": len(shown), "items": shown}, ensure_ascii=False, indent=2))
            elif args.resource == "players":
                table(f"Player coverage | target {args.target} replay files", ("Player / aliases", "UUID", "Replays", "Needed"),
                      [(" / ".join(row["nicknames"]), row["uuid"][:8], row["replays"], row["needed"]) for row in shown], args.no_color)
                print("Counts are indexed replay files per player. Run TCC check to find duplicates.")
            else:
                table("Source issues", ("Status", "Path", "Issue"), [(row["status"], row["path"], (row["error"] or {}).get("message", "")) for row in shown], args.no_color)
            if not args.as_json:
                if len(shown) != total:
                    print(f"Showing {len(shown)} of {total}. Use --limit 0 for all rows.")
                if not total:
                    print("No matching rows. Import replays with: TCC ingest <file-or-directory>")
        return 0
    except (ReplayError, OSError, sqlite3.Error, ValueError) as exc:
        error = exc.details if isinstance(exc, ReplayError) else {"code": "collection", "message": str(exc)}
        print(json.dumps(error, ensure_ascii=False) if args.as_json else clean(f"Error: {error['message']}"), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Already committed imports are safe; source files were not modified.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
