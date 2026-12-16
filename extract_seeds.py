"""Extract world seeds from .rrf replay files into text files, one per line.

Reads only meta.json inside each .rrf zip (no record decoding, no API calls).
Seed type is not stored in the file, so village/shipwreck can't be separated.

Writes to seeds/:
    overworld.txt - every overworldSeed
    nether.txt    - every netherSeed
    end.txt       - every theEndSeed
"""

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPLAYS = ROOT / "TCC" / "replays"
SEEDS_DIR = ROOT / "seeds"


def read_meta(path):
    try:
        with zipfile.ZipFile(path) as zf:
            return json.loads(zf.read("meta.json"))
    except (OSError, zipfile.BadZipFile, KeyError, json.JSONDecodeError) as exc:
        print(f"  skip {path.name}: {exc}", file=sys.stderr)
        return None


def write_list(name, values):
    unique = sorted({str(v) for v in values if v is not None}, key=lambda s: (len(s), s))
    if unique:
        (SEEDS_DIR / f"{name}.txt").write_text("\n".join(unique) + "\n", encoding="utf-8")
    return len(unique)


def main():
    files = sorted(REPLAYS.glob("*.rrf"))
    if not files:
        sys.exit(f"No .rrf files in {REPLAYS}")
    SEEDS_DIR.mkdir(exist_ok=True)

    buckets = {"overworld": [], "nether": [], "end": []}
    keys = {"overworld": "overworldSeed", "nether": "netherSeed", "end": "theEndSeed"}
    read = 0
    for i, path in enumerate(files, 1):
        meta = read_meta(path)
        if meta is None:
            continue
        read += 1
        for name, key in keys.items():
            if meta.get(key) is not None:
                buckets[name].append(meta[key])
        if i % 1000 == 0:
            print(f"read {i}/{len(files)} files", flush=True)

    counts = {name: write_list(name, values) for name, values in buckets.items()}
    print(f"done: {read}/{len(files)} files -> {counts}")


if __name__ == "__main__":
    main()
