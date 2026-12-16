# How replay data is stored

This document explains where TCC keeps replay data, what the SQLite index contains, and what happens when you download, ingest, check and fix replays. It describes decoder 0.3.1 and collection schema version 1.

## The short version

There are three layers. Only the first is precious.

| Layer | Location | What it is | If you lose it |
| --- | --- | --- | --- |
| Source replays | `TCC/replays/*.rrf` | The original files from MCSR Ranked. The single source of truth. | Gone, unless you download them again. **Back this folder up.** |
| Collection index | `TCC/data/tcc.sqlite3` | A summary of each replay: metadata, players, record counts, fingerprints, problems. | Nothing important. Delete it and run `TCC ingest replays` to rebuild it. |
| Exports (planned) | `TCC/out/` | Per-tick tracks and features for analysis (Phase 3, not built yet). | Regenerate from the sources. |

The index never stores decoded records (positions, camera angles, and so on). It only stores summaries. Any analysis reads the `.rrf` files again through the decoder.

## Getting replays: the downloader

`fetch_replays.py` in the workspace root (`E:\TCC data`) downloads match ids listed in `replay_ids.txt`, one per line.

- Files are named with the next free number (`272.rrf`, `273.rrf`, ...), **not** the match id. The match id lives inside the file (`meta.json`) and in the index (`replays.match_id`).
- `replay_download_state.json` remembers the next number, so numbering continues across runs.
- An id is removed from `replay_ids.txt` only after its file has been saved completely.
- The downloader does **not** check whether a match was already downloaded. If an id appears twice in the list, it is downloaded twice. `TCC check` reports such exact copies and `TCC fix` removes them.
- Downloading does not update the index. Run `TCC ingest replays` afterwards.

## The index database

`data/tcc.sqlite3` is a normal SQLite file. You can open it with any SQLite tool (for example DB Browser for SQLite) to look around, but change it only through `TCC` commands. `PRAGMA user_version` is `1`. TCC refuses to open a database with an unknown version or an unexpected set of tables.

The three tables are connected by `sha256`, the SHA-256 hash of a whole `.rrf` file. A file's hash identifies its exact contents, so two identical files share one hash regardless of their names.

```
sources (one row per file path)  ──sha256──►  replays (one row per distinct content)  ◄──sha256──  runs (one row per player in that replay)
```

### `sources`: files on disk

One row for every `.rrf` path that ingestion has seen.

| Column | Meaning |
| --- | --- |
| `path` (primary key) | Absolute path of the file, e.g. `E:\TCC data\TCC\replays\272.rrf`. |
| `sha256` | Hash of the file when last checked. Empty if it could not be read. |
| `status` | `verified` (decoded successfully), `failed` (could not be decoded) or `missing` (no longer on disk). |
| `error_json` | For `failed`/`missing`: the error, with file, player, chunk, byte offset and type id where available. |
| `checked_at` | When the path was last checked (UTC). |
| `size`, `mtime_ns` | File size and modification time (nanoseconds) at last check. Lets ingest skip hashing unchanged files. |

### `replays`: decoded file contents

One row per distinct file content (per `sha256`), no matter how many paths have that content.

| Column | Meaning |
| --- | --- |
| `sha256` (primary key) | Content hash. |
| `decoder_version` | Decoder version that produced this row, e.g. `0.3.1`. |
| `match_id` | MCSR Ranked match id from `meta.json`, stored as text. Not unique, and there is no index on it. |
| `match_type` | `2` = ranked, `3` = private. |
| `seed_key` | JSON list of the overworld, nether and end seeds. |
| `meta_json` | The full `meta.json`: players, Elo, result and so on. |
| `chunk_count` | Number of compressed chunks in `replay.rpd`. |
| `record_count` | Total decoded records, all players. |
| `warnings_json` | Non-fatal observations, currently only `tick_regression` (absolute ticks going backwards by one tick, which is normal). |

### `runs`: one player in one replay

One row per player per replay content. A ranked match normally has two rows.

| Column | Meaning |
| --- | --- |
| `sha256`, `uuid` (primary key) | Replay content and player UUID (dashed, lowercase). |
| `nickname` | Name at the time of the match. A player can have several names over time; UUID is the identity. |
| `record_sha256` | Fingerprint of this player's raw recorded bytes. If two different files have the same fingerprint for the same player, that player's recording was copied. |
| `record_count` | Records decoded for this player. |
| `first_tick`, `last_tick`, `max_tick` | First, last and highest game tick (20 ticks = 1 second). |

### What "counts" in listings

`TCC list` and `TCC stats` only count a replay when both:

1. its `replays.decoder_version` equals the installed decoder version, and
2. at least one `sources` row for it is `verified`.

Player counts are **files** per player. Two identical files therefore count twice until `TCC fix` removes one. Rows from an older decoder version are reported as `stale_files` and ignored until reingested.

## Ingestion, step by step

`TCC ingest replays` (or `TCC ingest <file-or-folder> ...`):

1. **Find files.** Walks folders for `*.rrf`, skipping `.git`, `.venv` and `__pycache__`.
2. **Skip unchanged files.** If the path's `sources` row is `verified` and its recorded `size`/`mtime_ns` still match the file on disk — and the `replays` row was made by the current decoder version — the file is counted `cached` without hashing or decoding. `--force` skips this.
3. **Hash the rest.** New files and files whose size/mtime changed are hashed; if a `replays` row with that hash already exists **and** was made by the current decoder version, decoding is skipped (`cached`) and the path is marked `verified`.
4. **Otherwise decode strictly.** Every record of every chunk is decoded; any unknown record type or leftover byte fails the file. The file is hashed again afterwards. If it changed (for example, it was still downloading), ingestion fails it with `source_changed`.
5. **Save atomically.** The `replays` row, its `runs` rows and the `sources` row are written in one transaction. A crash leaves either the old state or the new state, never half of each.
6. **Record failures.** If decoding fails, the path becomes `failed` with the error. `TCC list issues` shows these.
7. **Mark missing files.** Any previously seen path inside the scanned folders that no longer exists becomes `missing`.

Ingestion never copies, moves, changes or deletes `.rrf` files.

### Why the decoder version matters

The cache key is file hash **plus** decoder version. When the decoder changes, bump `__version__` in `rrf/__init__.py` (and `pyproject.toml`). The next ingest then decodes everything again. Example: the MCSR update that introduced meta version 41 broke three files and silently misread a fourth. Version 0.3.1 fixed the decoder, and the version bump made the index recompute all of them.

## Checking and fixing

- `TCC check` re-scans all indexed paths, then reports:
  - **duplicate files:** several paths with the same `sha256`.
  - **repeated recordings:** the same player with the same `record_sha256` in different file contents.
  - **source issues:** `failed` or `missing` paths.
  - **stale files:** rows from an older decoder version.

  It changes nothing and returns exit code 1 if anything is found.
- `TCC fix` deletes exact duplicate **files** from disk, keeping the first path alphabetically, and removes their `sources` rows. This is the only command that deletes replays. `TCC fix --dry-run` shows what it would delete. Repeated recordings are never touched.
- By default `TCC fix` only looks at what is already in the index. Files downloaded since the last ingest are invisible to it. Run `TCC ingest replays` first, or use `TCC fix --refresh`.

Sharing a seed is not a duplicate; both players in a ranked match always share seeds.

## Maintenance

| Task | How |
| --- | --- |
| Add new downloads | `TCC ingest replays` |
| Start the index from scratch | Make sure no TCC command is running, delete `data/tcc.sqlite3`, run `TCC ingest replays`. |
| Use a separate collection | `--db PATH` on any command. |
| Back up | Copy `replays/`. The database is optional. Copy it only while no TCC command is running. |
| Inspect one file without the index | `rrf verify replays/272.rrf` |

## Known limitations

- **Paths are absolute.** Moving or renaming the `TCC data` folder or drive marks every file `missing` and re-adds it under the new path. That works, but the old rows stay until removed.
- **Old rows are not cleaned up.** A `replays` row whose files are all gone stays in the database, but is ignored by listings.
- **Match ids are not deduplicated.** Nothing stops the same match from being downloaded twice; it is only caught afterwards as an exact duplicate file.
- **One writer at a time.** SQLite is used in its default (rollback journal) mode with a 30-second lock timeout. Running two ingests at once makes one wait or fail. This is fine for a single-user CLI.
- **No decoded data is stored.** This is deliberate. Per-tick tracks for analysis belong in Phase 3 exports, not in this index.
