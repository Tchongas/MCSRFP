# TCC collection index used by WP1

Source: `TCC/docs/collection-storage.md` and `TCC/rrf/dataset.py`. Schema version: `PRAGMA user_version = 1`.

The index is private metadata. WP1 opens it with SQLite URI `mode=ro` and `PRAGMA query_only=ON`. It never ingests, updates, migrates, or deletes index rows or source replays.

## Tables

- `sources`: `path TEXT PRIMARY KEY`, `sha256 TEXT`, `status TEXT NOT NULL`, `error_json TEXT`, `checked_at TEXT NOT NULL`.
- `replays`: `sha256 TEXT PRIMARY KEY`, `decoder_version TEXT NOT NULL`, `match_id TEXT`, `match_type INTEGER`, `seed_key TEXT NOT NULL`, `meta_json TEXT NOT NULL`, `chunk_count INTEGER NOT NULL`, `record_count INTEGER NOT NULL`, `warnings_json TEXT NOT NULL`.
- `runs`: `sha256 TEXT NOT NULL REFERENCES replays(sha256)`, `uuid TEXT NOT NULL`, `nickname TEXT NOT NULL`, `record_sha256 TEXT`, `record_count INTEGER NOT NULL`, `first_tick INTEGER`, `last_tick INTEGER`, `max_tick INTEGER`; primary key `(sha256, uuid)`.
- Indexes: `sources_sha ON sources(sha256, status)` and `runs_player ON runs(uuid)`.

Join `sources.sha256 = replays.sha256 = runs.sha256`. Multiple source paths can identify the same replay content. Match ID is not unique. UUID is player identity, not nickname. `seed_key` is a JSON list of the three seeds. `meta_json` contains replay version, date, players, Elo and other metadata; it must not be copied into public reports.

## Active candidates

Require the configured decoder version, a verified source that still exists, supported metadata version, a nonempty recording fingerprint, a positive configured minimum record count, and the configured minimum raw tick span (`max_tick - first_tick + 1`). Keep one verified path per replay content. Deduplicate identical `(normalized UUID, record_sha256)` recordings across content hashes. Private sessions remain eligible.

These are necessary index checks, not the section 9 quality filter: the index does not contain per-tick position/camera writes, active ticks, or pause-truncated duration. The user approved a provisional shortlist of 20 players instead of an exact top 10. Rank by candidate recording count, sample at most 40 recordings per player with a fixed configured seed, and write the union of their source files. All participants in each selected file are built.

The final top 10 and their usable counts must be selected after track-level active-tick, quit and AFK checks. No claim that the provisional shortlist passed those checks is made. Selected identities and recording references are written only under `data/private/`; public output contains aggregate counts and replay paths only.

## Fingerprints and versions

`replays.sha256` fingerprints the whole replay file. `runs.record_sha256` fingerprints the player's decoded raw recording. Track `run_id` uses the builder's own chunk-byte fingerprint, which is distinct from the index fingerprint. Keep both for later cross-reference. Index decoder versions and track builder versions are separate; WP1 uses builder 0.3.0 without changing track integration.
