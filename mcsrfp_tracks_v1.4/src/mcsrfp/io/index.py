from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import random
import sqlite3
from uuid import UUID


@dataclass(frozen=True)
class IndexRun:
    player_uuid: str = field(repr=False)
    path: Path
    source_sha256: str
    record_sha256: str
    match_id: str | None
    match_type: int | None
    seed_key: str
    record_count: int
    first_tick: int
    max_tick: int


@dataclass
class Candidates:
    runs: list[IndexRun] = field(repr=False)
    report: dict


@dataclass
class SmokeSelection:
    selected: list[IndexRun] = field(repr=False)
    files: list[Path]
    report: dict


def read_candidates(index: str | Path, *, decoder_version: str, min_span_ticks: int,
                    min_records: int, min_meta_version: int) -> Candidates:
    if min_span_ticks < 1 or min_records < 1:
        raise ValueError('Selection bounds must be positive')
    with sqlite3.connect(Path(index).resolve().as_uri() + '?mode=ro', uri=True) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute('PRAGMA query_only=ON')
        if connection.execute('PRAGMA user_version').fetchone()[0] != 1:
            raise ValueError('Unsupported collection index schema')
        total = connection.execute('SELECT COUNT(*) FROM runs').fetchone()[0]
        indexed = connection.execute('''
            SELECT s.path, p.sha256, p.match_id, p.match_type, p.seed_key, p.meta_json,
                   r.uuid, r.record_sha256, r.record_count, r.first_tick, r.max_tick
            FROM sources s JOIN replays p ON p.sha256=s.sha256
            JOIN runs r ON r.sha256=p.sha256
            WHERE s.status='verified' AND p.decoder_version=?
            ORDER BY p.sha256, r.uuid, s.path
        ''', (decoder_version,)).fetchall()
    counts = Counter()
    by_recording = {}
    source_paths = defaultdict(list)
    for row in indexed:
        source_paths[(row['sha256'], row['uuid'])].append(row)
    runs = []
    for rows in source_paths.values():
        existing = [r for r in rows if Path(r['path']).suffix.lower() == '.rrf' and Path(r['path']).is_file()]
        if not existing:
            counts['missing_source'] += 1
            continue
        row = existing[0]
        if json.loads(row['meta_json']).get('version', 0) < min_meta_version:
            counts['unsupported_meta_version'] += 1
            continue
        if not row['record_sha256'] or row['record_count'] < min_records:
            counts['empty_or_unfingerprinted'] += 1
            continue
        if row['first_tick'] is None or row['max_tick'] is None or row['max_tick'] - row['first_tick'] + 1 < min_span_ticks:
            counts['short_raw_span'] += 1
            continue
        uid = str(UUID(row['uuid']))
        fingerprint = (uid, row['record_sha256'])
        if fingerprint in by_recording:
            counts['duplicate_recordings'] += 1
            continue
        by_recording[fingerprint] = True
        runs.append(IndexRun(uid, Path(row['path']).resolve(), row['sha256'], row['record_sha256'],
                             row['match_id'], row['match_type'], row['seed_key'], row['record_count'],
                             row['first_tick'], row['max_tick']))
    counts['index_runs'] = total
    counts['verified_current_runs'] = len(source_paths)
    counts['candidate_runs'] = len(runs)
    counts['candidate_players'] = len({r.player_uuid for r in runs})
    return Candidates(runs, dict(counts))


def select_smoke(candidates: Candidates, *, players: int, max_runs: int, min_runs: int,
                 seed: int) -> SmokeSelection:
    if players < 1 or min_runs < 1 or max_runs < min_runs:
        raise ValueError('Invalid shortlist settings')
    groups = defaultdict(list)
    for run in candidates.runs:
        groups[run.player_uuid].append(run)
    rng = random.Random(seed)
    eligible = sorted(p for p, runs in groups.items() if len(runs) >= min_runs)
    rng.shuffle(eligible)
    eligible.sort(key=lambda p: -len(groups[p]))
    if len(eligible) < players:
        raise ValueError(f'Only {len(eligible)} players meet the provisional index bounds; {players} requested')
    selected, player_counts = [], []
    for uid in eligible[:players]:
        group = sorted(groups[uid], key=lambda r: (r.source_sha256, str(r.path)))
        sample = rng.sample(group, min(max_runs, len(group)))
        selected.extend(sorted(sample, key=lambda r: (r.source_sha256, str(r.path))))
        player_counts.append(dict(candidate_runs=len(group), sampled_runs=len(sample)))
    files = sorted({r.path for r in selected}, key=lambda p: str(p).casefold())
    report = dict(provisional=True, quality_filter_complete=False, seed=seed,
                  shortlisted_players=players, eligible_candidate_players=len(eligible),
                  selected_player_runs=len(selected), selected_files=len(files),
                  min_candidate_runs=min_runs, max_runs_per_player=max_runs,
                  player_counts=player_counts, index_filters=candidates.report)
    return SmokeSelection(selected, files, report)


def write_selection(selection: SmokeSelection, files_output: str | Path,
                    private_output: str | Path, report_output: str | Path) -> None:
    files_output, private_output, report_output = map(Path, (files_output, private_output, report_output))
    outputs = [p.resolve() for p in (files_output, private_output, report_output)]
    if len(set(outputs)) != 3 or any(p.suffix.lower() == '.rrf' for p in outputs):
        raise ValueError('Selection output paths must be distinct and must not be replay paths')
    if private_output.parent.name != 'private':
        raise ValueError('Selected identities must remain under a private directory')
    if any(p.exists() for p in outputs):
        raise FileExistsError('Selection output already exists')
    private = [{**asdict(r), 'path': str(r.path)} for r in selection.selected]
    payloads = [('\n'.join(str(p) for p in selection.files) + '\n'),
                json.dumps(dict(report=selection.report, selected_runs=private), indent=2),
                json.dumps(selection.report, indent=2)]
    for path, text in zip((files_output, private_output, report_output), payloads):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x', encoding='utf-8') as handle:
            handle.write(text)
