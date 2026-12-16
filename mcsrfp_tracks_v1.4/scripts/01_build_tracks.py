#!/usr/bin/env python
"""Build per-run track files (.npz) from .rrf replays.

NOT yet run against real files: it relies on the TCC/rrf API as described in the notes
(open_replay, iter_chunks, decode_chunk, chunk.player_uuid, chunk.data). Run it on 2-3
files first (--limit 3) and read the angle-semantics verdict it prints at the end.

Example:
    python scripts/01_build_tracks.py TCC/replays --tcc TCC --out data/tracks --limit 3
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcsrfp.tracks import (  # noqa: E402
    USED_TYPES,
    BuildConfig,
    EmptyTrackError,
    build_track,
    diagnose_angle_semantics,
    estimate_offset,
    infer_world_ids,
    phase_ids,
    player_events,
    save_npz,
    validate_track,
)
from mcsrfp.tracks.phases import monotone_violation_details, monotone_violations  # noqa: E402


def resolve_files(replays: Path, files_from: Path | None) -> list[Path]:
    if files_from is None:
        return sorted(p.resolve() for p in replays.glob('*.rrf'))
    files_from = files_from.resolve()
    files, seen = [], set()
    for line in files_from.read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        path = (files_from.parent / line).resolve()
        if path.suffix.lower() != '.rrf':
            raise ValueError('File list entries must be replay paths')
        if path not in seen:
            seen.add(path)
            files.append(path)
    return files


def build_file(job: dict) -> dict:
    path = Path(job['path'])
    started = time.perf_counter()
    rows, built = [], []
    verdicts, votes = Counter(), Counter()
    sys.path.insert(0, job['tcc'])
    from rrf.chunks import iter_chunks  # noqa: E402
    from rrf.container import open_replay  # noqa: E402
    from rrf.errors import ReplayError  # noqa: E402
    from rrf.records import decode_chunk  # noqa: E402

    try:
        import rrf  # noqa: E402

        decoder_version = getattr(rrf, '__version__', 'unknown')
    except Exception:  # pragma: no cover
        decoder_version = 'unknown'

    try:
        with zipfile.ZipFile(path) as zf:
            meta = json.loads(zf.read('meta.json'))
            try:
                timelines = json.loads(zf.read('timelines.json'))
            except KeyError:
                timelines = []
        if meta.get('version', 0) < 40:
            rows.append(dict(file=path.name, status='skipped', reason='meta version < 40'))
        else:
            seed_key = f"{meta.get('overworldSeed')}:{meta.get('netherSeed')}:{meta.get('theEndSeed')}"
            per_player, hashes, last_tick = {}, {}, {}
            with open_replay(path) as c:
                for chunk in iter_chunks(c):
                    uid = str(chunk.player_uuid)
                    hashes.setdefault(uid, hashlib.sha256()).update(chunk.data)
                    bucket = per_player.setdefault(uid, [])
                    for rec in decode_chunk(chunk, path):
                        t = rec['tick']
                        if t > last_tick.get(uid, -(2**31)):
                            last_tick[uid] = t
                        if rec['type_id'] in USED_TYPES:
                            bucket.append(dict(tick=t, type_id=rec['type_id'], payload=rec['payload']))
            cfg = BuildConfig(angle_mode=job['angle_mode'])
            for uid, recs in per_player.items():
                run_id = hashes[uid].hexdigest()[:16]
                row = dict(file=path.name, run_id=run_id)
                if (Path(job['out']) / f'{run_id}.npz').exists() and not job['overwrite']:
                    rows.append({**row, 'status': 'exists'})
                    continue
                diag = diagnose_angle_semantics(recs)
                verdicts[diag['verdict']] += 1
                votes['absolute'] += diag['votes_absolute']
                votes['delta'] += diag['votes_delta']
                try:
                    result = build_track(recs, cfg, last_tick=last_tick.get(uid))
                except EmptyTrackError:
                    rows.append({**row, 'status': 'empty', 'reason': 'no usable player pose records'})
                    continue
                extra = dict(
                    run_id=run_id, player_uuid=uid, match_id=meta.get('matchId'),
                    match_type=meta.get('matchType'), meta_version=meta.get('version'),
                    date_ms=meta.get('date'), seed_key=seed_key, source_file=path.name,
                    decoder_version=decoder_version,
                    fingerprint="sha256 of this player's chunk bytes (own hash, not the index record_sha256)",
                )
                tl = player_events(timelines, uid)
                timeline_info = dict(n_timeline_events=len(tl))
                if tl:
                    result.arrays['phase_id'] = phase_ids(result.arrays['tick'], tl, job['phase_offset'])
                    timeline_info.update(
                        phase_offset=job['phase_offset'], monotone_violations=monotone_violations(tl),
                        monotone_details=monotone_violation_details(tl), alignment=estimate_offset(result.arrays, tl),
                        world_ids=infer_world_ids(result.arrays, tl, job['phase_offset']),
                    )
                extra['timeline'] = timeline_info
                rows.append({**row, 'status': 'ok', **result.header, 'validation': validate_track(result),
                             'active_ticks': int((result.arrays['pos_updated'] | result.arrays['look_updated']).sum()),
                             'timeline': timeline_info})
                built.append((result, extra))
    except ReplayError as exc:
        code = getattr(exc, 'details', {}).get('code', 'decoder_error')
        rows = [dict(file=path.name, status='decode_error', reason=f'ReplayError ({code})')]
        built = []
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        rows = [dict(file=path.name, status='decode_error', reason='Invalid, unreadable or incomplete replay structure')]
        built = []
    return dict(rows=rows, built=built, verdicts=dict(verdicts), votes=dict(votes),
                seconds=time.perf_counter() - started)


def run_jobs(jobs, workers):
    if workers == 1:
        yield from map(build_file, jobs)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        iterator = iter(jobs)
        pending = deque()
        for _ in range(workers):
            job = next(iterator, None)
            if job is not None:
                pending.append(pool.submit(build_file, job))
        while pending:
            yield pending.popleft().result()
            job = next(iterator, None)
            if job is not None:
                pending.append(pool.submit(build_file, job))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('replays', type=Path, nargs='?', default=Path('TCC/replays'), help='directory with .rrf files')
    ap.add_argument('--files-from', type=Path, help='one replay path per line, relative to the list file')
    ap.add_argument('--workers', type=int, default=1, help='parallel decoding processes; parent alone writes outputs')
    ap.add_argument('--tcc', type=Path, default=Path('TCC'), help='path that contains the rrf package')
    ap.add_argument('--out', type=Path, default=ROOT / 'data' / 'tracks')
    ap.add_argument('--limit', type=int, default=None, help='only process the first N files')
    ap.add_argument(
        '--angle-mode', choices=['delta', 'absolute'], default='absolute',
        help='how to read yaw/pitch in PLAYER_POSITION_DELTA. Measured on real replays: absolute.',
    )
    ap.add_argument(
        '--overwrite', action='store_true',
        help='rebuild tracks that already exist (and start a fresh build_log.jsonl). Needed after '
        'changing --angle-mode or --phase-offset, because existing tracks are otherwise skipped.',
    )
    ap.add_argument(
        '--fast', action='store_true',
        help='skip files without opening them when build_log.jsonl already maps the file to run '
        'ids and every one of those tracks exists. New/unlogged files still decode fully; '
        '--overwrite and omitting --fast keep the old verify-everything behavior.',
    )
    ap.add_argument(
        '--phase-offset', type=int, default=0,
        help='ticks added to timeline times before assigning phases (default 0). The alignment '
        'report in the log shows whether a nonzero value is needed; it is never applied automatically.',
    )
    args = ap.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        ap.error('--workers and --limit must be positive')
    try:
        selected = resolve_files(args.replays, args.files_from)
    except (OSError, ValueError):
        ap.error('Cannot read replay list; check its paths and format')
    if not selected:
        ap.error('No replay files selected')
    files = selected[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / 'build_log.jsonl'
    if args.overwrite and log_path.exists():
        log_path.unlink()
    preskipped = []
    if args.fast and not args.overwrite:
        logged = {}
        if log_path.exists():
            for line in log_path.read_text(encoding='utf-8').splitlines():
                row = json.loads(line)
                if row.get('status') in ('ok', 'exists') and row.get('run_id'):
                    logged.setdefault(row.get('file'), set()).add(row['run_id'])
        have = {p.stem for p in args.out.glob('*.npz')}
        pending = []
        for p in files:
            if logged.get(p.name) and logged[p.name] <= have:
                preskipped.append(dict(file=p.name, status='exists', run_ids=sorted(logged[p.name])))
            else:
                pending.append(p)
        files = pending
        if preskipped:
            print(f'fast: {len(preskipped)}/{len(selected)} files already built, decoding {len(files)}',
                  file=sys.stderr)
    verdicts, votes, statuses = Counter(), Counter(), Counter()
    jobs = [dict(path=str(p), tcc=str(args.tcc.resolve()), out=str(args.out.resolve()),
                 angle_mode=args.angle_mode, phase_offset=args.phase_offset, overwrite=args.overwrite) for p in files]
    started = time.perf_counter()
    seen, per_file_seconds = set(), []
    failed_files = 0
    with log_path.open('a', encoding='utf-8') as log:
        for row in preskipped:
            for rid in row['run_ids']:
                log.write(json.dumps({'file': row['file'], 'run_id': rid, 'status': 'exists'}) + '\n')
                statuses['exists'] += 1
        for i, payload in enumerate(run_jobs(jobs, args.workers), start=1):
            per_file_seconds.append(payload['seconds'])
            verdicts.update(payload['verdicts'])
            votes.update(payload['votes'])
            outputs = {meta['run_id']: (result, meta) for result, meta in payload['built']}
            for row in payload['rows']:
                rid = row.get('run_id')
                if row['status'] == 'ok':
                    if rid in seen or ((args.out / f'{rid}.npz').exists() and not args.overwrite):
                        row = dict(file=row['file'], run_id=rid, status='exists')
                    else:
                        result, meta = outputs[rid]
                        save_npz(result, args.out / f'{rid}.npz', meta)
                        seen.add(rid)
                log.write(json.dumps(row) + '\n')
                statuses[row['status']] += 1
            log.flush()
            failed_files += int(any(r['status'] == 'decode_error' for r in payload['rows']))
            print(f'files completed: {i}/{len(files)}', file=sys.stderr)
    elapsed = time.perf_counter() - started
    estimable = bool(files) and not failed_files and statuses['ok'] > 0 and not (statuses['exists'] or statuses['skipped'])
    timing = dict(selected_files=len(selected), sample_files=len(files), workers=args.workers,
                  elapsed_seconds=elapsed, seconds_per_file=elapsed / len(files) if files else 0.0,
                  preskipped_files=len(preskipped), per_file_seconds=per_file_seconds,
                  failed_files=failed_files, statuses=dict(statuses),
                  estimated_full_build_seconds=elapsed / len(files) * len(selected) if estimable else None,
                  estimate_basis='sample wall time extrapolated at the same worker count; not a guarantee')
    (args.out / 'timing.json').write_text(json.dumps(timing, indent=2), encoding='utf-8')
    print('angle mode used:', args.angle_mode)
    print('angle-semantics verdicts over built runs:', dict(verdicts))
    print('total votes (absolute vs delta):', dict(votes))
    if verdicts and set(verdicts) == {'absolute'} and args.angle_mode != 'absolute':
        print("WARNING: verdicts say 'absolute' but this build used --angle-mode", args.angle_mode)
    if verdicts and set(verdicts) == {'delta'} and args.angle_mode != 'delta':
        print("WARNING: verdicts say 'delta' but this build used --angle-mode", args.angle_mode)
    if not verdicts:
        print('No runs were built in this pass (all existing?). Use --overwrite to rebuild.')
    print(
        "If verdicts are not unanimous 'delta' (or 'absolute'), do NOT trust the tracks yet:"
        ' rerun with --angle-mode matching the verdict and inspect validate warnings in', log_path,
    )
    print('timing:', json.dumps(timing))
    return int(failed_files > 0)


if __name__ == '__main__':
    raise SystemExit(main())
