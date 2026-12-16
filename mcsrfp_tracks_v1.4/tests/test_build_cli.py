import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / '01_build_tracks.py'


def load_script():
    spec = importlib.util.spec_from_file_location('build_cli', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_file_list_relative_deduplicated_and_ordered(tmp_path):
    module = load_script()
    paths = tmp_path / 'files.txt'
    paths.write_text('second.rrf\nfirst.rrf\nsecond.rrf\n\n', encoding='utf-8')
    assert module.resolve_files(tmp_path, paths) == [tmp_path / 'second.rrf', tmp_path / 'first.rrf']


@pytest.fixture
def fake_replays(tmp_path):
    package = tmp_path / 'tcc' / 'rrf'
    package.mkdir(parents=True)
    modules = {
        '__init__.py': "__version__='test'\n",
        'errors.py': 'class ReplayError(Exception):\n    pass\n',
        'container.py': 'from zipfile import ZipFile\ndef open_replay(path):\n    return ZipFile(path)\n',
        'chunks.py': 'import json\nfrom types import SimpleNamespace\ndef iter_chunks(c):\n    for r in json.loads(c.read("chunks.json")):\n        yield SimpleNamespace(player_uuid=r["uuid"], data=json.dumps(r["records"]).encode())\n',
        'records.py': 'import json\ndef decode_chunk(chunk, path):\n    yield from json.loads(chunk.data)\n',
    }
    for name, source in modules.items():
        (package / name).write_text(source, encoding='utf-8')
    files = []
    for i in range(3):
        path = tmp_path / f'{i}.rrf'
        records = [dict(tick=0, type_id=1, payload=dict(world=0, x=float(i), y=64., z=0., yaw=0, pitch=0)),
                   dict(tick=1, type_id=15, payload=dict(dx=100, dy=0, dz=0)),
                   dict(tick=5, type_id=18, payload=dict(hand=0)),
                   dict(tick=3, type_id=18, payload=dict(hand=1))]
        with zipfile.ZipFile(path, 'w') as z:
            z.writestr('meta.json', json.dumps(dict(version=41, matchId=i, matchType=2)))
            z.writestr('chunks.json', json.dumps([dict(uuid='00000000-0000-0000-0000-000000000001', records=records)]))
            z.writestr('timelines.json', '[]')
        files.append(path)
    listing = tmp_path / 'files.txt'
    listing.write_text('\n'.join(str(p) for p in files), encoding='utf-8')
    return package.parent, listing, files


def run_build(tcc, listing, out, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), '--files-from', str(listing), '--tcc', str(tcc),
                           '--out', str(out), *extra], capture_output=True, text=True)


def test_workers_match_serial_and_preserve_sources(fake_replays, tmp_path):
    tcc, listing, files = fake_replays
    before = [p.read_bytes() for p in files]
    serial, parallel = tmp_path / 'serial', tmp_path / 'parallel'
    a = run_build(tcc, listing, serial, '--workers', '1')
    b = run_build(tcc, listing, parallel, '--workers', '2')
    assert a.returncode == b.returncode == 0, a.stderr + b.stderr
    first = [json.loads(s) for s in (serial / 'build_log.jsonl').read_text().splitlines()]
    second = [json.loads(s) for s in (parallel / 'build_log.jsonl').read_text().splitlines()]
    assert first == second
    assert len(first) == 3
    assert all(r['builder_version'] == '0.3.0' for r in first)
    assert all(r['event_regressions'] == 1 for r in first)
    assert all(r['tick_regressions'] == 0 for r in first)
    for row in first:
        with np.load(serial / f'{row["run_id"]}.npz', allow_pickle=False) as x, np.load(parallel / f'{row["run_id"]}.npz', allow_pickle=False) as y:
            assert set(x.files) == set(y.files)
            for key in x.files:
                np.testing.assert_array_equal(x[key], y[key])
    assert before == [p.read_bytes() for p in files]
    assert '00000000-0000-0000-0000-000000000001' not in (serial / 'build_log.jsonl').read_text() + a.stdout + a.stderr


def test_failed_file_logged_and_timing_has_no_false_success(fake_replays, tmp_path):
    tcc, listing, _ = fake_replays
    listing.write_text(str(tmp_path / 'missing.rrf'), encoding='utf-8')
    out = tmp_path / 'failed'
    result = run_build(tcc, listing, out, '--workers', '2')
    assert result.returncode != 0
    rows = [json.loads(s) for s in (out / 'build_log.jsonl').read_text().splitlines()]
    assert rows[0]['status'] == 'decode_error' and rows[0]['reason']
    timing = json.loads((out / 'timing.json').read_text())
    assert timing['failed_files'] == 1
    assert timing['estimated_full_build_seconds'] is None


def test_limit_timing_and_existing_tracks(fake_replays, tmp_path):
    tcc, listing, _ = fake_replays
    out = tmp_path / 'limited'
    first = run_build(tcc, listing, out, '--limit', '1')
    assert first.returncode == 0, first.stderr
    timing = json.loads((out / 'timing.json').read_text())
    assert timing['sample_files'] == 1 and timing['selected_files'] == 3
    assert timing['elapsed_seconds'] > 0
    assert timing['estimated_full_build_seconds'] == pytest.approx(timing['elapsed_seconds'] * 3)
    second = run_build(tcc, listing, out, '--limit', '1')
    assert second.returncode == 0, second.stderr
    rows = [json.loads(s) for s in (out / 'build_log.jsonl').read_text().splitlines()]
    assert rows[-1]['status'] == 'exists'
    assert json.loads((out / 'timing.json').read_text())['estimated_full_build_seconds'] is None


def test_empty_participant_does_not_discard_valid_opponent(fake_replays, tmp_path):
    tcc, listing, files = fake_replays
    with zipfile.ZipFile(files[0]) as z:
        meta = z.read('meta.json')
        chunks = json.loads(z.read('chunks.json'))
    chunks.append(dict(uuid='00000000-0000-0000-0000-000000000002', records=[]))
    source = tmp_path / 'metadata_only.rrf'
    with zipfile.ZipFile(source, 'w') as z:
        z.writestr('meta.json', meta)
        z.writestr('chunks.json', json.dumps(chunks))
    listing.write_text(str(source), encoding='utf-8')
    out = tmp_path / 'metadata_only'
    result = run_build(tcc, listing, out)
    assert result.returncode == 0, result.stderr
    rows = [json.loads(s) for s in (out / 'build_log.jsonl').read_text().splitlines()]
    assert [r['status'] for r in rows] == ['ok', 'empty']
    assert len(list(out.glob('*.npz'))) == 1


def test_workers_must_be_positive(fake_replays, tmp_path):
    tcc, listing, _ = fake_replays
    result = run_build(tcc, listing, tmp_path / 'invalid', '--workers', '0')
    assert result.returncode != 0
    assert not (tmp_path / 'invalid').exists()
