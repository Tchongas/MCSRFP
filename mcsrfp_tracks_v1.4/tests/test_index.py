import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from uuid import UUID

import pytest

from mcsrfp.io.index import read_candidates, select_smoke, write_selection


@pytest.fixture
def index(tmp_path):
    db = tmp_path / 'index.sqlite3'
    with sqlite3.connect(db) as c:
        c.executescript('''
            PRAGMA user_version=1;
            CREATE TABLE sources(path TEXT PRIMARY KEY, sha256 TEXT, status TEXT, error_json TEXT, checked_at TEXT);
            CREATE TABLE replays(sha256 TEXT PRIMARY KEY, decoder_version TEXT, match_id TEXT,
                match_type INTEGER, seed_key TEXT, meta_json TEXT, chunk_count INTEGER, record_count INTEGER, warnings_json TEXT);
            CREATE TABLE runs(sha256 TEXT, uuid TEXT, nickname TEXT, record_sha256 TEXT,
                record_count INTEGER, first_tick INTEGER, last_tick INTEGER, max_tick INTEGER, PRIMARY KEY(sha256,uuid));
        ''')
        for i in range(12):
            path = tmp_path / f'{i}.rrf'
            path.write_bytes(b'fixture')
            c.execute('INSERT INTO sources VALUES(?,?,?,?,?)', (str(path), str(i), 'verified', None, 'now'))
            c.execute('INSERT INTO replays VALUES(?,?,?,?,?,?,?,?,?)',
                      (str(i), 'test', str(i), 3 if i == 0 else 2, '[1,2,3]', json.dumps({'version': 41}), 1, 10000, '[]'))
            for p in (1, 2):
                c.execute('INSERT INTO runs VALUES(?,?,?,?,?,?,?,?)',
                          (str(i), str(UUID(int=p)), 'private_name', f'{p}-{i}', 10000, 0, 9999, 9999))
    return db


def read(db):
    return read_candidates(db, decoder_version='test', min_span_ticks=6000, min_records=1, min_meta_version=40)


def test_index_read_only_and_deduplicated(index, tmp_path):
    with sqlite3.connect(index) as c:
        alias = tmp_path / 'copy.rrf'
        alias.write_bytes(b'fixture')
        c.execute('INSERT INTO sources VALUES(?,?,?,?,?)', (str(alias), '0', 'verified', None, 'now'))
        c.execute("UPDATE runs SET record_sha256='1-0' WHERE sha256='1' AND nickname='private_name' AND uuid=?", (str(UUID(int=1)),))
    before = index.read_bytes()
    result = read(index)
    assert len(result.runs) == 23
    assert index.read_bytes() == before
    assert result.report['duplicate_recordings'] == 1
    assert any(r.match_type == 3 for r in result.runs)
    assert 'private_name' not in repr(result)
    assert str(UUID(int=1)) not in repr(result)


def test_index_filters_status_version_span_and_empty(index):
    with sqlite3.connect(index) as c:
        c.execute("UPDATE sources SET status='failed' WHERE sha256='0'")
        c.execute("UPDATE replays SET decoder_version='stale' WHERE sha256='1'")
        c.execute("UPDATE runs SET max_tick=10 WHERE sha256='2'")
        c.execute("UPDATE runs SET record_count=0 WHERE sha256='3'")
        c.execute("UPDATE replays SET meta_json=? WHERE sha256='4'", (json.dumps({'version': 39}),))
        c.execute("UPDATE runs SET record_sha256=NULL WHERE sha256='5'")
    result = read(index)
    assert len(result.runs) == 12
    assert all(r.path.name not in {'0.rrf', '1.rrf', '2.rrf', '3.rrf', '4.rrf', '5.rrf'} for r in result.runs)


def test_deterministic_selection_and_private_outputs(index, tmp_path):
    candidates = read(index)
    result = select_smoke(candidates, players=2, max_runs=5, min_runs=5, seed=42)
    assert result == select_smoke(candidates, players=2, max_runs=5, min_runs=5, seed=42)
    assert result != select_smoke(candidates, players=2, max_runs=5, min_runs=5, seed=99)
    assert len(result.selected) == 10
    assert 5 <= len(result.files) <= 10
    assert result.report['provisional'] is True
    assert len(set(result.files)) == len(result.files)
    output = tmp_path / 'smoke_files.txt'
    private = tmp_path / 'private' / 'smoke_selection.json'
    summary = tmp_path / 'selection.json'
    write_selection(result, output, private, summary)
    assert all(Path(line).is_absolute() for line in output.read_text().splitlines())
    assert str(UUID(int=1)) not in summary.read_text() + output.read_text()
    assert str(UUID(int=1)) in private.read_text()
    with pytest.raises(FileExistsError):
        write_selection(result, output, private, summary)


def test_missing_index_is_not_created(tmp_path):
    db = tmp_path / 'missing.sqlite3'
    with pytest.raises(sqlite3.OperationalError):
        read(db)
    assert not db.exists()


def test_unknown_schema_rejected(index):
    with sqlite3.connect(index) as c:
        c.execute('PRAGMA user_version=99')
    with pytest.raises(ValueError, match='schema'):
        read(index)


def test_insufficient_players_fails_without_identity_leak(index):
    with pytest.raises(ValueError) as exc:
        select_smoke(read(index), players=3, max_runs=5, min_runs=5, seed=42)
    assert str(UUID(int=1)) not in str(exc.value)


def test_missing_source_is_excluded(index):
    with sqlite3.connect(index) as c:
        c.execute("UPDATE sources SET path=path || '.gone' WHERE sha256='0'")
    assert len(read(index).runs) == 22


def test_selection_cli_is_provisional_and_keeps_identities_private(index, tmp_path):
    config = tmp_path / 'data.yaml'
    config.write_text(json.dumps(dict(index='index.sqlite3', decoder_version='test', shortlist_players=2,
                                     max_runs_per_player=5, min_candidate_runs=5, seed=42, min_span_ticks=6000,
                                     min_records=1, min_meta_version=40, files_output='smoke_files.txt',
                                     private_output='private/selection.json', report_output='selection.json',
                                     world_ids=dict(overworld=0, nether=1, end=2))), encoding='utf-8')
    script = Path(__file__).resolve().parents[1] / 'scripts' / '00_select_smoke.py'
    command = [sys.executable, str(script), '--config', str(config)]
    before = index.read_bytes()
    first = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)['shortlisted_players'] == 2
    assert json.loads(first.stdout)['quality_filter_complete'] is False
    assert str(UUID(int=1)) not in first.stdout + first.stderr
    assert 'private_name' not in first.stdout + first.stderr
    assert index.read_bytes() == before
    second = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert second.returncode != 0
