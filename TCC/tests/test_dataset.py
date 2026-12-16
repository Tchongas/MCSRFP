import json
import shutil
import struct
from pathlib import Path
from uuid import UUID
from zipfile import ZipFile

import pytest
import zstandard as zstd

from rrf.dataset import Dataset
from rrf.errors import ReplayError


ALICE = UUID(int=1).hex
BOB = UUID(int=2).hex


def make_replay(path: Path, match: int = 1, seed: str = "100", nickname: str = "Alice", tick: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = UUID(ALICE).bytes + b"\x83\x14\xff" + struct.pack(">i", tick)
    compressed = zstd.ZstdCompressor(write_content_size=False).compress(body)
    with ZipFile(path, "w") as archive:
        archive.writestr("meta.json", json.dumps({"version": 40, "matchId": match, "matchType": 2,
            "overworldSeed": seed, "netherSeed": "200", "theEndSeed": seed,
            "players": [{"uuid": ALICE, "nickname": nickname}], "result": {"uuid": ALICE, "time": 1000}}))
        archive.writestr("timelines.json", "[]")
        archive.writestr("replay.rpd", struct.pack(">I", len(compressed)) + compressed)
    return path


def test_ingest_and_idempotency(tmp_path: Path) -> None:
    path = make_replay(tmp_path / "one.rrf")
    original = path.read_bytes()
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        assert dataset.ingest([path])["indexed"] == 1
        assert dataset.ingest([path])["cached"] == 1
        players = dataset.players(target=5)
        assert len(players) == 1
        assert players[0]["uuid"] == str(UUID(ALICE))
        assert players[0]["replays"] == 1
        assert "unique_runs" not in players[0]
        assert "seeds" not in players[0]
        assert players[0]["needed"] == 4
        assert dataset.stats()["players"] == 1
    assert path.read_bytes() == original


def test_duplicate_files_and_repackaged_runs(tmp_path: Path) -> None:
    original = make_replay(tmp_path / "one.rrf")
    shutil.copyfile(original, tmp_path / "copy.rrf")
    make_replay(tmp_path / "repack.rrf", match=999)
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        result = dataset.ingest([tmp_path])
        assert result["indexed"] == 2
        assert result["cached"] == 1
        player = dataset.players()[0]
        assert player["replays"] == 3
        assert player["needed"] == 17
        assert dataset.stats()["replays"] == 3
        report = dataset.check()
        assert report["status"] == "issues"
        assert len(report["duplicate_files"]) == 1
        assert len(report["duplicate_files"][0]["paths"]) == 2
        assert len(report["repeated_recordings"]) == 1
        assert len(report["repeated_recordings"][0]["replays"]) == 2


def test_replay_counts_and_renames(tmp_path: Path) -> None:
    make_replay(tmp_path / "one.rrf", nickname="Alice")
    make_replay(tmp_path / "two.rrf", match=2, seed="300", nickname="NewAlice")
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        dataset.ingest([tmp_path])
        player = dataset.player("Alice")
        assert player["replays"] == 2
        assert set(player["nicknames"]) == {"Alice", "NewAlice"}
        assert dataset.player(ALICE)["uuid"] == str(UUID(ALICE))
        assert len(dataset.replays(player="newalice")) == 2
        assert dataset.players(search="ALICE")[0]["uuid"] == str(UUID(ALICE))


def test_bad_files_do_not_abort_import(tmp_path: Path) -> None:
    make_replay(tmp_path / "good.rrf")
    (tmp_path / "bad.rrf").write_bytes(b"not a ZIP")
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        result = dataset.ingest([tmp_path])
        assert result["indexed"] == 1
        assert result["failed"] == 1
        assert len(result["errors"]) == 1
        assert len(dataset.failures()) == 1
        assert len(dataset.players()) == 1


def test_changed_file_and_missing_file_do_not_leave_stale_counts(tmp_path: Path) -> None:
    path = make_replay(tmp_path / "one.rrf")
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        dataset.ingest([tmp_path])
        path.write_bytes(b"broken")
        dataset.ingest([tmp_path])
        assert dataset.players() == []
        make_replay(path, match=2)
        dataset.ingest([tmp_path])
        assert len(dataset.players()) == 1
        path.unlink()
        dataset.ingest([tmp_path])
        assert dataset.players() == []
        assert dataset.failures()[0]["status"] == "missing"


def test_player_lookup_and_target_validation(tmp_path: Path) -> None:
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        with pytest.raises(ReplayError, match="No player"):
            dataset.player("unknown")
        with pytest.raises(ValueError):
            dataset.players(target=-1)


def test_case_insensitive_extension_and_overlapping_paths(tmp_path: Path) -> None:
    path = make_replay(tmp_path / "nested" / "one.RRF")
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        result = dataset.ingest([tmp_path, path])
        assert result["discovered"] == 1
        assert dataset.players()[0]["replays"] == 1


def test_force_and_decoder_version_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import rrf.dataset as module
    path = make_replay(tmp_path / "one.rrf")
    original = module.inspect_replay
    calls = []
    def inspect(source: Path) -> dict:
        calls.append(source)
        return original(source)
    monkeypatch.setattr(module, "inspect_replay", inspect)
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        dataset.ingest([path])
        dataset.ingest([path])
        assert len(calls) == 1
        dataset.ingest([path], force=True)
        assert len(calls) == 2
        monkeypatch.setattr(module, "__version__", "future-test-version")
        assert dataset.stats()["stale_files"] == 1
        assert dataset.players() == []
        dataset.ingest([path])
        assert len(calls) == 3
        assert dataset.stats()["stale_files"] == 0


def test_ambiguous_nickname_requires_uuid(tmp_path: Path) -> None:
    one = make_replay(tmp_path / "one.rrf")
    two = tmp_path / "two.rrf"
    with ZipFile(one) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    meta = json.loads(members["meta.json"])
    meta["players"][0]["uuid"] = BOB
    compressed = zstd.ZstdCompressor().compress(UUID(BOB).bytes + b"\x83\x14\xff\x00\x00\x00\x00")
    with ZipFile(two, "w") as archive:
        archive.writestr("meta.json", json.dumps(meta))
        archive.writestr("timelines.json", members["timelines.json"])
        archive.writestr("replay.rpd", struct.pack(">I", len(compressed)) + compressed)
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        dataset.ingest([tmp_path])
        assert len(dataset.players()) == 2
        with pytest.raises(ReplayError) as error:
            dataset.player("Alice")
        assert error.value.details["code"] == "ambiguous_player"
        assert dataset.player(ALICE)["uuid"] == str(UUID(ALICE))
        assert dataset.check()["status"] == "clean"


def test_same_player_same_seed_different_replays_are_allowed(tmp_path: Path) -> None:
    make_replay(tmp_path / "one.rrf", match=1, tick=0)
    make_replay(tmp_path / "two.rrf", match=2, tick=50)
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        dataset.ingest([tmp_path])
        assert dataset.players(target=5)[0]["replays"] == 2
        assert dataset.players(target=5)[0]["needed"] == 3
        assert dataset.check()["status"] == "clean"


def test_empty_replay_counts_as_file_without_false_duplicate(tmp_path: Path) -> None:
    path = tmp_path / "empty.rrf"
    with ZipFile(path, "w") as archive:
        archive.writestr("meta.json", json.dumps({"version": 40, "players": [{"uuid": ALICE, "nickname": "Alice"}]}))
        archive.writestr("timelines.json", "[]")
        archive.writestr("replay.rpd", b"")
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        dataset.ingest([path])
        assert dataset.players()[0]["replays"] == 1
        assert dataset.stats()["replays"] == 1
        assert dataset.check()["duplicate_files"] == []
        assert dataset.check()["repeated_recordings"] == []


def test_source_change_during_verification_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import rrf.dataset as module
    path = make_replay(tmp_path / "one.rrf")
    original = module.inspect_replay
    def inspect(source: Path) -> dict:
        result = original(source)
        source.write_bytes(b"changed")
        return result
    monkeypatch.setattr(module, "inspect_replay", inspect)
    with Dataset(tmp_path / "db.sqlite3") as dataset:
        result = dataset.ingest([path])
        assert result["errors"][0]["code"] == "source_changed"
        assert dataset.players() == []
