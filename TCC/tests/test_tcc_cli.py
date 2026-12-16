import json
from pathlib import Path

import pytest

from rrf.tcc_cli import main
from test_dataset import ALICE, make_replay


def test_overview_table_needs_no_database(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    database = tmp_path / "not-created" / "index.sqlite3"
    assert main(["--db", str(database)]) == 0
    output = capsys.readouterr().out
    assert "ingest" in output
    assert "players" in output
    assert not database.exists()


def test_cli_workflow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    replay = make_replay(tmp_path / "samples" / "one.rrf")
    database = tmp_path / "index.sqlite3"
    assert main(["Ingest", str(replay), "--db", str(database), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["indexed"] == 1
    assert main(["--db", str(database), "List", "Players", "--target", "5", "--json"]) == 0
    player = json.loads(capsys.readouterr().out)["items"][0]
    assert player["needed"] == 4
    assert main(["show", "player", ALICE, "--db", str(database), "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["replays_detail"]) == 1
    assert main(["show", "replay", "1", "--db", str(database), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["match_id"] == "1"
    assert main(["Check", "--db", str(database), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "clean"
    assert main(["stats", "--db", str(database), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["files"] == 1


def test_bad_input_exit_status_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    database = tmp_path / "index.sqlite3"
    assert main(["ingest", str(tmp_path / "missing.rrf"), "--db", str(database), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["failed"] == 1
    assert main(["show", "player", "unknown", "--db", str(database), "--json"]) == 1
    assert json.loads(capsys.readouterr().err)["code"] == "player_not_found"


def test_empty_collection_and_limits(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    database = tmp_path / "index.sqlite3"
    assert main(["list", "players", "--db", str(database), "--no-color"]) == 0
    assert "TCC ingest" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        main(["list", "players", "--target", "-1"])
    assert error.value.code == 2


def test_json_command_overview(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["commands"]) >= 6


def test_removed_commands(tmp_path: Path) -> None:
    for argv in (["tui"], ["help"], ["list", "replays"]):
        with pytest.raises(SystemExit) as error:
            main(argv)
        assert error.value.code == 2


def test_below_target_and_limit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = make_replay(tmp_path / "one.rrf")
    database = tmp_path / "index.sqlite3"
    main(["ingest", str(path), "--db", str(database), "--json"])
    capsys.readouterr()
    main(["list", "players", "--db", str(database), "--target", "1", "--below-target", "--json"])
    assert json.loads(capsys.readouterr().out)["total"] == 0


def test_check_reports_duplicates_without_modifying_sources(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import shutil
    original = make_replay(tmp_path / "one.rrf")
    copy = tmp_path / "copy.rrf"
    shutil.copyfile(original, copy)
    make_replay(tmp_path / "repack.rrf", match=999)
    before = {path: path.read_bytes() for path in tmp_path.glob("*.rrf")}
    database = tmp_path / "index.sqlite3"
    assert main(["check", str(tmp_path), "--db", str(database), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["checked_files"] == 3
    assert len(report["duplicate_files"]) == 1
    assert len(report["repeated_recordings"]) == 1
    assert all(path.read_bytes() == raw for path, raw in before.items())
    assert main(["list", "players", "--db", str(database), "--target", "5", "--json"]) == 0
    player = json.loads(capsys.readouterr().out)["items"][0]
    assert player["replays"] == 3
    assert player["needed"] == 2
    assert "unique_runs" not in player
    assert "seeds" not in player


def test_check_refreshes_missing_sources(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = make_replay(tmp_path / "one.rrf")
    database = tmp_path / "index.sqlite3"
    assert main(["ingest", str(path), "--db", str(database), "--json"]) == 0
    capsys.readouterr()
    path.unlink()
    assert main(["check", "--db", str(database), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "issues"
    assert report["checked_files"] == 0
    assert report["source_issues"][0]["status"] == "missing"
