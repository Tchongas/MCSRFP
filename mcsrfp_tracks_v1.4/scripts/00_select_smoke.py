from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

from pydantic import BaseModel, ConfigDict, Field, model_validator
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from mcsrfp.io.index import read_candidates, select_smoke, write_selection


class SelectionConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')
    index: Path
    decoder_version: str
    shortlist_players: int = Field(ge=1, strict=True)
    max_runs_per_player: int = Field(ge=1, strict=True)
    min_candidate_runs: int = Field(ge=1, strict=True)
    min_span_ticks: int = Field(ge=1, strict=True)
    min_records: int = Field(ge=1, strict=True)
    min_meta_version: int = Field(ge=1, strict=True)
    seed: int = Field(strict=True)
    min_active_ticks: int | None = Field(default=None, ge=1, strict=True)
    max_afk_share: float | None = Field(default=None, gt=0, le=1, strict=True)
    keep_quit_runs: bool = True
    min_runs: int | None = Field(default=None, ge=1, strict=True)
    files_output: Path
    private_output: Path
    report_output: Path
    world_ids: dict[str, int]

    @model_validator(mode='after')
    def check_settings(self):
        if self.max_runs_per_player < self.min_candidate_runs:
            raise ValueError('Run cap must not be lower than minimum candidate coverage')
        if set(self.world_ids) != {'overworld', 'nether', 'end'} or len(set(self.world_ids.values())) != 3:
            raise ValueError('Three distinct world IDs are required')
        return self


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True, help='YAML settings; paths are relative to this file')
    args = parser.parse_args()
    try:
        path = args.config.resolve()
        config = SelectionConfig.model_validate(yaml.safe_load(path.read_text(encoding='utf-8')))
        index = (path.parent / config.index).resolve()
        outputs = [(path.parent / getattr(config, key)).resolve()
                   for key in ('files_output', 'private_output', 'report_output')]
        if index in outputs or len(set(outputs)) != 3:
            raise ValueError('Selection outputs must not collide with inputs or one another')
        if any(p.exists() for p in outputs):
            raise FileExistsError('Selection output already exists')
        before = hashlib.sha256(index.read_bytes()).hexdigest()
        candidates = read_candidates(index, decoder_version=config.decoder_version,
                                     min_span_ticks=config.min_span_ticks, min_records=config.min_records,
                                     min_meta_version=config.min_meta_version)
        selection = select_smoke(candidates, players=config.shortlist_players, max_runs=config.max_runs_per_player,
                                 min_runs=config.min_candidate_runs, seed=config.seed)
        if hashlib.sha256(index.read_bytes()).hexdigest() != before:
            raise ValueError('Index changed during selection; retry after ingestion has stopped')
        selection.report.update(index_sha256=before, decoder_version=config.decoder_version,
                                min_span_ticks=config.min_span_ticks, min_records=config.min_records,
                                min_meta_version=config.min_meta_version)
        write_selection(selection, *outputs)
    except (OSError, ValueError, sqlite3.Error, yaml.YAMLError) as exc:
        if isinstance(exc, FileExistsError):
            print('Selection output already exists; use new output paths.', file=sys.stderr)
        else:
            print(f'Selection failed ({type(exc).__name__}); check configuration and index coverage. '
                  'Sensitive metadata omitted.', file=sys.stderr)
        return 1
    print(json.dumps(selection.report, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
