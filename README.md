# MCSR Behavioral Fingerprinting (TCC)

Open-set behavioral biometrics for Minecraft Speedrunning (MCSR Ranked) replays using metric learning (TCN + AAM-softmax).

## Key Documents
- [`SPEC.md`](SPEC.md) — Authoritative project specification (v2.0)
- [`Spec_list.md`](Spec_list.md) — Current implementation status checklist (S0–S8)
- [`mcsrfp_tracks_v1.4/FINDINGS.md`](mcsrfp_tracks_v1.4/FINDINGS.md) — Running log of build results, metrics, and anomalies
- [`mcsrfp_tracks_v1.4/PIPELINE.md`](mcsrfp_tracks_v1.4/PIPELINE.md) — Human-readable pipeline overview
- [`mcsrfp_tracks_v1.4/docs/index_schema.md`](mcsrfp_tracks_v1.4/docs/index_schema.md) — SQLite index schema

---

## Repository Layout
```text
.
├── fetch_replays.py              # Root replay downloader (queue -> TCC/replays/)
├── fetch_match_ids.py            # Fetch match IDs into replay_ids.txt
├── SPEC.md / Spec_list.md        # Specification & checklist
├── TCC/                          # Pure-Python .rrf decoder & SQLite collection CLI
│   ├── rrf/                      # Decoder package
│   ├── replays/                  # Downloaded .rrf files (gitignored)
│   └── .venv/                    # Shared Python virtualenv (gitignored)
└── mcsrfp_tracks_v1.4/           # ML pipeline, tracks, models, evaluation
    ├── configs/                  # data.yaml, features.yaml, gate_q.yaml, gate_m.yaml, ablation/
    ├── src/mcsrfp/               # tracks/, data/, features/, models/, eval/, cli.py
    ├── scripts/                  # Stage scripts (00..11 + pack_colab_data.py)
    ├── tests/                    # Unit & leakage tests
    └── colab_runner.ipynb        # Ready-to-run Google Colab notebook
```

---

## 1. Downloading Replays (Root)
Downloads `.rrf` files listed in `replay_ids.txt` into `TCC/replays/` (requires `curl.exe`; safe to stop with `Ctrl+C`):
```powershell
python fetch_replays.py
python fetch_replays.py --interval 60 --queue replay_ids.txt
```

---

## 2. Decoding & Collection Index (`TCC/`)
Run from `TCC/` (or globally via `tcc` on PATH; default DB is `data/tcc.sqlite3`):
```powershell
tcc                                # Print command table
tcc ingest replays                 # Ingest & verify new .rrf files
tcc stats                          # Collection overview
tcc list players --target 20       # Player run counts
tcc list issues                    # Invalid/missing/duplicate issues
tcc check                          # Refresh & verify integrity / duplicates
tcc fix                            # Repair index issues
tcc show player <name-or-uuid>     # Player details
tcc show replay <match-or-sha>     # Replay details

# Low-level decoder commands
.venv\Scripts\rrf info replays\14182329.rrf
.venv\Scripts\rrf verify replays\14182329.rrf
```

---

## 3. Data Pipeline & Everyday CLI (`mcsrfp`)
Installed in `TCC\.venv` (`mcsrfp.exe`). Run from `mcsrfp_tracks_v1.4/`:
```powershell
# Rebuild tracks -> manifest -> protocols -> tensors after ingesting new replays
mcsrfp update --workers 4

# Inspection & exploratory similarity
mcsrfp stats                                         # Manifest & protocol overview
mcsrfp models                                        # List trained checkpoints in runs/
mcsrfp similar                                       # Top similar player pairs (alt candidates)
mcsrfp similar <name-or-pseudo>                      # Players most similar to target
mcsrfp compare <playerA> <playerB>                   # Head-to-head cosine & rank
mcsrfp embed <run_id> --ckpt runs\<dir>\best.pt      # Score a run against gallery
```

---

## 4. Training, Gates & Evaluation Scripts (`mcsrfp_tracks_v1.4/scripts/`)
Use `..\TCC\.venv\Scripts\python.exe` on Windows (or `python` on Google Colab):

| Script | Stage | Purpose |
|---|---|---|
| `01_build_tracks.py` | S0 | Build per-run `.npz` tracks from `.rrf` files |
| `02_build_manifest.py` | S1 | Build `data/manifest.parquet` + private `truth_table.parquet` |
| `03_make_protocol.py` | S2 | Build K=5 `grouped` & `temporal` protocols + O2 plans |
| `04_build_features.py` | S3 | Extract 223 hand-crafted features (`data/features_v0.parquet`) |
| `05_baseline.py` | S3 | Run M0 LDA baseline & Gate Q (`configs/gate_q.yaml`) |
| `06_build_tensors.py` | S4 | Cache float16 per-run tensors (`data/tensors/<hash>/`) |
| `07_sanity.py` | S5a | Run overfit & random-labels sanity checks |
| `08_train.py` | S5b / S6 / S8 | Train M1-small (supports `--fold`, `--seed`, `--epochs`, `--keep-groups`, `--drop-groups`, `--no-aug`, `--tag`) |
| `09_gate_m.py` | S5c | Gate M evaluation across 3 seeds (`configs/gate_m.yaml`) |
| `10_ablate.py` | S6 | `--mode perturb` (zero/shuffle + controls) & `--mode icc` (ICC/ANOVA) |
| `11_s7_eval.py` | S7 | O2 growing space, temporal/grouped eval, minutes curve, account-sharing sim, audits |

Example end-to-end training & evaluation:
```bash
python scripts/08_train.py --fold 0 --seed 42 --epochs 30 --device cuda
python scripts/09_gate_m.py --ckpts runs/<s42>/best.pt runs/<s43>/best.pt runs/<s44>/best.pt --fold 0 --device cuda
python scripts/10_ablate.py --mode perturb --ckpt runs/<s42>/best.pt --fold 0 --device cuda
python scripts/10_ablate.py --mode icc --fold 0
python scripts/11_s7_eval.py --ckpt runs/<s42>/best.pt --fold 0 --protocol data/protocol/grouped --device cuda
python scripts/11_s7_eval.py --ckpt runs/<s42>/best.pt --fold 0 --protocol data/protocol/temporal --device cuda
```

---

## 5. Google Colab Workflow
1. On PC, pack only the pseudonymized data needed for training (never includes `data/private/` or `.rrf` files):
   ```powershell
   cd mcsrfp_tracks_v1.4
   ..\TCC\.venv\Scripts\python.exe scripts\pack_colab_data.py
   ```
2. Upload the generated `data_<hash>.tar` to Google Drive (`MyDrive/mcsrfp/`).
3. Open [`mcsrfp_tracks_v1.4/colab_runner.ipynb`](mcsrfp_tracks_v1.4/colab_runner.ipynb) in Google Colab (GPU runtime), set `REPO_URL` and `DATA_TAR`, and run the cells. Outputs (`runs/`) are symlinked to Google Drive so checkpoints and reports persist.

---

## 6. Running Tests
```powershell
# Root replay downloader (offline, mocked)
python -B -m unittest test_fetch_replays -v

# TCC decoder & collection CLI
cd TCC
.venv\Scripts\python.exe -m pytest -q

# mcsrfp_tracks_v1.4 (tracks, manifest, leakage, dataset, model, Gate M, S6, S7)
cd mcsrfp_tracks_v1.4
..\TCC\.venv\Scripts\python.exe -m pytest -q
```
