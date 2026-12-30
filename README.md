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

# 24/7 Production single-pass pipeline (SQLite WAL + 3 prototypes: old/middle/recent, cap 60/player)
mcsrfp prod-ingest ..\TCC\replays --ckpt runs\<dir>\best.pt --db data\prod.sqlite3
mcsrfp check ..\TCC\replays\12345.rrf --ckpt runs\<dir>\best.pt --db data\prod.sqlite3
mcsrfp prod-reembed ..\TCC\replays --ckpt runs\<new_dir>\best.pt --db data\prod_v2.sqlite3
```

### Production SQLite + Google Drive Sync (if running on Colab)
Never open a SQLite WAL database directly on mounted Google Drive. Instead:
1. **Start of session:** Copy `MyDrive/mcsrfp/prod.sqlite3` → `/content/prod.sqlite3` (<0.2s, ~10–25 MB).
2. **During work:** Run `mcsrfp prod-ingest` / `mcsrfp check` against `/content/prod.sqlite3` with `--backup /content/drive/MyDrive/mcsrfp/prod.sqlite3`.
3. **End of each batch (automatic):** `EmbeddingStore.backup_to()` safely merges WAL and writes an uncorrupted single-file snapshot back to Drive. *(On local PC/VPS, just use `data\prod.sqlite3` directly.)*

---

## 4. Model Tiers & Training Scripts (`mcsrfp_tracks_v1.4/scripts/`)
Use `..\TCC\.venv\Scripts\python.exe` on Windows (or `python` on Google Colab).

### Model Tiers (`--tier` in `08_train.py`, auto-detected in eval & production)
| Tier | Input | Width | Embedding | Params | Purpose |
|---|---|---:|---:|---:|---|
| **`bedrock`** | 23-ch (full) | 64 | 64-d | ~230k | Frozen legacy baseline (`s44-60ep` fallback) |
| **`iron`** | 16-ch (lean) | 48 | 64-d | ~125k | Fast / lightweight edge model |
| **`diamond`** *(default)* | 16-ch (lean) | 64 | 64-d | ~224k | Balanced lean production model |
| **`netherite`** | 16-ch (lean) | 128 | 128-d | ~0.90M | Flagship high-capacity model |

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

## 5. Google Colab & Production Setup Guide

### Google Drive Folder Layout (`My Drive / mcsrfp /`)
```text
My Drive / mcsrfp /
├── data_<hash>.tar           # Only needed for Section 1-2 (training/eval)
├── prod.sqlite3              # 24/7 SQLite WAL vector store (auto-synced by Section 3)
└── runs /                    # Symlinked from Colab; stores all best.pt & reports
    ├── 2026-12-18-m1small-f0-s44-60ep/   # Bedrock (frozen 23-ch fallback)
    ├── <date>-iron-f0-s42-45ep/          # Lean 16-ch Iron
    ├── <date>-diamond-f0-s42-60ep/       # Lean 16-ch Diamond
    └── <date>-netherite-f0-s42-60ep/     # Lean 16-ch Netherite
```

### A. Training a New Tier (`iron` / `diamond` / `netherite`) on Colab
1. **Pack training bundle on PC** (optional `--max-runs-per-player 60` keeps the `.tar` small and capped at `20 old + 20 middle + 20 recent` per player; never includes `data/private/` or `.rrf` files):
   ```powershell
   cd mcsrfp_tracks_v1.4
   ..\TCC\.venv\Scripts\python.exe scripts\pack_colab_data.py --max-runs-per-player 60
   ```
2. Upload `data_<hash>.tar` to `My Drive / mcsrfp /`.
3. Open [`mcsrfp_tracks_v1.4/colab_runner.ipynb`](mcsrfp_tracks_v1.4/colab_runner.ipynb) in Colab (**Runtime → T4 GPU**).
4. Run **Section 0** (Setup), pick your `TIER` (`iron` / `diamond` / `netherite`) and `SEEDS = (42, 43)` in **Section 1**, and benchmark against `bedrock` in **Section 2**.

### B. 24/7 Production Mode (Single-Pass `.rrf` → SQLite WAL)
- **No `.npz` tracks or tensors are written** — `.rrf` files are decoded, tensorized, and embedded in RAM, saving only the 256-byte embedding per run (capped at `20 old + 20 middle + 20 recent` per player).
- **On Colab:** Run **Section 0**, then jump straight to **Section 3** (`3A` copies `prod.sqlite3` from Drive → local SSD, runs `mcsrfp prod-ingest` with `--backup` back to Drive; `3B` checks a suspect `.rrf` and lists the Top-15 most similar player pairs).
- **On local PC / VPS:** Skip the Drive copy and point `--db data\prod.sqlite3` directly at your local SSD:
  ```powershell
  mcsrfp prod-ingest ..\TCC\replays --ckpt runs\<tier>\best.pt --db data\prod.sqlite3
  mcsrfp check suspect.rrf --ckpt runs\<tier>\best.pt --db data\prod.sqlite3
  ```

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
