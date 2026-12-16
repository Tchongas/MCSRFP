# MCSR Fingerprint — how the pipeline works

Human-readable overview. For technical findings see `FINDINGS.md`; for the full
specification see `../SPEC.md`.

## The idea in one paragraph

Each replay gives one track per player (~10 min of per-tick gameplay: camera,
movement, hotbar, actions). A small neural net (M1-small, ~230k params) turns any
60-second window into a 64-number **embedding** — a fingerprint. It was trained so
that windows from the same player cluster together and different players separate.
That's it. Identifying a run = embed it and check which player's centroid is closest.
A brand-new player needs no retraining: embed a few of their runs, average, done.
Rejecting strangers = "no centroid is close enough".

## Where things live

| path | what |
|---|---|
| `data/tracks/*.npz` | per-run track arrays (built from replays) |
| `data/manifest.parquet` | one row per run: quality flags, lengths, ids (pseudonyms) |
| `data/private/` | salt + truth table (nickname ↔ pseudo id). **Never commit/share** |
| `data/protocol/{grouped,temporal}/` | folds: who is known/unknown, which runs are train/probe |
| `data/features_v0.parquet` | 223 hand-crafted stats per run (M0 baseline) |
| `data/tensors/<manifest_hash12>/` | float16 tensors the net consumes (keyed by manifest hash) |
| `runs/*/best.pt` | trained model checkpoint + scaler + player list |
| `runs/*/run_embeddings.parquet` | cached embeddings for every run (built on demand) |
| `FINDINGS.md` | running log of results, anomalies, decisions |

## Everyday commands (the `mcsrfp` tool)

```powershell
mcsrfp                    # help
mcsrfp stats              # dataset + protocols overview
mcsrfp models             # trained checkpoints
mcsrfp similar            # most similar player PAIRS (alt-account candidates)
mcsrfp similar <name>     # players most similar to <name>
mcsrfp compare <a> <b>    # head-to-head cosine + rank
mcsrfp embed <run_id> --ckpt runs\<dir>\best.pt   # does this run match a known player?
```

Names work as input; outputs show nicknames by default — add `--hidename` for
pseudo ids, `--json` for machine-readable output. Embedding commands use the GPU
automatically (torch 2.6.0+cu124 on the 1050 Ti).

## When new replays arrive

Replays → `tcc ingest` (in the TCC folder, as usual). Then one command:

```powershell
mcsrfp update          # selection -> tracks -> manifest -> protocol -> tensors
```

It regenerates `data/all_files.txt` (players with ≥3 candidate runs), builds only
the new track files, rebuilds manifest/protocol/tensors, and clears stale
embedding caches so `similar`/`embed` re-embed on next use. If any step fails it
stops and says which one. `--workers N` controls track-build parallelism (default 4).

## Retraining the model

```powershell
..\TCC\.venv\Scripts\python.exe scripts\08_train.py --fold 0 --seed 42 --epochs 30
```

~76 s/epoch on the GPU → ~40 min for 30 epochs. Output: `runs/<date>-m1small-f<k>-s<seed>/`
with `best.pt`, `train_log.jsonl`, TensorBoard logs. **You do NOT need to retrain
when new players appear** (open set = new people just get a centroid). Retrain when
the eligible-player count grows a lot — more classes → a better embedding space.
The first trained model: 47 known players, val EER 0.5%, val rank-1 99.5%.

After retraining, refresh the caches used by `similar`/`embed`:

```powershell
del runs\<new-dir>\*.parquet   # they rebuild on first use anyway
```

## The evaluation story so far

- **M0 baseline** (hand-crafted features + LDA): rank-1 ~88%, EER ~5.6% — the idea
  works even without a neural net. Gate Q passed everything except DIR@1%FAR on
  one fold (4.1% vs 5% needed).
- **M1-small** (the TCN): val EER 0.5%, rank-1 ~100% after 30 epochs. Gate M
  (probes + strangers, 3 seeds, vs M0) is the next package — S5c.
- **Suspicious pairs**: `mcsrfp similar` already surfaces 0.85–0.90 pairs
  (e.g. S0eul↔toomcoos) — potential alt accounts, on the audit list.

## Things to know / gotchas

- **Identities stay private.** All tooling prints nicknames locally but files only
  carry pseudo ids; the real mapping is `data/private/truth_table.parquet`.
- **Thresholds are fixed by the spec** and were not tuned after seeing results —
  that's deliberate scientific hygiene, not an oversight.
- Roles differ per fold: a player can be `known` in folds 1–3 and `test_unknown`
  in fold 4. "Not in this fold's gallery" is normal, not a bug.
- The tensor cache dir is named after the manifest hash — rebuilds don't collide
  with old caches; old `data/tensors/<old-hash>/` dirs can be deleted to save space.
- `data/` is gitignored wholesale — nothing private or generated can be committed.
- The model file `best.pt` contains the network + scaler; embeddings are always
  computed on demand, never stored inside it.
- Full test suite: `..\TCC\.venv\Scripts\python.exe -m pytest -q` (99 tests).

## Work-package status (SPEC v2.0)

S0 tracks ✓ · S1 manifest ✓ · S2 protocol ✓ · S3 features+baseline+gate Q ✓ ·
S4 tensors+dataset ✓ · S5a model+sanity ✓ · S5b first training ✓ ·
**S5c gate M — pending** · S6 ablations · S7 O2/temporal eval · S8 final freeze.
