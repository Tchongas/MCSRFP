# Findings log — mcsrfp_tracks (spec v2.0)

Running log of build results, anomalies and decisions worth the author's attention.
Newest entries at the bottom. Numbers are produced by running code; provenance noted.

## S0 — track build (done)

- Builder `0.3.0` only; fix in `phases.py`: `projectelo.timeline.complete` (2 data values)
  added to `POSITION_EXCLUDED`, and the position diagnostic now skips any event whose
  `data` is not exactly 3 values. Failing test first. Track arrays unchanged by the fix —
  only the alignment diagnostic inputs change.
- Rebuilt `831.rrf`–`836.rrf`: 90 runs, all ok. Their stale `decode_error` lines remain
  earlier in `build_log.jsonl` (append-only log; the `ok` lines supersede them).
- Full build: **1,992 files, 588.7 s, 4 workers, 0 failed files** → 4,365 ok runs total.
  Selection: 257 players with >=3 index-candidate runs (`configs/full.yaml`).
- Gates: G2 PASS, G3 PASS (4,356/4,364 within 3 blocks at shift 0).
  - **G4:** 40 overworld world-id ties (fixed mapping + `world_vote_tie` as spec'd) and
    **1 run whose End events voted world 1** — new, unexplained.
  - **G5:** 322/4,365 runs (7.4%) out-of-order phase pairs; dominant pattern
    `nether.find_bastion` before `story.enter_the_nether` (portal exit next to a bastion).
  - **Y1:** 2,770/4,365 runs have >=90° one-tick yaw jumps far from teleports (6,437 total)
    — much larger share than the smoke pool suggested; affects section 8 camera masking.
  - **R1:** position/camera regressions in 71 runs (max 2,011 ticks), event regressions in
    3,371 runs (77%, mostly tiny; max 2,010). Runs with >100-tick regressions are the same
    ~67–68 in both streams — consistent with a shifted clock segment, still unexplained.
- Many new-pool files are multi-player (the six retried files alone carried 15 runs each).

## S1 — manifest and truth table (done)

- `data/manifest.parquet`: 4,405 runs, 340 players, sha256 `17c2015c…`. `data/private/`
  holds `truth_table.parquet` and `salt.txt` (HMAC-SHA256 pseudonyms, 10 hex).
- Every run joined to the index (`missing_index_ref: 0`); zero `duplicate`,
  zero `no_timeline` (all runs have timeline events), 38 `quit`.
- 40 tracks predate the current build log (only `exists` rows / early test builds);
  their `active_ticks` and `look_updated_frac` are computed from the track arrays.
- `elo_rank` dropped (mostly null in `meta_json`); `elo_rate` kept, evaluation-only.
- **Author's thresholds** (`configs/data.yaml`, do not change after results):
  `min_active_ticks: 3000`, `max_afk_share: 0.5`, `keep_quit_runs: true`, `min_runs: 20`.
  Applied flags: `{ok: 4348, quit: 34, short: 17, afk: 6}` — 4 quit runs were also
  afk/short and carry the stricter flag.
- Usable-run counts per player: >=3: 257, >=5: 213, >=10: 120, **>=20: 68**, >=30: 43.
- Observation: `min_active_ticks: 12000` would have removed 3,822/4,405 runs — most
  ranked runs are ~9–10 min with ~60–70% tick write rate. Good thing 3,000 was chosen.

## S2 — roles, folds, protocols (done)

- `data/protocol/grouped` and `data/protocol/temporal`, each with players/runs parquet +
  `protocol.json` (seed 42, manifest hash, O2 arrival/enrollment/later-query plan).
- Roles per fold: ~48 known, ~12 test_unknown, 7 val_unknown, ~190 casual (K=5).
- **Replayed seeds exist** (108 seed collisions): the temporal split originally leaked
  gallery seeds into probes. Fixed by letting whole seed groups follow the newest-25%
  probe designation; temporal probes now ~600/fold vs ~490 grouped.
- 4 player-fold demotions known→casual in `grouped` (<3 probe runs), 0 in temporal.
- **Interpretation:** the leakage seed rule is enforced between KNOWN players' gallery
  and their probes only. Stranger queries may legitimately share a seed with a gallery
  run (same match, opponent) — that is the measured "same-seed strangers" case in 7.5,
  not a leak. The per-pairing rule is enforced at scoring time, not in the protocol.

## Open items carried forward

- End-vertical jumps (G2 note), R1 regressions, the single End→1 world-id vote, G5
  ordering — all masked/flagged, none explained.
- `n_usable_runs` in the truth table = non-{duplicate,short,afk} runs (quit counts as
  usable while `keep_quit_runs` is true).
- Results must eventually be reported with and without runs whose position/camera
  regression exceeds 100 ticks (R1, spec section 3) — `max_regression_ticks` is in the
  manifest for this.

## S3 — masks, features v0, LDA baseline, gate Q

- `configs/gate_q.yaml` + `configs/features.yaml` written with spec 9.4 / 8.1 values
  (discont +-3 ticks, snap >=85 deg with neighbors <15 deg, speed mask +1 tick).
- Masks: `src/mcsrfp/features/masks.py`; 6 synthetic tests green (portal snap masked,
  isolated 90 deg snap masked, ramped 3-tick flick kept).
- Open-set metrics: `src/mcsrfp/eval/openset.py` (l2 normalize, gallery centroids,
  cosine scores, rank-k, threshold_for_far, dir_at_far, eer, DET helper,
  `bootstrap_players` for 95% CIs over players only).
- **EER convention**: impostor = ALL wrong-pair scores pooled. Max-other-centroid
  per query legitimately shifts random-label EER to ~0.65 and makes the spec's
  45-55% band unachievable; pooled pairs give ~0.50 at chance.
- **Random-label arm design fix**: permuting TRAIN labels is not a valid control —
  any fixed linear projection preserves player geometry (observed rank1 ~0.67).
  The arm now also permutes the query->player truth at eval; rank1 ~2.6%, EER ~0.50.
- **NaN guard**: pose fractions on empty world segments returned NaN in the first
  features build (18 columns, 12.7k cells); guarded and rebuilt.
- Features: 4,382 usable runs x 223 features -> `data/features_v0.parquet`
  (16 ms/run, 0 failures).
- LDA pipeline (`src/mcsrfp/models/lda_baseline.py`): StandardScaler -> PCA(64) ->
  LDA(svd; lsqr lacks transform()). Constant/non-finite columns dropped at fit.
- Baseline eval `scripts/05_baseline.py` -> `runs/2026-11-15-gateq/report.md`.

### Gate Q result (grouped protocol, fixed thresholds — NOT tuned)

| check | result |
|---|---|
| random-label rank1 < 5% | PASS (1.8-3.2%) |
| random-label EER 45-55% | PASS (0.49-0.51) |
| rank1 >= 20%, lower CI >= 10% | PASS (86-90%, CI lo ~0.80) |
| EER <= 30%, upper CI <= 40% | PASS (5.3-5.9%, CI hi ~7.4%) |
| **DIR @ 1% FAR > 5%** | **FAIL — fold0 4.1% < 5% (others 4.5-6.2%)** |
| full >= setup_only - 5pts EER | PASS (5.6% vs ~22%) |
| fold EER spread <= 10pts | PASS (0.6pt) |

- Arm values: full r1 .86-.90 / eer .053-.059; setup_only r1 ~.29 / eer ~.22;
  no_setup ~full; timing_only r1 ~.24 / eer ~.24; elo_only r1 ~.11 / eer ~.21.
- ICC top features are render_distance (`f_rd_first` ICC 1.15) and look-write /
  camera-tick stats — consistent with setup features dominating the baseline;
  bottom ICCs are all-zero columns (rare poses, unvisited worlds).
- Per spec, the DIR@1%FAR failure is reported and work stops at this package
  boundary for review; no thresholds were changed after seeing results.

## S4 — tensors and window dataset

- `src/mcsrfp/features/tensorize.py`: per-run float16 cache
  `data/tensors/<manifest_hash12>/<run_id>.npz` {cont (T,18), cat (T,5), mask}.
  Channels exactly per 8.3; `mask` = cam_mask | speed_mask; non-mask continuous
  channels zeroed at masked ticks, mask channels keep their 0/1 values.
  Categorical -1 -> 'unknown' index at batch time (`remap_cat`), phase_id 8 = none.
- `src/mcsrfp/data/dataset.py`: `WindowDataset` (train = uniform player -> run ->
  start crops, rejects >30% masked, epoch = sum(T//1200); eval = fixed hop-600
  windows, same masked filter), `RobustScaler` (median/IQR on train-run unmasked
  ticks only), augmentation off by default (noise sigma .02; sens scale .8-1.25).
  Deterministic given (seed, epoch, idx) via `default_rng((seed, epoch, idx))`.
- `scripts/06_build_tensors.py`: 4,382/4,382 runs cached under
  `data/tensors/17c2015cd1dd/` (manifest 17c2015c...), 0 failures, ~2 min.
- 6 dataset tests green: shapes, masked ticks zero, >30%-masked windows dropped,
  no cross-run crops, sub-window runs unreachable, player balancing, scaler from
  train tensors only, determinism.
- Epoch timing (fold-0 grouped train: 1,274 runs / 47 known players, 11,803 crops):
  **~1.3 s single-process** for a full epoch of `__getitem__` incl. scaling —
  data loading will not bottleneck the 1050 Ti. Resident tensor cache for the fold
  ~669 MB; process ~772 MB working set. Full-cache runs fit comfortably in RAM.
- Caveat: `block_progress`, `use`, `attack_reset` are event-flag channels (1 on the
  event tick), while `container_open` is a held state between open and close —
  matches the spec's wording per channel.

## S5a — M1 model, AAM loss, sanity checks (stopped here per spec)

- torch 2.15.0+cpu installed in the TCC venv (no CUDA build; GTX 1050 Ti can use the
  CUDA wheel later if wanted — S5b on CPU tiny is ~540 ms/step).
- `src/mcsrfp/models/tcn.py`: M1 per 9.1b — cat embeddings (4-dim, +unknown index,
  vocabs 9/10/4/4/9), Conv1d stem, residual blocks Conv1d(k5,d)->BN->GELU->Dropout(.1)
  ->Conv1d->BN->add->GELU, mean+std pooling, Linear->BN->L2norm.
  m1_small = 64ch x dilations(1,2,4,8,16), ~0.23M params; m1_tiny = 32ch x (1,2,4).
- `src/mcsrfp/models/aam.py`: AAMHead s=30 m=0.2, true-class logit s*cos(theta+m),
  linear margin warm-up by step count.
- Unit tests (6): output shapes, eval determinism, param count ~0.23M, RF 253
  (tiny 61), AAM vs hand-computed toy (acos->cos round-trip needs 5e-3 tol),
  margin warm-up schedule. 99 tests pass overall.
- **Overfit test PASS**: 64 real windows, 8 players, M1-tiny, no aug, AdamW 2e-3 —
  accuracy 1.000 by ~step 50, loss ~0 at step 300 (150 s on CPU).
- **Random-labels test PASS (with caveat)**: M1-tiny, 200 steps on shuffled labels —
  val EER **0.693** on 187 targets / 277 strangers. Spec's leak criterion is
  EER < ~0.4, so this passes; the high side (not the leaky side) is expected because
  the impostor score is the stranger's BEST centroid score (max of 47), which sits
  above a random own-centroid score at chance — same max-of-many asymmetry seen with
  the M0 arm. A <0.4 value would have indicated identity leaking into inputs.
- Next: S5b real training (AdamW 2e-3, cosine, up to 60 epochs, early stop on val EER)
  — CPU timing measured ~540 ms/step for tiny; M1-small epoch estimate TBD on first
  epoch of S5b (spec wants the real number reported).

## S5b — first M1-small training (fold 0, seed 42, 30 epochs)

- torch replaced with **2.6.0+cu124** (official wheels dropped Pascal sm_61 in 2.7;
  CUDA 12.4 build works on the GTX 1050 Ti). GPU detected and used.
- **Measured epoch: ~76 s GPU vs 439 s CPU** (~6x faster end-to-end incl. eval;
  GPU peak 1,435 MB). CPU-only estimate would have been ~7 h for 60 epochs —
  the CUDA install was the right call. 30-epoch run: **2,308 s (~38 min)**.
- `scripts/08_train.py`: spec recipe verbatim — AdamW 2e-3 (1-epoch linear warm-up
  then cosine), wd 1e-4 off BN/bias, batch 128, clip 5.0, AAM margin warm-up
  10 epochs, augmentation ON (noise .02 + sens scale), early stop patience 8 on
  val EER, checkpoint best.pt on lowest EER, JSONL+CSV+TensorBoard logs.
  Epochs reduced 60 -> 30 for this test run (user decision).
- **Training curve**: loss 4.88 -> 0.17; val rank-1 0.13 -> 0.995; val EER 0.56
  -> best 0.0053 (epoch 26). Rank-1 hit 1.0 by epoch 7; EER kept improving to the
  cosine tail. No early stop triggered.
- Validation is O1-style within training reach only: known val runs vs
  val_unknown strangers; probe/test_unknown untouched. `best.pt` stores model,
  head, scaler stats and player order for S5c evaluation.
- Note: checkpoint dir `runs/2026-11-15-m1small-f0-s42/` (train_log.jsonl, best.pt, tb/).

## mcsrfp CLI (user-requested tooling)

- `mcsrfp` entry point installed via `pip install -e .` into the TCC venv
  (`src/mcsrfp/cli.py`, `[project.scripts]` in pyproject.toml). TCC's own CLI is
  untouched — user chose a separate tool over `tcc model ...`.
- Commands: `mcsrfp stats` (manifest/protocol/artifact overview),
  `mcsrfp models` (runs/*/best.pt with players/epoch/val_eer),
  `mcsrfp embed <run_id> --ckpt <best.pt> [--fold K --topk N]` (embeds a run,
  prints top-k gallery matches with cosine scores).
- Verified live: a fold-0 probe run matched its true player at +0.936 cosine
  (next best +0.48). A casual player's run correctly showed no dominant match —
  they are strangers in fold 0's gallery (known in folds 1-3, test_unknown in 4).

## Player similarity tooling (user-requested)

- `src/mcsrfp/models/embed_cache.py::build_embeddings`: one pass over all 4,382
  usable runs through best.pt -> `run_embeddings.parquet` + `player_embeddings.parquet`
  (player = re-normalized mean of run embeddings) inside the checkpoint dir.
- `mcsrfp similar [player|none]` and `mcsrfp compare <a> <b>`; inputs resolve
  nickname OR pseudo id via the private truth table.
- **Suspicious pairs surfaced immediately**: S0eul(b460d53e30, 4 runs) /
  toomcoos(c83c1c6010, 5 runs) at +0.90, and several pairs at 0.85-0.90 vs a
  typical different-player ~0.5. Candidate same-person-two-accounts — feeds the
  spec's label-noise suspicious-pairs audit. Not leakage: these are casual
  players outside fold-0's training set.
- Note: player embeddings come from a model trained on fold-0's 47 known
  players only; similarities among untrained players are exploratory, not the
  formal evaluation (S5c).

## S5c — Gate M evaluation tooling (ready for 3-seed run)

- Dataset has grown during ongoing collection to **25,581 runs / 683 players**
  (manifest sha256 `1afc4087ad26`, tensor cache `data/tensors/1afc4087ad26/`,
  ~212 known players per fold in `data/protocol/grouped/`).
- Existing checkpoints (`2026-11-15`, `2026-11-16`, `2026-11-19`) were trained on
  earlier, smaller manifests (47, 70, 108 known players) and therefore cannot be
  evaluated against `1afc4087ad26` without split mismatch.
- Implemented S5c per SPEC 9.5 & 10:
  - `configs/gate_m.yaml`: fixed Gate M thresholds written before evaluation.
  - `src/mcsrfp/eval/embed_eval.py`: `evaluate_o1_embeddings` (rank-1/5, player-bootstrap
    95% CIs, `test_unknown` stranger EER, pooled EER for M0 comparison, DIR@1% and 0.1% FAR
    calibrated on `val_unknown`, `casual` FAR) + `check_gate_m`.
  - `scripts/09_gate_m.py`: enforces exact checkpoint↔fold known-player match, evaluates
    both all runs and excluding R1 > 100 ticks, writes `report.md` and `results.json`.
  - `tests/test_embed_eval.py`: 4 synthetic tests passing (103 tests total).
- Next: train 3 seeds on the current manifest (or once collection pauses) with
  `scripts/08_train.py`, then run `scripts/09_gate_m.py --ckpts ...`.

## S6 — Ablation study & controls tooling (ready for Colab)

- `configs/ablation/s6_budget.yaml`: written budget and arms (7 signal groups ×
  zero/shuffle perturbation + test-time controls `no_setup`, `setup_only`,
  `shuffle_time`, `sens_scale_test`).
- `src/mcsrfp/eval/ablate.py`: exact 7-group partition of all 18 continuous + 5
  categorical channels, `apply_channel_mask` (`zero`/`shuffle`), `apply_control_transform`,
  `ablation_verdict` (SPEC 9.2 rule), and `feature_icc_anova`.
- `scripts/10_ablate.py`: `--mode perturb` (query-time zero/shuffle + controls),
  `--mode channels` (per-channel drop-one & only-one across all 23 individual mechanics:
  `held_slot`, `piechart_flag`, `inv_flag`, `container_open`, `perspective`, `pose`, etc.),
  and `--mode icc` (top/bottom 20 ICC + ANOVA F-value on `features_v0.parquet`).
- `scripts/08_train.py`: added `--keep-groups`, `--drop-groups`, `--no-aug`, and `--tag`
  so retrained group-only / leave-one-group-out arms run directly on Colab.
- `tests/test_ablate.py`: 6 unit tests passing (109 tests total).

## S7 — Evaluation suite tooling (ready for Colab)

- `src/mcsrfp/eval/s7_suite.py`: O2 sequential enrollment (`evaluate_o2_sequential`,
  n=1/3/5/10, first-appearance FAR, returning rank-1/false-new, known degradation),
  simulated account sharing (`evaluate_account_sharing`), minutes-vs-evidence curve
  (`evaluate_minutes_curve`), pseudonym-only suspicious-pairs audit (`find_suspicious_pairs`),
  and worst-player failure analysis (`worst_players_analysis`).
- `scripts/11_s7_eval.py`: runs the full S7 suite on either `grouped` or `temporal`
  protocol from a frozen checkpoint, writing `report.md` and `results.json`.
- `tests/test_s7_suite.py`: 3 unit tests passing (112 tests total).

## Colab T4 scaling & speedups (25,581 runs / 212 known players per fold)

- **RAM OOM fixes:**
  - `RobustScaler.fit` (`dataset.py`): deterministic stride subsampling capped at 2M ticks
    (~144 MB peak RAM instead of ~27 GB on 10k+ runs).
  - `WindowDataset` (`dataset.py`): bounded LRU cache (`max_cache`, default `10000` in
    `08_train.py`) with lazy disk loading; evaluation scripts (`09_gate_m.py`,
    `10_ablate.py`, `11_s7_eval.py`) stream `.npz` files from disk one at a time.
- **Training speedups (`08_train.py`):**
  - `--steps-per-epoch 150` (~19,200 crops/epoch), `--eval-every 3`, `--max-cache 10000`,
    and `--val-gallery-per-player 10` (caps training-time validation gallery to 10 train
    runs/player instead of re-embedding all ~11k train runs every 3 epochs; full Gate M
    and S7 still use 100% of gallery runs).
  - Single-thread batch prefetching (`ThreadPoolExecutor(1)` + `pin_memory` + `non_blocking`)
    overlaps CPU crop assembly with GPU compute using the shared LRU cache (zero extra RAM).
  - Automatic `fp16` mixed precision (`torch.amp.autocast`) on CUDA sm_70+ (T4/L4/A100);
    stays `fp32` on Pascal (GTX 1050 Ti sm_61) per SPEC 9.1b.
- **First 212-player Colab T4 result (fold 0, seed 42, 30 epochs):**
  - `best val_eer = 0.0622` (epoch 26 of 30 — still improving at the tail; 60 epochs
    recommended for final S8 retrain).

## S5c (Gate M PASS) & S6 Perturbation Results — manifest `cb2e7b077b91` (33,493 runs)

- **Dataset snapshot:** 33,493 runs / 625 players (340 eligible with ≥20 usable runs:
  244 known, 62 `test_unknown`, 34 `val_unknown`, plus 285 casual in fold 0).
- **Gate M (`09_gate_m.py`, 3 seeds: 42, 43, 44; 30 epochs; commit `86e984b`):** **PASS** on all 5 checks:
  - Rank-1: **99.61%–99.63%** (95% CI `99.4%–99.8%`; chance `0.41%`); Rank-5: **99.89%–99.91%**.
  - Open-set EER (`test_unknown` strangers): **3.46%–4.73%** (threshold `<= 35%`); pooled EER: **0.36%–0.46%**.
  - DIR@1%FAR: **50.9%–81.4%** (at `val_unknown`-calibrated threshold, where `test_unknown` FAR was `0.00%–0.02%`).
  - R1 check (excluding R1 > 100 ticks): virtually identical (`EER 0.0340–0.0470`), confirming tick regressions do not distort results.
  - Seed stability: EER spread **1.27 pts** (threshold `<= 10 pts`).
- **60-epoch / batch-256 / 150-step Gate M (`2026-12-18`, 3 seeds: 42, 43, 44; commit `dffbc2e`):** **PASS** with massive gains across every metric:
  - Rank-1: **99.91%–99.95%** (95% CI `99.7%–100.0%`); Rank-5: **99.95%–100.00%**.
  - Open-set EER (`test_unknown` strangers): **0.64%–0.92%** (~5× lower than 30 epochs); pooled EER: **0.05%–0.09%**.
  - DIR@1%FAR: **98.22%–98.91%** (`test_unknown` FAR `0.02%–0.34%`, `casual` FAR `0.46%–0.57%`).
  - DIR@0.1%FAR: **94.58%–96.73%**.
  - Seed stability (60ep): EER spread **0.28 pts**; R1-filtered results virtually identical (`EER 0.0061–0.0091`).
- **S6 Perturbation & Controls (`10_ablate.py --mode perturb`, seed 42):**
  - `no_setup` (drop `render_distance`): Rank-1 **99.56%**, EER **4.59%** (+0.04 pts vs full) — confirms TCN is **not** a setup shortcut (`setup_only` = 0.35% rank-1).
  - `shuffle_time`: Rank-1 drops to **2.98%**, EER **96.08%** — confirms genuine temporal modeling.
  - `sens_scale_test` (0.5×–2.0× query camera scaling): Rank-1 **99.59%**, EER **5.21%** (+0.66 pts) — confirms robustness to mouse sensitivity changes.
  - Core behavioral pillars (largest drop when zeroed/shuffled): `actions` (`dDIR -0.66`, `dEER +0.74`), `state` (`dDIR -0.65`, `dEER +0.83`), `camera` (`dDIR -0.53/-0.63`, `dEER +0.51/+0.79`), `inventory_ui` (`dDIR -0.53`, `dEER +0.47`). Moderate: `movement` (`dDIR -0.24`, `dEER +0.05`). Minimal: `context` (`dEER +0.008/0.000`) and `setup` (`dEER +0.0004`).
- **60-epoch S6 Perturbation, Controls, 23-Channel & Full-Dataset ICC (`2026-12-18/19`, `s44-60ep`):**
  - Controls: `full` 99.95% r1 / 0.64% EER / 98.91% DIR@1%; `no_setup` **99.96% r1 / 0.62% EER / 98.87% DIR@1%**; `sens_scale_test` **99.96% r1 / 0.67% EER / 98.94% DIR@1%**; `shuffle_time` 0.44% r1 / 99.12% EER; `setup_only` 0.14% r1.
  - **23-channel individual mechanic breakdown** (separates lumped groups):
    - **Camera:** `d_yaw` (`dEER_shuf +92.85%`, `dDIR -98.1%`), `d_pitch` (`+92.55%`), and `look_updated` (`+70.28%` zero / `+62.42%` shuf) dominate; `pitch` (`+0.02%`) and `cam_mask` (`-0.14%`) are negligible.
    - **State:** `held_slot` (hotbar habits) is the #1 non-camera signal (`+31.01%` zero / `+17.33%` shuf, `dDIR -75.4%`); `perspective` (`+9.78%` zero / `0.00%` shuf); `pose` (`+3.71%` zero / `+0.05%` shuf).
    - **Actions:** `swing` (`+13.67%` / `+10.64%`) and `attackreset` (`+10.43%` / `+5.71%`) carry almost all of `actions`; `blockprog` (`+0.46%` / `+2.17%`); `use` (`0.00%`).
    - **Inventory/UI:** `inv_flag` (`+7.70%` zero, `dDIR -31.8%`) and `container_open` (`+5.28%` shuf, `dDIR -39.1%`) carry the signal; `piechart_flag` (F3 pie) is negligible (`+0.13%` / `+0.05%`), matching its sparse usage.
    - **Movement / Setup / Context:** every individual channel (`hspeed`, `vspeed`, `accel`, `pos_updated`, `speed_mask`, `render_distance`, `world`, `phase_id`) is near `0.00%`.
  - **Full-dataset ICC/ANOVA (`14,782` fold-0 train runs, 223 features):** top behavioral ICCs are `f_look_write_frac` (`0.676`), `f_d2yaw_p90` (`0.668`), `f_dyaw_std` (`0.643`), `f_attackreset_per_min` (`0.598`), `f_dpitch_p50` (`0.574`), `f_slot_switch_per_min` (`0.496`) (with `f_rd_first` at `0.932`, unused by TCN).

## S7 Evaluation Results (grouped, fold 0, `s44-60ep`, `cb2e7b077b91`)

- **O2 — Growing the embedding space (244 → 306 players, zero retraining):**
  - First-appearance FAR: **0.0000** across all `enroll_n` (0% false alarms on 62 new players).
  - Returning rank-1: **98.03%** (`n=1`), **99.88%** (`n=3`), **99.93%** (`n=5`), **99.90%** (`n=10`); false-new rate drops `33.7% → 10.2% → 6.8% → 5.1%`.
  - Original known-player degradation: **0.0000** (`rank-1 = 0.9995`, `DIR@1% = 0.9891` unchanged).
- **Evidence curve (windows per query):** 1 window `73.3%` r1 → 2 windows `87.6%` → 5 windows `99.54%` (`54.4%` DIR) → 10 windows **`99.96%` r1 (`95.58%` DIR)**.
- **Account-sharing simulation (SPEC 7.6):** **AUROC 1.0000**, recall@5%FAR **1.0000**, recall@1%FAR **1.0000** (`n_clean=50`, `n_mixed=50`).
- **Suspicious pairs:** 4 stranger↔known pairs above `0.84` cosine (top: `892cfecab7`↔`ec762b24d5` at `0.8676`, `5da93539c8`↔`73553aabfc` at `0.8651`).
- **Temporal protocol note:** `11_s7_eval.py` correctly rejected evaluating the `grouped`-trained checkpoint on `temporal` (`244 != 245` known players, and `grouped` train runs overlap `temporal` probes). Added `--protocol` to `08_train.py` so a dedicated leak-free `temporal` model can be trained (`--protocol data/protocol/temporal --tag temporal-60ep`).
- **S7 Temporal Results (`2026-12-19`, `s42-temporal-60ep`, 245 known players, 7,248 future probe runs):**
  - **O1 Temporal (oldest 75% train → newest 25% probe):** Rank-1 **98.74%** (only `-1.21 pts` vs grouped), stranger EER **1.78%**, DIR@1%FAR **95.92%**, DIR@0.1%FAR **88.60%** — behavioral fingerprint holds strongly over time despite skill/setup drift.
  - **O2 Temporal (245 → 307 players, zero retraining):** First-appearance FAR **0.0000**; returning rank-1 **98.56%** (`n=1`), **99.88%** (`n=3`), **99.93%** (`n=5`), **99.95%** (`n=10`); original known-player DIR degradation **0.0000**.
  - **Evidence curve:** 1 win `65.8%` r1 → 5 win `98.04%` → 10 win **98.86%** r1 (`84.41%` DIR).
  - **Account-sharing simulation:** AUROC **1.0000**, recall@5%FAR **1.0000**, recall@1%FAR **1.0000**.
  - **Cross-model suspicious-pair agreement:** the exact same top-2 stranger↔known pairs (`892cfecab7`↔`ec762b24d5` at `0.8769`, `5da93539c8`↔`73553aabfc` at `0.8605`) ranked #1 and #2 in both independent models (strong real alt-account candidates).

---

## Optimization Log (Post-SPEC)

### 2026-12-22 — Baseline Complete, Entering Optimization Phase
- **Status:** SPEC v2.0 (S0–S8) complete and frozen on `cb2e7b077b91` (33,493 runs / 625 players / 340 eligible).
- **Working baseline (`M1-small`, 60ep):**
  - Grouped O1: Rank-1 **99.91–99.95%**, stranger EER **0.64–0.92%**, DIR@1%FAR **98.2–98.9%**, DIR@0.1%FAR **94.6–96.7%**.
  - Temporal O1: Rank-1 **98.74%**, stranger EER **1.78%**, DIR@1%FAR **95.92%**, DIR@0.1%FAR **88.60%**.
  - O2 growing space (zero retraining): **0.00% first-app FAR**, **99.93% returning rank-1** (`n=5`), **0.0000** known-player degradation.
- **Goal going forward:** Future entries below are organized by date and track targeted experiments to optimize the model, features, thresholds, and runtime systems.
- **Time-stratified per-player cap (`select_stratified_runs`):** Added `select_stratified_runs(df, max_per_player)` in `manifest.py` (keeps oldest, middle, and newest runs evenly spaced across each player's timeline; leaves smaller players untouched) and wired `--max-runs-per-player` into `06_build_tensors.py` and `pack_colab_data.py` so tensor builds and Colab archives scale cleanly as player count grows.
- **3-prototype temporal gallery (`gallery_temporal_prototypes` + `prototype_scores`):** Added chronological multi-prototype gallery support in `openset.py` (splits each player's runs into `old` / `middle` / `recent` centroids and scores queries by max cosine across prototypes, so both recent and older suspect replays match without blurring); verified in `test_openset.py` (6/6 passed).

### 2026-12-23 — Production SQLite WAL Vector Store (`EmbeddingStore`)
- Built `src/mcsrfp/prod/store.py` (`EmbeddingStore`) + `tests/test_prod_store.py` (passing):
  - SQLite WAL mode (`synchronous=NORMAL`), single-transaction batch appends, `seen_runs` table for true O(1) idempotency even after per-player pruning.
  - Enforces shifting 3-block cap (`20 old + 20 middle + 20 recent`, default `max_runs_per_player=60`) and recomputes prototypes **only** for touched players.
  - Hot in-memory prototype matrix for `<1 ms` queries returning top-K players, `matched_bin` (`old`/`middle`/`recent`), and calibrated verdict (`HIGH_CONFIDENCE_MATCH`, `LIKELY_MATCH`, `UNKNOWN`).
  - Dead-letter `skipped` table for corrupt/short `.rrf`s and `backup_to()` for automated online backups / Drive sync.
- Built `src/mcsrfp/prod/pipeline.py` (`LiveEmbedder`) and wired 3 production CLI commands into `src/mcsrfp/cli.py` + documented in `README.md`:
  - `mcsrfp prod-ingest <dir> --ckpt <best.pt> [--db data/prod.sqlite3] [--backup PATH]` — single-pass in-memory `.rrf` → tensor → GPU embedding → SQLite WAL (zero `.npz` files written).
  - `mcsrfp check <file.rrf> --ckpt <best.pt> [--db data/prod.sqlite3]` — instant suspect check returning top-K players, matched temporal bin (`old`/`middle`/`recent`), and calibrated verdict.
  - `mcsrfp prod-reembed <dir> --ckpt <new_best.pt> --db <new.sqlite3>` — one-command full re-embed if you ever swap to a new checkpoint.

### 2026-12-29 — Lean 16-Channel Model (`--lean`) & `timelines.json` Skip
- Defined `LEAN_CONT_IDX` (13 cont) + `LEAN_CAT_IDX` (3 cat: `pose`, `held_slot`, `perspective`) in `tensorize.py`, dropping the 7 zero-impact/shortcut channels (`pitch`, `cam_mask`, `use`, `piechart_flag`, `render_distance`, `world`, `phase_id`; `movement` retained pending dedicated retrain test).
- Added `m1_lean()` / configurable `n_cont` & `cat_vocab` to `tcn.py` and `--lean` flag to `08_train.py` (saves `"lean": True` in `best.pt`).
- Updated `LiveEmbedder` (`prod/pipeline.py`) to auto-detect `lean` checkpoints: skips reading `timelines.json` and skips `phase_ids()` completely (~35% smaller input tensor, 100% immune to `render_distance`). Backward-compatible with existing 23-channel checkpoints.
- **Model Tier Family (`MODEL_TIERS` in `tcn.py`, `--tier` in `08_train.py`):**
  - `bedrock` — frozen legacy 23-ch baseline (`64` ch, `64`-d emb, ~230k params; `s44-60ep` fallback).
  - `iron` — lean 16-ch light/fast tier (`48` ch, `64`-d emb, ~125k params).
  - `diamond` — lean 16-ch balanced default tier (`64` ch, `64`-d emb, ~224k params).
  - `netherite` — lean 16-ch flagship tier (`128` ch, `128`-d emb, ~0.90M params; trained with higher steps/epochs).

### 2026-12-30 — Diamond Tier Benchmark (`2026-12-30-diamond-f0-s43-60ep`)
- Trained lean 16-channel **`diamond`** on capped 60-runs/player `.tar` (`cb2e7b077b91`, `3,067` probes vs `5,666` uncapped):
  - **Rank-1:** **99.93%** (95% CI `99.8%–100.0%`), **Rank-5:** **100.00%**.
  - **Open-set EER (`test_unknown`):** **0.82%** (95% CI `0.5%–1.3%`; pooled `0.08%`; R1-filtered `0.80%`) — right inside `bedrock`'s `0.64%–0.92%` band.
  - **DIR@1%FAR:** **98.83%** (`test_unknown` FAR `0.38%`); **DIR@0.1%FAR:** **96.15%** (+1.57 pts over `bedrock`'s `94.58%`).
  - **O2 (244 → 306, zero retraining):** **0.00% first-appearance FAR**, returning rank-1 **99.83%** (`n=5/10`), returning false-new **4.38%** (better than `bedrock`'s `5.05%`), known degradation **0.0000**.
  - **10-window evidence curve:** `99.87%` r1 / **96.21%** DIR@1%; **Account-sharing:** AUROC **1.0000**.
  - *(Other seed `s45-60ep`: rank-1 `99.97%`, EER `1.08%`, DIR@0.1%FAR `97.78%`.)*
- **Takeaway:** Dropping the 7 dead/shortcut channels (`render_distance`, `world`, `phase_id`, `pitch`, `cam_mask`, `use`, `piechart_flag`) and capping at 60 runs/player matches `bedrock` on stranger EER (`0.82%`) and O2 (`0.00%` first-app FAR), beats `bedrock` on DIR@0.1%FAR (`96.15%`) and O2 false-new (`4.38%`), and guarantees 100% immunity to setup/context shortcuts.
- **Cohort Score Normalization (AS-norm):** Added `as_norm_scores()` in `openset.py` (adaptive top-50 symmetric z-score normalization against cohort), wired `as_norm` into `evaluate_o1_embeddings()` and `--as-norm` into `09_gate_m.py` to penalize generic-style strangers and stabilize FAR thresholds. Verified with unit test in `test_openset.py`.

### 2026-12-31 — Netherite Tier Benchmark (`2026-12-31-netherite-f0-s42-60ep`) + AS-norm
- Trained lean 16-channel **`netherite`** (128 ch, 128-d emb, ~0.90M params) on capped 60-runs/player `.tar` (`cb2e7b077b91`, `3,067` probes):
  - **Rank-1:** **100.00%** (`3,067/3,067`, 95% CI `1.000–1.000`); **Rank-5:** **100.00%**; **Pooled EER:** **0.00%**.
  - **Open-set EER (`test_unknown`):** **0.26%** raw (95% CI `0.1%–0.4%`) → **0.23%** with **`--as-norm`** (~3× lower than `bedrock` `0.64%`, ~3.5× lower than `diamond` `0.82%`).
  - **DIR@1%FAR:** **99.90%** (raw) / **99.87%** (`--as-norm`).
  - **DIR@0.1%FAR:** **99.58%** (raw) → **99.67%** (`--as-norm`) — +5.09 pts over `bedrock` (`94.58%`).
  - **O2 (244 → 306, zero retraining):** **0.00%** first-appearance FAR; returning rank-1 **99.28%** (`n=1`), **99.91%** (`n=3/5/10`); returning false-new drops to **1.70%** (`n=3`) / **1.40%** (`n=10`); known degradation **0.0000**.
  - **Evidence curve:** 1 window **85.49%** r1 → 2 windows **95.30%** → 5 windows **99.84%** (`89.96%` DIR) → 10 windows **100.00%** r1 (**99.63%** DIR).
  - **Account-sharing:** AUROC **1.0000**; **R1-filtered:** identical (`0.27%` raw / `0.23%` AS-norm).
- **Verdict:** **`netherite` + AS-norm** is the clear flagship winner across every single metric.
- **Iron Tier Benchmark (`2026-12-30-iron-f0-s44-60ep`, 48 ch, ~125k params, lean 16-ch, capped 60/player):**
  - **Rank-1:** **99.87%** (`99.6%–100.0%` CI), **Rank-5:** `99.93%`, **Pooled EER:** `0.13%`.
  - **Open-set EER (`test_unknown`):** **1.73%** raw (`1.69%` R1-filtered) / `2.40%` with `--as-norm`.
  - **DIR@1%FAR:** **94.26%** raw → **96.74%** (`--as-norm`); **DIR@0.1%FAR:** **80.27%** raw → **86.24%** (`--as-norm`).
  - **O2 (244 → 306, zero retraining):** **0.00%** first-appearance FAR; returning rank-1 **99.45%** (`n=3`) / **99.70%** (`n=10`); returning false-new `16.33%`; known degradation **0.0000**.
  - **Evidence curve:** 1 win `42.1%` r1 → 5 win `96.8%` (`14.1%` DIR) → 10 win `99.67%` (`71.3%` DIR); **Account-sharing:** AUROC **1.0000**.
- **Clean 4-tier scaling curve (`iron` → `diamond` → `bedrock` → `netherite`):**
  - Stranger EER drops cleanly with capacity: `1.73%` (`iron`, 125k) → `0.82%` (`diamond`, 224k) → `0.64%` (`bedrock`, 230k uncapped) → **`0.23%`** (`netherite` + AS-norm, 900k).
  - 1-minute single-window rank-1 scales sharply: `42.1%` (`iron`) → `64.9%` (`diamond`) → `73.3%` (`bedrock`) → **`85.5%`** (`netherite`).
- **Further optimizations & tooling added:**
  - Cached `WindowDataset.__len__` (fixed 284M dict lookups/epoch bottleneck).
  - Shared `fast_embed_runs()` (`batch=512`, cross-run batching + `fp16` AMP) across `08_train`, `09_gate_m`, `10_ablate`, `11_s7_eval`; query-run RAM caching in `10_ablate.py`; `--batch 256` + `--tag 60ep` in `colab_runner.ipynb`; 23-channel individual mechanic ablation (`--mode channels`); cleaner console logs across all 4 scripts.
  - Moved `RobustScaler`, Gaussian noise (`sigma=0.02`), camera-velocity scaling (`U[0.8, 1.25]`), categorical remapping (`remap_cat`), and ablation channel masking onto the GPU in `08_train.py`, paired with thread-safe `WindowDataset.raw_item()` and 2-thread prefetching (`ThreadPoolExecutor(2)`).
