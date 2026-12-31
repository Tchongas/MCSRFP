# MCSR Behavioral Fingerprinting: Spec v2.0

**Thesis:** open-set behavioral biometrics by metric learning. We learn, from replays, an embedding of each player's gameplay style, and ask: if a known player plays on another account, can the model recognize them, and can it tell that a stranger is not one of the known players? Use cases: ban evasion and account sharing. An ablation study measures which parts of the gameplay carry identity and which are not worth using.

This document replaces v1.4 and is the single source of truth. **[done]** means the code exists and its tests pass; **[todo]** means not written.

---

## 1. Goal and claims

**Setting.** The dataset holds replays of many players (about 350 with 30+ runs when collection ends; 80 with 20+ runs now). The replays are pseudonymized, and a private **truth table** keeps the mapping from each pseudonym to the real account (section 4.3), because evaluation needs to know who is who.

**The task, in the ban-evasion scenario.**
1. **Enroll:** every known player has a reference embedding computed from their past replays (the gallery).
2. **Query:** a new account plays; we have its replays.
3. **Decide:** either "this is known player X, with score s", or "nobody we know". Queries can come from a known player on a new account (should be matched to X) or from a person we have never seen (should be rejected). This is why the problem is **open set**.

**Why metric learning, and what "open set" means here.** The network is trained with an angular-margin loss so that windows of the same player cluster and different players separate. The embedding space is **open**: a new identity is added by averaging embeddings of their replays, with no retraining, while a classifier with 350 output units cannot grow. So every new account faces a decision with two real outcomes:
- **It is an alt or shared account of someone already in the space:** match it to that player (ban evasion detected).
- **It is a genuinely new person:** do not accuse anyone; enroll them as a new identity so later accounts can be matched to them.
Telling these two apart, and growing the space without damaging it, is the central problem of the thesis (protocols O1 and O2 in section 7).

**Metrics**
- **Open-set identification:** the **detection and identification rate (DIR) at a fixed false-alarm rate (FAR)**: among queries from known players, the share ranked first correctly with score above the threshold; FAR is the share of queries from genuinely new people wrongly matched to someone. Reported at FAR 1% and 0.1% (a wrongful accusation is the expensive error).
- **Growing the space (O2):** how well new people are recognized as new, and later matched to themselves once enrolled, as the number of enrolled identities grows and as a function of runs used to enroll.
- **Closed-set identification:** rank-1 and rank-5 on known-player queries (threshold ignored).
- **Verification:** EER of same-player against different-player pairs, plus FRR at fixed FAR.
- **Cost of evidence:** all of the above against minutes of query gameplay (1, 2, 5, 10, and several runs).
- **Ablation study:** how each signal group changes these metrics (section 9).

**What can be claimed.** Replays carry camera and position state at 20 Hz, not raw mouse input. A positive result is about a *gameplay-style plus setup fingerprint*. The scenario is simulated: the data has no real alt accounts, so "another account" means held-out runs of the same player, and a real evader may deliberately change behavior and settings (the `no_setup` and sensitivity-scaling arms estimate this). Account sharing (two people on one account) is a secondary, simulated test (section 7.6).

Out of scope: live inference, raw input devices, other games, publishing identifiable data.

## 2. Plan in one page

| step | what | status |
|---|---|---|
| S0 | tracks for all usable players: fix the 6 failed files, build the rest of the candidate set | done (builder 0.3.0) |
| S1 | manifest, quality flags, truth table | done (currently 25,581 runs / 683 players, hash `1afc4087ad26`) |
| S2 | roles (known, unknown), folds, leakage tests | done (`grouped` + `temporal`, K=5, leakage tests green) |
| S3 | masks, hand-crafted features, baseline embedding, open-set metrics, **gate Q** | done (`runs/2026-11-15-gateq`, DIR@1%FAR fold0 4.1% < 5% reported) |
| S4 | tensors and window dataset | done (`data/tensors/1afc4087ad26/`) |
| S5 | M1-small: TCN with angular-margin loss, sanity checks, **gate M** | S5a/S5b done; S5c (`configs/gate_m.yaml`, `embed_eval.py`, `09_gate_m.py`) ready for 3-seed run on current manifest |
| S6 | ablation study and controls | code + tests done (`ablate.py`, `10_ablate.py`, `s6_budget.yaml`, `08_train.py` group flags); ready for Colab runs |
| S7 | O2 (growing the space), temporal protocol, minutes-versus-evidence, account-sharing simulation, controlled alt-account test, failure analysis | code + tests done (`s7_suite.py`, `11_s7_eval.py`); ready for Colab runs |
| S8 | final retrain on the full dataset, freeze | todo |

S3 is the quick test of whether the idea works and needs no neural network. **Fast path to the model:** S0, S1, S2, S4, S5; S3 can run in parallel or right after, because M0 is the baseline that M1-small is compared with.

## 3. Data status and gates

Tracks are built with builder 0.3.0 on the first 20-player pool (696 replay files, 794 candidate runs, shortlist seed 42; the pool was chosen from index run counts because the index has no quality information). Figures below are as reported by the implementing agent; they were not independently re-run.

| gate | result and decision |
|---|---|
| Build | 690 of 696 files built (1,388 player tracks), 663 s with one worker. Six files (`831.rrf` to `836.rrf`) failed in the timeline-position diagnostic: `projectelo.timeline.complete` carries 2 values and the code assumed 3. The replays are fine. **To do:** add the event to `POSITION_EXCLUDED`, skip events whose `data` does not have 3 values, test first, rebuild those six. |
| G1 angle semantics | **PASS** (absolute; 24015 votes against 773 on 80 runs; re-checked at every build). |
| G2 pose plausibility | **PASS**, no pitch warnings. Real jumps (deaths, respawns, dimension changes, pearls, per the author) are masked, not corrected. The End vertical 5 to 9 block jumps have no confirmed cause. |
| G3 timeline alignment | **PASS**: 1,387 of 1,388 runs within 3 blocks at shift 0. |
| G4 world ids | Mapping overworld 0, nether 1, End 2 is fixed in config. In 8 runs the overworld vote was tied (run-start anchor against `follow_ender_eye`); they use the fixed mapping and carry `world_vote_tie`. |
| G5 timeline order | **93 of 1,388 runs (6.7%)** have out-of-order phase events (2.5% in the first 80). Coarse phases come from the `world` array; timeline sub-phases get `phase_conflict`. |
| Y1 yaw snaps | Exact +/-90 and +/-180 degree one-tick rotations. Author's explanation: deaths, respawns, dimension changes. Unverified in the data, so masked (section 8). |
| R1 tick regressions | **Large and not understood.** Position/camera: 27 runs, largest 1,510 ticks. Events: 1,053 runs, largest 1,504 ticks (the 3-file sample had at most 1 tick, so the sample misled). Stored per run in the manifest. Event timing may be off by up to about 75 s in some runs; rate features tolerate small shifts but per-world and per-phase event features may not. Every result is reported once with all runs and once without runs whose position/camera regression exceeds 100 ticks. |

**Builder history.** 0.1 and 0.2 are invalid (0.2 clamped all records, which moved late-stamped events by up to 401 ticks). 0.3 clamps only position/camera records and keeps event ticks. Never mix builder versions in one manifest.

Re-run: `pytest`, `python scripts/01_build_tracks.py ... --overwrite`, `python scripts/00_summarize_log.py`.

## 4. Data artifacts

### 4.1 Per-run track: `data/tracks/{run_id}.npz` [done]

`run_id` is the first 16 hex characters of sha256 over that player's chunk bytes in file order. This is the builder's own fingerprint, not the index's `record_sha256`, so it deduplicates identical recordings but does not match the index column. The manifest keeps the index value alongside for cross-reference.

Per-tick arrays, 20 Hz grid, forward-filled (all the same length T):

| key | dtype | meaning |
|---|---|---|
| `tick` | int32 | absolute tick of each row (timeline time / 50) |
| `world` | int16 | raw world id from the records (mapping in section 3) |
| `x`, `y`, `z` | float32 | absolute position. Stored, not fed to the model. |
| `yaw` | float32 | degrees, unwrapped (continuous, can exceed 360) |
| `pitch` | float32 | degrees |
| `pos_updated`, `look_updated` | bool | a position / camera record was written at this tick |
| `discont` | bool | mask for velocity features: absolute-record jump above 10 blocks, spawn, any world change, or a one-tick step above 4 blocks (`fast_step`) |
| `fast_step` | bool | the subset of `discont` caused by a one-tick step above `max_speed` (4 blocks/tick) |
| `pose`, `held_slot`, `perspective`, `health`, `render_distance` | int16 | last known value, -1 if not yet seen |
| `phase_id` | int8 | 0 to 7 (section 6). **Only present when the player has timeline events.** |

Event streams: `ev_<name>`, int32 arrays of shape (n, 1 + width), column 0 is the absolute tick.

| name | columns after tick |
|---|---|
| `swing` | hand |
| `use` | flags (hand and 3, finished and 4) |
| `inventory` | slot, item, count, durability |
| `container` | container_type (255 closed, 254 inventory), slots |
| `pie_chart` | row count |
| `block_progress` | progress |
| `portal` | active |
| `render_distance` | distance |
| `effect` | effect, amplifier, duration |
| `pause` | paused |
| `attack_reset` | 0 |

`meta` (JSON string in the file): builder header (`builder_version`, `angle_mode`, `tick_start`, `tick_end`, `n_ticks_raw`, `n_ticks_kept`, `quit`, `quit_tick`, `n_records_used`, `tick_regressions`, `orphan_delta_pos`, `orphan_delta_angle`, `n_player_remove`) plus `run_id`, `player_uuid`, `match_id`, `match_type`, `meta_version`, `date_ms`, `seed_key`, `source_file`, `decoder_version`, and `timeline` (`n_timeline_events`, `phase_offset`, `monotone_violations`, `alignment`, `world_ids`).

The tracks directory contains real UUIDs. It is private; pseudonymization happens at the manifest.

### 4.2 Build log: `data/tracks/build_log.jsonl` [done]
One JSON line per run with `status` (`ok`, `empty`, `exists`, `decode_error`, `skipped`), the header, the validation block, and the timeline block. It contains no UUIDs.

### 4.3 Manifest and truth table [todo]
**Manifest** `data/manifest.parquet`: one row per run, the single source of truth for training and evaluation. Columns: `run_id, index_record_sha256, player_pseudo_id, match_id, seed_key, date_ms, match_type, meta_version, builder_version, n_ticks_kept, active_ticks, look_updated_frac, quit, quality_flag, has_phase, phase_conflict, world_vote_tie, max_regression_ticks, max_event_regression_ticks, path`. `quality_flag` is one of `ok`, `short`, `afk`, `quit`, `duplicate`, `no_timeline`. `elo_rate` and `elo_rank` are present **for evaluation only**, never model inputs. Mixed `builder_version` values are refused. The index schema is in `docs/index_schema.md`.

**Truth table** `data/private/truth_table.parquet` (private, gitignored, never committed or published): `player_pseudo_id, uuid, nickname (if the index has it), n_usable_runs`. This is the ground truth that says which runs belong to which player; evaluation needs it, and so does any later audit. Pseudonym = first 10 hex characters of HMAC-SHA256(salt, uuid); the salt lives in `data/private/salt.txt`. Training and evaluation code read only pseudonyms; only the manifest builder and a separate audit script may open the truth table. The manifest, logs and reports contain no UUID or nickname.

**What a label means.** A label is an *account* (UUID). The thesis assumes each identity has exactly one UUID, except a small, controlled set of known alt accounts reserved for testing (to be added later; they are never mixed into training or into the false-alarm computation). If an uncontrolled person owns two UUIDs, their cross-account pairs are scored as strangers and inflate the false-accept rate; section 7.5 lists a private audit of suspiciously similar pairs.

### 4.4 Protocol files: `data/protocol/{name}/` [todo]
`players.parquet` (columns `fold, player_pseudo_id, role`), `runs.parquet` (columns `fold, run_id, role`) and a sidecar JSON with the seed and manifest hash. Roles are defined in section 7. Training code never builds its own splits.

### 4.5 Run outputs: `runs/{experiment_id}/`
`config.yaml` (resolved), `metrics.json`, TensorBoard logs, `checkpoints/`, `embeddings.parquet`, `scores.parquet`, `figures/`, and the git commit, manifest hash, folds hash and builder version.

## 5. Track builder behavior [done]

- Input is one player's records in recording order (never sorted). A **position/camera** record whose tick is earlier than its predecessor's carries later state, so it is treated as happening at the running tick. **Events and state channels** (swings, inventory, held slot, pause, ...) keep their own stamped tick. Regressions are counted separately for the two streams (`tick_regressions`, `max_regression_ticks`, `event_regressions`, `max_event_regression_ticks`).
- `discont` marks every tick that must not feed velocity features: absolute-record jumps above 10 blocks, spawns and respawns, any world change (also when it arrives through a look record), and any one-tick step above 4 blocks (`fast_step`). Deaths, portals and pearls all fall under it.
- Player records only: absolute (types 1, 2, 4, and 3 for look) set state; types 14 and 15 add i16 position deltas in 1/4096 block. In type 14 the yaw/pitch fields are **absolute angles** (measured, G1), so they set the camera instead of adding to it. The small-delta types (48, 49) belong to other entities and are not used.
- Yaw is unwrapped; an absolute yaw is re-anchored to the nearest equivalent of the running yaw.
- Records are written only on change, so gaps are forward-filled and `pos_updated` / `look_updated` mark real writes.
- A tick range ends at an unclosed pause of at least 600 ticks (spectator tail); `quit` and `quit_tick` are recorded.
- The track starts at the first tick with a complete pose (position and camera).
- Players with no pose records raise `EmptyTrackError` (for example metadata-only players).
- **The old "drift check" is dropped.** There is no look-only delta record, so absolute records also carry real motion and their residual does not measure drift. The builder reports the jump distribution at absolute position records, and `validate_track` checks plausibility instead (speed, pitch range, camera update rate).

Known limits: the chunk-boundary state carry-over is verified only on synthetic data; the late-run event alignment in G3 is indirect evidence that it works. The causes of the large tick regressions (R1) are not understood.

## 6. Phases [done]

From `timelines.json`: a list of `{uuid, type, time ms, data}` for all players in a match, unordered, with 32-hex UUIDs (normalized before matching). `time` is not a multiple of 50 ms, so it is rounded to the nearest tick.

A phase starts at the first occurrence of its event. A tick's phase is the highest phase whose event has fired, so phases are monotone and a missing event skips a phase.

| id | phase | starts at |
|---|---|---|
| 0 | overworld_early | start of run |
| 1 | nether_early | `story.enter_the_nether` |
| 2 | bastion | `nether.find_bastion` (runs to the fortress, so it includes the trip) |
| 3 | fortress | `nether.find_fortress` |
| 4 | overworld_travel | `projectelo.timeline.blind_travel` |
| 5 | stronghold | `story.follow_ender_eye` |
| 6 | end | `story.enter_the_end` |
| 7 | finished | `projectelo.timeline.dragon_death` |

Verified on one real sample (one match, two players): events come out in phase order with no violations. Boundaries are heuristic. Alignment with replay ticks is gate G3. Runs without timeline events get no `phase_id`. Coarse phases (overworld, nether, End) always come from the `world` array; timeline phases are used only for sub-phases and flagged `phase_conflict` when they disagree with the track.

## 7. Evaluation protocol (open set) [todo]

Every rule here exists to stop a number from being flattered by leakage. Players are the unit of generalization, seeds are the unit of leakage.

### 7.1 Players and roles
Eligible players have at least `min_runs` usable runs (20). Within a fold:

| role | who | used for |
|---|---|---|
| `known` | most eligible players | trained on; their train and val runs form the gallery |
| `val_unknown` | about 10% of eligible players, never trained | early stopping, threshold choice |
| `test_unknown` | the fold's players (1/K of eligible, K = 5) | strangers at test time; also enrolled later without retraining (7.4) |
| `casual` | players below `min_runs` (with at least 3 usable runs) | extra strangers at test time only, never trained |

Every eligible player is `test_unknown` in exactly one fold, so pooled results cover all of them. Development can use one fold; the final numbers use all K.

### 7.2 Runs
Runs of `known` players are split **by seed group** (both players of a match share a seed and stay together) into: `train` (about 65%), `val` (10%) and `probe` (about 25%, never seen in training). Runs of `val_unknown`, `test_unknown` and `casual` players are never trained on. Players with few runs get at least 3 probe runs or leave the known set. Two probe protocols:
- **Random grouped** (development): probe seed groups drawn at random.
- **Temporal** (final report): the newest 25% of each known player's runs are probes. This is the real ban-evasion situation (the account appears *after* enrollment) and includes drift in skill and setup.

### 7.3 O1: a new account appears (match a known player, or reject)
- **Gallery:** for each known player, the mean of the L2-normalized window embeddings of their train and val runs, re-normalized.
- **Query:** one run (about 10 minutes) from a known player's probe set (**target query**: an alt account of someone in the space) or from a `test_unknown` or `casual` player (**new-person query**). The query embedding is the same mean over its windows. A query never shares a `seed_key` with the gallery runs of the player it is scored against.
- **Score:** cosine similarity to every gallery centroid; the identity is the best match and the score is its similarity. Decide "match" if the score is at least a threshold; the threshold is set on `val_unknown` queries to reach the target FAR, then applied to the test set.
- **Metrics:** DIR at FAR 1% and 0.1%, rank-1 and rank-5 on target queries, EER, DET curve.

### 7.4 O2: growing the embedding space (add new identities; primary, equal weight with O1)
This is the open-set claim: new real players can be added without retraining and without breaking the old ones.
- **Sequential enrollment simulation.** Start with the gallery of `known` players. The `test_unknown` players arrive one at a time in a fixed random order. For each, the first query (a run, played on a seed not used for enrollment) must be **rejected as new** (an accusation here is a false alarm). The player is then enrolled from n runs (n = 1, 3, 5, 10) and added to the gallery. Later runs of the same player, as a second "account", must be **matched to them, not flagged as new** (a miss here is a false "new"). Finally the old known players' queries are re-scored against the grown gallery.
- **Metrics:** false-alarm rate for first appearances; correct-match rate after enrollment (rank-1 over the grown gallery); false "new" rate for returning players; and **degradation of the original known players' rank-1 and DIR as the gallery grows** (does adding people hurt the old ones). Curves against gallery size and against n.
- **Without retraining** is a hard rule: the network weights are frozen during O2.
- A real new player and a real alt look the same until the second account appears, so O2 measures the loop "new, enroll, recognize later". When real alt accounts are available (open item), they are the true test of both O1 and O2.

### 7.5 Controls, uncertainty and audits
- **Uncertainty:** bootstrap over players (resample players, recompute), never over queries. Also report the spread over the K folds, and results with and without runs whose position/camera regression exceeds 100 ticks (R1).
- **Same-seed strangers:** also score strangers whose queries were played on the same seed as the target queries. If strangers score higher there, the route (seed) is leaking identity.
- **Suspicious pairs audit (private):** list stranger-known pairs with unusually high scores; they may be one person with two accounts, or a label error. Real alt accounts found this way are a finding for the thesis; they are removed from FAR computations and reported separately. The controlled alt accounts reserved for testing are evaluated as a separate table, never pooled with the simulation.
- **Leakage tests (`tests/test_leakage.py`, written first, must fail on a deliberately leaky split):** no player in two roles within a fold; no unknown player in training; no `seed_key`, `match_id`, `run_id` or recording hash shared between gallery and query; probes absent from training windows; scaling statistics fit on training runs only; deterministic given the seed.

### 7.6 Account sharing (simulated, secondary)
Build pseudo-accounts that mix runs of two known players (and clean accounts of one player). Score each run against the account centroid built from earlier runs, and evaluate how well a low-consistency score flags the mixed accounts (AUROC and recall at fixed false-alarm rate). The data has no real shared accounts, so this only shows feasibility.

## 8. Inputs: masks, features, tensors [todo]

### 8.1 Masks (`features/masks.py`, one place for everything)
- **Discontinuity mask:** `discont` ticks (section 5).
- **Camera mask:** `discont` +/- 3 ticks, plus **isolated snaps**: ticks with |d_yaw| at least 85 degrees while |d_yaw| at ticks +/-1 and +/-2 is below 15 degrees. The premise is an assumption: a mouse flick spreads over neighbouring ticks, a rotation applied by the game does not. Masked ticks are excluded from statistics (not counted as zeros) and are 0 with a mask channel in tensors. Thresholds in `configs/features.yaml`; `no_snap_mask` is an ablation arm.
- **Speed mask:** `discont` ticks and the next tick.
- Every feature function reports `n_masked`.

### 8.2 Hand-crafted features v0 (one row per run; used by the baseline in S3)
Computed overall and per world (overworld, nether, End) on unmasked ticks, with `visited_<world>` flags:
- camera: mean, std, p50, p90, p99 of |d_yaw| and |d_pitch|; kurtosis of d_yaw; share of ticks above 5 and 20 degrees; median and p90 of |second difference of yaw|; pitch mean and std; share of ticks with a camera write;
- movement: horizontal speed mean, std, p50, p90; share of ticks without a position write; vertical speed std; pose histogram;
- actions: swing rate per minute and inter-swing interval (mean, p50, p90); use-start rate; block-progress and attack-reset rates;
- hotbar: switch rate, slot-occupancy entropy, transition entropy;
- inventory and UI: inventory events, container opens, mean container open time, pie-chart events (all per minute);
- setup: render distance first value, time-weighted mean, min, max, number of changes.

Run length and phase timestamps are deliberately excluded (they encode seed and skill).

### 8.3 Per-tick tensor for the neural model (60 s windows = 1200 ticks, hop 600)
All channels are position-free and seed-invariant by construction. Absolute x/y/z and absolute yaw are excluded because they encode the route.

| group | channels |
|---|---|
| camera | d_yaw, d_pitch, absolute pitch, `look_updated`, camera mask |
| movement | horizontal speed, vertical velocity, acceleration, `pos_updated`, speed mask |
| state (embedded) | pose, held_slot, perspective, world, timeline phase (8 = none) |
| actions | swing, use, block_progress active, attack_reset |
| inventory/UI | inventory event flag, container open state, pie_chart flag |
| setup | render_distance (time-varying) |

Robust scaling (median and IQR) is fit on the training identities only. Windows are cut after identities are assigned, so no window can cross a split. Windows with more than 30 percent masked ticks are dropped.

## 9. Models, ablation study and controls

### 9.1 Models
- **M0 baseline [todo]:** standardized hand-crafted features (section 8.2), a linear projection learned on the training runs of known players (PCA then LDA, with identities as classes), cosine scoring against gallery centroids. No neural network. It is the smoke test and the baseline the network has to beat.
- **M1 TCN [todo]:** a temporal convolutional network trained with an angular-margin softmax. Detailed in 9.1b. The first build is **M1-small**, deliberately minimal.
- **M2 transformer [todo, only if M1 plateaus on the full data].**

### 9.1b M1 in detail

**Idea.** Take a 60 s window of gameplay (1200 ticks), run it through a 1-D convolutional network over time, pool over time, and project to a 64-dimensional unit vector (the embedding). Train it as a classifier over the known players with a loss that forces a margin between players on the unit sphere. After training, the classifier part is thrown away; only the embedding network is used, so any new player can be enrolled by averaging embeddings (section 7).

**Input (per window).** 18 continuous channels plus 5 categorical channels (embedded to 4 dimensions each, 20 in total), so 38 input channels. All of it is position-free and seed-invariant (section 8.3).

| group | continuous channels (18) |
|---|---|
| camera | d_yaw, d_pitch, absolute pitch, `look_updated`, camera mask |
| movement | horizontal speed, vertical velocity, acceleration, `pos_updated`, speed mask |
| actions | swing, use, block-progress active, attack-reset |
| inventory/UI | inventory-event flag, container-open flag, pie-chart flag |
| setup | render distance |

Categorical channels (each an embedding table of dimension 4, with an extra index for unknown): pose, held slot, perspective, world, timeline phase (index 8 = none). Masked ticks are zero in the continuous channels, and the mask channels tell the network where. Robust scaling (median, IQR) is fitted on the training runs of the fold only. Raw (unscaled) float16 values are cached per run; scaling and augmentation happen when a batch is built.

**Architecture (M1-small).**

| stage | operation | output shape |
|---|---|---|
| input | embed categoricals, concatenate | (B, 38, 1200) |
| stem | Conv1d(38 to 64, kernel 5, same padding), BatchNorm, GELU | (B, 64, 1200) |
| blocks 1 to 5 | residual block with dilation 1, 2, 4, 8, 16 | (B, 64, 1200) |
| pooling | mean and standard deviation over time, concatenated | (B, 128) |
| projection | Linear(128 to 64), BatchNorm, L2 normalize | (B, 64) embedding |
| training head | AAM weights W, one unit vector per known player | (B, N_known) |

Residual block: Conv1d(k=5, dilation d) then BatchNorm, GELU, Dropout(0.1), a second Conv1d(k=5, dilation d), BatchNorm, add the block input, GELU. The convolutions are not causal: the whole window is available at test time.

- **Receptive field:** 1 + 4 (stem) + 2 x 4 x (1+2+4+8+16) = 253 ticks, about 12.7 s. Each output position therefore sees a 12.7 s context, and pooling over the 60 s window summarizes it. This is the main design lever: longer dilations see longer habits (for example how a player plans a bastion visit), shorter ones see motor micro-patterns.
- **Size:** about 0.23 million parameters plus 64 x N_known for the AAM weights (about 22 thousand at 350 players). Tiny on purpose: a model this small cannot memorize 1,000-run data easily, so if it works, it works on generalizable structure.
- **Compute (my estimate, not measured):** about 0.26 GMAC per window forward, roughly 3 times that for training, so about 1 to 3 minutes per epoch of about 16,000 windows on the GTX 1050 Ti, and about 1 to 1.5 GB of GPU memory at batch 128. Do not use mixed-precision: Pascal consumer GPUs have slow fp16, so cache data as float16 but compute in float32. **The first package measures the real epoch time and reports it.**
- **M1-tiny (debug only):** 32 channels and 3 blocks (dilations 1, 2, 4). Used for the overfit test and CPU runs; never for results.

**Loss: AAM-softmax (additive angular margin, the ArcFace form).** With unit embedding e and unit class vector w_j, cos(theta_j) = w_j . e. For the true class y the logit is s cos(theta_y + m), for the others s cos(theta_j), followed by ordinary cross-entropy. Intuition: the true class must win by an angular margin m, which forces tight, well-separated clusters that carry over to players the network has not seen. Defaults: scale s = 30, margin m = 0.2 reached by a linear warm-up over the first 10 epochs (starting with a large margin makes early training unstable). With few classes in the first experiments, also try m = 0.1 and 0.3 (a small, written-down grid, tuned on validation only).

**Sampling and augmentation (training).**
- **Window sampling:** random 1200-tick crops from random training runs (uniform over valid positions), not a fixed grid. Crops with more than 30% masked ticks are rejected. Evaluation uses fixed windows (hop 600).
- **Player balancing:** a player's sampling probability is the same for everyone, so a 93-run player does not dominate a 20-run one. An epoch is defined as as many crops as the training set has non-overlapping windows.
- **Augmentation:** gaussian noise on continuous channels (sigma 0.02 in scaled units); random scaling of the camera-velocity channels by a factor between 0.8 and 1.25 (simulates unrecorded sensitivity and FOV; arm `sens_scale_aug`). Switched off later for ablation; off by default for the first overfit test.
- **Not in the first version:** hard-negative batches (see below), channel-group dropout, time masking, mixing runs.

**Optimization.** AdamW, learning rate 2e-3 with 1 epoch of warm-up then cosine decay, weight decay 1e-4 (not on BatchNorm and biases), batch 128, gradient clipping 5.0, up to 60 epochs, early stopping with patience 8 on validation EER. Seeds are fixed; every run folder stores the config, git commit and manifest hash.

**Validation during training (every epoch).** Embed the `val` runs of known players and the runs of `val_unknown` players (fixed windows, mean per run), build gallery centroids from the training runs, and compute (i) rank-1 on the `val` runs and (ii) EER with `val` runs as target queries and `val_unknown` runs as new-person queries. Checkpoint on lowest EER. Never touch `probe` runs or `test_unknown` players here.

**Inference.** Fixed windows, hop 600; each window embedding is L2-normalized; a run's embedding is the re-normalized mean. Multi-run queries average over runs.

**Sanity checks, in order (each must pass before the next step is trusted):**
1. Unit tests: shapes, no NaNs, masked ticks are zero, deterministic given a seed, an identical batch gives identical embeddings in eval mode.
2. **Overfit test:** 64 windows from 8 players, no augmentation, M1-tiny: training accuracy about 100% within 300 steps. If not, the model or loss is broken.
3. **Random-labels test:** same training with player labels shuffled across runs; validation EER must stay near 50%. If it drops below about 40%, something leaks identity into the input (for example a run-level shortcut).
4. **Learning curve:** training loss falls; validation rank-1 on known `val` runs is above chance (chance is 1/N_known).
5. **Collapse check:** the mean pairwise cosine between different players' embeddings stays well below 1, and embedding norms before normalization do not go to zero. Plot a 2-D projection of validation players for inspection (a picture, not a metric).
6. Only then compare with M0 on the same protocol (Gate M, 9.5).

**Later experiments, in order of cost (each is one ablation arm, written down now):**
- **Hard-negative batches (`hardneg_batches`).** Each epoch, build batches by picking a player and filling the rest of the players of the batch from that player's nearest classes (largest cosine between AAM class vectors, refreshed every epoch). The loss then sees confusable players more often. Risk: a "hard negative" can be the same person under another account, which pulls true alts apart; the suspicious-pairs audit (7.5) and the controlled alt set check this. Only after the plain model works.
- Wider or deeper TCN; different dilation schedule; attention pooling instead of mean and standard deviation.
- Longer windows (120 s) or multi-crop averaging at test time.
- Cohort score normalization (subtract a stranger-cohort mean score before the threshold) **[done: `as_norm_scores` in `openset.py`, `--as-norm` in `09_gate_m.py`]** and several prototypes per player **[done: `gallery_temporal_prototypes` in `openset.py`, `EmbeddingStore` in `prod/store.py`]**.
- Sub-center AAM; transformer encoder (M2).

### 9.2 The ablation study (the second thesis contribution)
**Question:** which parts of the gameplay differ most between players, and which are not worth using? An answer here also tells a future system what it must record.

Signal groups (channels in section 8.3, features in 8.2), with finer subgroups:

| group | subgroups |
|---|---|
| camera | velocity (d_yaw, d_pitch), acceleration, absolute pitch, camera-write rate |
| movement | speed, vertical velocity, acceleration, position-write rate |
| state | pose, held slot, perspective |
| actions | swings, item use, block progress, attack reset |
| inventory and UI | inventory events, container use, pie-chart (F3) use |
| setup | render distance |
| context | world and phase indicators |

Four kinds of ablation, each answering something different:
1. **Group-only and leave-one-group-out (retrained, 3 seeds).** *Only* shows how much a group carries alone; *without* shows what it adds beyond the rest. Both are needed: when groups are redundant, leave-one-out understates importance and group-only overstates it.
2. **Test-time perturbation (no retraining, cheap).** Zero or shuffle one channel group on the queries and measure the drop; this is permutation importance.
3. **Where in the run identity lives.** Evaluate per world (overworld, nether, End), per timeline phase, and with windows of 10, 30, 60 and 120 s; and the evidence curve of query minutes.
4. **Feature-level ranking (hand-crafted features, cheap).** The intraclass correlation (between-player over total variance, ICC) and the ANOVA F-value of each feature on training runs; list the top 20 and the bottom 20.

The result is a table: group, number of channels, change in DIR at FAR 1%, change in EER, with player-bootstrap intervals, and a verdict. **Rule written now:** a group is *worth keeping* if removing it changes DIR@1%FAR by more than its interval, or if it is above chance alone; otherwise it is a candidate to drop. The verdict is reported, not hidden, even when it is that a group does nothing.

**Budget.** Retrained arms are 7 groups times 2 (only and without) times 3 seeds, about 42 trainings plus the finer subgroups. If the measured epoch time makes that too slow on the 1050 Ti, run the subgroup ablations with M0 (minutes each), run the TCN ablations at group level with fewer seeds, and rent a GPU for the final run. Write the chosen budget down before starting.

### 9.3 Controls and shortcut arms (every final table contains these)
| arm | purpose |
|---|---|
| `random_labels` | training identities permuted; DIR near zero and EER near 50 percent, otherwise there is a bug |
| `setup_only` | render distance only: how much of the signal is just setup, which an evader can change |
| `no_setup` | everything except render distance: what survives an evader who resets settings |
| `shuffle_time` | windows shuffled in time: is temporal order used |
| `no_snap_mask` | does the isolated-snap rule matter |
| `sens_scale_aug` | training augmentation for unrecorded sensitivity and FOV |
| `sens_scale_test` | scale camera velocities of the queries by 0.5 to 2: simulates a sensitivity change by the evader |
| `same_seed` strangers | does the route leak (section 7.5) |
| `timing_only` | run length and phase timestamps: a seed and skill shortcut |
| `elo_only` | Elo (evaluation only) as the score: is it just skill |

### 9.4 Gate Q: is the idea worth building? (thresholds fixed before any result; they are my judgment, change them now or not at all)
Evaluated on M0, protocol O1 (random grouped probes), query = one full run, folds as in 7.1. With about 64 known players, chance rank-1 is about 1.6 percent; chance EER is 50 percent.

| check | pass condition |
|---|---|
| Integrity | leakage tests green; `random_labels` rank-1 below 5 percent and EER between 45 and 55 percent |
| Signal | rank-1 at least 20 percent with the lower bound of its 95 percent player-bootstrap interval at least 10 percent; EER at most 30 percent with upper bound at most 40 percent. Strong signal: rank-1 at least 50 percent and EER at most 15 percent |
| Open set | DIR at 1 percent FAR above 5 percent (a threshold exists at all) |
| Beyond setup | `full` EER at least 5 points lower than `setup_only` |
| Stability | the K folds agree: highest minus lowest EER at most 10 points |

Outcomes: pass means build M1 (S4 to S6). Signal but `setup_only` is close: continue, and the claim becomes setup plus style. Integrity fails: fix before anything else. No signal: do not build the neural model yet; check feature ICC for any informative feature, check masks and features on two players known to differ, look at R1-affected runs separately, try one small TCN, then discuss with the supervisor. A failure of hand-crafted features does not strictly prove a network would fail.

### 9.5 Gate M: does the small neural model work? (thresholds fixed before any result, in `configs/gate_m.yaml`)
Evaluated like gate Q (protocol O1, random grouped probes, same folds), for M1-small. Report M0 next to it when M0 exists.

| check | pass condition |
|---|---|
| Sanity | the overfit test and the random-labels test of 9.1b pass |
| It generalizes to new players | EER on `test_unknown` strangers at most 35% (upper bound at most 42%); DIR at 1% FAR above 5% |
| It identifies known players | rank-1 on probe runs at least 20% with the lower bound of its interval at least 10% (chance is about 1.6% with 64 players) |
| Not worse than the simple baseline | when M0 exists: M1-small EER no more than 3 points worse than M0 (a worse small model is fine, a model that loses to LDA on hand features means a problem) |
| Stable | the folds (or, in the first run, three training seeds) agree: highest minus lowest EER at most 10 points |

Outcomes: pass means scale up (wider model, more data, the arms of 9.2 and 9.3). Learns on training data (loss falls, training accuracy high) but fails the generalization row: overfitting, so strengthen augmentation and regularization, reduce width, add players. Fails the overfit test: a bug in the model, loss or data. Passes the random-labels test only barely: stop and look for a leak. Neither M0 nor M1 beats chance on strangers: there is not enough signal at this data size; see gate Q outcomes.

## 10. Implementation work packages

Size S is under a day of agent time, M about a day, L several days; build waiting is not counted. One package per agent session, tests green before moving on.

**S0 Finish the tracks (M).** Add a failing test for `projectelo.timeline.complete` (2 data values) in the position diagnostic, then fix `phases.py` (exclude the event; skip events whose data does not have 3 values) and rebuild the six failed files. Extend the build from the 20-player pool to every player with at least 3 usable runs by index count (about 1,237 files, roughly 20 minutes with one worker). Done when: builder 0.3.0 only, summarizer run, failures listed with reasons.

**S1 Manifest and truth table (M).** `data/manifest.py`, `data/anonymize.py`, `scripts/02_build_manifest.py`, `tests/test_manifest.py`. Section 4.3. Quality flags from active ticks, quit and length; print the histograms and the number of runs each candidate threshold removes (the author chooses thresholds, section 11). Done when: no UUID or nickname in the manifest or any log; the truth table exists in `data/private/`; per-filter counts and the manifest hash printed.

**S2 Roles, folds, leakage tests (M).** Tests first: `tests/test_leakage.py`, `tests/test_protocol.py`; then `data/protocol.py`, `scripts/03_make_protocol.py`. Section 7.1 and 7.2, both probe protocols. Done when: tests green on synthetic data, the deliberately leaky split fails, and the real protocol exists with per-role player and run counts printed.

**S3 Masks, features v0, baseline, gate Q (L).** `features/masks.py`, `features/handcrafted.py`, `models/lda_baseline.py`, `eval/openset.py` (gallery, scores, DIR/FAR, rank-k, EER, DET, bootstrap over players), `scripts/04_build_features.py`, `scripts/05_baseline.py`, `configs/features.yaml`, `configs/gate_q.yaml` (thresholds written before the first run). Synthetic mask tests: a portal-style snap is masked, an isolated 90-degree snap is masked, a ramped flick over three ticks is not. Metric tests on synthetic embeddings with known answers (perfect separation gives EER 0; random gives about 50). Done when: one command writes `runs/<date>/report.md` with the gate-Q verdict, all control arms, and the feature ICC ranking.

**S4 Tensors and dataset (M).** `features/tensorize.py`, `data/dataset.py`, `tests/test_dataset.py`. Section 8.3 and 9.1b. Per-run cache of raw float16 tensors (`data/tensors/<manifest_hash>/<run_id>.npz`: continuous array, categorical array, mask); a dataset class that crops random windows from training runs (balanced over players) or returns fixed windows for evaluation, fits the robust scaler on the fold's training runs only, applies augmentation on the fly. Tests: shapes; masked ticks are zero; crops with more than 30% masked ticks are rejected; no crop crosses runs; no probe or unknown-player run is reachable from the training dataset; scaling statistics from training runs only; deterministic given a seed. Done when: one epoch of batches loads in a measured time, memory use is reported, and the tests pass.

**S5 M1-small, in three steps (L).** `models/tcn.py`, `models/heads.py` (AAM), `train/train_embed.py`, `eval/embed_eval.py`, `scripts/06_train.py`, `configs/model/tcn_small.yaml`, `configs/model/tcn_tiny.yaml`, `configs/train/embed_small.yaml`, `configs/gate_m.yaml`.
- **S5a, model and loss with tests:** shapes, parameter count (about 0.23 million), receptive field equals 253 ticks, AAM loss on a toy example against a hand-computed value, determinism. Run the overfit test and the random-labels test (9.1b). Stop and report.
- **S5b, first real training:** one fold, one seed, M1-small. Report the measured epoch time and GPU memory first, then the full training curve and validation metrics. Do not tune anything except the written margin grid.
- **S5c, gate M:** evaluate on the probe runs and strangers with the open-set metrics, three seeds, player-bootstrap intervals, M0 next to it when it exists. Paste the report.
Done when: gate M verdict printed by the script from the thresholds in `configs/gate_m.yaml`.

**S6 Ablation study (L).** `eval/ablate.py`, `scripts/08_ablate.py`, `configs/ablation/*.yaml`. Section 9.2 and 9.3: the four kinds of ablation, the controls, the verdict table with intervals, and the figure.

**S7 Growing the space and extra evaluation (L).** O2 sequential enrollment (7.4) with the baseline first, then the TCN; temporal protocol, minutes-versus-evidence, per-world and per-phase results, account-sharing simulation (7.6), suspicious-pairs audit, who-is-confused-with-whom, threshold calibration, failure analysis of the worst players.

**S8 Final retrain (M).** Freeze the dataset (rebuild tracks, manifest, protocol; record hashes). Choose hyperparameters on `val_unknown` only. Rerun everything unchanged on the full data. Archive aggregate metrics only; delete throwaway models.

### Perfecting backlog (do not start before gate Q)
P1 (before any number is reported): rebuild with the final builder and pin versions; AFK and quit thresholds from histograms; dedupe by `record_sha256` and detect one recording under two accounts; run registry in every `runs/` folder; intervals everywhere; control arms in every table.
P2: root-cause the tick regressions (which stream, why; failing test first); explicit death, respawn and portal events from spawn records and world changes, then audit the snap explanation and the End vertical jumps; features v1 (flick amplitude, duration, overshoot and correction, tortuosity, item-acquisition-to-use latency); TCN improvements (balanced sampling, multi-crop averaging, margin schedule, score normalization against a cohort of strangers, several prototypes per player; a small search with a written budget); pydantic configs and one CLI per stage; caching keyed by manifest hash; README, data dictionary, model card.
P3: transformer encoder; pre-commit and a marker for tests that need real data; look for FOV or sensitivity in the record types.

## 11. Data selection and AFK filtering [todo, thresholds from histograms]
A run is usable if it has at least a minimum active duration, is not mostly AFK, and (for window-level use) a window has enough unmasked ticks. AFK players are removed; session recordings are kept, grouped by seed. Active ticks, quit-tail length and AFK share are stored in the manifest; thresholds are chosen after looking at the histograms of the whole dataset, written to `configs/data.yaml` and never changed after results are seen. Counts removed by each filter are reported.

## 12. Confounds
- **Seed and route:** every run is a different seed; absolute position and yaw are not inputs; gallery and query never share a seed; `same_seed` strangers test the remaining risk.
- **Skill:** better players share features (fast routes, efficient movement), and strangers of similar skill are harder to reject. `elo_only` and per-Elo-band results (strangers from the same band) measure it. Elo is never a model input.
- **Setup:** render distance is part of the fingerprint and an evader can change it; `setup_only` and `no_setup` quantify both sides.
- **Unrecorded hardware and settings:** sensitivity, FOV, mouse, polling rate. Augmentation and the ablations address this; they cannot remove it.
- **Label noise:** one person with two UUIDs, or one account shared by two people, turns true matches into strangers (or the reverse). The suspicious-pairs audit finds candidates.
- **Strangers are not typical evaders:** `casual` players and held-out regulars are different populations from a determined cheater; they are reported separately.
- **Masking:** the snap rule may remove real flicks; `no_snap_mask` measures this.

## 13. Tooling and reproducibility
Python with numpy, pandas, scikit-learn, PyTorch (GPU later), TensorBoard plus JSON logs. Windsurf IDE; Windows paths and multiprocessing spawn are supported (`--workers`). Seeds are set everywhere; every run folder records the git commit, manifest hash, protocol hash and builder version. Hardware: GTX 1050 Ti, 16 GB RAM (VRAM assumed 4 GB, unchecked).

Further reading (from memory; verify before citing): Deng et al. 2019, *ArcFace*; Snyder et al. 2018, *x-vectors*; Bai, Kolter and Koltun 2018, the temporal convolutional network paper; the NIST FRVT 1:N reports for the open-set identification metrics (FPIR and FNIR, which correspond to FAR and 1 minus DIR); Pfeuffer et al. 2019 and Miller et al. 2020 on identifying people from VR motion data; Geirhos et al. 2020 on shortcut learning.

## 14. Ethics and data handling
Replays are public, UUIDs are public identifiers, and the university's ethics review is done. Pseudonymization is not anonymization: a pseudonym can be linked back by anyone with the same public data, so the truth table and the salt stay in `data/private/` (gitignored), logs and the manifest contain no UUIDs or nicknames, and only aggregate metrics are published. **Dual use:** a system that links accounts by play style can also deanonymize players who want anonymity. The thesis states this, reports the false-alarm rates that matter, and recommends that any real use treat a match as evidence for human review, never as proof.

## 15. Known risks
1. Hand-crafted features may fail while a network would work (see the outcomes of gate Q).
2. Per-player runs are correlated; query-level intervals are overoptimistic, so bootstrap over players.
3. No real alt-account data yet: the scenario is simulated by held-out runs, and a real evader may change behavior; the controlled alt set will test this.
4. Unrecorded settings may drive the signal; ablations separate them.
5. Tick regressions (R1) may corrupt event timing in some runs; results are reported with and without those runs.
6. Masks may remove real behavior or keep game-applied rotations.
7. Unexplained observations (End vertical jumps, G5 order violations, R1) are masked or routed around, not understood.
8. Labels are accounts, not verified persons.
9. Dual use and re-identification (section 14).
10. Numbers from the current 20-player build are not thesis results; only S8 on the full data is.

## 16. Decisions log and open items
| item | decision |
|---|---|
| Thesis | open-set metric learning: recognize known players on other accounts, reject strangers; ablation study of what carries identity |
| Primary metric | DIR at FAR 1% and 0.1%; rank-1; EER |
| Sample unit | 60 s windows (hop 600) for the network; whole runs for hand-crafted features |
| Query | one run (about 10 min), pooled 1, 2, 5 minutes and several runs for the evidence curve |
| Protocols | O1 new account (match or reject) and O2 growing the space (both primary); temporal probes for the final report (author confirmed) |
| Folds | K = 5 over eligible players (each is `test_unknown` once) |
| Labels | one UUID per identity, except a controlled alt-account test set added later (author confirmed) |
| `min_runs` | 20, also for the final data (author confirmed) |
| Jumps | deaths, respawns, dimension changes, pearls: masked, not corrected |
| Phases | coarse from the `world` array; timeline sub-phases with a conflict flag |
| Elo | never a model input |
| Publication | aggregate metrics only |
| Compute | GTX 1050 Ti, 16 GB RAM; rent a GPU only if the measured epoch time requires it |

Open: gate-Q thresholds (author to confirm before S3); AFK and minimum-run thresholds (after histograms); controlled alt-account test set (author will provide later); the VRAM assumption; the Windsurf rules filename.

---

## Appendix A: rules for the Windsurf agent
1. Read this SPEC.md before every session; ask when it is silent instead of inventing.
2. Write tests first. Do not mark a package done with a failing test.
3. Never write real UUIDs or nicknames into the manifest, logs, reports, commit messages or anything outside `data/private/`. Only the manifest builder and the audit script may open the truth table.
4. Never put Elo, absolute position, absolute yaw or the seed into a model input.
5. Do not change `src/mcsrfp/tracks/` unless the package says so or you first add a failing test that shows a real bug; bump `BUILDER_VERSION` when behavior changes.
6. Never mix `builder_version` values in one manifest.
7. Never build splits inside training code; read roles from `data/protocol/`. An unknown-role player must never appear in training.
8. Gate-Q thresholds (9.4) and the AFK thresholds are written to config before the first result is seen and not changed afterwards.
9. Report only numbers produced by running code, with player-bootstrap intervals; say what you did not verify.
10. Seed everything; record commit, manifest hash and protocol hash in every run folder.
11. One work package per session.

## Appendix B: kickoff prompts
Each starts with: *Read SPEC.md (the sections named) and Appendix A. Write tests first. Do not change `src/mcsrfp/tracks/` except as the package says. Report only numbers you produced by running code, and say what you did not verify.* WP1 of the old spec (index schema, `io/index.py`, `--files-from`, `--workers`, 20-player pool) is done; reuse it.

**S0 (finish the tracks).**
> Read sections 3, 5, 6, 10 (S0). First add a failing test for `projectelo.timeline.complete` (2 data values) in the timeline-position diagnostic, then fix `src/mcsrfp/tracks/phases.py` (add the event to `POSITION_EXCLUDED`; skip events whose data does not have 3 values), and rebuild the six failed files (`831.rrf` to `836.rrf`). Then extend the selection from the 20-player pool to every player with at least 3 usable runs by index count, using the existing `--files-from` and `--workers`. Show me the file count and a time estimate from a 3-file timing run and wait for my go before the build. Afterwards run `scripts/00_summarize_log.py`, write the full output to a file, and show me the gate lines and the R1 numbers (which stream, how many runs, largest size).

**S1 (manifest and truth table).**
> Read sections 4.3, 10 (S1), 11. Implement the manifest, pseudonymization and the private truth table. No UUID or nickname may appear in the manifest, any log, any report or the console output. Print histograms of active ticks, quit-tail length and AFK share, and how many runs each candidate threshold would remove. Do not choose thresholds; I will. Also print the number of players with at least 3, 5, 10, 20 and 30 usable runs.

**S2 (roles, folds, leakage).**
> Read sections 7 and 10 (S2). The protocol must also support O2 (sequential enrollment, 7.4): provide the arrival order of `test_unknown` players and the enrollment and later-query run sets per player. Write `tests/test_leakage.py` and `tests/test_protocol.py` first, including a deliberately leaky split that must fail and a test that no unknown-role player appears in training. Then implement the roles and run splits (random grouped and temporal) with K = 5. Print per-role player and run counts per fold, and the number of target and stranger queries per fold.

**S3 (masks, features, baseline, gate Q).**
> Read sections 7, 8.1, 8.2, 9.1 (M0), 9.3, 9.4, 10 (S3). Write `configs/gate_q.yaml` first with the thresholds exactly as in 9.4, then the masks (with the synthetic tests), features v0, the LDA baseline, and the open-set metrics (DIR at FAR, rank-k, EER, bootstrap over players) with tests on synthetic embeddings. Run once and paste `report.md` in full. Do not tune anything after seeing the results; if a check fails, list it and stop.

**S4 (tensors and dataset).**
> Read sections 7, 8.3, 9.1b and 10 (S4). Write the dataset tests first (shapes, masked ticks zero, crops rejected above 30% masked, no probe or unknown-player run reachable from the training dataset, scaler fitted on training runs only, determinism). Then implement the per-run float16 tensor cache and the dataset class exactly as described, with balanced player sampling. Report the time to load one epoch of batches and the memory used. Do not train anything.

**S5a (model, loss, sanity tests).**
> Read sections 9.1b, 9.5 and 10 (S5, step S5a), and Appendix A. Write the tests first: output shapes, parameter count about 0.23 million, receptive field 253 ticks, the AAM loss against a hand-computed toy example, determinism in eval mode. Implement M1-tiny and M1-small and the AAM head exactly as specified; do not add features that are not listed. Run the overfit test (64 windows, 8 players, M1-tiny, no augmentation) and the random-labels test and paste both results. Stop there and wait.

**S5b (first training).**
> Read sections 7, 9.1b, 9.5 and 10 (S5, step S5b). Train M1-small on one fold, one seed, using the optimization settings of 9.1b. Before the full run, measure and report the real epoch time and GPU memory; if an epoch takes more than 5 minutes, tell me and propose a smaller epoch definition rather than changing the model. Log training loss and the per-epoch validation rank-1 and EER with TensorBoard and JSON. Do not tune anything, and do not look at the probe runs or the `test_unknown` players. Paste the training curve summary.

**S5c (gate M).**
> Read sections 7, 9.5 and 10 (S5, step S5c). Write `configs/gate_m.yaml` with the thresholds exactly as in 9.5 before evaluating. Then evaluate the trained model with the open-set metrics (DIR at FAR, rank-k, EER, bootstrap over players), three seeds, and paste the full report. If a check fails, list it and stop; do not change the model or thresholds.

**S6 to S8.**
> Read section 10 for the package, sections 7, 8.3 and 9, and Appendix A. Implement only that package, tests first, stop when its done condition is met, and say what you did not verify.
