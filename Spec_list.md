# Implementation Status — SPEC v2.0

See `SPEC.md` for the authoritative specification and `mcsrfp_tracks_v1.4/FINDINGS.md` for detailed metrics and logs.

- [x] S0 full track build: builder `0.3.0`, `projectelo.timeline.complete` fix in `phases.py`, G2/G3 pass, G4/G5/Y1/R1 findings logged.
- [x] S1 manifest + private truth table (`data/manifest.parquet`, `data/private/truth_table.parquet`); thresholds applied (`min_active_ticks: 3000`, `max_afk_share: 0.5`, `keep_quit_runs: true`, `min_runs: 20`). Currently grown to 25,581 runs / 683 players (`1afc4087ad26`).
- [x] S2 grouped + temporal K=5 protocols (`data/protocol/{grouped,temporal}/`); seed-group atomicity enforced; leakage tests green.
- [x] S3 masks + features v0 (223 cols) + LDA baseline + Gate Q (`runs/2026-11-15-gateq`): all checks PASS except DIR@1%FAR fold 0 (`4.1% < 5%`) — reported, not tuned.
- [x] S4 float16 tensor cache (`data/tensors/<manifest_hash12>/`) + `WindowDataset` + `RobustScaler`.
- [x] S5a M1-tiny/small + AAM head + unit tests; overfit PASS (acc `1.0` by ~step 50); random-labels PASS (EER `0.693`, no leak).
- [x] S5b M1-small CUDA training (`torch 2.6.0+cu124`, GTX 1050 Ti): 30 epochs, best val EER `0.0053`–`0.0099`, val rank-1 `0.995`–`1.0`.
- [x] S5c Gate M evaluation tooling (`configs/gate_m.yaml`, `src/mcsrfp/eval/embed_eval.py`, `scripts/09_gate_m.py`, `tests/test_embed_eval.py`); 103 tests green.
- [x] S5c Gate M 3-seed evaluation run (`cb2e7b077b91`, 33,493 runs, 244 known players): **PASS** on all 5 checks (rank-1 99.61–99.63%, stranger EER 3.46–4.73%, DIR@1%FAR 50.9–81.4%, spread 1.27 pts).
- [x] S6 ablation & controls tooling (`configs/ablation/s6_budget.yaml`, `src/mcsrfp/eval/ablate.py`, `scripts/10_ablate.py` incl. 23-channel `--mode channels`, `tests/test_ablate.py`, `--keep-groups`/`--drop-groups`/`--no-aug`/`--tag` in `08_train.py`); 113 tests green.
- [x] S6 group perturbation, controls, 23-channel individual mechanics & full-dataset ICC (`cb2e7b077b91`, `s44-60ep`): `no_setup` 99.96% r1 / 0.62% EER, `sens_scale_test` 99.96% r1 / 0.67% EER, `shuffle_time` 0.44% r1; top individual channels: `d_yaw`, `d_pitch`, `look_updated`, `held_slot`, `swing`, `attackreset`, `inv_flag`, `container_open` (`piechart_flag` negligible).
- [x] S7 evaluation suite tooling (`src/mcsrfp/eval/s7_suite.py`, `scripts/11_s7_eval.py`, `tests/test_s7_suite.py`): O2 sequential enrollment, temporal/grouped eval, minutes-vs-evidence curve, account-sharing sim, suspicious-pairs audit, worst-player failure analysis; 112 tests green.
- [x] S7 grouped evaluation (`cb2e7b077b91`, `s44-60ep`): O2 growing space (244→306, 0% first-app FAR, 99.93% returning r1 at n=5, 0.0000 degradation), 10-window r1 99.96% / DIR 95.58%, account-sharing AUROC 1.0000.
- [x] S7 temporal evaluation (`cb2e7b077b91`, `s42-temporal-60ep`, 245 known, 7,248 future probes): O1 rank-1 98.74%, EER 1.78%, DIR@1%FAR 95.92%, DIR@0.1%FAR 88.60%; O2 0% first-app FAR, 99.95% returning r1 at n=10, 0.0000 DIR degradation; account-sharing AUROC 1.0000.
- [x] S8 final freeze: `cb2e7b077b91` (33,493 runs / 625 players / 340 eligible) accepted as final thesis dataset; no additional retrain required.
