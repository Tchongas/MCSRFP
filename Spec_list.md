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
- [x] S6 group perturbation & controls run (`cb2e7b077b91`, seed 42): `no_setup` 99.56% r1 / 4.59% EER, `shuffle_time` 2.98% r1, `sens_scale_test` 99.59% r1 / 5.21% EER.
- [ ] S6 23-channel (`--mode channels`) & retrained arms on 60-epoch batch.
- [x] S7 evaluation suite tooling (`src/mcsrfp/eval/s7_suite.py`, `scripts/11_s7_eval.py`, `tests/test_s7_suite.py`): O2 sequential enrollment, temporal/grouped eval, minutes-vs-evidence curve, account-sharing sim, suspicious-pairs audit, worst-player failure analysis; 112 tests green.
- [ ] S7 Colab execution (grouped + temporal protocols).
- [ ] S8 final retrain on frozen full dataset.
