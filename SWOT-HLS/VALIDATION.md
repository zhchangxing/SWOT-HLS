# Validation status
- All Python sources: syntax parsed.
- Screening: completed v0.2 frozen-RF run against private inputs. Every selection mask at every retained budget matched the archived 191 run; WSE probability differences < 1e-12. At 30% retention: Q 251/505, WSE 346/534, exactly as the paper. No results_190 required by the revised entry point.
- RF refit mode: all five RF outer folds completed in a separate local attempt, but the combined run was interrupted by the execution limit during LightGBM evaluation; full refit parity is not yet certified.
- Other upstream stages: source-level path corrections only, not end-to-end tested. Historical input/checkpoint contracts remain required. 192/193 full matched-refit not rerun.
- Manifest exporter: author workstation output received and checked in v0.3. Internal counts, sequence ordering, pair timing, shared folds and evaluation membership pass. Provider identifiers are not yet resolved; no source data downloaded. See data/manifest_validation.json. No additional model training was conducted for v0.3.

## Final repository-preparation check
- 25 Python files parsed, 24 source-map hashes checked, metadata schemas, counts and folds verified with `verify_release.py`.
- Screening input preflight rerun on existing private inputs: WSE 1,779, Q 1,685, feature counts 289/285; no classifier fit.
- Nine numerical self-tests passed in the current container; no raw input data or additional scientific experiment required.
- Added four historical source scripts for retained fold-0 training provenance, static FDC regionalization, the required 164p reference chain and optical-visibility feature preparation. They are not independently validated as a complete pipeline. The original 165c2a geometry helper remains absent.
- No provider granule download or historical gauge recovery was attempted. No full model weights, raw inputs or reach-level predictions were copied into the candidate.

| Self-test | Result |
|---|---|
| `192_table1_guard75_matched_rank_aux_v1_1.py` | PASS |
| `193_table1_original314_matched_v1_4.py` | PASS |
| `code/discharge/164j_A_fivefold_HLS_to_FDC_bridge_CPU_v1_1.py` | PASS |
| `code/discharge/164p_A_frozen164j_groupout_T40_T80_Qblind_eval_v1.py` | PASS |
| `code/discharge/167e_apply_164j_T40_HGB_full1686_v1_1.py` | PASS |
| `code/discharge/168d_wse_firststage_to_q_fair_ablation_v1.py` | PASS |
| `code/global/162d_A100_history_window_pilot_v1_1.py` | PASS |
| `code/global/166g_run_existing40_frozen_optical_a100_v1.py` | PASS |
| `code/global/166h_run_frozen40_Q_allroutes_v1_3.py` | PASS |
