# SWOT-supervised WSE ranking for river discharge estimation

Research code and study indexes for *SWOT-Supervised Water-Surface Elevation Ranking from Optical Time Series for Global River Discharge Estimation*.

The method learns within-reach water-surface elevation (WSE) ranks from optical image sequences using SWOT supervision. Predicted ranks are calibrated to long-term discharge percentiles and converted to discharge using flow-duration curves (FDCs) regionalized from river and catchment attributes. The repository contains the method implementations, suitability screening, matched representation comparison, and the study's frozen reach and observation indexes.

## Contents

- `code/`: WSE ranking, optical window inference, regionalized FDC and percentile calibration, evaluation and feature analysis.
- `run_suitability.py`, `suitability_features.py`, `rf_training.py`: final fixed-LightGBM and random-forest screening.
- `192_table1_guard75_matched_rank_aux_v1_1.py`, `193_table1_original314_matched_v1_4.py`: matched representation comparison and supporting functions.
- `data/`: source links, study identifiers, basin and fold assignments, logical WSE/T40 observation indexes, and local input schemas.
- `WORKFLOW.md`: stage-by-stage local prerequisites and outstanding reproduction constraints.
- `VALIDATION.md`: scope of verification; `SOURCE_MAP.csv`: original and distributed script hashes.

## Obtain data and set up the environment

Download source products from the providers listed in [`data/data_sources.md`](data/data_sources.md), using the study versions and their access terms. No original satellite imagery, observed WSE or discharge time series, complete feature matrices, trained weights, or per-reach predictions are redistributed. See [`data/README.md`](data/README.md) for the metadata format and limitations. The logical optical indexes identify reach, product, and acquisition time; they do not guarantee unique provider granule selection. The T80 scene index and historical gauge-to-reach crosswalk are not distributed.

Install the dependencies appropriate to your local environment. Use a compatible PyTorch/CUDA installation for GPU training and inference. The package list is a dependency guide, not a fully locked cross-platform training environment. The `terratorch` import in the historical model file is optional and is needed only for its alternative backbone mode, not the paper's CNN mode.

```bash
python -m pip install -r requirements.txt
python verify_release.py
```

`verify_release.py` uses the Python standard library only. It checks source hashes, manifest schemas, population sizes, uniqueness and fold consistency; it does not train any model or contact a data service. For a list of stage-specific prerequisites, see [`WORKFLOW.md`](WORKFLOW.md). Historical scripts retain their original intermediate-table and model contracts; some exact-input reconstruction steps and the 165c2a geometry helper are not included. Do not treat this release as an independently verified one-command reproduction from downloaded raw data.

## Suitability evaluation

Prepare the five local tables described in `data/suitability_input_schema.json` under `<local_project>/inputs/`. These contain derived features and evaluation labels, not direct provider downloads. The ordered feature lists are in `data/suitability_feature_order.csv`.

```bash
python run_suitability.py --root /path/to/local_project --mode preflight
python run_suitability.py --root /path/to/local_project --mode full
```

The default full mode refits the original RF classifiers, then runs the fixed LightGBM screening and train-fold gate selection. The optional `--frozen-rf` mode uses locally archived original 186 inner and outer probabilities and the replay audit (not distributed). That mode was reproduced against the authors' frozen inputs. The full RF-refit path has not completed end-to-end parity testing. The historical 190 comparator is no longer required. Screening is retrospective grouped cross-validation, not an independent external test. The evaluation manifest includes 1,779 WSE reaches and 1,686 Q reaches; one invalid Q metric row is excluded in the classifier evaluation.

## Verification and data access

Nine data-free numerical self-tests and the metadata integrity check pass. The retained screening implementation has reproduced the reported 30% retention results using the original frozen RF probabilities. Other model fits and the end-to-end pipeline have not been rerun in a clean workspace. See `VALIDATION.md` for details. Original model/data hashes remain in the historical scripts to prevent silent replacement of inputs.

The code and indexes do not grant additional rights to third-party data. Obtain restricted records from their original providers under applicable terms. The authors should confirm the code license, exact historical discharge archive access, and any request-based access to derived research materials before public release.
