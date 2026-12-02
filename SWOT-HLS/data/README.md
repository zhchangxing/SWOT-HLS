# Data access and frozen study indexes

This directory contains only identifiers, fold assignments, feature definitions and input schemas. No satellite raster, observed water level or discharge value, complete training matrix, or model weight is redistributed.

| File | Content |
|---|---|
| `reach_fold_manifest.csv` | 4,554 unique reaches, 738 basin groups, fold 0–4 and study membership flags |
| `wse_observation_manifest.csv.gz` | 53,772 matched SWOT/HLS events, 2,133 reaches |
| `q_optical_manifest.csv.gz` | 73,200 logical HLS observations, 1,830 reaches, 40 per reach |
| `q_candidate_reach_fold_manifest.csv` | 2,467 Q candidate reaches before HLS/Q availability screening |
| `evaluation_reach_fold_manifest.csv` | WSE T20 and Q T40/N5 evaluation reach memberships |
| `suitability_feature_order.csv` | Ordered screening features (289 WSE and 285 Q) |
| `manifest_validation.json` | Internal integrity checks and SHA-256 digests |

## Obtaining source data

Use `data_sources.md` to obtain the original datasets. Join reach IDs to SWORD v17c for geometry. For WSE, use the SWOT RiverSP D node data and the frozen event time; the `swot_event_key` encodes reach, pass and cycle. HLS logical keys encode reach ID, product, and UTC acquisition time in Unix milliseconds. Use the product and exact time with the reach location to identify candidate granules in Earthdata or Earth Engine. Multiple overlapping tiles can have the same acquisition time; do not arbitrarily substitute the first candidate. The current indexes do not contain the original tile/granule list or complete crop/mosaic specification. They support discovery, not guaranteed pixel-identical retrieval. No T80 scene list is included. The historical gauge-to-reach mapping and exact archived discharge sources are not included; do not treat all historic records as GRDC-Caravan. Follow provider access terms. See the input schemas and code contracts for locally prepared inputs; the full raw-to-input construction workflow has not been independently validated.
