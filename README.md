# Manifold-Gated Transformer for Solar Flare Forecasting

Code, trained models, and the t-SNE manifold for 24-hour forecasting of ≥M-class
solar flares from SDO/HMI SHARP vector magnetograms.

The framework combines a cycle-stratified, active-region-disjoint evaluation
protocol with physics-informed feature engineering, t-SNE manifold gating of
easy negatives, a 7-seed Transformer ensemble, and isotonic probability
calibration. It operates as a public forecasting service that updates every
five minutes.

**Reference:** Jiang, J. & Li, G. *Solar flare forecasting with a manifold-gated
Transformer.* (manuscript under review)

---

## Repository contents

```
pipeline/
  Stratified_Cycle_NoMTL.ipynb    Full training pipeline (data loading, labelling,
                                  feature engineering, split, t-SNE manifold,
                                  gating, Transformer training, calibration)
data/
  sharp_bulk_download.ipynb       Historical bulk retrieval of the training corpus
                                  (cell 7 — see "Data" below)
  sharp_download.py               Operational incremental retrieval used by the
                                  live service (hmi.sharp_cea_720s_nrt, 4-day backfill)
  Downloadflareevent.ipynb        NOAA GOES X-ray flare catalogue retrieval
artifacts/
  K_3000/                         Main configuration (K = 3000)
  BASELINE_no_gating/             Ablation: no manifold gating
  mapper_A.keras                  Learned MLP projector into the t-SNE space
  tsne_3d_pipeA.npy               3-D t-SNE embedding of the training set
  tsne_labels_pipeA.npy           Labels for the embedded training samples
  split_info.json                 Active-region counts per partition per cycle
  top_35_features.{csv,json}      The 35 RF-selected input features
  results_calibrated.csv          Calibrated test-set metrics, full K scan
serving/
  flask_api.py                    REST API + web backend (production server)
  ptah_realtime_predict.py        Self-contained realtime inference module
  Web_model_NoMTL.ipynb           Deployment notebook
```

### `artifacts/K_3000/`

| File | Contents |
|---|---|
| `seed_{42,123,456,789,1000,2024,31415}.weights.h5` | The 7-seed ensemble weights |
| `best_model.keras` | Single best model from the hyperparameter search |
| `isotonic_regressor.pkl` | Isotonic calibrator, fitted on the validation set |
| `scaler.pkl`, `scaler_A.pkl` | Feature scalers (model input, t-SNE projector input) |
| `selected_features.json` | The 35 selected features (same as `artifacts/top_35_features.json`) |
| `best_hp.json` | Winning hyperparameter configuration |
| `results.json` | Raw (uncalibrated) test metrics and gating statistics |
| `predictions.npz`, `predictions_calibrated.npz` | Full test-set predictions |

---

## Environment

```bash
pip install -r requirements.txt
```

Notably: `tensorflow`, `keras-tuner`, `openTSNE`, `scikit-learn`.
GPU training was performed on a single NVIDIA RTX 4090; inference runs on CPU.

> Versions in `requirements.txt` are lower bounds, not a lockfile. See the note
> at the top of that file — for exact reproduction of the published numbers,
> use the shipped `artifacts/` rather than re-training.

---

## Data

Raw inputs are public and are **not** redistributed here.

| Source | Product | Access |
|---|---|---|
| SDO/HMI | SHARP CEA vector magnetograms, `hmi.sharp_cea_720s_nrt` | [JSOC, Stanford](http://jsoc.stanford.edu/) |
| SDO/HMI | Lorentz-force parameters, `cgem.Lorentz` (retrieved alongside SHARP) | [JSOC, Stanford](http://jsoc.stanford.edu/) |
| NOAA SWPC | GOES X-ray flare event list | [NCEI](https://www.ngdc.noaa.gov/stp/space-weather.html) |

Retrieval is implemented in two scripts:

- **`data/sharp_bulk_download.ipynb`** — the historical archive that produced the
  training corpus. It downloads month by month over 2010–2025 (rolling window,
  resumable, with automatic 5-day chunking when a whole month fails) and writes
  one CSV per month. **Cell 7 is the configuration that produced the corpus**;
  cells 0–3 and 6 are earlier variants (pure SHARP, or SHARP + CGEM without the
  flux-weighted coordinates) and are kept for provenance.

  Cell 7 issues two JSOC queries per month:

  | Series | Keywords | Role |
  |---|---|---|
  | `hmi.sharp_cea_720s_nrt` | 30 — the 25 SHARP parameters plus `T_REC`, `HARPNUM`, `NOAA_AR`, `LAT_FWT`, `LON_FWT` | primary |
  | `cgem.Lorentz` | `T_REC`, `HARPNUM`, `TOTFX`, `TOTFY`, `TOTFZ`, `EPSX`, `EPSY`, `EPSZ` | fallback |

  Six keywords (`TOTFX`, `TOTFY`, `TOTFZ`, `EPSX`, `EPSY`, `EPSZ`) appear in both
  series. The script intends to merge them with `suffixes=('_sharp', '_cgem')`
  and then to collapse the pairs back to the plain names, keeping the SHARP value
  where present. In practice pandas' default `_x` / `_y` suffixes were produced
  in 15 of the 186 monthly files, so that collapse step did not match and the
  suffixed columns survived — see the note under "Method" below. Output files
  are named `sharp_cgem_YYYY_MM.csv`.

- **`data/sharp_download.py`** — the operational path. Queries the JSOC AJAX
  endpoint for `hmi.sharp_cea_720s_nrt` with an explicit 30-keyword list and a
  4-day rolling backfill, keeping the live service's master CSV current.

A SHARP record is labelled positive if its active region produces an M- or
X-class flare within the following 24 hours.

**Corpus:** 2,757,814 12-minute observations of 2,373 active regions
spanning May 2010 – December 2025 (96,895 M-class and 11,404 X-class frame
labels).

---

## Method

1. **Feature engineering.** The 25 base SHARP parameters are expanded into 145
   candidates: the 25 base parameters, 100 temporal-evolution features (first and
   second differences, 6-step rolling means, 12-step rolling slopes) and 20
   physics-based features (five named dimensionless ratios in `eng_basic`, eight
   further ratios in `eng_adv`, and seven log-compressed quantities). Degree-2
   interaction-only polynomial terms bring the pool to 10,585. A Random Forest
   (50 trees, depth 10) ranks them by Gini importance on a stratified
   100,000-sample subset; the top 35 are retained.

   > **Note on the corpus.** In 15 of the 186 monthly retrieval files the six
   > Lorentz-force keywords (`TOTFX`, `TOTFY`, `TOTFZ`, `EPSX`, `EPSY`, `EPSZ`)
   > were written with pandas' default `_x` / `_y` merge suffixes instead of the
   > plain names. The pipeline reads columns by plain name, so those six
   > parameters are absent for those 15 months, and the twelve suffixed columns
   > additionally enter the candidate pool when all files are concatenated.
   > None of the 35 selected features references either the six parameters or the
   > suffixed columns, so the trained model and every reported metric are
   > unaffected.

2. **Stratified Cycle Split.** Active regions are assigned to Cycle 24 or 25 by
   their first observation year (boundary 2020-01-01), sorted chronologically
   within each cycle, and split 75 / 12.5 / 12.5. The corresponding subsets are
   merged across cycles. Partitions are active-region disjoint.

   | Partition | Cycle 24 ARs | Cycle 25 ARs | Total ARs | Frames | Positive rate |
   |---|---|---|---|---|---|
   | Train | 992 | 787 | 1,779 | 2,098,388 | 3.85% |
   | Validation | 165 | 131 | 296 | 346,269 | 5.21% |
   | Test | 166 | 132 | 298 | 313,157 | 3.02% |
   | **Total** | 1,323 | 1,050 | **2,373** | **2,757,814** | 3.93% |

3. **t-SNE manifold and gating.** Barnes-Hut t-SNE (perplexity 100) embeds the
   standardised 25-dimensional SHARP training data into 3-D. An MLP learns a
   deterministic projector into that space. Negatives whose *K* nearest
   neighbours contain no positive sample ("easy" negatives) are subsampled to
   10%; all positives and "hard" negatives are retained. The embedding uses
   only the SHARP parameters, never the label.

4. **Transformer.** Two encoder blocks, 8 attention heads, `d_model` 128,
   GELU feed-forward network, sigmoid head. Class-weighted binary
   cross-entropy (α = 0.85). Maximum Mean Discrepancy domain adaptation with
   Gaussian kernels at three bandwidths.

5. **Ensemble and adaptation.** 7 seeds (42, 123, 456, 789, 1000, 2024, 31415),
   followed by test-time entropy minimisation (5 gradient steps on LayerNorm
   parameters, learning rate 1e-4).

6. **Calibration.** Isotonic regression fitted on validation predictions and
   applied unchanged to the test set.

Selected hyperparameters: `d_model` 128, `n_heads` 8, `dropout` 0.4,
learning rate 1e-4, `l2` 0.005, `fl_alpha` 0.85, `fl_gamma` 0.0.

---

## Reproducing the published results

| Output | Source |
|---|---|
| Table 1 (main performance) | `artifacts/results_calibrated.csv`, rows `BASELINE` and `K=3000` |
| Table 2 (benchmark comparison) | compiled from the cited literature; no code required |
| Supplementary Table 1 (partition statistics) | `artifacts/split_info.json`, plus frame counts from the pipeline |
| Supplementary Table 2 (K scan) | `artifacts/results_calibrated.csv` (all 8 rows) |
| Fig. 5 (reliability diagram) | `artifacts/K_3000/predictions{,_calibrated}.npz` |
| Fig. 6 (ROC / PR, confusion matrix) | same |

Published calibrated test-set metrics:

| Configuration | TSS | HSS2 | ROC-AUC | PR-AUC | BSS | Threshold |
|---|---|---|---|---|---|---|
| BASELINE (no gating) | 0.757 | 0.245 | 0.945 | 0.383 | +0.242 | 0.081 |
| **K = 3000** | **0.732** | **0.298** | **0.945** | **0.376** | **+0.241** | **0.079** |

### Running the pipeline

`pipeline/Stratified_Cycle_NoMTL.ipynb` is the working notebook, kept in the
order it was executed. Cell map:

| Cell | Purpose | Writes to |
|---|---|---|
| 0 | Full training pipeline (train + K scan) | `v12_Stratified_Cycle_NoMTL/` |
| 1 | Re-evaluation of a completed run | `v12_Stratified_Cycle_NoMTL/` |
| 2–3 | Isotonic calibration of ensemble predictions | `v12_Stratified_Cycle_NoMTL/` |
| 4 | **Full training pipeline — the configuration used for the paper** | `v12_Stratified_Cycle_NoMTL_1/` |
| 5 | (markdown) | — |
| 6–9 | Donahue-style random-split controlled comparison | `v12_Donahue_Split/` |

Only **cell 4** corresponds to the released `artifacts/`. Cells 0 and 4 are the
same code with different output directories; cell 4 is the later run.

Set `ROOT_DIR`, `CSV_DIR`, and `FLARE_FILE` at the top of the cell to your own
paths before running. `K_CANDIDATES` is shipped as the full seven-value list so
that Supplementary Table 2 is reproducible; set it to `[3000]` for a single
configuration if you only need the main result.

> **Note.** The notebook is research code and assumes the SHARP archive has
> already been retrieved into `CSV_DIR` as one CSV per period, with a
> `NOAA_AR` column and a `T_REC` timestamp column. Retrieval for the live
> system is in `data/sharp_download.py`.

---

## Operational deployment

`serving/` contains the production system that runs at Macau University of
Science and Technology:

- `ptah_realtime_predict.py` — loads an artifact bundle (weights, scalers,
  manifold, calibrator), polls JSOC every 5 minutes via the `drms` client,
  engineers features, routes frames through the t-SNE pre-filter, and returns
  calibrated probabilities.
- `flask_api.py` — REST API and web backend, serving the public interface.
- `Web_model_NoMTL.ipynb` — deployment notebook.

The two-stage decision routes the 36.65% of frames that fall in the safe zone
of the trained manifold directly to the lowest risk tier; the remainder pass
through the Transformer ensemble and the isotonic calibrator. Calibrated
probabilities are mapped to four operational tiers (LOW: <0.079,
MEDIUM: 0.079–0.150, HIGH: 0.150–0.300, CRITICAL: ≥0.300).

Public service: <https://swf.must.edu.mo>

The web frontend is gated by a shared access token that `flask_api.py` reads
from the `SWF_ACCESS_TOKEN` environment variable — no credential is stored in
this repository. Export it before launching:

```bash
export SWF_ACCESS_TOKEN='...'
python flask_api.py
```

Requests from outside localhost are refused when the variable is unset
(fail closed).

---

## Citation

```bibtex
@article{JiangLi2026ManifoldGated,
  title   = {Solar flare forecasting with a manifold-gated Transformer},
  author  = {Jiang, Junshen and Li, Gang},
  year    = {2026},
  note    = {manuscript under review}
}
```

Please also acknowledge the original data providers (SDO/HMI, JSOC Stanford)
and NOAA SWPC.

---

## License

MIT — see [LICENSE](LICENSE).

## Contact

Junshen Jiang, Macau University of Science and Technology —
jiangjunshen099@gmail.com
