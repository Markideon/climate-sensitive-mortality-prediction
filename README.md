# Climate-Sensitive Mortality Prediction

**Project author:** Nickel  
**Git branch:** `nickel/climate-sensitive-mortality`  
**Project type:** End-to-end supervised machine-learning classification

## Objective

Predict the supplied binary `is_climate_sensitive` label from mortality-record attributes and the record-level weather fields included in the provided training and test CSVs. The model predicts an existing label. It does not establish that climate caused a particular death and is not a clinical or public-health decision tool.

## Expected deliverables

- A documented Jupyter notebook: `notebooks/01_end_to_end_analysis_and_modeling.ipynb`
- Reusable Python modules in `src/climate_mortality/`
- Exploratory and model-result visualisations in `reports/figures/`
- Model comparisons, feature-set ablation, nested grouped-CV results and holdout interpretation in `reports/`
- Final findings and methodological limitations in `reports/final_results.md` and `reports/data_provenance_and_limitations.md`
- Tests and a GitHub Actions test workflow

## Supplied data and boundaries

The supplied local inputs were:

| File | Contents |
|---|---|
| `Train (1).csv` | 3,146 labelled rows, 13 columns |
| `Test.csv` | 1,030 unlabelled rows, 12 predictor columns |
| `data_dictionary.csv` | Descriptions of the 13 training fields |
| `downloaded_climate_features_data_dictionary(2).csv` | Definitions of 16 additional climate/environmental features |

The labelled training data contain 2,047 class-1 records (65.07%) and 1,099 class-0 records (34.93%). The test file contains the same predictor schema without the target. The test IDs do not overlap the training IDs.

The additional climate-feature dictionary describes rainfall accumulations, rolling temperature statistics, hot-day counts, vegetation indices, elevation and slope. **The corresponding feature observation table was not supplied.** These 16 fields were not fabricated, imputed or used.

The model uses only columns physically present in both CSVs. The four supplied record-level weather fields are average temperature, maximum temperature, minimum temperature and precipitation. The source dictionary does not specify units or original provenance for these four weather variables; this repository does not infer them.

Raw mortality CSVs, fitted model binaries and row-level prediction files are intentionally excluded from this public repository. Place the original files locally at `data/raw/train.csv` and `data/raw/test.csv` before running the notebook or pipeline. See `data/raw/README.md`.

## Methodology

1. Validate the supplied schemas, identifiers, dates, numeric ranges, target labels and train/test separation.
2. Explore target balance, age/date patterns, weather distributions and location coverage.
3. Engineer temperature range, average-temperature position within the reported range, log-transformed precipitation and cyclical month/day-of-year features.
4. Compare baseline classifiers using location-grouped validation; assess weather-only predictors separately.
5. Compare demographic/calendar, non-weather and all-feature sets under the same grouped folds.
6. Estimate generalisation with nested, location-grouped cross-validation; tune the HistGradientBoosting pipeline inside each outer training fold.
7. Fit the final model using grouped cross-validation and produce the challenge-format predictions.
8. Conduct a separate held-out-location diagnostic and permutation-importance analysis.

Only 1 of the 11 test location names occurs in training. Random row-level validation could leak location-specific patterns between training and validation. The primary model estimate therefore uses five outer stratified location-grouped folds, with three inner grouped folds for hyperparameter tuning in each outer training partition.

## Evaluation definition

The challenge scoring definition is:

`0.60 × F1 (binary predictions at the fixed 0.5 threshold) + 0.40 × ROC-AUC`

The prediction file format is `ID`, `TargetF1`, `TargetRAUC`; `TargetF1` is derived using the fixed 0.5 threshold and `TargetRAUC` contains the unrounded positive-class probability. See the [challenge page](https://zindi.world/competitions/climate-risk-health-prediction-challenge). Its published closing date is 18 October 2026; this repository prepares the prediction format and does not claim a leaderboard submission.

## Key results from the supplied labelled training data

Nested location-grouped cross-validation of the selected HistGradientBoosting pipeline:

| Metric | Mean | Fold standard deviation |
|---|---:|---:|
| F1 at 0.5 | 0.8121 | 0.0104 |
| ROC-AUC | 0.8211 | 0.0111 |
| Weighted challenge score | 0.8157 | 0.0104 |
| Average precision | 0.8952 | 0.0092 |
| Balanced accuracy | 0.7042 | 0.0172 |
| Precision | 0.7832 | 0.0110 |
| Recall | 0.8435 | 0.0201 |

The grouped-CV best search score of 0.8183 is a hyperparameter-selection estimate, not an independent test score. The separate 8-location holdout diagnostic scored F1 0.7947, ROC-AUC 0.8147 and weighted score 0.8027.

Feature ablation on identical grouped folds produced weighted scores of 0.8167 for demographic/calendar features, 0.8165 for non-weather predictors and 0.8147 for all supplied predictors. The weather-and-season-only model had ROC-AUC 0.5181; the best of the separate climate-only classifiers had ROC-AUC 0.5547.

These comparisons show little incremental predictive value from the supplied weather variables under the tested models and validation setup. They do **not** prove that climate has no effect on mortality. Age and calendar year dominate the separate held-out-location permutation-importance diagnostic; this may reflect target construction or data-collection patterns and needs careful interpretation.

## Visualisations

![Training target distribution](reports/figures/target_distribution.svg)

![Location-grouped model comparison](reports/figures/model_comparison.svg)

![Feature-set ablation](reports/figures/feature_ablation.svg)

![Climate-only ROC-AUC comparison](reports/figures/climate_only_auc.svg)

![Held-out-location permutation importance](reports/figures/permutation_importance.svg)

![Training and test location coverage](reports/figures/location_coverage.svg)

## Reproduction

Use Python 3.10 or later. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
# Place train.csv and test.csv in data/raw/ before running.
python -m climate_mortality.pipeline --train data/raw/train.csv --test data/raw/test.csv --output .
pytest -q
```

Open the Jupyter notebook for the full analysis narrative, audit, engineered features, saved model-comparison tables, validation results, interpretation and submission checks. Set `REBUILD_PIPELINE = True` in its final cell, or run the pipeline command above, to rerun nested grouped validation, final grouped hyperparameter search and local test prediction generation.

## Limitations and responsible interpretation

1. The supplied dictionary defines the target but does not document how `is_climate_sensitive` was assigned. Label validity is unverified.
2. Mortality provenance and the origin/units of the supplied record-level climate measurements are not independently authenticated by the supplied files.
3. The 16 additional climate features are definitions only; their observation data were not supplied.
4. Ten of the eleven test locations are unseen by name in training, and some test coordinates fall outside training coordinate ranges.
5. Calendar year may capture changes in data collection or label assignment rather than a climate mechanism.
6. Test labels were not supplied, so test-set performance cannot be measured.
7. Predicted probabilities have not been independently calibrated.

Do not interpret these model outputs as causal attribution, individual mortality risk, clinical advice or sufficient evidence for policy action. Validate the target assignment and data provenance, obtain the missing climate observations, and conduct further geographic validation before making climate-specific claims.
