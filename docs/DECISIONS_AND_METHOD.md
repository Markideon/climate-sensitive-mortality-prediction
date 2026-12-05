# Method and decision log

## Scope

The model target is the supplied binary field `is_climate_sensitive`. It is treated as an existing label to predict. The source and rules behind that label are not described in the supplied data dictionary; the analysis cannot independently validate the label or infer a causal relationship.

## Data boundary

Only columns physically present in the supplied `Train` and `Test` CSVs are used. The separate climate feature dictionary describes 16 additional features, but the corresponding feature observations are absent. They are not imputed, simulated, or approximated.

## Validation choice

The test split has 11 distinct location labels, and only one label overlaps training. Random row-level splitting would permit records from the same location to appear in both training and validation. The primary validation therefore uses stratified group folds keyed by `location`. The nested outer CV estimates generalization to held-out location groups; an additional group holdout is reserved before tuning for a permutation-importance diagnostic.

## Model selection

A set of fixed baselines is compared under the same grouped folds. Histogram gradient boosting is tuned using the weighted challenge score. The outer nested grouped-CV estimate is used as the primary performance estimate; the best score from the final search on all labelled data is reported only as a selection score.

## Score and output contract

The challenge page requires a binary prediction in `TargetF1` and raw class-1 probability in `TargetRAUC`, with the binary class derived from the default threshold 0.5. It weights F1 at 60% and ROC-AUC at 40%. Probability values are not rounded and the threshold is not tuned.

Source: https://zindi.world/competitions/climate-risk-health-prediction-challenge

## Data protection

Raw row-level mortality files, model binaries, and row-level prediction outputs are excluded from Git. The repository contains source code, aggregate analysis, report figures, dictionaries, and machine-readable metrics. Users must place input files locally before execution.

## Result interpretation

The weather-only AUC is close to 0.5, and the fixed model ablation shows no improvement from adding supplied weather values to non-weather predictors. This indicates weak incremental predictive value in this dataset under this model and grouped validation; it does not prove absence of climate effects. Age and calendar-year importance may reflect target construction or dataset-specific patterns.

The final full-training search evaluates 24 randomly sampled parameter configurations across 5 location-grouped folds; this score is a model-selection summary rather than a new independent validation estimate.
