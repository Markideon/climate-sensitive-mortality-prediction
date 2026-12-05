# Results, conclusions and recommendations

## 1. Scope and evaluation design

This project predicts the supplied binary field `is_climate_sensitive`. The supplied data dictionary defines the values but does not document how the labels were assigned. The model therefore predicts an existing dataset label; it does not establish climate causation for any individual death.

The labelled training file contains 3,146 records; the test file contains 1,030 records. Training includes 39 distinct location names and test includes 11. Only one test location name occurs in training. Random row-level validation would allow same-location records to cross the validation boundary, so the primary assessment is nested location-grouped cross-validation.

The outer assessment uses five stratified group folds grouped by `location`; each outer training partition performs three-fold grouped hyperparameter search. The challenge metric is:

```
0.60 × F1-score (probability threshold fixed at 0.5)
+ 0.40 × ROC-AUC
```

The independent test labels were not supplied, so no test-set metric is available.

## 2. Target distribution

| Label | Meaning in supplied dictionary | Records | Percentage |
|---:|---|---:|---:|
| 0 | Not climate-sensitive | 1,099 | 34.93% |
| 1 | Climate-sensitive | 2,047 | 65.07% |
| | **Total** | **3,146** | **100.00%** |

The class ratio is approximately 1.86:1. Accuracy alone is not sufficient; evaluation includes F1, ROC-AUC, average precision, balanced accuracy, precision and recall.

## 3. Fixed model comparison

The models were compared under grouped location folds. Scores below are mean fold estimates from the fixed model-comparison experiment; they should not be conflated with the nested tuned-HistGradientBoosting estimate in Section 4.

| Model | Weighted score | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|
| Gradient Boosting | 0.8107 | 0.8082 | 0.8144 | 0.8887 |
| HistGradientBoosting (baseline configuration) | 0.8041 | 0.7999 | 0.8105 | 0.8920 |
| Random Forest | 0.7968 | 0.7851 | 0.8143 | 0.8895 |
| Extra Trees | 0.7886 | 0.7775 | 0.8053 | 0.8838 |
| Logistic Regression | 0.7707 | 0.7582 | 0.7893 | 0.8698 |
| Dummy Prior | 0.6730 | 0.7883 | 0.5000 | 0.6507 |

The dummy baseline illustrates why the weighted challenge metric and ROC-AUC are useful alongside F1: a majority-class prediction can obtain a superficially high F1 under class imbalance while having no ranking discrimination (AUC = 0.5).

## 4. Nested grouped-CV result for the tuned model

The selected HistGradientBoosting pipeline was tuned within the outer training folds and scored on outer held-out location groups.

| Metric | Mean across outer folds | Fold standard deviation |
|---|---:|---:|
| F1 at fixed 0.5 threshold | 0.8121 | 0.0104 |
| ROC-AUC | 0.8211 | 0.0111 |
| Weighted challenge score | **0.8157** | 0.0104 |
| Average precision | 0.8952 | 0.0092 |
| Balanced accuracy | 0.7042 | 0.0172 |
| Precision | 0.7832 | 0.0110 |
| Recall | 0.8435 | 0.0201 |

The separate final grouped hyperparameter search over all labelled training data evaluated 24 parameter configurations and obtained a best grouped-CV selection score of 0.8183. This is a model-selection score, not an independent performance estimate.

A separately reserved location holdout used 31 locations for fitting/tuning and eight locations for evaluation (453 held-out records). It returned F1 0.7947, ROC-AUC 0.8147 and weighted score 0.8027. Its confusion matrix was TN=89, FP=67, FN=57, TP=240. This is a diagnostic on a single location split; nested grouped CV remains the primary summary.

## 5. Climate-specific analysis and feature ablation

The highest ROC-AUC among the tested climate-only classifiers was 0.5547 (HistGradientBoosting). Random Forest achieved 0.5451 and Logistic Regression 0.4986.

A fixed-configuration feature-set ablation used identical grouped folds:

| Feature set | Features | Weighted challenge score |
|---|---:|---:|
| Demographic and calendar | 8 | 0.8167 |
| Non-weather predictors | 10 | 0.8165 |
| All supplied predictors | 17 | 0.8147 |
| Weather and season only | 11 | 0.6803 |

The supplied record-level weather fields do not show incremental predictive improvement when added to the compared non-weather predictors in this experiment. The weather-only models also have weak discrimination. These are predictive results for the supplied labels and available fields; they do **not** establish that climate has no influence on mortality.

The independent held-out-location permutation-importance diagnostic identified age and calendar year as the strongest predictors. This could reflect the process used to create the labels, differences in collection periods, or dataset-specific association. The target-generation process is unknown, so these importances must not be read as causal effects.

## 6. Geographic generalisation

Only one of 11 test location names appears in training. Ten test location names are not seen in training. In addition, 177 test rows have latitude values outside the training latitude range and 61 test rows have longitude values outside the training longitude range. These are covariate-shift signals relevant to generalisation; the coordinates remain within valid global latitude/longitude limits.

Location-grouped validation is therefore more appropriate than random row splitting for the supplied setting. It does not fully reproduce the test geography, and the model's performance on the actual unlabelled test locations cannot be measured without labels.

## 7. Test prediction file

The locally generated prediction output has 1,030 rows and the required columns:

- `ID`: original test identifier, preserved in original order.
- `TargetF1`: binary prediction from the fixed 0.5 threshold.
- `TargetRAUC`: unrounded class-1 probability.

All generated probabilities were checked to be finite and within [0, 1], and the binary values were checked against the fixed threshold. The actual row-level output is kept outside this public repository because it is derived from sensitive mortality records. No test labels were provided, so its accuracy is unknown.

The challenge page lists a closing date of 18 October 2026; that date had passed by the project date of 5 December 2026. This project prepares the required prediction file format and does not claim that a leaderboard submission was made.

## 8. Conclusions

1. A reproducible classifier of the supplied `is_climate_sensitive` label was developed and assessed using location-grouped validation.
2. The tuned model achieved a nested location-grouped mean weighted score of 0.8157, with mean F1 0.8121 and mean ROC-AUC 0.8211.
3. The supplied temperature and precipitation features show weak standalone discrimination and no incremental improvement in the fixed ablation experiment.
4. Age and calendar year carry more predictive signal than the supplied weather measurements in this dataset; that result may be influenced by the undocumented target-generation process.
5. Ten of eleven test locations are unseen by name in training, and test coordinates include values outside the training coordinate ranges. Geographic transfer remains a material limitation.
6. The model predicts the supplied label. It does not demonstrate climate causation, independently validate the label, or quantify an individual's mortality risk.

## 9. Recommendations

- Obtain and document the exact clinical/epidemiological rules and source used to assign `is_climate_sensitive`.
- Verify mortality data provenance, climate-data provenance, date matching, spatial matching and measurement units.
- Obtain the observations for the 16 additional rainfall, rolling-temperature, hot-day, vegetation and terrain variables in the separate feature dictionary before using them.
- Conduct external or spatially blocked validation on geographically representative held-out locations.
- Investigate whether age and calendar-year patterns are part of target construction or reflect data-collection changes.
- Assess probability calibration using a suitable held-out dataset if probabilities will be interpreted.
- Do not use the predictions as clinical advice, individual mortality-risk estimates or causal evidence for policy action.
