# Data provenance and limitations

| Item | Evidence available | Treatment in this project |
|---|---|---|
| Mortality record source | Not identified in the supplied CSVs or training data dictionary | Provenance remains unverified; no claim of authenticated official mortality records |
| Record-level `avg_temperature`, `max_temperature`, `min_temperature`, `precipitation` source and units | The dictionary describes these fields but supplies no source or measurement units | Used as supplied; no unit or provenance is inferred |
| Additional climate feature definitions | Separate data dictionary defines 16 rolling rainfall, temperature, vegetation and terrain fields and identifies CHIRPS, ERA5-Land, MODIS and SRTM sources | Definitions are documented; the corresponding observation table was not supplied, so none of these variables are used |
| Target assignment | The dictionary defines `1` as climate-sensitive and `0` as not climate-sensitive | Label-generation methodology, clinical basis and label quality are not documented or independently verified |
| Test labels | No target column in the supplied Test.csv | Predictions were generated locally; test-set performance cannot be measured |
| Geographic overlap | 39 training location names, 11 test location names, one shared name | Location-grouped nested validation used; test transfer remains uncertain |
| Coordinate range | 177 test rows have latitude outside the training range; 61 have longitude outside the training range | Reported as covariate-range shift, not as invalid coordinates |
| Causal identification | No causal design, counterfactual, confounder strategy or label-assignment protocol supplied | Results are predictive associations only, not causal estimates |

## Data handling

The repository excludes original row-level mortality files, fitted model binaries and row-level predictions. These artifacts are available only in the user's local workspace. Do not commit the mortality CSVs or personal/record-level data to a public repository unless the data owner has verified the disclosure basis and publication permissions.

## Interpretive boundary

A classifier trained against `is_climate_sensitive` can estimate that supplied label. It cannot establish that climate caused an individual death. Strong model performance, feature importance, feature ablation or a correlation between weather and the supplied label does not independently validate the label or prove a causal relationship.

Before further scientific interpretation, obtain the source and assignment protocol for the target, authenticate mortality and climate data provenance, verify units and space-time matching, and obtain the missing climate feature observations.
