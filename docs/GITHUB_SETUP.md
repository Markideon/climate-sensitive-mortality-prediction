# GitHub repository and branch

## Destination and status

- Repository: https://github.com/Markideon/climate-sensitive-mortality-prediction
- Default branch: `main`
- Project branch: `nickel/climate-sensitive-mortality`
- Project author display name: `Nickel`

The project branch is maintained separately from `main`. The remote branch was created from `main`; the project commit is published to the project branch only.

## Clone and inspect

```bash
git clone https://github.com/Markideon/climate-sensitive-mortality-prediction.git
cd climate-sensitive-mortality-prediction
git fetch origin
git switch --track origin/nickel/climate-sensitive-mortality
```

## Re-run locally

Place the supplied row-level source files in `data/raw/train.csv` and `data/raw/test.csv` after cloning. The repository intentionally excludes the raw data, trained model binary and row-level predictions. Install dependencies and follow the reproduction steps in the root README.

## Data protection

- `data/raw/*.csv` and `data/raw/*.parquet` are ignored.
- `models/*.joblib` and `models/*.pkl` are ignored.
- `outputs/*.csv` and `outputs/*.parquet` are ignored.
- Aggregate reports, source code, tests, reference dictionaries, the notebook and summary visualisations are included.

Do not add row-level mortality records, personal information, or fitted model artifacts trained on sensitive individual-level records to this public repository without a verified publication basis.
