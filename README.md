# CS210 Final Project

## Overview

This project builds a traffic crash data pipeline that:
- cleans and merges the main datasets,
- adds data of municipal socioeconomic values via Census,
- builds a binary classification dataset,
- trains an XGBoost model and outputs evaluations + diagnostic plots,
- makes a dashboard for model diagnostics and prediction.

The code is organized in main scripts plus data files:
- `dataset.py`: data preparation, feature aggregation, and socioeconomic mapping.
- `main.py`: modeling pipeline with preprocessing, training, evaluation, plotting, and inference helpers.
- `dashboard.py`: Streamlit dashboard with metrics/plots plus an interactive prediction calculator.
- `fetch_socioeconomic_municipality.py`: helper to query Census ACS and normalize place/county names.
- `inspect_fips.py`: quick check of `cs_fips` values in the final dataset.

## Data Workflow

1. Run `python main.py`.
2. `main.py` calls `load_cleaned_dataset()`.
3. `load_cleaned_dataset()` calls `ensure_cleaned_dataset()`.
4. `ensure_cleaned_dataset()` checks for `model_dataset.csv`.
   - If `model_dataset.csv` does not exist, importing `dataset.py` executes the dataset construction pipeline.
5. `dataset.py` loads the raw source files from `Data/` and converts `.xlsx` files to `.csv` if needed.
6. It normalizes column names, parses crash times, and derives fields like `hour`, `is_night`, and `is_weekend`.
7. It aggregates `vehicles` by `accident_id` to compute `num_vehicles`, `motorcycles_present`, `trucks_present`, and total `fatalities_onboard`.
8. It aggregates `people` by `accident_id` to compute `num_people`, `mean_age`, `young_driver_present`, `seatbelt_rate`, and `alcohol_involved`.
9. It merges crash, vehicle, and person aggregates into a single dataset and creates the target label `fatal_crash` when `fatalities_onboard > 0`.
10. It fills missing defaults for vehicle/person aggregate fields and attempts socioeconomic enrichment by matching normalized municipality+county names.
11. It writes `Data/municipality_match_map.csv` for mapping diagnostics.
12. It drops `accident_id` and writes the final cleaned dataset as `model_dataset.csv`.

## Model workflow

1. `main.py` loads `model_dataset.csv`.
2. `transform_for_classifier(df, numeric_medians=None)` builds features:
   - extracts `month`, `weekday`, and `is_weekend` from `month_of_date`
   - fills/parses `hour` and derives `is_night` when missing
   - drops unused columns such as raw location text, matching metadata, and `fatalities_onboard`
   - imputes numeric missing values with medians (computed during training or supplied for inference)
   - one-hot encodes the categorical fields `road_system`, `road_characteristics`, `weather_conditions`, and `light_conditions`
3. `preprocess_for_classifier()` defines `y = fatal_crash` and returns `(X, y, numeric_medians)`.
4. `fit_and_evaluate_classifier()` trains an `XGBClassifier` on an 80/20 train/test split with `stratify=y` and returns a `ClassifierEvaluation` object.
5. `predict_fatal_crash()` performs one-row prediction by:
   - transforming the row with training medians,
   - aligning columns to `model.feature_names_in_` with `fill_value=0`,
   - returning `(predicted_class, probability_of_fatal)`.
6. `train_binary_classifier()` prints:
   - prepared feature shape
   - target distribution
   - classification report on the test set
   - top 20 feature importances
7. It generates plot files in `plots/`:
   - `plots/target_distribution.png`
   - `plots/feature_importance.png`
   - `plots/shap_summary.png` (if `shap` is installed and works)
   - `plots/correlation_heatmap.png`
   - `plots/pairplot_top_features.png`

## Dashboard Workflow

`dashboard.py` provides five tabs:

1. `Overview`: dataset size, split size, and target class balance.
2. `Performance`: classification report, confusion matrix, ROC, and PR curves.
3. `Features`: top-N XGBoost feature importances.
4. `Diagnostics (plots)`: displays static PNG outputs from `plots/`.
5. `Predict`: interactive calculator where users set the same model features and get:
   - predicted label (`fatal` / `not fatal`)
   - predicted probability `P(fatal)`
   - decision based on user-selected threshold.

## Files

- `dataset.py`: ETL and final dataset writer `model_dataset.csv`.
- `main.py`: training/evaluation pipeline, preprocessing helpers, and `predict_fatal_crash`.
- `dashboard.py`: Streamlit diagnostics and interactive prediction calculator.
- `fetch_socioeconomic_municipality.py`: normalization + Census fetch routine.
- `model_dataset.csv`: generated output dataset.
- `Data/`: raw input CSV data and supporting tables.
- `plots/`: output visual files from `main.py`.
- `requirements.txt`: Python dependencies.

## Dependencies

Install requirements:

```bash
pip install -r requirements.txt
```

## `fetch_socioeconomic_municipality.py`

Functions:
- `normalize_municipality(s)`: lowercases, strips punctuation and jurisdiction suffixes (township, city, borough, etc.).
- `normalize_county(s)`: lowercases, strips punctuation and trailing `county`.
- `fetch_places(state_fips='34', year='2020', api_key=None)`: uses `census` library to retrieve ACS 5-year place data and returns a normalized DataFrame with `median_household_income`, `poverty_rate`, `population`, and `cs_fips` when available.

## `dataset.py` workflow

1. Read source files: `crashes`, `vehicles`, `people`, and metadata files.
2. Normalize columns with `clean_columns()`.
3. Parse crash hour with `parse_hour()` and derive `is_night` / `is_weekend`.
4. Produce vehicle-level aggregates via `vehicle_features`:
   - `num_vehicles`, `motorcycles_present`, `trucks_present`, `fatalities_onboard`.
5. Produce person-level aggregates via `people_features`:
   - `num_people`, `mean_age`, `young_driver_present`, `seatbelt_rate`, `alcohol_involved`.
6. Merge everything to the `dataset` DataFrame.
7. Create target label: `fatal_crash = (fatalities_onboard > 0)`.
8. Fill basic NA defaults.
9. Add municipal socioeconomics.
10. Write `Data/municipality_match_map.csv` for mapping diagnostics.
11. Drop `accident_id` and write `model_dataset.csv`.

## `main.py` workflow

1. `ensure_cleaned_dataset()` ensures `model_dataset.csv` exists (imports `dataset.py` to generate if needed).
2. `load_cleaned_dataset()` loads the CSV.
3. `transform_for_classifier(df, numeric_medians=None)`:
   - build `month`, `weekday`, `is_weekend` from `month_of_date`.
   - parse numeric `hour`, derive `is_night`.
   - drop irrelevant columns.
   - impute numeric missing values.
   - encode categoricals (`road_system`, `road_characteristics`, `weather_conditions`, `light_conditions`) using one-hot encoding.
4. `preprocess_for_classifier(df)`: define the target `y = fatal_crash`, return features and medians.
5. `fit_and_evaluate_classifier(df)`: train/evaluate `XGBClassifier` and return `ClassifierEvaluation`.
6. `predict_fatal_crash(ev, row, threshold=0.5)`: one-row prediction using model-aligned columns.
7. `train_binary_classifier(df, label)`: print metrics and generate plots.
8. `main()` runs the full pipeline.

## `dashboard.py` workflow

1. Validate `model_dataset.csv` exists.
2. Cache model training/evaluation with `_cached_evaluation`.
3. Cache reference data for defaults/options with `_cached_reference_df`.
4. Render analytics tabs and static diagnostic plots.
5. In `Predict`:
   - gather feature values from UI controls,
   - build one-row DataFrame,
   - call `predict_fatal_crash(...)`,
   - display predicted class and probability.

## Plot outputs

- `plots/target_distribution.png`
- `plots/feature_importance.png`
- `plots/shap_summary.png` 
- `plots/correlation_heatmap.png`
- `plots/pairplot_top_features.png`

## Run the project

Train and generate plots:

```bash
python main.py
```

Launch dashboard:

```bash
streamlit run dashboard.py
```
