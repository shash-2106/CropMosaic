# CropMosaic — Final Integration & Verification Report

## 1. Runtime & Model Verification
- **Virtual Environment:** Python `3.12.13` (`.venv`) with dependencies installed from `requirements.txt`, including `scikit-learn==1.6.1`, `pymoo==0.6.2`, `Flask==3.1.3`, `pandas==2.3.3`, `numpy==2.5.5`, and `joblib==1.6.0`.
- **Loaded ML Artifact:** `model/yield_prediction_pipeline.pkl` loads cleanly via `ml.yield_prediction.load_yield_pipeline()` without compatibility hacks.
  - Pipeline steps: `preprocessor` (`ColumnTransformer` with `OneHotEncoder` on `['Crop', 'Season']` and numeric passthrough on 7 environmental/soil features) → `regressor` (`RandomForestRegressor(n_estimators=100, max_depth=15, min_samples_leaf=2, random_state=42)`).
  - **2013–2014 Validation:** MAE `496.91 kg/ha`, RMSE `843.68 kg/ha`, R² `0.7734` (recorded in `model/model_metadata.json`).
  - **2015–2017 Held-out Test:** MAE `542.99 kg/ha`, RMSE `966.59 kg/ha`, R² `0.7022`.

## 2. Feature Inventory & Integration Status
- **API Endpoints (`app.py`):**
  - `GET /`: Serves `index.html` dashboard.
  - `POST /predict` & `POST /api/optimize`: Runs suitability filtering → Random Forest yield prediction (`kg/ha`) → `NSGA2` (`pop_size=80`, `n_gen=150`, `SBX(prob=0.9, eta=15)`, `PolynomialMutation(prob=1/n_var, eta=20)`, `max_crops=5`) → returns Conservative, Balanced, and Aggressive portfolios.
  - `POST /api/scenario`: Independently optimizes baseline and modified environmental/water overrides (`rainfall`, `temperature`, `humidity`, `water_limit`/`water_availability`) without mutating baseline state.
- **Unit & Economic Consistency:**
  - Predicted yields (`kg/ha`) are converted to `tonnes/ha` (`/ 1000.0`) before multiplying by `CROP_AGRONOMIC_DATA[crop]['price']` (`INR/MT`).
  - Cultivation costs (`INR/ha`) and water consumption (`m³/ha`) are computed per allocated hectare.
  - Scenario currency deltas in `index.html` are formatted with a `₹` prefix.
- **Crop Coverage & Scientific Integrity:**
  - **8 of 22** crops in `Crop_recommendation.csv` intersect with `CROP_ALIASES`, `SEASONS`, and `CROP_AGRONOMIC_DATA`: `blackgram`, `chickpea`, `cotton`, `lentil`, `maize`, `mungbean`, `pigeonpeas`, `rice`.
  - All 8 `(Crop, Season)` pairs exist in the trained `OneHotEncoder` categories.
  - `blackgram`, `lentil`, and `mungbean` map to the aggregate `Minor Pulses` category and are explicitly labeled as aggregate predictions in both API responses (`is_aggregate_category: true`) and the UI.
  - The 14 unsupported crops are excluded with explicit reasons and summarized in the UI.

## 3. Measured Test Results
Executed `MPLCONFIGDIR=/tmp/mpl .venv/bin/python -m unittest discover -s tests -v`:
- **Total:** `21` tests run in `3.843s` — **21 passed, 0 failed, 0 errors**.
- **Test Suites:**
  - `tests/test_yield_integration.py` (6 tests): Schema validation, missing/invalid inputs, unknown crops, negative prediction rejection.
  - `tests/test_scenario_api.py` (10 tests): Scenario isolation, strategy metric deltas, `422` infeasible scenario handling, repair/5-crop cap, metadata fallback/activation behavior.
  - `tests/test_real_model_integration.py` (5 tests, real `RandomForestRegressor` + real `NSGA2`): Verified `/predict`, `/api/optimize`, `/api/scenario`, profit objective replacement vs. static yields, `Minor Pulses` aggregate labeling, active `crop_reliability` MAE/bands, active `feature_outside_training_range` warnings, water/budget/land/5-crop invariants, `400` invalid input handling, and `422` infeasible portfolio handling.
- **Browser Smoke Test:** Flask server started on `http://localhost:8000`, but automated Chrome DevTools connection was blocked (`DevToolsActivePort` not found / remote debugging not enabled in Chrome).

## 4. Academic Reproducibility & Remaining Limitations
- **Notebook:** Executed Colab notebook preserved with outputs at `experiments/CropMosaic_Final.ipynb`.
- **Activated Metadata:** `feature_ranges` (1981–2012 training min/max) and `crop_validation_metrics` (all 21 crops, 2015–2017 held-out test split, `minimum_crop_validation_observations: 30`) are populated in `model/model_metadata.json`.
- `CROP_AGRONOMIC_DATA` prices, costs, and water requirements are static regional averages, not dynamically predicted.
- `GA.py` remains in the repository as an unused legacy script.
- Results are model-based estimates and do not represent real-world agricultural field validation.
