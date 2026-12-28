# 🌾 CropMosaic — Crop Portfolio Optimization

A web-based crop portfolio optimization dashboard built with Flask, pandas, NumPy, and `pymoo`. It generates multi-objective crop allocations using NSGA-II and helps farmers balance profit, water use, and land area under real agricultural constraints.

## 📋 Overview

This project evaluates viable crops for a given soil and climate profile, then uses evolutionary optimization to propose three portfolio strategies:
- **Conservative (Min Water)**
- **Balanced Compromise**
- **Aggressive (Max Profit)**

It factors in:
- soil nutrients (`N`, `P`, `K`)
- temperature, humidity, pH, rainfall
- farm area, water budget, and financial budget

## ✨ Key Features

- **Flask backend** serving a single-page dashboard (`/`, `/api/optimize`, `/predict`, `/api/scenario`)
- **Random Forest yield prediction** (`scikit-learn==1.6.1`) replacing static yields in profit calculations
- **NSGA-II multi-objective optimization** via `pymoo` (maximizing profit, minimizing water under area, water, budget, and 5-crop cardinality constraints)
- **Candidate crop filtering & coverage transparency** (8 of 22 dataset crops supported, aggregate `Minor Pulses` labeling, explicit exclusion reasons)
- **Crop-wise reliability & out-of-range warnings** backed by `model/model_metadata.json`
- **Environmental What-If Scenario simulator** comparing baseline vs. modified climate/water inputs with Chart.js visualizations
- **Reproducible academic notebook** (`experiments/CropMosaic_Final.ipynb`) and verification report (`FINAL_VERIFICATION.md`)

## 🔧 Requirements

- Python 3.11 or 3.12 (required for `scikit-learn==1.6.1` compatibility with the serialized pipeline)
- `venv` or `virtualenv`
- Dependencies listed in `requirements.txt` (`Flask`, `Flask-Cors`, `numpy`, `pandas`, `pymoo`, `joblib`; `scikit-learn==1.6.1` is pinned for model compatibility)

## 📦 Installation & Setup

1. Open a terminal in the repository root (this folder is named `Crop_allocate` in the workspace):
```bash
cd Crop_allocate
```

2. Create a Python 3.12 virtual environment and install dependencies:
```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> Note: The yield pipeline is loaded once when the Flask process starts. If `model/yield_prediction_pipeline.pkl` cannot be loaded (missing file or incompatible scikit-learn version), the API will fail to start instead of falling back to static yields.

## 🚀 Running the Application & Tests

Start the Flask server:
```bash
.venv/bin/python app.py          # Windows: .venv\Scripts\python app.py
```

Open your browser at:
- `http://localhost:8000`

Run the full unit and real-model integration test suite (`21` tests):
```bash
MPLCONFIGDIR=/tmp/mpl .venv/bin/python -m unittest discover -s tests -v
```

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serve the web dashboard |
| `/api/optimize` | POST | Run crop portfolio optimization (returns a frontend-friendly `portfolios` map plus prediction metadata) |
| `/predict` | POST | Run ML yield prediction and crop portfolio optimization (returns the same core result under `strategies`) |
| `/api/scenario` | POST | Independently optimize baseline and changed environmental inputs, then compare them |

`/api/optimize` and `/predict` use the same optimization pipeline and validation rules; they mainly differ in response shape for the dashboard vs. programmatic use.

### Example request
```bash
curl -X POST http://localhost:8000/api/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "N": 45,
    "P": 40,
    "K": 35,
    "temperature": 26.5,
    "humidity": 70,
    "ph": 6.5,
    "rainfall": 110,
    "farm_area": 10,
    "water_limit": 75000,
    "budget": 500000
  }'
```

## 📁 Project Structure

```
Crop_allocate/                  # Workspace/repo root
├── app.py                      # Flask API and optimization server
├── index.html                  # Frontend dashboard (Chart.js)
├── portfolio_optimization.py   # NSGA-II crop portfolio problem definition
├── ml/
│   └── yield_prediction.py     # Random Forest inference, reliability, and range checks
├── model/
│   ├── yield_prediction_pipeline.pkl
│   ├── model_metadata.json
│   └── feature_columns.json
├── tests/                      # Unit and real-model integration tests
├── experiments/
│   └── CropMosaic_Final.ipynb  # Executed Colab notebook (outputs preserved)
├── Crop_recommendation.csv     # Agronomic dataset used for candidate filtering
├── requirements.txt            # Python dependencies (scikit-learn pinned)
├── FINAL_VERIFICATION.md       # Measured test results and verification report
├── mermaid.js                  # Mermaid diagram source for system architecture
├── favicon.png                 # Dashboard favicon
├── pareto_frontier_metrics.png # Pareto/frontier visualization artifact
├── package-lock.json           # Lockfile present in repo (frontend is otherwise static)
├── GA.py                       # Legacy PyGAD/LinearRegression script (unused by web app)
└── README.md                   # This file
```

Local/generated folders such as `.venv/` and `__pycache__/` may also exist but are not source assets.

## 🧭 How to Use

1. Enter values for soil nutrients, climate, and resource constraints.
2. Click **Run Optimization Search**.
3. Review the recommended portfolios and crop allocations.
4. Use the preset buttons for quick arid, tropical, or temperate scenarios.
5. (Optional) Use the **Environmental What-If Scenario** panel to compare baseline vs. modified rainfall/temperature/humidity/water inputs.

## 🛠️ Notes, Model Performance & Limitations

- **NSGA-II Configuration (`app.py` / `portfolio_optimization.py`):** `pop_size=80`, `n_gen=150`, `FloatRandomSampling()`, `SBX(prob=0.9, eta=15)`, `PolynomialMutation(prob=1/n_var, eta=20)`, `eliminate_duplicates=True`, `seed=42`, `max_crops=5`. Objectives minimize `-total_profit` and `total_water`. Constraints enforce `total_water <= water_limit` and `total_cost <= budget`; allocations are also repaired/normalized so the portfolio uses at most 5 crops and `sum(land_fractions) <= 1.0`.
- **Yield Model (`model/yield_prediction_pipeline.pkl`):** `RandomForestRegressor` (`n_estimators=100`, `max_depth=15`, `min_samples_leaf=2`, `random_state=42`) with `OneHotEncoder` on `Crop` and `Season` (`scikit-learn==1.6.1`).
  - **2013–2014 Validation:** MAE `496.91 kg/ha`, RMSE `843.68 kg/ha`, R² `0.7734`.
  - **2015–2017 Held-out Test:** MAE `542.99 kg/ha`, RMSE `966.59 kg/ha`, R² `0.7022`.
- **Crop Coverage & Aggregate Categories:** Out of 22 crops in `Crop_recommendation.csv`, **8** are supported by both the ML model and `CROP_AGRONOMIC_DATA` (`blackgram`, `chickpea`, `cotton`, `lentil`, `maize`, `mungbean`, `pigeonpeas`, `rice`). `blackgram`, `lentil`, and `mungbean` map to the aggregate `Minor Pulses` category and therefore share the same predicted yield for a given environment. The remaining 14 crops are excluded with explicit reasons.
- **Units:** ML yield is predicted in `kg/ha` and converted to `tonnes/ha` (`/ 1000.0`) before multiplying by crop prices (`INR/MT`). Cultivation costs (`INR/ha`) and water requirements (`m³/ha`) are static regional estimates from `CROP_AGRONOMIC_DATA`.
- **Reliability & Range Warnings:** `feature_ranges` (1981–2012 training min/max), `crop_validation_metrics` (21 crops from the 2015–2017 held-out test split), and `minimum_crop_validation_observations: 30` are populated in `model/model_metadata.json`, activating `input_range_warnings()` and `crop_reliability()` (`<=20%`, `20–50%`, `>50%` relative-MAE bands).
- **What-If Scenarios:** `/api/scenario` independently re-optimizes baseline and modified inputs (`rainfall`, `temperature`, `humidity`, `water_limit`/`water_availability`) without mutating shared state. Model-based estimates do not constitute real-world agricultural validation.
- **Runtime behavior:** The model is loaded once at process startup (no request-time reload or static-yield fallback). If `Crop_recommendation.csv` is missing, the app still starts with a synthetic fallback for candidate filtering, but suitability results are less realistic.
- **Legacy Code:** `GA.py` is an older PyGAD + LinearRegression prototype retained for reference only and is not used by the Flask application.

### Scenario request

```json
{
  "baseline": {
    "N": 45, "P": 40, "K": 35,
    "temperature": 26.5, "humidity": 70, "ph": 6.5, "rainfall": 110,
    "farm_area": 10, "water_limit": 75000, "budget": 500000
  },
  "scenario": {
    "rainfall": 220,
    "temperature": 28,
    "water_limit": 90000
  }
}
```

`scenario` accepts one or more overrides from `rainfall`, `temperature`, `humidity`, and `water_limit` (also accepted as `water_availability`). The baseline and modified estimates are run independently; scenario changes do not mutate global inputs or agronomic data.

## 🧪 Troubleshooting

- If the app fails to start, confirm the virtual environment is activated.
- If `Crop_recommendation.csv` is missing, the app still runs with fallback data, but crop filtering may be less realistic.
- To change the port, edit the last line in `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=8000)
```

## 🚀 Future Improvements

- Expand ML crop coverage and per-crop agronomic cost/water data beyond the 8 currently intersecting crops
- Add persistence for saved portfolio scenarios and exported reports
- Connect dynamic regional market price and input cost feeds instead of static `CROP_AGRONOMIC_DATA` averages

## 🎓 Technologies Used

- **Backend:** Python 3.12, Flask, Flask-CORS
- **ML / Yield Prediction:** scikit-learn 1.6.1 (`RandomForestRegressor` pipeline), joblib
- **Multi-Objective Optimization:** `pymoo` (NSGA-II)
- **Data Processing:** NumPy, Pandas
- **Frontend:** HTML5, CSS3, JavaScript (Vanilla), Chart.js

## 📄 License

Open source project for agricultural technology

## 👨‍💻 Author

Created as an intelligent crop recommendation system

---

**For questions or issues, check the API endpoints or review the code comments in `app.py`**
