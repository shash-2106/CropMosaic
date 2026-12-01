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

- **Flask backend** serving a single-page dashboard
- **NSGA-II multi-objective optimization** via `pymoo`
- **Candidate crop filtering** based on local agronomic viability
- **Portfolio allocation output** with crop area breakdowns
- **Interactive browser UI** with presets and charts
- **Fallback dataset handling** when `Crop_recommendation.csv` is missing

## 🔧 Requirements

- Python 3.8+
- `venv` or `virtualenv`
- Python packages:
  - `flask`
  - `flask-cors`
  - `numpy`
  - `pandas`
  - `pymoo`
  - `joblib`
  - `scikit-learn==1.6.1`

## 📦 Installation & Setup

1. Open a terminal and navigate to the project folder:
```powershell
cd C:\Users\koppa\Downloads\CropMosaic
```

2. Create a virtual environment:
```powershell
python -m venv .venv
```

3. Activate the virtual environment:
```powershell
.venv\Scripts\activate
```

4. Install dependencies:
```powershell
pip install -r requirements.txt
```

## 🚀 Running the Application

Start the Flask server:
```powershell
.venv\Scripts\python app.py
```

Open your browser at:
- `http://localhost:8000`

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serve the web dashboard |
| `/api/optimize` | POST | Run crop portfolio optimization |
| `/predict` | POST | Run ML yield prediction and crop portfolio optimization |
| `/api/scenario` | POST | Independently optimize baseline and changed environmental inputs, then compare them |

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
CropMosaic/
├── .venv/                      # Optional virtual environment
├── app.py                      # Flask API and optimization server
├── index.html                 # Frontend dashboard
├── portfolio_optimization.py  # Custom crop portfolio problem definition
├── Crop_recommendation.csv    # Agronomic dataset used for candidate filtering
└── README.md                  # This file
```

## 🧭 How to Use

1. Enter values for soil nutrients, climate, and resource constraints.
2. Click **Run Optimization Search**.
3. Review the recommended portfolios and crop allocations.
4. Use the preset buttons for quick arid, tropical, or temperate scenarios.

## 🛠️ Notes

- `app.py` loads `Crop_recommendation.csv` if available. If the file is missing, the app builds a synthetic fallback dataset from `portfolio_optimization.py`.
- The frontend sends requests to `/api/optimize` and renders the three generated portfolios.
- The environmental scenario simulator sends the most recent baseline plus changes in rainfall, temperature, humidity, and/or available water to `/api/scenario`.
- The optimization engine uses `NSGA2` with 150 generations for fast results.
- ML yield is predicted in kg/ha and converted to tonnes/ha before multiplying by allocated hectares. The existing crop prices are INR/tonne; existing cultivation cost values are INR/ha and remain unchanged.
- Crop-wise reliability is marked "Reliability not established" unless crop-specific validation MAE, observation counts, and a minimum-observation threshold are added to `model/model_metadata.json`. Relative-error labels use <=20%, 20-50%, and >50% MAE-to-prediction bands; these are descriptive bands, not confidence levels.
- Out-of-training-range warnings require `feature_ranges` in `model/model_metadata.json`, with a `min` and `max` for each numeric feature. The supplied metadata has no such ranges, so the API and dashboard explicitly report that the check is unavailable.
- The current metadata includes one overall test MAE, but no crop-specific validation errors or per-feature training ranges. That overall test score is shown only as context and is not used as a per-crop reliability estimate.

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

## 🚀 Improvements

Potential next steps:
- add a `requirements.txt`
- expose additional API endpoints for candidate crop statistics
- enable budget and water constraint visual comparison
- add persistence for saved portfolio scenarios
- `rainfall` - Rainfall in mm (0-300)
- `label` - Crop name (rice, maize, chickpea, kidneybeans, coffee)

## 🎓 Technologies Used

- **Backend:** Python, Flask, Flask-CORS
- **ML/AI:** PyGAD (Genetic Algorithm), scikit-learn (Linear Regression)
- **Data Processing:** NumPy, Pandas
- **Frontend:** HTML5, CSS3, JavaScript (Vanilla)

## 📄 License

Open source project for agricultural technology

## 👨‍💻 Author

Created as an intelligent crop recommendation system

---

**For questions or issues, check the API endpoints or review the code comments in `app.py`**
