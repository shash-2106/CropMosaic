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
pip install flask flask-cors numpy pandas pymoo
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
- The optimization engine uses `NSGA2` with 150 generations for fast results.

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
