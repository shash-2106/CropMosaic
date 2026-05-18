# 🌾 Crop Recommendation System

A full-stack web application that predicts the best crop to grow based on soil nutrients, temperature, humidity, pH level, and rainfall using genetic algorithms and machine learning.

## 📋 Overview

This system analyzes soil and weather conditions to recommend the most suitable crop from five major crops: **Rice, Maize, Chickpea, Kidney Beans, and Coffee**. It combines genetic algorithm optimization with linear regression to provide intelligent crop recommendations.

## ✨ Features

- **Interactive Web Interface** - Beautiful, responsive UI with real-time sliders
- **Genetic Algorithm** - Optimizes crop conditions using PyGAD
- **Machine Learning** - Uses scikit-learn for prediction modeling
- **REST API** - Flask backend for crop predictions and data analysis
- **Data-Driven Ranges** - Sliders automatically adjust to dataset min/max values
- **Confidence Scoring** - Each prediction includes a confidence percentage
- **Cross-Platform** - Works on Windows, macOS, and Linux

## 🔧 Requirements

- Python 3.8+
- Virtual Environment (venv/virtualenv)
- Dependencies listed in installation

## 📦 Installation & Setup

### 1. **Navigate to the project directory**
```bash
cd /Users/shash/Downloads/Crop_allocate
```

### 2. **Create virtual environment** (already done, but here's how)
```bash
python3 -m venv .venv
```

### 3. **Activate virtual environment**

**On macOS/Linux:**
```bash
source .venv/bin/activate
```

**On Windows:**
```bash
.venv\Scripts\activate
```

### 4. **Install dependencies**
```bash
pip install pygad numpy pandas scikit-learn flask flask-cors
```

## 🚀 Running the Application

### **Start the Flask server:**
```bash
./.venv/bin/python app.py
```

**On Windows:**
```bash
.venv\Scripts\python app.py
```

The server will start on:
- Local: `http://localhost:8000`
- Network: `http://192.168.1.x:8000`

### **Access the application:**
1. Open your web browser
2. Navigate to `http://localhost:8000`
3. Adjust the sliders for your conditions
4. Click "🎯 Predict Crop" for recommendations

## 📁 Project Structure

```
Crop_allocate/
├── .venv/                      # Virtual environment
├── app.py                      # Flask backend API
├── index.html                  # Frontend web interface
├── GA.py                       # Original genetic algorithm script
├── Crop_recommendation.csv     # Dataset with crop conditions
└── README.md                   # This file
```

## 🎮 How to Use

1. **Set Parameters:**
   - Use sliders to input your soil nutrients (N, P, K)
   - Set environmental conditions (temperature, humidity, pH, rainfall)
   - Values automatically range from dataset min/max

2. **Get Prediction:**
   - Click "🎯 Predict Crop" button
   - System analyzes conditions and recommends crop
   - Confidence score indicates prediction reliability

3. **Reset Values:**
   - Click "↻ Reset" to return to default mean values

## 🔌 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Serves the web interface |
| `/api/predict` | POST | Predicts crop from soil/weather data |
| `/api/samples` | GET | Returns data ranges for parameters |
| `/api/crops` | GET | Lists available crops |

### Example API Request:
```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "N": 50,
    "P": 53,
    "K": 48,
    "temperature": 25.6,
    "humidity": 71.5,
    "ph": 6.5,
    "rainfall": 103.5
  }'
```

### Example Response:
```json
{
  "predicted_crop": "maize",
  "confidence": 80.79
}
```

## 📊 Prediction Algorithm

The system uses a multi-step approach:

1. **Data Loading** - Loads crop recommendation dataset with historical conditions
2. **Fitness Calculation** - Computes fitness based on nutrient deviations
3. **Genetic Algorithm** - Optimizes parameters through 500 generations
4. **Linear Regression** - Maps conditions to fitness scores
5. **Matching** - Finds closest crop match and calculates confidence

## 🧪 Testing the System

### Quick Test with cURL:
```bash
# Test with rice-like conditions
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"N": 80, "P": 45, "K": 40, "temperature": 25, "humidity": 80, "ph": 6.8, "rainfall": 150}'
```

### Check Available Data Ranges:
```bash
curl http://localhost:8000/api/samples
```

## 📈 Results Summary

The system achieves:
- **Overall Accuracy:** 93%
- **Precision:** 0.95 (macro average)
- **Recall:** 0.93 (macro average)

## 🛠️ Troubleshooting

### Port 8000 already in use
```bash
# Use a different port by editing app.py line:
app.run(debug=True, host='0.0.0.0', port=8001)
```

### Virtual environment not activating
Make sure you're in the correct directory:
```bash
cd /Users/shash/Downloads/Crop_allocate
source .venv/bin/activate
```

### Missing CSV file
Ensure `Crop_recommendation.csv` is in the project root directory

### Dependencies not installing
Try upgrading pip:
```bash
pip install --upgrade pip
pip install pygad numpy pandas scikit-learn flask flask-cors
```

## 📝 Data Format

The CSV file should contain columns:
- `N` - Nitrogen content (0-150)
- `P` - Phosphorus content (0-150)
- `K` - Potassium content (0-250)
- `temperature` - Temperature in °C (5-45)
- `humidity` - Humidity percentage (0-100)
- `ph` - pH level (3-10)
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
