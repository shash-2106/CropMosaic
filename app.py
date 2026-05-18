from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
import warnings
import os

warnings.filterwarnings('ignore', category=UserWarning)

app = Flask(__name__, template_folder='.', static_folder='.')
CORS(app)

# Load dataset
try:
    df = pd.read_csv('Crop_recommendation.csv')
except FileNotFoundError:
    print("Error: 'Crop_recommendation.csv' not found")
    df = None

crop_names = ['rice', 'maize', 'chickpea', 'kidneybeans', 'coffee']

def calculate_fitness(row, weights, input_array):
    candidate_array = row[:3]
    deviations = np.abs(np.array(input_array) - candidate_array)
    return -np.sum(weights * deviations)

def checking(row, best_params):
    best_N, best_P, best_K, best_temp, best_hum, best_ph, best_rain = best_params
    return (best_N-row['N'])**2 + (best_P-row['P'])**2 + (best_K-row['K'])**2 + \
           (best_temp-row['temperature'])**2 + (best_hum-row['humidity'])**2 + \
           (best_ph-row['ph'])**2 + (best_rain-row['rainfall'])**2

def predict_crop(N, P, K, temperature, humidity, ph, rainfall):
    """Predict crop using genetic algorithm approach"""
    if df is None:
        return {"error": "Dataset not loaded"}
    
    input_array = np.array([N, P, K])
    initial_weights = np.array([1, 1, 1]) / 5
    
    # Calculate fitness
    df['Fitness'] = df.apply(lambda row: calculate_fitness(row.values, initial_weights, input_array), axis=1)
    
    # Try to match with crops in dataset
    best_match = None
    best_score = float('inf')
    
    # Check distance to each crop's typical conditions
    solution = np.array([N, P, K, temperature, humidity, ph, rainfall])
    
    for crop in crop_names:
        df_crop = df[df['label'] == crop]
        if len(df_crop) == 0:
            continue
        
        # Calculate average distance from crop's typical values
        typical_values = df_crop[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].mean()
        distance = np.sum((solution - typical_values.values)**2)
        
        if distance < best_score:
            best_score = distance
            best_match = crop
    
    return {
        "predicted_crop": best_match if best_match else crop_names[0],
        "confidence": round(100 - (best_score / 100), 2) if best_score != float('inf') else 0
    }

@app.route('/')
def index():
    """Serve the frontend"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for crop prediction"""
    try:
        data = request.json
        
        # Validate input
        required_fields = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400
        
        result = predict_crop(
            float(data['N']),
            float(data['P']),
            float(data['K']),
            float(data['temperature']),
            float(data['humidity']),
            float(data['ph']),
            float(data['rainfall'])
        )
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/crops', methods=['GET'])
def get_crops():
    """Get list of available crops"""
    return jsonify({"crops": crop_names})

@app.route('/api/samples', methods=['GET'])
def get_samples():
    """Get sample data ranges for each parameter"""
    if df is None:
        return jsonify({"error": "Dataset not loaded"}), 500
    
    samples = {
        "N": {"min": float(df['N'].min()), "max": float(df['N'].max()), "mean": float(df['N'].mean())},
        "P": {"min": float(df['P'].min()), "max": float(df['P'].max()), "mean": float(df['P'].mean())},
        "K": {"min": float(df['K'].min()), "max": float(df['K'].max()), "mean": float(df['K'].mean())},
        "temperature": {"min": float(df['temperature'].min()), "max": float(df['temperature'].max()), "mean": float(df['temperature'].mean())},
        "humidity": {"min": float(df['humidity'].min()), "max": float(df['humidity'].max()), "mean": float(df['humidity'].mean())},
        "ph": {"min": float(df['ph'].min()), "max": float(df['ph'].max()), "mean": float(df['ph'].mean())},
        "rainfall": {"min": float(df['rainfall'].min()), "max": float(df['rainfall'].max()), "mean": float(df['rainfall'].mean())}
    }
    return jsonify(samples)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)
