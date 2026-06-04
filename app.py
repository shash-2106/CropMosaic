from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import numpy as np
import pandas as pd
from pymoo.optimize import minimize
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.termination import get_termination
import warnings

# Import the problem setup and data constants from your new optimization file
from portfolio_optimization import CropPortfolioProblem, filter_viable_crops, CROP_AGRONOMIC_DATA, FARM_AREA

warnings.filterwarnings('ignore', category=UserWarning)

app = Flask(__name__, template_folder='.', static_folder='.')
CORS(app)

# Load baseline dataset for the clustering threshold criteria
try:
    df = pd.read_csv('Crop_recommendation.csv')
except FileNotFoundError:
    print("Warning: 'Crop_recommendation.csv' not found. Creating synthetic fallback for baseline.")
    all_labels = list(CROP_AGRONOMIC_DATA.keys()) * 10
    df = pd.DataFrame(np.random.rand(len(all_labels), 7) * 50, columns=['N','P','K','temperature','humidity','ph','rainfall'])
    df['label'] = all_labels

@app.route('/')
def index():
    """Serve the single-page agricultural planning dashboard"""
    return render_template('index.html')

@app.route('/api/optimize', methods=['POST'])
def api_optimize():
    """
    Executes real-time NSGA-II land allocation portfolio optimization
    based on custom localized soil and weather profiles.
    """
    try:
        data = request.json
        
        # Parse inputs
        user_input = {
            'N': float(data['N']),
            'P': float(data['P']),
            'K': float(data['K']),
            'temperature': float(data['temperature']),
            'humidity': float(data['humidity']),
            'ph': float(data['ph']),
            'rainfall': float(data['rainfall'])
        }
        
        # Step 1: Run environmental threshold filtering matrix
        selected_crops = filter_viable_crops(df, user_input, tolerance=1.5)
        
        if len(selected_crops) < 2:
            return jsonify({"error": "Localized constraints are too narrow to build a safe cluster portfolio."}), 400
            
        # Step 2: Configure the custom pymoo boundary definitions
        problem = CropPortfolioProblem(target_crops=selected_crops)
        
        algorithm = NSGA2(
            pop_size=80,
            sampling=FloatRandomSampling(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=PolynomialMutation(prob=1.0 / problem.n_var, eta=20),
            eliminate_duplicates=True
        )
        
        # Keep generation counts slightly lower for fast web service response
        termination = get_termination("n_gen", 150)
        
        res = minimize(
            problem,
            algorithm,
            termination,
            seed=42,
            verbose=False
        )
        
        if res.X is None or len(res.X) == 0:
            return jsonify({"error": "Evolutionary engine failed to settle on a valid optimization state."}), 500
            
        # Step 3: Decode and label specific diverse points along the Pareto Frontier
        pareto_profits = -res.F[:, 0]
        pareto_water = res.F[:, 1]
        
        sorted_indices = np.argsort(pareto_profits)
        
        strategy_mappings = {
            "Conservative (Min Water)": sorted_indices[0],
            "Balanced Compromise": sorted_indices[len(sorted_indices) // 2],
            "Aggressive (Max Profit)": sorted_indices[-1]
        }
        
        response_portfolios = {}
        
        for strategy_name, idx in strategy_mappings.items():
            raw_weights = res.X[idx]
            sum_weights = np.sum(raw_weights)
            
            # Enforce land conservation boundary rule
            if sum_weights > 0:
                fractions = raw_weights / sum_weights
            else:
                fractions = np.ones(len(selected_crops)) / len(selected_crops)
                
            breakdown = []
            for i, crop_name in enumerate(selected_crops):
                pct = float(fractions[i] * 100)
                ha = float(fractions[i] * FARM_AREA)
                
                if pct > 0.5:  # Filter out trivial trace allocations
                    breakdown.append({
                        "crop": crop_name,
                        "percentage": round(pct, 2),
                        "hectares": round(ha, 2)
                    })
            
            response_portfolios[strategy_name] = {
                "profit": round(float(pareto_profits[idx]), 2),
                "water": round(float(pareto_water[idx]), 2),
                "allocations": breakdown
            }
            
        return jsonify({
            "viable_candidates": selected_crops,
            "portfolios": response_portfolios
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)