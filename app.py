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
from portfolio_optimization import CropPortfolioProblem, filter_viable_crops, CROP_AGRONOMIC_DATA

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
    try:
        data = request.json
        
        # Parse environmental inputs
        user_input = {
            'N': float(data['N']),
            'P': float(data['P']),
            'K': float(data['K']),
            'temperature': float(data['temperature']),
            'humidity': float(data['humidity']),
            'ph': float(data['ph']),
            'rainfall': float(data['rainfall'])
        }
        
        # Parse NEW resource constraints (with fallbacks just in case)
        farm_area = float(data.get('farm_area', 10.0))
        water_limit = float(data.get('water_limit', 75000.0))
        budget = float(data.get('budget', 500000.0)) # Default 5 Lakh
        
        selected_crops = filter_viable_crops(df, user_input, tolerance=3.0)
        
        if len(selected_crops) < 2:
            return jsonify({"error": "Localized constraints are too narrow."}), 400
            
        # Pass the new constraints to the Optimizer
        # Pass the new constraints to the Optimizer
        problem = CropPortfolioProblem(
            target_crops=selected_crops,
            farm_area=farm_area,
            water_ceiling=water_limit,
            budget=budget,
            max_crops=5  # Forces the algorithm to focus on 5 crops
        )
        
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
            # Use np.copy to avoid modifying the original pymoo result
            raw_weights = np.copy(res.X[idx])
            
            # ==========================================
            # STRICT CARDINALITY ENFORCEMENT (MAX 5 CROPS)
            # ==========================================
            max_crops = 5
            if len(raw_weights) > max_crops:
                # Find indices of the top 5 highest weights
                top_indices = np.argsort(raw_weights)[-max_crops:]
                
                # Create a clean array keeping ONLY those top 5 weights
                filtered_weights = np.zeros_like(raw_weights)
                filtered_weights[top_indices] = raw_weights[top_indices]
            else:
                filtered_weights = raw_weights

            sum_weights = np.sum(filtered_weights)
            
            # Enforce land conservation boundary rule using the filtered weights
            if sum_weights > 0:
                fractions = filtered_weights / sum_weights
            else:
                fractions = np.ones(len(selected_crops)) / len(selected_crops)
                
            breakdown = []
            for i, crop_name in enumerate(selected_crops):
                pct = float(fractions[i] * 100)
                ha = float(fractions[i] * farm_area) # Make sure this uses dynamic farm_area!
                
                # Slightly increase the threshold to catch floating point dust
                if pct > 1.0:  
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