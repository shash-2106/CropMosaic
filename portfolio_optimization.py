import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination

# ==========================================
# 1. REGIONAL AGRONOMIC LOOKUP DATA (22 CROPS)
# ==========================================
# Baseline averages mapped across all 22 categories in the ICAR dataset.
# Yield: Metric Tons per Hectare (MT/ha)
# Price: INR per Metric Ton (1 MT = 10 Quintals)
# Water Requirement: Cubic Meters per Hectare (m³/ha) per season
CROP_AGRONOMIC_DATA = {
    'rice':        {'yield': 4.0, 'price': 22000, 'water': 12000},
    'maize':       {'yield': 5.5, 'price': 21000, 'water': 5000},
    'chickpea':    {'yield': 1.6, 'price': 54000, 'water': 2500},
    'kidneybeans': {'yield': 1.2, 'price': 75000, 'water': 3500},
    'pigeonpeas':  {'yield': 1.1, 'price': 70000, 'water': 4000},
    'mothbeans':   {'yield': 0.6, 'price': 60000, 'water': 2000},
    'mungbean':    {'yield': 0.7, 'price': 72000, 'water': 2500},
    'blackgram':   {'yield': 0.8, 'price': 68000, 'water': 2500},
    'lentil':      {'yield': 1.0, 'price': 60000, 'water': 2000},
    'pomegranate': {'yield': 12.0, 'price': 80000, 'water': 6000},
    'banana':      {'yield': 35.0, 'price': 18000, 'water': 20000},
    'mango':       {'yield': 8.0, 'price': 50000, 'water': 8000},
    'grapes':      {'yield': 15.0, 'price': 65000, 'water': 7000},
    'watermelon':  {'yield': 25.0, 'price': 12000, 'water': 4000},
    'muskmelon':   {'yield': 20.0, 'price': 15000, 'water': 4500},
    'apple':       {'yield': 11.0, 'price': 90000, 'water': 7000},
    'orange':      {'yield': 14.0, 'price': 40000, 'water': 9000},
    'papaya':      {'yield': 40.0, 'price': 15000, 'water': 11000},
    'coconut':     {'yield': 10.0, 'price': 35000, 'water': 15000},
    'cotton':      {'yield': 2.2, 'price': 62000, 'water': 7000},
    'jute':        {'yield': 2.5, 'price': 50000, 'water': 8000},
    'coffee':      {'yield': 1.0, 'price': 200000, 'water': 10000}
}

# ==========================================
# REWRITTEN COST LOGIC: Non-Linear Margins
# ==========================================
for crop in CROP_AGRONOMIC_DATA:
    rev = CROP_AGRONOMIC_DATA[crop]['yield'] * CROP_AGRONOMIC_DATA[crop]['price']
    
    # 1. Base operational cost (labor, basic prep) ~ INR 25,000/ha
    # 2. Plus a variable cost (fertilizer, seeds, transport) scaling at 35% of expected revenue
    calculated_cost = 25000 + (rev * 0.35)
    
    # Ensure cost never exceeds 85% of revenue (safeguard against negative baseline margins)
    CROP_AGRONOMIC_DATA[crop]['cost'] = min(calculated_cost, rev * 0.85)

# Global Fixed Constants
# FARM_AREA = 10.0          # Total land available in hectares
# WATER_CEILING = 75000.0    # Maximum allowable water volume in m³ for the farm portfolio

# ==========================================
# 2. CUSTOM PYMOO OPTIMIZATION PROBLEM
# ==========================================
class CropPortfolioProblem(ElementwiseProblem):
    
    def __init__(self, target_crops, farm_area, water_ceiling, budget, max_crops=5):
        self.target_crops = target_crops
        self.num_crops = len(target_crops)
        self.max_crops = max_crops # NEW: Cardinality constraint limit
        
        self.farm_area = float(farm_area)
        self.water_ceiling = float(water_ceiling)
        self.budget = float(budget)
        
        self.revenues = np.array([CROP_AGRONOMIC_DATA[c]['yield'] * CROP_AGRONOMIC_DATA[c]['price'] for c in target_crops])
        self.costs = np.array([CROP_AGRONOMIC_DATA[c]['cost'] for c in target_crops])
        self.profits = self.revenues - self.costs
        self.water_reqs = np.array([CROP_AGRONOMIC_DATA[c]['water'] for c in target_crops])
        
        super().__init__(
            n_var=self.num_crops,        
            n_obj=2,                     
            n_ieq_constr=2,              
            xl=np.zeros(self.num_crops), 
            xu=np.ones(self.num_crops)   
        )

    def _evaluate(self, x, out, *args, **kwargs):
        # ---------------------------------------------------------
        # NEW: TOP-K REPAIR OPERATOR
        # Zero out all but the largest 'max_crops' weights
        # ---------------------------------------------------------
        if self.num_crops > self.max_crops:
            # Find the threshold value of the 5th largest weight
            threshold = np.sort(x)[-self.max_crops]
            # Set anything below that threshold to 0.0
            x = np.where(x >= threshold, x, 0.0)
            
        # Enforce sum(x) == 1.0 boundary condition by normalizing
        sum_x = np.sum(x)
        if sum_x > 1.0:
            allocation_fractions = x / sum_x
        else:
            allocation_fractions = x
            
        allocated_hectares = allocation_fractions * self.farm_area
        
        # Calculate Objectives
        total_profit = np.sum(allocated_hectares * self.profits)
        f1 = -total_profit
        
        total_water = np.sum(allocated_hectares * self.water_reqs)
        f2 = total_water
        
        # Calculate Constraints
        g1 = total_water - self.water_ceiling
        
        total_cost = np.sum(allocated_hectares * self.costs)
        g2 = total_cost - self.budget
        
        out["F"] = [f1, f2]
        out["G"] = [g1, g2]

# ==========================================
# 3. ENVIRONMENT FILTERING PIPELINE
# ==========================================
def filter_viable_crops(df, user_input, tolerance=None, top_k=10):
    """
    Ranks crops based on how closely they match the user's soil/weather profile.
    Returns the top_k closest matches to guarantee the optimizer always has viable options.
    """
    crop_scores = []
    grouped = df.groupby('label')
    
    for crop, group in grouped:
        distance = 0
        for feature, val in user_input.items():
            # Skip rainfall because the farmer has an irrigation budget
            if feature == 'rainfall':
                continue 
            
            mean_val = group[feature].mean()
            if pd.isna(mean_val) or mean_val == 0:
                mean_val = 0.001  # Prevent division by zero errors
            
            # Calculate the percentage difference from the crop's ideal mean
            pct_diff = abs(val - mean_val) / mean_val
            distance += pct_diff
            
        crop_scores.append((crop, distance))
        
    # Sort the list by lowest distance (the lowest score means it is the closest match)
    crop_scores.sort(key=lambda x: x[1])
    
    # Extract just the names of the top K crops
    viable_crops = [item[0] for item in crop_scores[:top_k]]
    
    return viable_crops

# ==========================================
# 4. EXECUTION PIPELINE
# ==========================================
if __name__ == "__main__":
    print("Initializing Multi-Objective Evolutionary Engine...")
    
    mock_user_input = {
        'N': 45.0, 'P': 40.0, 'K': 35.0,
        'temperature': 26.5, 'humidity': 70.0,
        'ph': 6.5, 'rainfall': 110.0
    }
    
    try:
        df = pd.read_csv('Crop_recommendation.csv')
    except FileNotFoundError:
        print("Warning: Base CSV missing. Utilizing localized synthetic environment bounds.")
        all_labels = list(CROP_AGRONOMIC_DATA.keys()) * 10
        df = pd.DataFrame(np.random.rand(len(all_labels), 7) * 50, columns=['N','P','K','temperature','humidity','ph','rainfall'])
        df['label'] = all_labels

    selected_crops = filter_viable_crops(df, mock_user_input)
    print(f"Viable candidate crops matching regional conditions ({len(selected_crops)}): {selected_crops}\n")
    
    problem = CropPortfolioProblem(target_crops=selected_crops)
    
    algorithm = NSGA2(
        pop_size=100,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PolynomialMutation(prob=1.0/problem.n_var, eta=20),
        eliminate_duplicates=True
    )
    
    termination = get_termination("n_gen", 300)
    
    print("Executing NSGA-II evolutionary search loop across 300 generations...")
    res = minimize(
        problem,
        algorithm,
        termination,
        seed=42,
        save_history=True,
        verbose=False
    )
    
    if res.X is not None:
        print("\nOptimization complete. Pareto-Optimal Frontier compiled.")
        
        pareto_profits = -res.F[:, 0]
        pareto_water = res.F[:, 1]
        
        # Sort solutions by profit to show a clear spectrum of choices
        sorted_indices = np.argsort(pareto_profits)
        
        # Select a few distinct portfolios along the frontier to display (e.g., Min Water, Median, Max Profit)
        display_indices = [sorted_indices[0], sorted_indices[len(sorted_indices)//2], sorted_indices[-1]]
        labels = ["Eco-Water Conservative Portfolio", "Balanced Compromise Portfolio", "Maximum Profit Portfolio"]
        
        for idx, label in zip(display_indices, labels):
            print(f"\n============================================================")
            print(f" STRATEGY: {label}")
            print(f"============================================================")
            print(f" > Expected Net Profit : INR {pareto_profits[idx]:,.2f}")
            print(f" > Total Water Required: {pareto_water[idx]:,.2f} m³")
            print(f"------------------------------------------------------------")
            print(f"  {'Crop Name':<15} | {'Land Allocation (%)':<20} | {'Area (Hectares)':<15}")
            print(f"------------------------------------------------------------")
            
            # Extract raw decision variable weights for this specific portfolio solution
            raw_weights = res.X[idx]
            sum_weights = np.sum(raw_weights)
            
            # Normalize to guarantee exact allocation breakdown matching the farm boundary
            if sum_weights > 1.0:
                fractions = filtered_weights / sum_weights
            else:
                fractions = filtered_weights
                
            for i, crop_name in enumerate(selected_crops):
                percentage = allocation_fractions[i] * 100
                hectares = allocation_fractions[i] * FARM_AREA
                
                # Only display crops that receive more than a fractional threshold (e.g., > 0.1%)
                if percentage > 0.1:
                    print(f"  {crop_name:<15} | {percentage:<19.2f}% | {hectares:<13.2f} ha")
                    
        # ==========================================
        # 5. GENERATING PARETO FRONTIER VISUALIZATION
        # ==========================================
        plt.figure(figsize=(10, 6))
        plt.scatter(pareto_water, pareto_profits, c='crimson', edgecolors='black', alpha=0.8, label='Pareto Optimal Portfolios')
        
        # Highlight our three specific strategies on the plot
        for idx, label in zip(display_indices, labels):
            plt.scatter(pareto_water[idx], pareto_profits[idx], color='gold', edgecolor='black', s=150, zorder=5)
            plt.annotate(label, (pareto_water[idx], pareto_profits[idx]), textcoords="offset points", xytext=(0,10), ha='center', fontsize=8, weight='bold')

        plt.title('NSGA-II Frontier: Crop Distribution Analysis', fontsize=12, fontweight='bold')
        plt.xlabel('Cumulative Water Footprint (m³)', fontsize=11)
        plt.ylabel('Regional Net Profit (INR)', fontsize=11)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.axvline(x=WATER_CEILING, color='navy', linestyle=':', linewidth=2, label='Regional Water Ceiling Limit')
        plt.legend(loc='best')
        plt.savefig('pareto_frontier_metrics.png', dpi=300)
        print("\nPareto frontier metrics saved as 'pareto_frontier_metrics.png'")
        
    else:
        print("Optimization failed to find a valid feasible solution space.")