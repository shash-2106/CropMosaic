import pygad
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import classification_report
import warnings

# Suppress specific warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)

def calculate_fitness(row, weights, input_array):
    candidate_array = row[:3]
    deviations = np.abs(np.array(input_array) - candidate_array)
    return -np.sum(weights * deviations)

def checking(row, best_params):
    best_N, best_P, best_K, best_temp, best_hum, best_ph, best_rain = best_params
    return (best_N-row['N'])**2 + (best_P-row['P'])**2 + (best_K-row['K'])**2 + \
           (best_temp-row['temperature'])**2 + (best_hum-row['humidity'])**2 + \
           (best_ph-row['ph'])**2 + (best_rain-row['rainfall'])**2

def main():
    # 1. Load Dataset
    try:
        df = pd.read_csv('Crop_recommendation.csv')
    except FileNotFoundError:
        print("Error: 'Crop_recommendation.csv' not found in the current directory.")
        return

    y_pred = []
    y_true = []
    crop_names = ['rice', 'maize', 'chickpea', 'kidneybeans', 'coffee']

    print("Starting processing...")
    for crop in crop_names:
        print(f"Analyzing: {crop}")
        # Sample 3 test cases per crop
        samples = df[['N', 'P', 'K']].loc[df['label'] == crop].sample(3).values.tolist()
        
        for input_array in samples:
            y_true.append(crop)
            initial_weights = np.array([1, 1, 1]) / 5
            
            # Calculate fitness for regression mapping
            df['Fitness'] = df.apply(lambda row: calculate_fitness(row.values, initial_weights, input_array), axis=1)
            
            # Prepare Linear Regression
            X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].loc[df['label'] == crop]
            y = df['Fitness'].loc[df['label'] == crop]
            
            lrmodel = LinearRegression()
            lrmodel.fit(X, y)
            reg_weights = lrmodel.coef_

            # Genetic Algorithm Fitness Function
            def fitness_func(ga_instance, solution, solution_idx):
                # Mapping back to the regression prediction
                return np.dot(reg_weights[:6], solution[:6])

            initial_pop = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].loc[df['label'] == crop].sample(n=20, random_state=42).to_numpy()
            
            ga_instance = pygad.GA(
                num_generations=500,
                num_parents_mating=4,
                fitness_func=fitness_func,
                sol_per_pop=8,
                num_genes=7,
                init_range_low=-2,
                init_range_high=5,
                parent_selection_type="rws",
                keep_parents=1,
                crossover_type="uniform",
                mutation_type="random",
                mutation_percent_genes=10,
                initial_population=initial_pop,
                suppress_warnings=True
            )
            
            ga_instance.run()
            solution, _, _ = ga_instance.best_solution()
            
            # Matching the solution back to the closest crop in the dataset
            match_fitness = []
            for c in crop_names:
                df_crop = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].loc[df['label'] == c].copy()
                df_crop['check'] = df_crop.apply(lambda r: checking(r, solution), axis=1)
                match_fitness.append(np.sum(df_crop['check'] / 100))
            
            y_pred.append(crop_names[np.argmin(match_fitness)])

    # Display Results
    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred))

if __name__ == "__main__":
    main()