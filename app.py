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
import math

# Import the problem setup and data constants from your new optimization file
from portfolio_optimization import (
    CROP_AGRONOMIC_DATA,
    CropPortfolioProblem,
    rank_crop_suitability,
    repair_and_normalize_allocations,
)
from ml.yield_prediction import (
    MODEL_METADATA,
    YieldModelError,
    YieldPredictionError,
    crop_reliability,
    input_range_warnings,
    load_yield_pipeline,
    map_crop_name,
    predict_crop_yields,
)

warnings.filterwarnings('ignore', category=UserWarning)

app = Flask(__name__, template_folder='.', static_folder='.')
CORS(app)

# Load once when the application process starts. There is intentionally no
# request-time model loading or static-yield fallback.
try:
    yield_pipeline = load_yield_pipeline()
except YieldModelError as exc:
    raise RuntimeError(str(exc)) from exc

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

def _number(data, key, aliases=(), minimum=None, strict_positive=False):
    names = (key,) + tuple(aliases)
    for name in names:
        if name in data:
            try:
                value = float(data[name])
            except (TypeError, ValueError) as exc:
                raise ValueError("Field {!r} must be numeric.".format(name)) from exc
            if not math.isfinite(value):
                raise ValueError("Field {!r} must be finite.".format(name))
            if minimum is not None and value < minimum:
                raise ValueError(
                    "Field {!r} must be at least {}.".format(name, minimum)
                )
            if strict_positive and value <= 0:
                raise ValueError("Field {!r} must be greater than zero.".format(name))
            return value
    raise ValueError("Missing required field: {}".format(key))


def optimize_and_format(data):
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")

    farmer_inputs = {
        "nitrogen": _number(data, "nitrogen", ("N",), minimum=0),
        "phosphorus": _number(data, "phosphorus", ("P",), minimum=0),
        "potassium": _number(data, "potassium", ("K",), minimum=0),
        "temperature": _number(data, "temperature", minimum=0),
        "humidity": _number(data, "humidity", minimum=0),
        "ph": _number(data, "ph", minimum=0),
        "rainfall": _number(data, "rainfall", minimum=0),
    }
    farm_area = _number(
        data, "farm_area", minimum=0, strict_positive=True
    )
    water_limit = _number(
        data, "water_limit", ("water_availability",), minimum=0, strict_positive=True
    )
    budget = _number(data, "budget", minimum=0, strict_positive=True)

    selected_crops, crop_suitability = rank_crop_suitability(
        df,
        {
            "N": farmer_inputs["nitrogen"],
            "P": farmer_inputs["phosphorus"],
            "K": farmer_inputs["potassium"],
            "temperature": farmer_inputs["temperature"],
            "humidity": farmer_inputs["humidity"],
            "ph": farmer_inputs["ph"],
            "rainfall": farmer_inputs["rainfall"],
        },
        tolerance=None,
        top_k=10,
    )
    if len(selected_crops) < 2:
        return None, None, "Localized constraints produced fewer than two suitable crops."

    predicted_yields = predict_crop_yields(
        yield_pipeline, farmer_inputs, selected_crops
    )
    crop_reliability_data = {}
    for crop in selected_crops:
        model_crop = map_crop_name(crop)
        info = crop_reliability(model_crop, predicted_yields[crop])
        info["model_crop_category"] = model_crop
        info["is_aggregate_category"] = model_crop == "Minor Pulses"
        crop_reliability_data[crop] = info
    warnings = input_range_warnings(farmer_inputs)
    test_metrics = MODEL_METADATA.get("metrics", {})
    validation_metrics = MODEL_METADATA.get("validation_metrics", {})
    model_test_summary = None
    if isinstance(test_metrics, dict) and test_metrics.get("test_mae") is not None:
        model_test_summary = {
            "test_mae_kg_per_ha": test_metrics["test_mae"],
            "test_rmse_kg_per_ha": test_metrics.get("test_rmse"),
            "test_r2": test_metrics.get("test_r2"),
            "validation_mae_kg_per_ha": (
                validation_metrics.get("validation_mae")
                if isinstance(validation_metrics, dict)
                else None
            ),
            "validation_r2": (
                validation_metrics.get("validation_r2")
                if isinstance(validation_metrics, dict)
                else None
            ),
            "note": (
                "Overall test-set MAE; it is not crop-specific and does not "
                "establish reliability for an individual crop."
            ),
        }

    problem = CropPortfolioProblem(
        target_crops=selected_crops,
        farm_area=farm_area,
        water_ceiling=water_limit,
        budget=budget,
        predicted_yields=predicted_yields,
        max_crops=5,
    )

    algorithm = NSGA2(
        pop_size=80,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PolynomialMutation(prob=1.0 / problem.n_var, eta=20),
        eliminate_duplicates=True,
    )
    res = minimize(
        problem,
        algorithm,
        get_termination("n_gen", 150),
        seed=42,
        verbose=False,
    )
    if res.X is None or len(res.X) == 0:
        raise RuntimeError("Evolutionary engine failed to find a valid portfolio.")

    feasible = []
    for index, constraints in enumerate(res.G):
        if np.all(constraints <= 1e-7):
            feasible.append(index)
    if not feasible:
        raise RuntimeError(
            "No portfolio satisfies the farm-area, water and budget constraints."
        )

    pareto_indices = np.asarray(feasible, dtype=int)
    pareto_profits = -res.F[pareto_indices, 0]
    pareto_water = res.F[pareto_indices, 1]
    profit_sort = np.argsort(pareto_profits)
    strategy_indices = {
        "conservative": pareto_indices[np.argmin(pareto_water)],
        "balanced": pareto_indices[profit_sort[len(profit_sort) // 2]],
        "aggressive": pareto_indices[profit_sort[-1]],
    }

    response_portfolios = {}
    for key, idx in strategy_indices.items():
        fractions = repair_and_normalize_allocations(
            res.X[idx], max_crops=problem.max_crops
        )

        breakdown = []
        total_revenue = 0.0
        total_profit = 0.0
        total_water = 0.0
        total_production_kg = 0.0
        total_cultivation_cost = 0.0
        for i, crop_name in enumerate(selected_crops):
            hectares = float(fractions[i] * farm_area)
            pct = float(fractions[i] * 100.0)
            if hectares <= 0.0:
                continue

            yield_kg_per_ha = float(predicted_yields[crop_name])
            yield_tonnes_per_ha = yield_kg_per_ha / 1000.0
            production_tonnes = yield_tonnes_per_ha * hectares
            production_kg = production_tonnes * 1000.0
            crop_price_per_mt = float(CROP_AGRONOMIC_DATA[crop_name]["price"])
            revenue = production_tonnes * crop_price_per_mt
            crop_cost_per_ha = float(CROP_AGRONOMIC_DATA[crop_name]["cost"])
            crop_cost = crop_cost_per_ha * hectares
            profit = revenue - crop_cost
            water = float(CROP_AGRONOMIC_DATA[crop_name]["water"]) * hectares
            model_crop_name = map_crop_name(crop_name)
            reliability = crop_reliability(model_crop_name, yield_kg_per_ha)
            reliability["model_crop_category"] = model_crop_name
            reliability["is_aggregate_category"] = model_crop_name == "Minor Pulses"

            total_revenue += revenue
            total_profit += profit
            total_water += water
            total_production_kg += production_kg
            total_cultivation_cost += crop_cost
            breakdown.append({
                "crop": crop_name,
                "percentage": round(pct, 4),
                "hectares": round(hectares, 4),
                "predicted_yield_kg_per_ha": round(yield_kg_per_ha, 2),
                "yield_tonnes_per_ha": round(yield_tonnes_per_ha, 4),
                "expected_production_kg": round(production_kg, 2),
                "expected_production_tonnes": round(production_tonnes, 4),
                "estimated_revenue": round(revenue, 2),
                "cultivation_cost_per_hectare": round(crop_cost_per_ha, 2),
                "cultivation_cost": round(crop_cost, 2),
                "estimated_profit": round(profit, 2),
                "water_consumption_m3": round(water, 2),
                "reliability": reliability,
            })

        response_portfolios[key] = {
            "profit": round(total_profit, 2),
            "revenue": round(total_revenue, 2),
            "water": round(total_water, 2),
            "expected_production_tonnes": round(total_production_kg / 1000.0, 4),
            "cultivation_cost": round(total_cultivation_cost, 2),
            "roi": round(
                (total_profit / budget * 100.0) if budget > 0 else 0.0,
                2,
            ),
            "allocations": breakdown,
        }

    return {
        "success": True,
        "candidate_crops": selected_crops,
        "predicted_yields": predicted_yields,
        "crop_reliability": crop_reliability_data,
        "crop_suitability": crop_suitability,
        "warnings": warnings,
        "model_test_metrics": model_test_summary,
        "strategies": response_portfolios,
    }, selected_crops, None


@app.route('/predict', methods=['POST'])
def predict():
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({
                "success": False,
                "error": "Request body must be valid JSON."
            }), 400
        result, _, error = optimize_and_format(payload)
        if error:
            return jsonify({"success": False, "error": error}), 400
        return jsonify(result)
    except YieldPredictionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except YieldModelError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503
    except (ValueError, KeyError, TypeError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"success": False, "error": str(exc)}), 422
    except Exception as exc:
        return jsonify({
            "success": False,
            "error": "Optimization failed: {}".format(exc),
        }), 500


def _difference(baseline_value, scenario_value):
    baseline_number = float(baseline_value)
    scenario_number = float(scenario_value)
    difference = scenario_number - baseline_number
    percentage = (
        difference / abs(baseline_number) * 100.0
        if baseline_number != 0
        else None
    )
    return {
        "baseline": round(baseline_number, 4),
        "scenario": round(scenario_number, 4),
        "difference": round(difference, 4),
        "difference_percent": round(percentage, 2) if percentage is not None else None,
    }


def compare_scenario_results(baseline, scenario):
    metric_names = (
        ("expected_production_tonnes", "expected_production_tonnes"),
        ("revenue", "revenue"),
        ("cultivation_cost", "cultivation_cost"),
        ("profit", "profit"),
        ("water", "water"),
    )
    strategy_comparisons = {}
    for strategy_name in baseline["strategies"]:
        baseline_strategy = baseline["strategies"][strategy_name]
        scenario_strategy = scenario["strategies"][strategy_name]
        metrics = {}
        for metric_name, response_key in metric_names:
            metrics[metric_name] = _difference(
                baseline_strategy.get(response_key, 0.0),
                scenario_strategy.get(response_key, 0.0),
            )

        baseline_allocations = {
            row["crop"]: row for row in baseline_strategy["allocations"]
        }
        scenario_allocations = {
            row["crop"]: row for row in scenario_strategy["allocations"]
        }
        crop_comparisons = {}
        compared_crops = (
            set(baseline_allocations)
            | set(scenario_allocations)
            | set(baseline["candidate_crops"])
            | set(scenario["candidate_crops"])
        )
        for crop in sorted(compared_crops):
            before = baseline_allocations.get(crop, {})
            after = scenario_allocations.get(crop, {})
            baseline_yield = baseline["predicted_yields"].get(crop)
            scenario_yield = scenario["predicted_yields"].get(crop)
            yield_difference = (
                _difference(baseline_yield, scenario_yield)
                if baseline_yield is not None and scenario_yield is not None
                else {
                    "baseline": baseline_yield,
                    "scenario": scenario_yield,
                    "difference": None,
                    "difference_percent": None,
                }
            )
            crop_comparisons[crop] = {
                "area_hectares": _difference(
                    before.get("hectares", 0.0), after.get("hectares", 0.0)
                ),
                "predicted_yield_kg_per_ha": yield_difference,
                "production_tonnes": _difference(
                    before.get("expected_production_tonnes", 0.0),
                    after.get("expected_production_tonnes", 0.0),
                ),
                "revenue": _difference(
                    before.get("estimated_revenue", 0.0),
                    after.get("estimated_revenue", 0.0),
                ),
                "cultivation_cost": _difference(
                    before.get("cultivation_cost", 0.0),
                    after.get("cultivation_cost", 0.0),
                ),
                "profit": _difference(
                    before.get("estimated_profit", 0.0),
                    after.get("estimated_profit", 0.0),
                ),
                "water": _difference(
                    before.get("water_consumption_m3", 0.0),
                    after.get("water_consumption_m3", 0.0),
                ),
            }
        strategy_comparisons[strategy_name] = {
            "metrics": metrics,
            "crop_allocations": crop_comparisons,
        }

    baseline_crops = set(baseline["candidate_crops"])
    scenario_crops = set(scenario["candidate_crops"])
    return {
        "candidate_crops": {
            "baseline": baseline["candidate_crops"],
            "scenario": scenario["candidate_crops"],
            "added": sorted(scenario_crops - baseline_crops),
            "removed": sorted(baseline_crops - scenario_crops),
            "unchanged": sorted(baseline_crops & scenario_crops),
        },
        "strategies": strategy_comparisons,
    }


@app.route('/api/scenario', methods=['POST'])
def api_scenario():
    try:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({
                "success": False,
                "error": "Request body must be a JSON object.",
            }), 400

        baseline_inputs = payload.get("baseline")
        scenario_overrides = payload.get("scenario")
        if not isinstance(baseline_inputs, dict) or not isinstance(scenario_overrides, dict):
            return jsonify({
                "success": False,
                "error": "Provide baseline and scenario objects.",
            }), 400

        allowed_overrides = {
            "rainfall",
            "temperature",
            "humidity",
            "water_limit",
            "water_availability",
        }
        unknown_overrides = set(scenario_overrides) - allowed_overrides
        if unknown_overrides:
            return jsonify({
                "success": False,
                "error": "Scenario may only change rainfall, temperature, humidity, "
                         "and available water.",
            }), 400
        if not scenario_overrides:
            return jsonify({
                "success": False,
                "error": "Change at least one environmental or water input.",
            }), 400

        # Work on copies so the original inputs and shared data remain unchanged.
        scenario_inputs = dict(baseline_inputs)
        if "water_availability" in scenario_overrides:
            scenario_inputs["water_limit"] = scenario_overrides["water_availability"]
        scenario_inputs.update({
            key: value
            for key, value in scenario_overrides.items()
            if key != "water_availability"
        })

        baseline_result, _, baseline_error = optimize_and_format(
            dict(baseline_inputs)
        )
        if baseline_error:
            return jsonify({"success": False, "error": baseline_error}), 422
        scenario_result, _, scenario_error = optimize_and_format(scenario_inputs)
        if scenario_error:
            return jsonify({"success": False, "error": scenario_error}), 422

        return jsonify({
            "success": True,
            "baseline": baseline_result,
            "scenario": scenario_result,
            "comparison": compare_scenario_results(
                baseline_result, scenario_result
            ),
            "simulation_notice": (
                "Scenario results are model-based estimates; changing these inputs "
                "does not guarantee the same real-world outcome."
            ),
        })
    except YieldPredictionError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except YieldModelError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503
    except (ValueError, KeyError, TypeError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"success": False, "error": str(exc)}), 422
    except Exception as exc:
        return jsonify({
            "success": False,
            "error": "Scenario optimization failed: {}".format(exc),
        }), 500


@app.route('/api/optimize', methods=['POST'])
def api_optimize():
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"error": "Request body must be valid JSON."}), 400
        result, selected_crops, error = optimize_and_format(payload)
        if error:
            return jsonify({"error": error}), 400

        portfolios = result["strategies"]
        frontend_portfolios = {}
        for key, details in portfolios.items():
            label = {
                "conservative": "Conservative (Min Water)",
                "balanced": "Balanced Compromise",
                "aggressive": "Aggressive (Max Profit)",
            }[key]
            frontend_portfolios[label] = {
                "profit": details["profit"],
                "water": details["water"],
                "revenue": details["revenue"],
                "expected_production_tonnes": details["expected_production_tonnes"],
                "cultivation_cost": details["cultivation_cost"],
                "allocations": details["allocations"],
            }

        return jsonify({
            "viable_candidates": selected_crops,
            "portfolios": frontend_portfolios,
            "predicted_yields": result["predicted_yields"],
            "crop_suitability": result["crop_suitability"],
            "crop_reliability": result["crop_reliability"],
            "warnings": result["warnings"],
            "model_test_metrics": result["model_test_metrics"],
        })
    except YieldPredictionError as exc:
        return jsonify({"error": str(exc)}), 400
    except YieldModelError as exc:
        return jsonify({"error": str(exc)}), 503
    except (ValueError, KeyError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 422
    except Exception as exc:
        return jsonify({"error": "Optimization failed: {}".format(exc)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)