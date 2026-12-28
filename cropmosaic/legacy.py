"""The original endpoints, in their original response shapes, for index.html.

They run the same engine and economics as v1 but need no login and save nothing.
The old form sends N, P, K, temperature, humidity, ph and rainfall; these are
read with the meanings documented for v1.
"""
import logging

from flask import Blueprint, jsonify, request

from ml.yield_prediction import (MODEL_METADATA, YieldModelError, YieldPredictionError,
                                 crop_reliability)

from . import recommend, web
from .validation import CONDITION_FIELDS, RESOURCE_FIELDS, ValidationError, number

legacy = Blueprint("legacy", __name__)
log = logging.getLogger(__name__)

# v1 condition name -> names the old page and old clients send
ALIASES = {
    "fertilizer_n_kg_per_ha": ("nitrogen", "N"),
    "fertilizer_p2o5_kg_per_ha": ("phosphorus", "P"),
    "fertilizer_k2o_kg_per_ha": ("potassium", "K"),
    "mean_annual_temperature_c": ("temperature",),
    "annual_rainfall_mm": ("rainfall",),
    "mean_annual_humidity_pct": ("humidity",),
    "soil_ph": ("ph",),
}
RESOURCES = {"area_ha": ("farm_area",), "water_m3": ("water_limit", "water_availability"),
             "budget_inr": ("budget",)}
LABELS = {"conservative": "Conservative (Min Water)", "balanced": "Balanced Compromise",
          "aggressive": "Aggressive (Max Profit)"}
SCENARIO_KEYS = {"rainfall", "temperature", "humidity", "water_limit", "water_availability"}
FERTILIZER_NOTE = (
    "N, P and K are read as fertilizer applied (kg/ha), not soil test values. "
    "Temperature, humidity and rainfall are yearly figures."
)


def _parse(data):
    if not isinstance(data, dict):
        raise ValueError("Request body must be a JSON object.")
    errors = {}

    def pick(names, low, high):
        name = next((n for n in names if n in data), names[0])
        return number(data.get(name), name, errors, low, high)

    conditions = {key: pick(ALIASES[key], low, high)
                  for key, (_, low, high) in CONDITION_FIELDS.items()}
    resources = {key: pick(RESOURCES[key], *RESOURCE_FIELDS[key]) for key in RESOURCE_FIELDS}
    if resources["area_ha"] == 0:
        errors["farm_area"] = "Must be greater than 0."
    if errors:
        raise ValidationError(errors)
    return conditions, resources


def optimize(data):
    conditions, resources = _parse(data)
    run = recommend.recommend(None, resources, conditions)

    reliability = {}
    for crop in run["crops"]:
        info = crop_reliability(crop["model_category"], crop["predicted_yield_kg_per_ha"])
        info["model_crop_category"] = crop["model_category"]
        info["is_aggregate_category"] = crop["is_aggregate_category"]
        reliability[crop["crop"]] = info

    strategies = {}
    for strategy in run["strategies"]:
        totals = strategy["totals"]
        rows = []
        for a in strategy["allocations"]:
            rows.append({
                "crop": a["crop"], "percentage": a["share_pct"], "hectares": a["area_ha"],
                "predicted_yield_kg_per_ha": a["predicted_yield_kg_per_ha"],
                "yield_tonnes_per_ha": round(a["predicted_yield_kg_per_ha"] / 1000, 4),
                "expected_production_tonnes": a["production_t"],
                "expected_production_kg": round(a["production_t"] * 1000, 2),
                "estimated_revenue": a["revenue_inr"],
                "cultivation_cost": a["cost_inr"],
                "cultivation_cost_per_hectare": round(a["cost_inr"] / a["area_ha"], 2)
                if a["area_ha"] else 0,
                "estimated_profit": a["profit_inr"],
                "water_consumption_m3": a["water_m3"],
                "reliability": reliability[a["crop"]],
            })
        strategies[strategy["key"]] = {
            "profit": totals["profit_inr"], "revenue": totals["revenue_inr"],
            "water": totals["water_m3"], "cultivation_cost": totals["cost_inr"],
            "expected_production_tonnes": totals["production_t"],
            "roi": round(totals["profit_inr"] / resources["budget_inr"] * 100, 2)
            if resources["budget_inr"] else 0.0,
            "allocations": rows,
        }

    metrics = MODEL_METADATA.get("metrics", {})
    return {
        "success": True,
        "status": run["status"],
        "candidate_crops": [c["crop"] for c in run["crops"]],
        "predicted_yields": {c["crop"]: c["predicted_yield_kg_per_ha"] for c in run["crops"]},
        "crop_reliability": reliability,
        "crop_suitability": [
            {"crop": c["crop"], "rank": i, "selected": True, "feature_differences": {},
             "exclusion_reason": None}
            for i, c in enumerate(run["crops"], 1)],
        "warnings": [{"code": "input_meaning", "message": FERTILIZER_NOTE}] + run["warnings"],
        "model_test_metrics": {
            "test_mae_kg_per_ha": metrics.get("test_mae"),
            "test_rmse_kg_per_ha": metrics.get("test_rmse"),
            "test_r2": metrics.get("test_r2"),
            "note": "Overall test-set error; individual crops differ widely.",
        },
        "strategies": strategies,
    }


def _difference(baseline, scenario):
    difference = float(scenario) - float(baseline)
    return {
        "baseline": round(float(baseline), 4),
        "scenario": round(float(scenario), 4),
        "difference": round(difference, 4),
        "difference_percent": round(difference / abs(float(baseline)) * 100, 2)
        if float(baseline) else None,
    }


def compare(baseline, scenario):
    metrics = ("expected_production_tonnes", "revenue", "cultivation_cost", "profit", "water")
    crop_fields = {
        "area_hectares": "hectares", "production_tonnes": "expected_production_tonnes",
        "revenue": "estimated_revenue", "cultivation_cost": "cultivation_cost",
        "profit": "estimated_profit", "water": "water_consumption_m3",
    }
    strategies = {}
    for key, before in baseline["strategies"].items():
        after = scenario["strategies"][key]
        old = {r["crop"]: r for r in before["allocations"]}
        new = {r["crop"]: r for r in after["allocations"]}
        crops = {}
        for crop in sorted(set(baseline["candidate_crops"]) | set(old) | set(new)):
            row = {name: _difference(old.get(crop, {}).get(field, 0),
                                     new.get(crop, {}).get(field, 0))
                   for name, field in crop_fields.items()}
            row["predicted_yield_kg_per_ha"] = _difference(
                baseline["predicted_yields"][crop], scenario["predicted_yields"][crop])
            crops[crop] = row
        strategies[key] = {
            "metrics": {m: _difference(before[m], after[m]) for m in metrics},
            "crop_allocations": crops,
        }
    before, after = set(baseline["candidate_crops"]), set(scenario["candidate_crops"])
    return {
        "candidate_crops": {
            "baseline": baseline["candidate_crops"], "scenario": scenario["candidate_crops"],
            "added": sorted(after - before), "removed": sorted(before - after),
            "unchanged": sorted(before & after),
        },
        "strategies": strategies,
    }


def _handled(build):
    """Old error shape: {"error": str}. Never includes internal exception text."""
    try:
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify({"success": False, "error": "Request body must be valid JSON."}), 400
        return jsonify(build(payload))
    except (ValueError, YieldPredictionError) as exc:   # our own messages
        return jsonify({"success": False, "error": str(exc)}), 400
    except YieldModelError:
        log.exception("Yield model unavailable")
        return jsonify({"success": False, "error": "The yield model is unavailable."}), 503
    except Exception:
        log.exception("Legacy optimization failed")
        return jsonify({"success": False, "error": "Optimization failed."}), 500


@legacy.post("/predict")
@web.rate_limit("legacy", 60)
def predict():
    return _handled(optimize)


@legacy.post("/api/optimize")
@web.rate_limit("legacy", 60)
def api_optimize():
    def build(payload):
        result = optimize(payload)
        return {
            "status": result["status"],
            "viable_candidates": result["candidate_crops"],
            "portfolios": {LABELS[k]: v for k, v in result["strategies"].items()},
            **{k: result[k] for k in (
                "predicted_yields", "crop_suitability", "crop_reliability", "warnings",
                "model_test_metrics")},
        }
    return _handled(build)


@legacy.post("/api/scenario")
@web.rate_limit("legacy", 60)
def api_scenario():
    def build(payload):
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        base, changes = payload.get("baseline"), payload.get("scenario")
        if not isinstance(base, dict) or not isinstance(changes, dict):
            raise ValueError("Provide baseline and scenario objects.")
        if set(changes) - SCENARIO_KEYS:
            raise ValueError("Scenario may only change rainfall, temperature, humidity, "
                             "and available water.")
        if not changes:
            raise ValueError("Change at least one environmental or water input.")
        changed = dict(base)
        for key, value in changes.items():
            changed["water_limit" if key == "water_availability" else key] = value
        baseline, scenario = optimize(dict(base)), optimize(changed)
        return {
            "success": True, "baseline": baseline, "scenario": scenario,
            "comparison": compare(baseline, scenario),
            "simulation_notice": "Scenario results are model-based estimates; changing "
                                 "these inputs does not guarantee the same real-world outcome.",
        }
    return _handled(build)
