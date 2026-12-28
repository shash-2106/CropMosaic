"""The recommendation service: yields -> economics -> NSGA-II -> response."""
import hashlib
import os
from functools import lru_cache

import numpy as np

import portfolio_optimization as engine
from ml.yield_prediction import (
    MODEL_DIRECTORY,
    MODEL_METADATA,
    SEASONS,
    crop_reliability,
    load_yield_pipeline,
    map_crop_name,
    predict_crop_yields,
)

from . import provenance
from .economics import CROPS, ECONOMICS, crop_terms, revenue_per_ha
from .validation import CONDITION_FIELDS

LIMITATIONS = [
    "Yields are district-level historical estimates, not a measurement of your field.",
    "The model was trained on data up to 2012 and tested on 2015-2017. Within many "
    "crops it explains little of the year-to-year variation.",
    "Plans use the 2013-2017 median yield of the farm's district or state where "
    "known, which was more accurate than the model in testing, and the model otherwise. "
    "Each crop's yield_source says which.",
    "Prices are support prices and costs are all-India averages. Profit is an "
    "estimate, not a forecast.",
    "Water need per hectare is a planning assumption.",
    "No uncertainty range, crop rotation or soil suitability rule is applied.",
]
# Rainfall below this is more likely a monthly figure than an annual total.
LIKELY_MONTHLY_RAINFALL_MM = 250


@lru_cache(maxsize=1)
def get_pipeline():
    return load_yield_pipeline()


@lru_cache(maxsize=1)
def model_hash():
    digest = hashlib.sha256()
    with open(os.path.join(MODEL_DIRECTORY, "yield_prediction_pipeline.pkl"), "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def condition_warnings(conditions):
    warnings = []
    ranges = MODEL_METADATA.get("feature_ranges", {})
    feature_names = {"ph": "pH"}
    for field, (model_name, _, _) in CONDITION_FIELDS.items():
        bounds = ranges.get(feature_names.get(model_name, model_name.capitalize()))
        value = conditions[field]
        if bounds and not bounds["min"] <= value <= bounds["max"]:
            warnings.append({
                "code": "outside_training_range", "field": "conditions." + field,
                "message": "{} = {:g} is outside the range the model learned from "
                           "({:g} to {:g}). Treat the yields with caution.".format(
                               field, value, bounds["min"], bounds["max"]),
            })
    if conditions["annual_rainfall_mm"] < LIKELY_MONTHLY_RAINFALL_MM:
        warnings.append({
            "code": "rainfall_looks_monthly", "field": "conditions.annual_rainfall_mm",
            "message": "Rainfall must be the total for a year. {:g} mm is very low for "
                       "that; check it is not a monthly figure.".format(
                           conditions["annual_rainfall_mm"]),
        })
    return warnings


def _rounded(value, digits=2):
    return round(float(value), digits) + 0.0


def recommend(season, resources, conditions, crops=None, overrides=None, seed=42,
              location=None, yield_source="auto"):
    """`season` is 'kharif', 'rabi', or None for every crop (legacy page only).

    `location` ({'state', 'district'}) selects the local median yields.
    `yield_source` is 'auto' (local median when known) or 'model'."""
    overrides = overrides or {}
    in_season = [c for c, row in CROPS.items() if season is None or row["season"] == season]
    chosen = [c for c in in_season if crops is None or c in crops]

    model_inputs = {CONDITION_FIELDS[k][0]: v for k, v in conditions.items()}
    yields = predict_crop_yields(get_pipeline(), model_inputs, in_season)

    area = resources["area_ha"]
    table, profit, water, cost = {}, [], [], []
    for crop in in_season:
        terms = crop_terms(crop, overrides.get(crop))
        model_crop = map_crop_name(crop)
        reference = provenance.historical_reference(model_crop, location)
        planning, source = provenance.planning_yield(yields[crop], reference, yield_source)
        per_ha = revenue_per_ha(planning, terms) - terms["cost_inr_per_ha"]
        reliability = crop_reliability(model_crop, yields[crop])
        reason = None
        if crop not in chosen:
            reason = "Not selected."
        elif per_ha <= 0:
            reason = "Expected to lose money at these values."
        table[crop] = {
            "crop": crop,
            "display_name": CROPS[crop]["display_name"],
            "eligible": reason is None,
            "reason": reason,
            "model_category": model_crop,
            "model_season": SEASONS[model_crop],
            "is_aggregate_category": model_crop == "Minor Pulses",
            "predicted_yield_kg_per_ha": yields[crop],
            "yield_unit": "kg/ha",
            "planning_yield_kg_per_ha": planning,
            "yield_source": source,
            "historical_reference": reference,
            **provenance.for_crop(model_crop, yields[crop], model_hash()),
            "historical_test_mae_kg_per_ha": reliability["validation_mae_kg_per_ha"],
            "market_product": terms["market_product"],
            "price_inr_per_quintal": _rounded(terms["price_inr_per_quintal"]),
            "cost_inr_per_ha": _rounded(terms["cost_inr_per_ha"]),
            "water_m3_per_ha": _rounded(terms["water_m3_per_ha"]),
            "profit_per_ha_inr": _rounded(per_ha),
        }
        if crop in chosen:
            profit.append(per_ha)
            water.append(terms["water_m3_per_ha"])
            cost.append(terms["cost_inr_per_ha"])

    result = engine.optimize_portfolio(
        profit, water, cost, area, resources["water_m3"], resources["budget_inr"], seed=seed
    )

    front = []
    for index, shares in enumerate(result.shares):
        front.append({
            "solution_id": index,
            "profit_inr": _rounded(result.profit[index]),
            "water_m3": _rounded(result.water[index]),
            "cost_inr": _rounded(result.cost[index]),
            "allocations": [
                {"crop": crop, "area_ha": _rounded(share * area, 4)}
                for crop, share in zip(chosen, shares) if share > 0
            ],
        })

    strategies = [
        _strategy(key, result.strategies[key], result, chosen, table, resources, overrides)
        for key in ("conservative", "balanced", "aggressive")
    ]

    model_used = any(table[crop]["yield_source"] == "model" for crop in chosen)
    # Weather, soil and fertilizer only matter where the model supplies a yield.
    warnings = condition_warnings(conditions) if model_used else [{
        "code": "conditions_not_used", "field": None,
        "message": "Weather, soil and fertilizer inputs did not affect this plan: it "
                   "uses local five-year median yields. Choose the model as the yield "
                   "source to test them.",
    }]
    if season is None:
        warnings.append({
            "code": "mixed_seasons", "field": None,
            "message": "Kharif and rabi crops are compared as if grown at the same time. "
                       "Choose a season for a usable plan.",
        })
    if any(row["is_aggregate_category"] and row["eligible"] for row in table.values()):
        warnings.append({
            "code": "aggregate_yield", "field": None,
            "message": "Moong, urad and lentil share one 'Minor Pulses' yield estimate. "
                       "Only price and cost set them apart.",
        })
    if result.status == engine.STATUS_NO_PROFIT:
        warnings.append({
            "code": "no_profitable_crops", "field": None,
            "message": "Every available crop is expected to lose money, so planting is "
                       "not advised.",
        })
    elif result.status == engine.STATUS_NO_PLANTING:
        warnings.append({
            "code": "no_feasible_planting", "field": None,
            "message": "Water or budget is zero, so nothing can be planted.",
        })
    elif len(set(result.strategies.values())) < 3:
        warnings.append({
            "code": "strategies_not_distinct", "field": None,
            "message": "There are too few different trade-offs to give three distinct plans.",
        })

    return {
        "status": result.status,
        "season": season,
        "inputs": {
            "resources": resources, "conditions": conditions,
            "crops": crops, "overrides": overrides, "location": location,
            "yield_source": yield_source,
        },
        "model": provenance.model_info(model_hash()),
        "algorithm": result.metadata,
        "economics_version": ECONOMICS["version"],
        "feasible_solution_count": len(front),
        "pareto_front": front,
        "strategies": strategies,
        "crops": list(table.values()),
        "warnings": warnings,
        "limitations": LIMITATIONS,
    }


def _strategy(key, index, result, chosen, table, resources, overrides):
    area = resources["area_ha"]
    allocations = []
    totals = dict.fromkeys(
        ("revenue_inr", "cost_inr", "profit_inr", "water_m3", "planted_area_ha",
         "production_t"), 0.0)
    for crop, share in zip(chosen, result.shares[index]):
        hectares = float(share) * area
        if hectares <= 0:
            continue
        terms = crop_terms(crop, overrides.get(crop))
        yield_kg = table[crop]["planning_yield_kg_per_ha"]
        production_t = yield_kg * hectares / 1000.0
        row = {
            "area_ha": hectares,
            "revenue_inr": revenue_per_ha(yield_kg, terms) * hectares,
            "cost_inr": terms["cost_inr_per_ha"] * hectares,
            "water_m3": terms["water_m3_per_ha"] * hectares,
        }
        row["profit_inr"] = row["revenue_inr"] - row["cost_inr"]
        totals["planted_area_ha"] += hectares
        totals["production_t"] += production_t
        for name in ("revenue_inr", "cost_inr", "profit_inr", "water_m3"):
            totals[name] += row[name]
        allocations.append({
            "crop": crop,
            "area_ha": _rounded(hectares, 4),
            "share_pct": _rounded(share * 100, 4),
            "predicted_yield_kg_per_ha": table[crop]["predicted_yield_kg_per_ha"],
            "planning_yield_kg_per_ha": yield_kg,
            "yield_source": table[crop]["yield_source"],
            "production_t": _rounded(production_t, 4),
            "market_product": terms["market_product"],
            "market_quantity_t": _rounded(
                production_t * terms["product_per_model_yield"], 4),
            "price_inr_per_quintal": _rounded(terms["price_inr_per_quintal"]),
            **{name: _rounded(row[name]) for name in
               ("revenue_inr", "cost_inr", "profit_inr", "water_m3")},
        })

    def constraint(used, limit):
        return {
            "used": _rounded(used, 4), "limit": limit,
            "satisfied": bool(used <= limit * (1 + 1e-9) + 1e-9),
        }

    out_totals = {name: _rounded(value, 4) for name, value in totals.items()}
    out_totals["fallow_area_ha"] = _rounded(max(area - totals["planted_area_ha"], 0.0), 4)
    return {
        "key": key,
        "solution_id": int(index),
        "totals": out_totals,
        "allocations": allocations,
        "constraints": {
            "land_ha": constraint(totals["planted_area_ha"], area),
            "water_m3": constraint(totals["water_m3"], resources["water_m3"]),
            "budget_inr": constraint(totals["cost_inr"], resources["budget_inr"]),
            "crop_count": constraint(len(allocations), result.metadata["max_crops"]),
        },
    }


def compare_runs(baseline, scenario):
    """Per-strategy differences between two runs."""
    metrics = ("profit_inr", "revenue_inr", "cost_inr", "water_m3", "production_t",
               "planted_area_ha")
    after = {s["key"]: s["totals"] for s in scenario["strategies"]}
    comparison = {}
    for strategy in baseline["strategies"]:
        key, before = strategy["key"], strategy["totals"]
        comparison[key] = {}
        for metric in metrics:
            old, new = float(before[metric]), float(after[key][metric])
            comparison[key][metric] = {
                "baseline": round(old, 4),
                "scenario": round(new, 4),
                "difference": round(new - old, 4),
                "difference_pct": round((new - old) / abs(old) * 100, 2) if old else None,
            }
    return {"strategies": comparison}
