"""Do Random Forest yields and five-year historical yields lead to different plans?

For every district with data in 2015-2017, run the unchanged NSGA-II twice with
identical resources and economics, once per yield source, then value both plans
at the yields that were actually recorded that year. A third run repeats the
forest with another seed, to measure how much is optimizer noise.

Usage: python scripts/allocation_experiment.py --data /path/to/csv [--baseline mean]
Writes docs/ml/ALLOCATION.md and allocation_runs.csv for the median, which the
application uses; with --baseline mean, the same names ending in _MEAN / _mean.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import portfolio_optimization as engine  # noqa: E402
from cropmosaic.economics import CROPS, crop_terms, revenue_per_ha  # noqa: E402
from ml import evaluation as ev  # noqa: E402
from ml.yield_prediction import FEATURE_COLUMNS, map_crop_name  # noqa: E402

OUT = os.path.join(ROOT, "docs", "ml")
AREA, BUDGET = 10.0, 500000.0
WATER_LIMITS = (75000.0, 20000.0)
STRATEGIES = ("conservative", "balanced", "aggressive")
# name -> (yield column, optimizer seed)
METHODS = {"forest": ("forest", 42), "five_year": ("five_year", 42),
           "forest_other_seed": ("forest", 43)}
EXAMPLE = ("Tumkur, Karnataka", 2017, "kharif", 75000.0)


def build_cases(data, model, statistic):
    """One case per district, year and season with at least two model crops."""
    test = data[data.Year.isin(ev.TEST_YEARS)].copy()
    test["forest"] = model.predict(test[FEATURE_COLUMNS])
    five, level = ev.five_year_district(data, test, statistic=statistic)
    test["five_year"], test["level"] = five, level
    test = test[test.level == "five_year"]
    cases = []
    for (region, year), group in test.groupby(["Region", "Year"]):
        rows = group.set_index("Crop")
        for season in ("kharif", "rabi"):
            crops = [c for c, row in CROPS.items()
                     if row["season"] == season and map_crop_name(c) in rows.index]
            if len({map_crop_name(c) for c in crops}) < 2:
                continue
            yields = {
                source: [float(rows.loc[map_crop_name(c), column]) for c in crops]
                for source, column in (("forest", "forest"), ("five_year", "five_year"),
                                       ("actual", "Yield"))
            }
            for water in WATER_LIMITS:
                cases.append((region, int(year), season, water, crops, yields))
    return cases


def per_hectare(crops, yields):
    terms = [crop_terms(c) for c in crops]
    profit = np.array([revenue_per_ha(y, t) - t["cost_inr_per_ha"]
                       for y, t in zip(yields, terms)])
    water = np.array([t["water_m3_per_ha"] for t in terms])
    cost = np.array([t["cost_inr_per_ha"] for t in terms])
    return profit, water, cost


def hypervolume(profit, water, water_limit, scale):
    """Area dominated by (water, profit) points, in units of scale x water limit."""
    order = np.argsort(water)
    x = np.asarray(water)[order] / water_limit
    y = np.maximum.accumulate(np.clip(np.asarray(profit)[order] / scale, 0, None))
    return float(np.sum(np.diff(np.append(x, 1.0)) * y))


def solve(case):
    region, year, season, water_limit, crops, yields = case
    actual, water, cost = per_hectare(crops, yields["actual"])
    out = []
    for method, (source, seed) in METHODS.items():
        profit, _, _ = per_hectare(crops, yields[source])
        result = engine.optimize_portfolio(profit, water, cost, AREA, water_limit, BUDGET,
                                           seed=seed)
        front_actual = result.shares @ actual * AREA
        row = {
            "district": region, "year": year, "season": season, "water_limit": water_limit,
            "method": method, "crops_offered": " ".join(crops), "status": result.status,
            "front_size": len(result.profit),
            "front_max_expected_profit": float(result.profit.max()),
            "front_actual_hypervolume": hypervolume(
                front_actual, result.water, water_limit, 1e5),
        }
        for name in STRATEGIES:
            index = result.strategies[name]
            shares = result.shares[index]
            row[name + "_expected_profit"] = float(result.profit[index])
            row[name + "_actual_profit"] = float(front_actual[index])
            row[name + "_water"] = float(result.water[index])
            row[name + "_plan"] = ";".join(
                "{}={:.3f}".format(c, s * AREA) for c, s in zip(crops, shares) if s > 0)
        out.append(row)
    return out


def shares_of(plan):
    if not isinstance(plan, str) or not plan:
        return {}
    return {k: float(v) / AREA for k, v in (item.split("=") for item in plan.split(";"))}


def moved(first, second):
    """Fraction of the farm that changes use between two plans."""
    a, b = shares_of(first), shares_of(second)
    a["fallow"] = 1 - sum(a.values())
    b["fallow"] = 1 - sum(b.values())
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def main_crop(plan):
    shares = shares_of(plan)
    return max(shares, key=shares.get) if shares else "none"


def compare(runs, strategy, other):
    """Paired comparison of the forest against another method."""
    key = ["district", "year", "season", "water_limit"]
    a = runs[runs.method == "forest"].set_index(key).sort_index()
    b = runs[runs.method == other].set_index(key).sort_index()
    shift = np.array([moved(x, y) for x, y in zip(a[strategy + "_plan"], b[strategy + "_plan"])])
    difference = a[strategy + "_actual_profit"] - b[strategy + "_actual_profit"]
    mean, low, high = ev.cluster_bootstrap(difference, a.index.get_level_values("district"))
    return {
        "strategy": strategy,
        "main_crop_differs": float(np.mean([main_crop(x) != main_crop(y) for x, y in zip(
            a[strategy + "_plan"], b[strategy + "_plan"])])),
        "land_moved": float(shift.mean()),
        "plans_differ": float(np.mean(shift > 0.1)),
        "forest_expected": float(a[strategy + "_expected_profit"].mean()),
        "other_expected": float(b[strategy + "_expected_profit"].mean()),
        "forest_actual": float(a[strategy + "_actual_profit"].mean()),
        "other_actual": float(b[strategy + "_actual_profit"].mean()),
        "difference": mean, "low": low, "high": high,
        "forest_water": float(a[strategy + "_water"].mean()),
        "other_water": float(b[strategy + "_water"].mean()),
        "forest_better": float((difference > 1).mean()),
        "other_better": float((difference < -1).mean()),
    }


def md(rows, columns):
    lines = ["| " + " | ".join(h for _, h, _ in columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(f.format(r[k]) for k, _, f in columns) + " |" for r in rows]
    return "\n".join(lines)


def example(cases, runs, label):
    region, year, season, water_limit = EXAMPLE
    found = [c for c in cases if c[:4] == (region, year, season, water_limit)]
    if not found:
        raise SystemExit("Example case not in the data: {}".format(EXAMPLE))
    crops, yields = found[0][4], found[0][5]
    yield_rows = [{"crop": c, "forest": yields["forest"][i], "five": yields["five_year"][i],
                   "actual": yields["actual"][i]} for i, c in enumerate(crops)]
    mine = runs[(runs.district == region) & (runs.year == year) & (runs.season == season)
                & (runs.water_limit == water_limit)].set_index("method")
    plan_rows = []
    for strategy in STRATEGIES:
        for method, source in (("forest", "Random Forest"), ("five_year", label)):
            row = mine.loc[method]
            plan_rows.append({
                "strategy": strategy, "method": source,
                "plan": row[strategy + "_plan"].replace(";", ", ").replace("=", " ") + " (ha)",
                "expected": row[strategy + "_expected_profit"],
                "actual": row[strategy + "_actual_profit"], "water": row[strategy + "_water"],
            })
    front_rows = [{
        "method": label, "size": int(mine.loc[m].front_size),
        "max": mine.loc[m].front_max_expected_profit,
        "hv": mine.loc[m].front_actual_hypervolume,
    } for m, label in (("forest", "Random Forest"), ("five_year", label))]
    return [
        "## One case in full: {}, {} {}".format(region, season, year),
        "10 ha, {:,.0f} m³ of water, ₹{:,.0f}. Yields in kg/ha:".format(water_limit, BUDGET),
        md(yield_rows, [("crop", "Crop", "{}"), ("forest", "Random Forest", "{:,.0f}"),
                        ("five", label, "{:,.0f}"), ("actual", "Recorded", "{:,.0f}")]),
        md(plan_rows, [("strategy", "Strategy", "{}"), ("method", "Yields from", "{}"),
                       ("plan", "Allocation", "{}"), ("expected", "Expected ₹", "{:,.0f}"),
                       ("actual", "At recorded yields ₹", "{:,.0f}"),
                       ("water", "Water m³", "{:,.0f}")]),
        md(front_rows, [("method", "Pareto front", "{}"), ("size", "Plans", "{}"),
                        ("max", "Highest expected ₹", "{:,.0f}"),
                        ("hv", "Hypervolume at recorded yields", "{:.3f}")]),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--baseline", choices=("median", "mean"), default="median")
    args = parser.parse_args()
    name = args.baseline
    label = "Five-year " + name
    suffix = "" if name == "median" else "_mean"
    data = ev.load_dataset(args.data)
    model = joblib.load(os.path.join(ROOT, "model", "yield_prediction_pipeline.pkl"))
    model.named_steps["regressor"].n_jobs = -1
    cases = build_cases(data, model, name)
    print(len(cases), "cases", flush=True)
    with ProcessPoolExecutor() as pool:
        runs = pd.DataFrame([row for rows in pool.map(solve, cases, chunksize=8)
                             for row in rows])
    os.makedirs(OUT, exist_ok=True)
    runs.to_csv(os.path.join(OUT, "allocation_runs{}.csv".format(suffix)), index=False, float_format="%.3f")

    columns = [
        ("strategy", "Strategy", "{}"), ("main_crop_differs", "Main crop differs", "{:.0%}"),
        ("land_moved", "Land moved, mean", "{:.0%}"), ("plans_differ", "Over 10% moved", "{:.0%}"),
    ]
    money = [
        ("strategy", "Strategy", "{}"), ("forest_expected", "Forest expected ₹", "{:,.0f}"),
        ("other_expected", "Historical expected ₹", "{:,.0f}"),
        ("forest_actual", "Forest at recorded ₹", "{:,.0f}"),
        ("other_actual", "Historical at recorded ₹", "{:,.0f}"),
        ("difference", "Forest minus five-year ₹", "{:+,.0f}"), ("low", "95% from", "{:+,.0f}"),
        ("high", "to", "{:+,.0f}"), ("forest_better", "Forest better", "{:.0%}"),
        ("other_better", "Five-year better", "{:.0%}"),
    ]
    sections = [
        "# Does the yield source change the allocation?",
        "Generated by `python scripts/allocation_experiment.py --data <csv>`. Same NSGA-II, "
        "economics and resources (10 ha, ₹500,000) for both yield sources; {:,} district, "
        "season, year and water-limit cases from {} districts, 2015-2017. Every run is in "
        "`allocation_runs{}.csv`. The historical yield is the **five-year {}**."
        .format(len(cases), runs.district.nunique(), suffix, name),
        "Each district is offered only crops it actually recorded that year. Plans are then "
        "valued at those **recorded yields**, with the same prices and costs. Prices are "
        "today's support prices, not those of 2015-2017, so this tests yield information "
        "only. The forest is also given the year's actual weather, which favours it.",
    ]
    for water in (None,) + WATER_LIMITS:
        part = runs if water is None else runs[runs.water_limit == water]
        rows = [compare(part, s, "five_year") for s in STRATEGIES]
        noise = [compare(part, s, "forest_other_seed") for s in STRATEGIES]
        sections += [
            "## " + ("All cases" if water is None else "Water limit {:,.0f} m³".format(water)),
            "Forest against five-year {}:".format(name),
            md(rows, columns),
            "Noise floor (forest against itself with another seed):",
            md(noise, columns),
            md(rows, money),
            md(rows, [("strategy", "Strategy", "{}"), ("forest_water", "Forest water m³", "{:,.0f}"),
                      ("other_water", "Five-year water m³", "{:,.0f}")]),
        ]
    key = ["district", "year", "season", "water_limit"]
    front = runs.pivot(index=key, columns="method", values=[
        "front_size", "front_max_expected_profit", "front_actual_hypervolume"])
    delta = (front["front_actual_hypervolume"]["forest"]
             - front["front_actual_hypervolume"]["five_year"])
    mean, low, high = ev.cluster_bootstrap(delta, front.index.get_level_values("district"))
    front_rows = [{"method": label, "size": front["front_size"][m].mean(),
                   "max": front["front_max_expected_profit"][m].mean(),
                   "hv": front["front_actual_hypervolume"][m].mean()}
                  for m, label in (("forest", "Random Forest"), ("five_year", label))]
    sections += [
        "## Whole Pareto fronts, all cases",
        md(front_rows, [("method", "Yields from", "{}"), ("size", "Plans", "{:.0f}"),
                        ("max", "Highest expected ₹", "{:,.0f}"),
                        ("hv", "Hypervolume at recorded yields", "{:.4f}")]),
        "Hypervolume difference, forest minus five-year: {:+.4f} (95% {:+.4f} to {:+.4f}). "
        "Higher is a better set of profit-water trade-offs.".format(mean, low, high),
    ] + example(cases, runs, label)
    with open(os.path.join(OUT, "ALLOCATION{}.md".format(suffix.upper())), "w", encoding="utf-8") as handle:
        handle.write("\n\n".join(sections) + "\n")
    print("done")


if __name__ == "__main__":
    main()
