"""Measure NSGA-II against an exact linear program on identical inputs.

The LP is a yardstick only; the product uses NSGA-II. With three resource
constraints an optimal LP solution uses at most three crops, so the five-crop
cap never binds and the LP solves the same problem exactly.

Usage: python scripts/benchmark_lp.py [--seeds 20] [--random 200] > docs/BENCHMARK.md
"""
import argparse
import os
import sys
import time

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import portfolio_optimization as engine  # noqa: E402


def lp_max_profit(p, w, c, area, water, budget):
    res = linprog(-p * area, A_ub=np.array([np.ones_like(p), w * area, c * area]),
                  b_ub=[1.0, water, budget], bounds=(0, 1), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return float(-res.fun)


def hypervolume(profit, water, best_profit, max_water):
    """2-D hypervolume in scaled space, reference point (water=1.1, profit=0)."""
    x, y = np.asarray(water) / max_water, np.asarray(profit) / best_profit
    order = np.argsort(x)
    x, y = x[order], np.maximum.accumulate(y[order])
    return float(np.sum(np.diff(np.append(x, 1.1)) * y))


def measure(p, w, c, area, water, budget, seed):
    result = engine.optimize_portfolio(p, w, c, area, water, budget, seed=seed)
    best = lp_max_profit(p, w, c, area, water, budget)
    used = result.shares @ w * area
    feasible = bool(
        np.all(result.shares.sum(axis=1) <= 1 + 1e-9)
        and np.all(used <= water * (1 + 1e-9))
        and np.all(result.cost <= budget * (1 + 1e-9))
        and np.all((result.shares > 0).sum(axis=1) <= engine.MAX_CROPS)
    )
    if result.status != engine.STATUS_COMPLETED or best <= 1e-9:
        return {"feasible": feasible, "status": result.status}
    top = result.strategies["aggressive"]
    water_at_best = result.water[top]
    chosen = []
    for index in result.strategies.values():
        exact = lp_max_profit(p, w, c, area, result.water[index], budget)
        chosen.append(1 - result.profit[index] / exact if exact > 0 else 0.0)
    grid = np.linspace(0, max(water_at_best, 1e-9), 101)
    exact_front = np.array([lp_max_profit(p, w, c, area, g, budget) for g in grid])
    scale_water = max(water_at_best, 1e-9)
    return {
        "feasible": feasible,
        "status": result.status,
        "gap": 1 - result.profit[top] / best,
        "strategy_gap": max(chosen),
        "hv_ratio": hypervolume(result.profit, result.water, best, scale_water)
        / hypervolume(exact_front, grid, best, scale_water),
        "ms": result.metadata["runtime_ms"],
        "profit": float(result.profit[top]),
        "water": float(water_at_best),
        "exact": best,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--random", type=int, default=200)
    args = parser.parse_args()

    from cropmosaic.recommend import recommend

    base = dict(fertilizer_n_kg_per_ha=45, fertilizer_p2o5_kg_per_ha=40,
                fertilizer_k2o_kg_per_ha=35, mean_annual_temperature_c=26.5,
                annual_rainfall_mm=900, mean_annual_humidity_pct=60, soil_ph=6.5)

    def inputs(season, area, water, budget, conditions=base):
        run = recommend(season, dict(area_ha=area, water_m3=water, budget_inr=budget),
                        conditions)
        rows = run["crops"]
        return tuple(np.array([r[k] for r in rows]) for k in
                     ("profit_per_ha_inr", "water_m3_per_ha", "cost_inr_per_ha"))

    scenarios = [
        ("Kharif, ample water", "kharif", 10, 75000, 500000),
        ("Kharif, water 20,000", "kharif", 10, 20000, 500000),
        ("Kharif, water 2,000", "kharif", 10, 2000, 50000),
        ("Kharif, tight budget", "kharif", 10, 75000, 100000),
        ("Rabi, ample water", "rabi", 10, 75000, 500000),
        ("Rabi, water 2,000", "rabi", 10, 2000, 500000),
    ]

    print("# NSGA-II against an exact LP\n")
    print("Regenerate with `python scripts/benchmark_lp.py`. Population {}, {} "
          "generations.\n".format(engine.POPULATION_SIZE, engine.GENERATIONS))
    print("*Gap* is how far below the exact answer NSGA-II lands. *Strategy gap* is "
          "the worst of the three chosen plans against the exact best profit at the "
          "same water. *HV ratio* compares Pareto-front hypervolume (1.0 is exact).\n")
    print("## Representative scenarios, {} seeds each\n".format(args.seeds))
    print("| Scenario | Feasible | Best profit, min to max (₹) | Exact (₹) | Worst gap "
          "| Worst strategy gap | Worst HV ratio | Water of best plan (m³) | ms |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, season, area, water, budget in scenarios:
        p, w, c = inputs(season, area, water, budget)
        rows = [measure(p, w, c, area, water, budget, s) for s in range(args.seeds)]
        col = lambda k: [r[k] for r in rows]
        print("| {} | {}/{} | {:,.0f} to {:,.0f} | {:,.0f} | {:.2%} | {:.2%} | {:.4f} "
              "| {:,.0f} to {:,.0f} | {:.0f} |".format(
                  label, sum(col("feasible")), len(rows), min(col("profit")),
                  max(col("profit")), rows[0]["exact"], max(col("gap")),
                  max(col("strategy_gap")), min(col("hv_ratio")), min(col("water")),
                  max(col("water")), np.median(col("ms"))))

    # Harder than the current price table: many profitable crops competing.
    rng = np.random.default_rng(7)
    rows, started = [], time.perf_counter()
    for i in range(args.random):
        n = int(rng.integers(2, 13))
        p = rng.uniform(-10000, 50000, n)
        p[0] = abs(p[0]) + 1000
        w = rng.uniform(1500, 15000, n)
        c = rng.uniform(15000, 90000, n)
        area = float(rng.uniform(0.5, 50))
        water = float(area * rng.uniform(300, 14000))
        budget = float(area * rng.uniform(3000, 90000))
        rows.append(measure(p, w, c, area, water, budget, seed=i))
    solved = [r for r in rows if "gap" in r]
    print("\n## {} random problems (2 to 12 crops, synthetic economics)\n".format(args.random))
    print("| Measure | Median | 95th percentile | Worst |")
    print("|---|---|---|---|")
    for name, key in (("Max-profit gap", "gap"), ("Strategy gap", "strategy_gap")):
        values = np.array([r[key] for r in solved])
        print("| {} | {:.2%} | {:.2%} | {:.2%} |".format(
            name, np.median(values), np.percentile(values, 95), values.max()))
    hv = np.array([r["hv_ratio"] for r in solved])
    print("| HV ratio (higher is better) | {:.4f} | {:.4f} | {:.4f} |".format(
        np.median(hv), np.percentile(hv, 5), hv.min()))
    print("\nFeasible: {}/{}. Total time including LP: {:.0f} s.".format(
        sum(r["feasible"] for r in rows), len(rows), time.perf_counter() - started))
    print("\nNSGA-II does not beat the LP anywhere, and cannot on a linear problem. "
          "These figures show how much it gives up.")


if __name__ == "__main__":
    main()
