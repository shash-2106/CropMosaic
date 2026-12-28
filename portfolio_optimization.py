"""NSGA-II crop allocation engine.

Decision variables are the share of farm area given to each profitable crop.
Objectives: maximize profit, minimize water. Constraints: land, water, budget
and a maximum number of crops.

Every candidate is repaired to a feasible allocation before it is evaluated, so
tight limits can never leave the search without a feasible individual. Planting
nothing is always feasible and is always part of the result.
"""
import time
from dataclasses import dataclass

import numpy as np
import pymoo
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.mutation import Mutation
from pymoo.core.problem import Problem
from pymoo.core.repair import Repair
from pymoo.core.sampling import Sampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize

POPULATION_SIZE = 100
GENERATIONS = 150
MAX_CROPS = 5
DEFAULT_SEED = 42
# Shares smaller than this are dropped: nobody sows 0.1% of a field.
MIN_SHARE = 1e-3
# Conservative = least water that still earns this fraction of the best profit.
CONSERVATIVE_PROFIT_SHARE = 0.35

STATUS_COMPLETED = "completed"
STATUS_NO_PROFIT = "no_profitable_crops"
STATUS_NO_PLANTING = "no_feasible_planting"

STRATEGY_METHOD = {
    "aggressive": "Highest profit on the Pareto front.",
    "balanced": (
        "Pareto point closest to the ideal (highest profit, zero water) after "
        "scaling profit by the best profit and water by the water that earns it."
    ),
    "conservative": (
        "Least water among Pareto points earning at least {:.0%} of the best "
        "profit.".format(CONSERVATIVE_PROFIT_SHARE)
    ),
}


def repair_allocations(shares, water, cost, area, water_limit, budget, max_crops=MAX_CROPS):
    """Map any matrix of shares to feasible allocations.

    Keeps the `max_crops` largest shares, then scales each row down until land,
    water and budget all hold. Scaling preserves the mix.
    """
    x = np.clip(np.atleast_2d(np.asarray(shares, dtype=float)), 0.0, 1.0).copy()
    if x.shape[1] > max_crops:
        drop = np.argsort(-x, axis=1, kind="stable")[:, max_crops:]
        np.put_along_axis(x, drop, 0.0, axis=1)
    x[x < MIN_SHARE] = 0.0
    limits = (
        (x.sum(axis=1), 1.0),
        (x @ water * area, water_limit),
        (x @ cost * area, budget),
    )
    scale = np.ones(len(x))
    for used, limit in limits:
        over = used > limit
        scale[over] = np.minimum(scale[over], limit / used[over])
    # The tiny shrink keeps floating-point sums on the feasible side.
    scale[scale < 1.0] *= 1.0 - 1e-12
    return x * scale[:, None]


class CropPortfolioProblem(Problem):
    def __init__(self, profit_per_ha, water_per_ha, cost_per_ha, area, water_limit,
                 budget, max_crops=MAX_CROPS):
        self.profit = np.asarray(profit_per_ha, dtype=float)
        self.water = np.asarray(water_per_ha, dtype=float)
        self.cost = np.asarray(cost_per_ha, dtype=float)
        self.area = float(area)
        self.water_limit = float(water_limit)
        self.budget = float(budget)
        self.max_crops = max_crops
        super().__init__(n_var=len(self.profit), n_obj=2, n_ieq_constr=3, xl=0.0, xu=1.0)

    def repair(self, x):
        return repair_allocations(
            x, self.water, self.cost, self.area, self.water_limit, self.budget, self.max_crops
        )

    def _evaluate(self, x, out, *args, **kwargs):
        profit = x @ self.profit * self.area
        water = x @ self.water * self.area
        cost = x @ self.cost * self.area
        out["F"] = np.column_stack([-profit, water])
        out["G"] = np.column_stack([
            x.sum(axis=1) - 1.0 - 1e-9,
            (water - self.water_limit) / max(self.water_limit, 1.0) - 1e-9,
            (cost - self.budget) / max(self.budget, 1.0) - 1e-9,
        ])


class _FeasibleRepair(Repair):
    def _do(self, problem, X, **kwargs):
        return problem.repair(X)


class _SparseSampling(Sampling):
    """Start from corners of the search space as well as random sparse mixes."""

    def _do(self, problem, n_samples, *args, random_state=None, **kwargs):
        n = problem.n_var
        rows = [np.zeros(n)]
        for fraction in (1.0, 0.75, 0.5, 0.25):
            for crop in range(n):
                corner = np.zeros(n)
                corner[crop] = 1.0
                rows.append(problem.repair(corner)[0] * fraction)
        while len(rows) < n_samples:
            size = random_state.integers(1, min(n, problem.max_crops) + 1)
            chosen = random_state.choice(n, size=size, replace=False)
            row = np.zeros(n)
            row[chosen] = random_state.dirichlet(np.ones(size))
            rows.append(problem.repair(row)[0] * random_state.uniform(0.05, 1.0))
        return np.array(rows[:n_samples])


class _SparseMutation(Mutation):
    """Polynomial mutation plus two moves that matter for allocations:
    remove one crop, and push a plan up against its resource limits."""

    def __init__(self):
        super().__init__()
        self.polynomial = PM(prob=1.0, eta=20)

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        mutated = self.polynomial._do(
            problem, X, random_state=random_state, **kwargs
        ).copy()
        for row in mutated:
            draw = random_state.random()
            if draw < 0.25:
                row[random_state.integers(problem.n_var)] = 0.0
            elif draw < 0.45:
                row *= random_state.uniform(1.0, 2.0)
        return mutated


def non_dominated(profit, water, tolerance=1e-6):
    """Indices of the non-dominated points (more profit, less water), sorted by
    increasing water. Duplicates are collapsed."""
    order = np.lexsort((-np.asarray(profit), np.asarray(water)))
    kept, best = [], -np.inf
    for index in order:
        if profit[index] > best + tolerance:
            kept.append(int(index))
            best = profit[index]
    return kept


def select_strategies(profit, water):
    """Pick three front positions. `profit` and `water` describe a front that
    is sorted by increasing water and may start with the empty plan."""
    profit, water = np.asarray(profit, dtype=float), np.asarray(water, dtype=float)
    planted = np.flatnonzero(profit > 0)
    if not len(planted):
        empty = int(np.argmin(water))
        return {"conservative": empty, "balanced": empty, "aggressive": empty}
    aggressive = int(planted[np.argmax(profit[planted])])
    best_profit, its_water = profit[aggressive], max(water[aggressive], 1e-9)
    distance = np.hypot(1.0 - profit[planted] / best_profit, water[planted] / its_water)
    balanced = int(planted[np.argmin(distance)])
    enough = planted[profit[planted] >= CONSERVATIVE_PROFIT_SHARE * best_profit]
    conservative = int(enough[np.argmin(water[enough])])
    if water[conservative] > water[balanced]:
        conservative = balanced
    return {"conservative": conservative, "balanced": balanced, "aggressive": aggressive}


@dataclass
class OptimizationResult:
    status: str
    shares: np.ndarray          # front x crops, sorted by increasing water
    profit: np.ndarray
    water: np.ndarray
    cost: np.ndarray
    strategies: dict            # key -> row index into the front
    metadata: dict


def optimize_portfolio(profit_per_ha, water_per_ha, cost_per_ha, area, water_limit,
                       budget, seed=DEFAULT_SEED, max_crops=MAX_CROPS,
                       population_size=POPULATION_SIZE, generations=GENERATIONS):
    profit_per_ha = np.asarray(profit_per_ha, dtype=float)
    water_per_ha = np.asarray(water_per_ha, dtype=float)
    cost_per_ha = np.asarray(cost_per_ha, dtype=float)
    arrays = (profit_per_ha, water_per_ha, cost_per_ha)
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("Crop economics must be finite.")
    if np.any(water_per_ha <= 0) or np.any(cost_per_ha <= 0):
        raise ValueError("Water and cost per hectare must be positive.")
    for name, value in (("area", area), ("water_limit", water_limit), ("budget", budget)):
        if not np.isfinite(value) or value < 0:
            raise ValueError("{} must be a finite number of at least 0.".format(name))

    n = len(profit_per_ha)
    started = time.perf_counter()
    # A loss-making crop can never be on the front: removing it raises profit
    # and frees water and money. Leave it out of the search.
    active = np.flatnonzero(profit_per_ha > 0)
    if area == 0 or water_limit == 0 or budget == 0:
        status = STATUS_NO_PLANTING
    elif not len(active):
        status = STATUS_NO_PROFIT
    else:
        status = STATUS_COMPLETED

    shares = np.zeros((1, n))
    evaluations = generations_run = 0
    if status == STATUS_COMPLETED:
        problem = CropPortfolioProblem(
            profit_per_ha[active], water_per_ha[active], cost_per_ha[active],
            area, water_limit, budget, max_crops,
        )
        algorithm = NSGA2(
            pop_size=population_size,
            sampling=_SparseSampling(),
            crossover=SBX(prob=0.9, eta=15),
            mutation=_SparseMutation(),
            repair=_FeasibleRepair(),
            eliminate_duplicates=True,
        )
        result = minimize(problem, algorithm, ("n_gen", generations), seed=seed, verbose=False)
        final = result.pop.get("X")
        feasible = np.all(result.pop.get("G") <= 0, axis=1)
        found = np.zeros((int(feasible.sum()) + 1, n))
        found[1:, active] = final[feasible]     # row 0 is the empty plan
        shares = found
        evaluations = int(result.algorithm.evaluator.n_eval)
        generations_run = generations

    front_profit = shares @ profit_per_ha * area
    front_water = shares @ water_per_ha * area
    keep = non_dominated(front_profit, front_water)
    shares, front_profit, front_water = shares[keep], front_profit[keep], front_water[keep]

    return OptimizationResult(
        status=status,
        shares=shares,
        profit=front_profit,
        water=front_water,
        cost=shares @ cost_per_ha * area,
        strategies=select_strategies(front_profit, front_water),
        metadata={
            "name": "NSGA-II",
            "library": "pymoo {}".format(pymoo.__version__),
            "population_size": population_size,
            "generations": generations_run,
            "evaluations": evaluations,
            "seed": seed,
            "max_crops": max_crops,
            "runtime_ms": int(round((time.perf_counter() - started) * 1000)),
            "objectives": ["maximize profit_inr", "minimize water_m3"],
            "strategy_method": STRATEGY_METHOD,
        },
    )
