import unittest

import numpy as np

import portfolio_optimization as engine

# Profit, water and cost per hectare for four crops; the third loses money.
PROFIT = np.array([30000.0, 19000.0, -700.0, 7000.0])
WATER = np.array([2500.0, 5000.0, 7000.0, 4000.0])
COST = np.array([25000.0, 44000.0, 82000.0, 47000.0])


def run(area=10, water=75000, budget=500000, profit=PROFIT, water_ha=WATER, cost=COST, **kw):
    return engine.optimize_portfolio(profit, water_ha, cost, area, water, budget, **kw)


class OptimizerTests(unittest.TestCase):
    def assert_valid(self, result, area, water, budget, water_ha=WATER, cost=COST):
        self.assertTrue(np.all(result.shares >= 0))
        self.assertTrue(np.all(result.shares.sum(axis=1) <= 1 + 1e-9))
        self.assertTrue(np.all(result.shares @ water_ha * area <= water * (1 + 1e-9)))
        self.assertTrue(np.all(result.shares @ cost * area <= budget * (1 + 1e-9)))
        self.assertTrue(np.all((result.shares > 0).sum(axis=1) <= engine.MAX_CROPS))
        for i in range(len(result.profit)):
            dominated = (result.profit >= result.profit[i]) & (result.water <= result.water[i]) & (
                (result.profit > result.profit[i]) | (result.water < result.water[i]))
            self.assertFalse(dominated.any(), "point {} is dominated".format(i))
        for index in result.strategies.values():
            self.assertTrue(0 <= index < len(result.profit))

    def test_resource_limits_from_very_low_to_very_high(self):
        for area, water, budget in ((10, 75000, 500000), (10, 20000, 500000), (10, 100, 500000),
                                    (10, 1e9, 1e11), (10, 75000, 100), (0.001, 1, 1),
                                    (10000, 1e9, 1e11), (10, 1e-3, 1e-3)):
            with self.subTest(area=area, water=water, budget=budget):
                result = run(area, water, budget)
                self.assertEqual(result.status, engine.STATUS_COMPLETED)
                self.assert_valid(result, area, water, budget)
                self.assertGreater(result.profit[result.strategies["aggressive"]], 0)

    def test_zero_resources_give_the_empty_plan(self):
        for area, water, budget in ((0, 75000, 500000), (10, 0, 500000), (10, 75000, 0)):
            with self.subTest(area=area, water=water, budget=budget):
                result = run(area, water, budget)
                self.assertEqual(result.status, engine.STATUS_NO_PLANTING)
                self.assertEqual(result.shares.sum(), 0)
                self.assertEqual(len(result.profit), 1)

    def test_no_profitable_crop_means_no_planting_never_a_loss(self):
        result = run(profit=np.array([-1.0, -5000.0, 0.0, -2.0]))
        self.assertEqual(result.status, engine.STATUS_NO_PROFIT)
        self.assertEqual(result.shares.sum(), 0)
        self.assertEqual(result.profit.tolist(), [0.0])

    def test_loss_making_crop_is_never_planted(self):
        self.assertEqual(run().shares[:, 2].sum(), 0)

    def test_empty_plan_is_always_on_the_front(self):
        result = run()
        self.assertEqual((result.profit[0], result.water[0]), (0, 0))

    def test_close_to_the_known_optimum(self):
        # Water 20000 and ample money: all of it goes to the best crop per m3.
        result = run(water=20000, budget=1e9)
        self.assertGreaterEqual(result.profit.max(), 0.99 * 30000 * 8)

    def test_max_crop_count(self):
        n = 9
        profit, water = np.linspace(10000, 18000, n), np.full(n, 3000.0)
        cost = np.full(n, 20000.0)
        result = run(profit=profit, water_ha=water, cost=cost)
        self.assert_valid(result, 10, 75000, 500000, water, cost)
        capped = engine.repair_allocations(np.full((1, n), 0.5), water, cost, 10, 75000, 500000)
        self.assertEqual(np.count_nonzero(capped), engine.MAX_CROPS)

    def test_same_seed_same_result(self):
        first, second = run(seed=7), run(seed=7)
        np.testing.assert_array_equal(first.shares, second.shares)
        self.assertEqual(first.strategies, second.strategies)

    def test_strategies_are_ordered_and_distinct(self):
        result = run()
        keys = ("conservative", "balanced", "aggressive")
        water = [result.water[result.strategies[k]] for k in keys]
        profit = [result.profit[result.strategies[k]] for k in keys]
        self.assertLess(water[0], water[1])
        self.assertLess(water[1], water[2])
        self.assertLess(profit[0], profit[1])
        self.assertLess(profit[1], profit[2])
        self.assertGreaterEqual(profit[0], engine.CONSERVATIVE_PROFIT_SHARE * profit[2])

    def test_strategy_selection_follows_the_documented_rule(self):
        profit = np.array([0, 20, 50, 80, 100.0])
        water = np.array([0, 10, 20, 70, 100.0])
        self.assertEqual(engine.select_strategies(profit, water),
                         {"conservative": 2, "balanced": 2, "aggressive": 4})

    def test_non_dominated_filter(self):
        profit = np.array([0, 10, 8, 20, 20, 10.0])
        water = np.array([0, 5, 6, 9, 12, 5.0])
        self.assertEqual(engine.non_dominated(profit, water), [0, 1, 3])

    def test_bad_arguments_are_errors_not_infeasibility(self):
        with self.assertRaises(ValueError):
            run(area=-1)
        with self.assertRaises(ValueError):
            run(water=float("nan"))
        with self.assertRaises(ValueError):
            run(water_ha=np.array([0, 1, 1, 1.0]))
        with self.assertRaises(ValueError):
            run(profit=np.array([np.inf, 1, 1, 1]))


if __name__ == "__main__":
    unittest.main()
