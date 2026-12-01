import copy
import unittest

import app as flask_app
from portfolio_optimization import CROP_AGRONOMIC_DATA


BASELINE_PAYLOAD = {
    "N": 45,
    "P": 40,
    "K": 35,
    "temperature": 26.5,
    "humidity": 70,
    "ph": 6.5,
    "rainfall": 110,
    "farm_area": 10,
    "water_limit": 75000,
    "budget": 500000,
}


class RealModelIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.client = flask_app.app.test_client()

    def _assert_portfolio_invariants(self, allocations, summary, payload):
        self.assertLessEqual(len(allocations), 5)
        total_ha = sum(row["hectares"] for row in allocations)
        self.assertLessEqual(total_ha, payload["farm_area"] + 1e-3)
        self.assertGreaterEqual(payload["farm_area"] - total_ha, -1e-3)
        self.assertLessEqual(summary["water"], payload["water_limit"] + 1e-3)
        self.assertLessEqual(summary["cultivation_cost"], payload["budget"] + 1e-2)

        for row in allocations:
            crop = row["crop"]
            ha = row["hectares"]
            pred_kg_ha = row["predicted_yield_kg_per_ha"]
            expected_tonnes = (pred_kg_ha / 1000.0) * ha
            expected_rev = expected_tonnes * CROP_AGRONOMIC_DATA[crop]["price"]
            expected_cost = CROP_AGRONOMIC_DATA[crop]["cost"] * ha
            expected_profit = expected_rev - expected_cost
            expected_water = CROP_AGRONOMIC_DATA[crop]["water"] * ha

            self.assertAlmostEqual(row["yield_tonnes_per_ha"], pred_kg_ha / 1000.0, places=3)
            self.assertAlmostEqual(row["expected_production_tonnes"], expected_tonnes, delta=0.001)
            self.assertAlmostEqual(row["expected_production_kg"], expected_tonnes * 1000.0, delta=0.5)
            self.assertAlmostEqual(row["estimated_revenue"], expected_rev, delta=15.0)
            self.assertAlmostEqual(row["cultivation_cost"], expected_cost, delta=15.0)
            self.assertAlmostEqual(row["estimated_profit"], expected_profit, delta=15.0)
            self.assertAlmostEqual(row["water_consumption_m3"], expected_water, delta=2.0)

    def test_real_model_predict_endpoint(self):
        response = self.client.post("/predict", json=BASELINE_PAYLOAD)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(len(data["candidate_crops"]), 8)
        self.assertIn("validation_mae_kg_per_ha", data["model_test_metrics"])
        self.assertAlmostEqual(data["model_test_metrics"]["validation_mae_kg_per_ha"], 496.91, places=2)
        self.assertAlmostEqual(data["model_test_metrics"]["test_r2"], 0.7022, places=4)

        # Predicted yield must differ from static CROP_AGRONOMIC_DATA yields
        self.assertNotAlmostEqual(
            data["predicted_yields"]["rice"] / 1000.0,
            CROP_AGRONOMIC_DATA["rice"]["yield"],
            places=2,
        )

        # Minor Pulses aggregate labeling and active per-crop reliability
        for pulse in ("blackgram", "lentil", "mungbean"):
            self.assertEqual(data["crop_reliability"][pulse]["model_crop_category"], "Minor Pulses")
            self.assertTrue(data["crop_reliability"][pulse]["is_aggregate_category"])
            self.assertIsNotNone(data["crop_reliability"][pulse]["validation_mae_kg_per_ha"])

        # Out-of-range check is now active (BASELINE_PAYLOAD is in-range, so 0 warnings)
        self.assertEqual(data["warnings"], [])

        # Out-of-range input triggers feature_outside_training_range warning
        out_of_range = dict(BASELINE_PAYLOAD, temperature=35.0)
        oor_resp = self.client.post("/predict", json=out_of_range)
        self.assertEqual(oor_resp.status_code, 200)
        self.assertTrue(
            any(
                w["code"] == "feature_outside_training_range" and w.get("feature") == "Temperature"
                for w in oor_resp.get_json()["warnings"]
            )
        )

        for strategy in data["strategies"].values():
            self._assert_portfolio_invariants(strategy["allocations"], strategy, BASELINE_PAYLOAD)

    def test_real_model_api_optimize_endpoint(self):
        payload = dict(BASELINE_PAYLOAD, water_limit=60000, budget=500000)
        response = self.client.post("/api/optimize", json=payload)
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(set(data["portfolios"].keys()), {
            "Conservative (Min Water)",
            "Balanced Compromise",
            "Aggressive (Max Profit)",
        })
        for portfolio in data["portfolios"].values():
            self._assert_portfolio_invariants(portfolio["allocations"], portfolio, payload)

    def test_no_feasible_solution_returns_422(self):
        infeasible = dict(BASELINE_PAYLOAD, water_limit=100, budget=100)
        response = self.client.post("/predict", json=infeasible)
        self.assertEqual(response.status_code, 422)
        self.assertFalse(response.get_json()["success"])

    def test_real_model_api_scenario_endpoint(self):
        baseline_copy = copy.deepcopy(BASELINE_PAYLOAD)
        response = self.client.post(
            "/api/scenario",
            json={
                "baseline": baseline_copy,
                "scenario": {"rainfall": 240, "temperature": 30, "water_limit": 90000},
            },
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(baseline_copy, BASELINE_PAYLOAD)
        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertIn("comparison", data)
        self.assertIn("simulation_notice", data)
        for strategy in data["baseline"]["strategies"].values():
            self._assert_portfolio_invariants(strategy["allocations"], strategy, BASELINE_PAYLOAD)
        scenario_payload = dict(BASELINE_PAYLOAD, rainfall=240, temperature=30, water_limit=90000)
        for strategy in data["scenario"]["strategies"].values():
            self._assert_portfolio_invariants(strategy["allocations"], strategy, scenario_payload)

    def test_invalid_inputs_return_400(self):
        bad_payload = dict(BASELINE_PAYLOAD, farm_area=-5)
        self.assertEqual(self.client.post("/predict", json=bad_payload).status_code, 400)
        self.assertEqual(self.client.post("/api/optimize", json={"N": "bad"}).status_code, 400)
        self.assertEqual(
            self.client.post("/api/scenario", json={"baseline": BASELINE_PAYLOAD, "scenario": {"ph": 8}}).status_code,
            400,
        )


if __name__ == "__main__":
    unittest.main()
