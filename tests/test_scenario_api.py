import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import app as flask_app
import ml.yield_prediction as yield_prediction
from ml.yield_prediction import crop_reliability, input_range_warnings
from portfolio_optimization import repair_and_normalize_allocations


BASELINE = {
    "N": 45,
    "P": 40,
    "K": 35,
    "temperature": 26.5,
    "humidity": 70,
    "ph": 6.5,
    "rainfall": 110,
    "farm_area": 5,
    "water_limit": 75000,
    "budget": 500000,
}


def scenario_result(rainfall):
    profit = 100.0 + float(rainfall)
    allocations = [{
        "crop": "rice",
        "hectares": 1.0,
        "percentage": 20.0,
        "predicted_yield_kg_per_ha": 3000.0,
        "yield_tonnes_per_ha": 3.0,
        "expected_production_kg": 3000.0,
        "expected_production_tonnes": 3.0,
        "estimated_revenue": profit + 100.0,
        "cultivation_cost": 100.0,
        "estimated_profit": profit,
        "water_consumption_m3": 12000.0,
        "reliability": {"category": "Reliability not established"},
    }]
    strategies = {
        key: {
            "profit": profit,
            "revenue": profit + 100.0,
            "water": 12000.0,
            "expected_production_tonnes": 3.0,
            "cultivation_cost": 100.0,
            "allocations": copy.deepcopy(allocations),
        }
        for key in ("aggressive", "balanced", "conservative")
    }
    return {
        "success": True,
        "candidate_crops": ["rice"],
        "predicted_yields": {"rice": 3000.0},
        "crop_reliability": {"rice": {"category": "Reliability not established"}},
        "crop_suitability": [],
        "warnings": [],
        "model_test_metrics": None,
        "strategies": strategies,
    }


class FakePipeline:
    def predict(self, frame):
        return np.arange(2500.0, 2500.0 + len(frame) * 100.0, 100.0)


class ScenarioApiTests(unittest.TestCase):
    def setUp(self):
        self.client = flask_app.app.test_client()

    def test_scenario_inputs_are_independent_for_environment_and_water_changes(self):
        original = copy.deepcopy(BASELINE)
        change_cases = [
            {"rainfall": 220},
            {"temperature": 31},
            {"humidity": 82},
            {"water_limit": 90000},
            {"water_availability": 90000},
            {"rainfall": 220, "temperature": 31, "humidity": 82, "water_limit": 90000},
        ]
        for overrides in change_cases:
            calls = []

            def fake_optimize(inputs):
                calls.append(copy.deepcopy(inputs))
                return scenario_result(inputs["rainfall"]), ["rice"], None

            with patch.object(flask_app, "optimize_and_format", side_effect=fake_optimize):
                response = self.client.post(
                    "/api/scenario",
                    json={"baseline": original, "scenario": overrides},
                )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], original)
            for key, value in overrides.items():
                canonical = "water_limit" if key == "water_availability" else key
                self.assertEqual(calls[1][canonical], value)
            self.assertEqual(original, BASELINE)

    def test_scenario_response_compares_all_strategy_metrics(self):
        with patch.object(
            flask_app,
            "optimize_and_format",
            side_effect=lambda inputs: (
                scenario_result(inputs["rainfall"]), ["rice"], None
            ),
        ):
            response = self.client.post(
                "/api/scenario",
                json={
                    "baseline": BASELINE,
                    "scenario": {"rainfall": 210},
                },
            )
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        delta = payload["comparison"]["strategies"]["aggressive"]["metrics"]["profit"]
        self.assertEqual(delta["difference"], 100.0)
        self.assertAlmostEqual(delta["difference_percent"], 47.62, places=2)
        self.assertIn("crop_allocations", payload["comparison"]["strategies"]["balanced"])
        self.assertIn("does not guarantee", payload["simulation_notice"])

    def test_scenario_rejects_missing_or_unsupported_changes(self):
        response = self.client.post("/api/scenario", json={"baseline": BASELINE})
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/api/scenario",
            json={"baseline": BASELINE, "scenario": {"ph": 7}},
        )
        self.assertEqual(response.status_code, 400)

    def test_no_feasible_scenario_returns_unprocessable(self):
        def fake_optimize(inputs):
            if inputs["rainfall"] != BASELINE["rainfall"]:
                return None, None, "No feasible portfolio."
            return scenario_result(inputs["rainfall"]), ["rice"], None

        with patch.object(flask_app, "optimize_and_format", side_effect=fake_optimize):
            response = self.client.post(
                "/api/scenario",
                json={"baseline": BASELINE, "scenario": {"rainfall": 400}},
            )
        self.assertEqual(response.status_code, 422)

    def test_zero_baseline_percentage_is_not_divided(self):
        result = flask_app._difference(0, 20)
        self.assertEqual(result["difference"], 20)
        self.assertIsNone(result["difference_percent"])

    def test_missing_metadata_does_not_claim_reliability_or_ranges(self):
        with patch.dict(yield_prediction.MODEL_METADATA, {}, clear=True):
            reliability = crop_reliability("Rice", 3000)
            warnings = input_range_warnings({
                "temperature": 25,
                "rainfall": 100,
                "humidity": 70,
                "ph": 6.5,
                "nitrogen": 40,
                "phosphorus": 30,
                "potassium": 20,
            })
        self.assertEqual(reliability["category"], "Reliability not established")
        self.assertIsNone(reliability["validation_mae_kg_per_ha"])
        self.assertEqual(warnings[0]["code"], "training_ranges_unavailable")

    def test_metadata_ranges_and_validation_metrics_are_applied_without_clipping(self):
        metadata = {
            "feature_ranges": {
                "Temperature": {"min": 5, "max": 35},
                "Rainfall": {"min": 100, "max": 800},
            },
            "crop_validation_metrics": {
                "Rice": {"mae_kg_per_ha": 100, "observations": 20}
            },
            "minimum_crop_validation_observations": 10,
        }
        inputs = {
            "temperature": 40,
            "rainfall": 900,
            "humidity": 70,
            "ph": 6.5,
            "nitrogen": 40,
            "phosphorus": 30,
            "potassium": 20,
        }
        with patch.dict(yield_prediction.MODEL_METADATA, metadata, clear=True):
            warnings = input_range_warnings(inputs)
            reliability = crop_reliability("Rice", 1000)
        self.assertEqual(len(warnings), 2)
        self.assertEqual(inputs["temperature"], 40)
        self.assertEqual(reliability["category"], "Lower relative validation error")
        self.assertEqual(reliability["validation_mae_kg_per_ha"], 100)

    def test_allocation_repair_preserves_five_crop_cap_and_unplanted_area(self):
        fractions = repair_and_normalize_allocations(
            np.array([0.3, 0.25, 0.2, 0.15, 0.1, 0.05, 0.01]), max_crops=5
        )
        self.assertEqual(np.count_nonzero(fractions), 5)
        self.assertLessEqual(float(np.sum(fractions)), 1.0)

    def test_optimization_cost_and_production_units_match_allocations(self):
        observed_problem = {}

        def fake_minimize(problem, *args, **kwargs):
            observed_problem["yields"] = problem.predicted_yields.copy()
            n = problem.n_var
            weights = np.array([
                np.linspace(0.7, 0.1, n),
                np.linspace(0.1, 0.7, n),
                np.full(n, 0.15),
            ])
            objectives = []
            constraints = []
            for row in weights:
                output = {}
                problem._evaluate(row, output)
                objectives.append(output["F"])
                constraints.append(output["G"])
            return SimpleNamespace(
                X=weights,
                F=np.asarray(objectives),
                G=np.asarray(constraints),
            )

        payload = dict(BASELINE, water_limit=1_000_000, budget=10_000_000)
        with patch.object(flask_app, "yield_pipeline", FakePipeline()), patch.object(
            flask_app, "minimize", side_effect=fake_minimize
        ):
            result, _, error = flask_app.optimize_and_format(payload)
        self.assertIsNone(error)
        self.assertTrue(len(observed_problem["yields"]) >= 2)

        for strategy in result["strategies"].values():
            allocations = strategy["allocations"]
            self.assertLessEqual(len(allocations), 5)
            self.assertLessEqual(sum(row["hectares"] for row in allocations), payload["farm_area"] + 1e-8)
            self.assertLessEqual(strategy["water"], payload["water_limit"])
            self.assertLessEqual(strategy["cultivation_cost"], payload["budget"])
            for row in allocations:
                self.assertAlmostEqual(
                    row["expected_production_tonnes"],
                    row["predicted_yield_kg_per_ha"] / 1000.0 * row["hectares"],
                    places=3,
                )
                self.assertAlmostEqual(
                    row["estimated_profit"],
                    row["estimated_revenue"] - row["cultivation_cost"],
                    places=1,
                )
            self.assertAlmostEqual(
                strategy["profit"],
                sum(row["estimated_profit"] for row in allocations),
                places=1,
            )

    def test_scenario_reuses_loaded_model(self):
        loaded_pipeline = flask_app.yield_pipeline
        with patch.object(flask_app, "load_yield_pipeline") as load_pipeline, patch.object(
            flask_app,
            "optimize_and_format",
            side_effect=lambda inputs: (
                scenario_result(inputs["rainfall"]), ["rice"], None
            ),
        ):
            response = self.client.post(
                "/api/scenario",
                json={"baseline": BASELINE, "scenario": {"rainfall": 200}},
            )
        self.assertEqual(response.status_code, 200)
        self.assertIs(flask_app.yield_pipeline, loaded_pipeline)
        load_pipeline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
