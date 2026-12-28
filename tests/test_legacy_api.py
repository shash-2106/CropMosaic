"""The old page must keep working without a database."""
import unittest

from cropmosaic import create_app
from tests.payloads import LEGACY

app = create_app({"RATE_LIMIT_ENABLED": False, "DATABASE_URL": ""})


class LegacyApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_optimize_keeps_its_shape(self):
        data = self.client.post("/api/optimize", json=LEGACY).get_json()
        self.assertEqual(set(data["portfolios"]), {
            "Conservative (Min Water)", "Balanced Compromise", "Aggressive (Max Profit)"})
        self.assertEqual(len(data["viable_candidates"]), 8)
        row = data["portfolios"]["Aggressive (Max Profit)"]["allocations"][0]
        for key in ("crop", "hectares", "percentage", "estimated_profit", "cultivation_cost",
                    "water_consumption_m3", "expected_production_tonnes"):
            self.assertIn(key, row)
        self.assertIn("rainfall_looks_monthly", [w["code"] for w in data["warnings"]])

    def test_predict_and_scenario(self):
        self.assertTrue(self.client.post("/predict", json=LEGACY).get_json()["success"])
        response = self.client.post("/api/scenario", json={
            "baseline": LEGACY, "scenario": {"water_limit": 20000}})
        self.assertEqual(response.status_code, 200)
        delta = response.get_json()["comparison"]["strategies"]["aggressive"]["metrics"]
        self.assertLess(delta["water"]["difference"], 0)
        self.assertLess(delta["profit"]["difference"], 0)

    def test_tight_limits_are_not_reported_infeasible(self):
        response = self.client.post("/predict", json=dict(LEGACY, water_limit=100, budget=100))
        self.assertEqual(response.status_code, 200)

    def test_invalid_input(self):
        for body in (dict(LEGACY, farm_area=-5), {"N": "bad"}, [1], dict(LEGACY, ph="nan")):
            self.assertEqual(self.client.post("/api/optimize", json=body).status_code, 400, body)
        self.assertEqual(self.client.post("/api/optimize", data="x").status_code, 400)
        self.assertEqual(self.client.post("/api/scenario", json={
            "baseline": LEGACY, "scenario": {"ph": 8}}).status_code, 400)

    def test_only_listed_files_are_served(self):
        for path in ("/app.py", "/./app.py", "/.git/config", "/README.md", "/.env",
                     "/model/yield_prediction_pipeline.pkl", "/Crop_recommendation.csv",
                     "/static/app.py", "/%2e%2e/app.py"):
            self.assertEqual(self.client.get(path).status_code, 404, path)
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_foreign_origin_gets_no_cors_header(self):
        response = self.client.options("/api/optimize", headers={
            "Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
        self.assertNotIn("Access-Control-Allow-Origin", response.headers)

    def test_v1_without_database_is_503_not_a_crash(self):
        response = self.client.post("/api/v1/auth/login",
                                    json={"email": "a@b.co", "password": "x" * 10})
        self.assertEqual(response.status_code, 503)


if __name__ == "__main__":
    unittest.main()
