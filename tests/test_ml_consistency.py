import json
import os
import unittest

import joblib
import numpy as np
import pandas as pd

from cropmosaic import recommend, validation
from ml import evaluation as ev
from ml import yield_prediction as ml
from tests.payloads import CONDITIONS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as handle:
        return json.load(handle)


INPUTS = {validation.CONDITION_FIELDS[k][0]: v for k, v in CONDITIONS.items()}
COLUMNS = ["Crop", "Season", "Temperature", "Rainfall", "Humidity", "pH", "Nitrogen",
           "Phosphorus", "Potassium"]


class FeatureSchemaTests(unittest.TestCase):
    def test_code_files_and_pipeline_use_one_column_order(self):
        metadata = ml.MODEL_METADATA["feature_columns"]
        self.assertEqual(ml.FEATURE_COLUMNS, COLUMNS)
        self.assertEqual(metadata["categorical"] + metadata["numerical"], COLUMNS)
        stored = read("model", "feature_columns.json")
        self.assertEqual(stored["features"], COLUMNS)
        self.assertEqual(list(recommend.get_pipeline().feature_names_in_), COLUMNS)

    def test_inference_matches_the_saved_pipeline_called_directly(self):
        direct = pd.DataFrame([{
            "Crop": "Rice", "Season": "Kharif", "Temperature": 26.5, "Rainfall": 900,
            "Humidity": 60, "pH": 6.5, "Nitrogen": 45, "Phosphorus": 40, "Potassium": 35,
        }])[COLUMNS]
        pipeline = joblib.load(os.path.join(ROOT, "model", "yield_prediction_pipeline.pkl"))
        self.assertAlmostEqual(
            ml.predict_crop_yields(recommend.get_pipeline(), INPUTS, ["rice"])["rice"],
            float(pipeline.predict(direct)[0]), places=2)

    def test_each_input_reaches_its_own_column(self):
        seen = []

        class Spy:
            def predict(self, frame):
                seen.append(frame.iloc[0].to_dict())
                return np.ones(len(frame))

        values = dict(nitrogen=1, phosphorus=2, potassium=3, temperature=4, humidity=5,
                      ph=6, rainfall=7)
        ml.predict_crop_yields(Spy(), values, ["rice"])
        for name, column in (("nitrogen", "Nitrogen"), ("phosphorus", "Phosphorus"),
                             ("potassium", "Potassium"), ("temperature", "Temperature"),
                             ("humidity", "Humidity"), ("ph", "pH"), ("rainfall", "Rainfall")):
            self.assertEqual(seen[0][column], values[name])

    def test_published_evaluation_belongs_to_the_shipped_model(self):
        summary = read("model", "evaluation.json")
        self.assertEqual(summary["model_sha256"], recommend.model_hash())
        self.assertEqual(set(summary["crops"]), set(ml.TRAINING_SEASONS))


class ProvenanceTests(unittest.TestCase):
    def test_reference_falls_back_from_district_to_state_to_country(self):
        from cropmosaic import provenance
        for location, level in (
                ({"state": "Karnataka", "district": "tumkur"}, "district"),
                ({"state": "karnataka", "district": "Nowhere"}, "state"),
                (None, "national")):
            reference = provenance.historical_reference("Rice", location)
            self.assertEqual(reference["level"], level, location)
            self.assertGreater(reference["yield_kg_per_ha"], 0)
        self.assertIsNone(provenance.historical_reference("Dragonfruit"))

    RESOURCES = {"area_ha": 10, "water_m3": 75000, "budget_inr": 500000}
    TUMKUR = {"state": "Karnataka", "district": "Tumkur"}

    def run_for(self, **kwargs):
        return recommend.recommend("kharif", self.RESOURCES, CONDITIONS, **kwargs)

    def assert_planned_on(self, run, source):
        for crop in run["crops"]:
            self.assertEqual(crop["yield_source"], source, crop["crop"])
            expected = (crop["predicted_yield_kg_per_ha"] if source == "model"
                        else crop["historical_reference"]["yield_kg_per_ha"])
            self.assertEqual(crop["planning_yield_kg_per_ha"], expected)

    def test_district_then_state_median_is_the_default(self):
        self.assert_planned_on(self.run_for(location=self.TUMKUR), "district_median")
        self.assert_planned_on(
            self.run_for(location={"state": "Karnataka", "district": "?"}), "state_median")

    def test_without_local_history_the_model_is_used_not_the_national_figure(self):
        for location in (None, {"state": "Atlantis", "district": "?"}):
            run = self.run_for(location=location)
            self.assert_planned_on(run, "model")
            self.assertEqual(run["crops"][0]["historical_reference"]["level"], "national")

    def test_model_can_still_be_chosen(self):
        run = self.run_for(location=self.TUMKUR, yield_source="model")
        self.assert_planned_on(run, "model")
        self.assertEqual(run["strategies"], self.run_for()["strategies"])

    def test_conditions_are_reported_as_unused_under_medians(self):
        wet = {**CONDITIONS, "annual_rainfall_mm": 2000}
        first = self.run_for(location=self.TUMKUR)
        second = recommend.recommend("kharif", self.RESOURCES, wet, location=self.TUMKUR)
        self.assertEqual(first["pareto_front"], second["pareto_front"])
        self.assertIn("conditions_not_used", [w["code"] for w in second["warnings"]])

    def test_interval_stays_around_the_model_prediction(self):
        run = self.run_for(location=self.TUMKUR)
        self.assertEqual(run["model"]["version"], recommend.model_hash()[:12])
        for crop in run["crops"]:
            interval = crop["prediction_interval"]
            self.assertLessEqual(interval["lower_kg_per_ha"], crop["predicted_yield_kg_per_ha"])
            self.assertGreaterEqual(interval["upper_kg_per_ha"],
                                    crop["predicted_yield_kg_per_ha"])

    def test_intervals_are_withheld_for_a_different_model(self):
        from cropmosaic import provenance
        self.assertIsNone(
            provenance.for_crop("Rice", 2000, "0" * 64)["prediction_interval"])


class BaselineTests(unittest.TestCase):
    def test_median_uses_the_same_window_and_resists_one_bad_year(self):
        history = self.history()
        history.loc[history.Year == 2006, "Yield"] = 1e6
        target = self.targets(("A, S", "Rice", "Kharif", 2008))
        self.assertEqual(ev.five_year_district(history, target, statistic="median")[0][0], 2005)
    def history(self):
        rows = [("A, S", "Rice", "Kharif", year, float(year)) for year in range(2000, 2011)]
        rows += [("B, S", "Rice", "Kharif", 2010, 100.0), ("C, S", "Rice", "Kharif", 1990, 7.0)]
        return pd.DataFrame(rows, columns=["Region", "Crop", "Season", "Year", "Yield"])

    def targets(self, *rows):
        return pd.DataFrame(rows, columns=["Region", "Crop", "Season", "Year"])

    def test_only_the_five_earlier_years_count(self):
        target = self.targets(("A, S", "Rice", "Kharif", 2008))
        values, level = ev.five_year_district(self.history(), target)
        self.assertEqual((values[0], level[0]), (np.mean([2003, 2004, 2005, 2006, 2007]),
                                                 "five_year"))
        future = self.history()
        future.loc[future.Year >= 2008, "Yield"] = 1e9
        self.assertEqual(ev.five_year_district(future, target)[0][0], values[0])

    def test_frozen_window_stops_at_the_origin(self):
        values, _ = ev.five_year_district(
            self.history(), self.targets(("A, S", "Rice", "Kharif", 2010)), origin=2005)
        self.assertEqual(values[0], 2003)

    def test_missing_history_falls_back_and_says_so(self):
        targets = self.targets(("C, S", "Rice", "Kharif", 2008), ("D, S", "Rice", "Kharif", 2008))
        values, level = ev.five_year_district(self.history(), targets)
        self.assertEqual(list(level), ["all_prior", "crop_mean"])
        self.assertEqual(values[0], 7.0)

    def test_metrics_and_conformal_quantile(self):
        scores = ev.metrics([1, 2, 3], [2, 3, 4])
        self.assertEqual((scores["mae"], scores["rmse"], scores["bias"], scores["r2"]),
                         (1, 1, 1, -0.5))
        self.assertEqual(ev.conformal_half_width(range(1, 10), 0.8), 8)
        self.assertIsNone(ev.conformal_half_width([1, 2, 3], 0.9))


if __name__ == "__main__":
    unittest.main()
