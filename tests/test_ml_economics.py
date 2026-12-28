import json
import os
import unittest

import pandas as pd

from cropmosaic import economics, recommend, validation
from ml import yield_prediction as ml
from tests.payloads import CONDITIONS, RESOURCES

ALL = list(economics.CROPS)


class ModelInputTests(unittest.TestCase):
    def test_pulses_use_the_season_they_were_trained_with(self):
        for crop in ("mungbean", "blackgram", "lentil"):
            self.assertEqual(ml.SEASONS[ml.map_crop_name(crop)], "Whole Year")

    def test_code_metadata_and_pipeline_agree(self):
        self.assertEqual(ml.MODEL_METADATA["crop_season_mapping"], ml.TRAINING_SEASONS)
        preprocessor = recommend.get_pipeline().named_steps
        encoder = next(
            transformer for step in preprocessor.values() if hasattr(step, "transformers_")
            for _, transformer, columns in step.transformers_ if "Crop" in list(columns))
        encoder = getattr(encoder, "steps", [(None, encoder)])[-1][1]
        crops, seasons = encoder.categories_[0], encoder.categories_[1]
        self.assertEqual(set(crops), set(ml.TRAINING_SEASONS))
        self.assertEqual(set(seasons), set(ml.TRAINING_SEASONS.values()))

    def test_every_supported_crop_gets_a_yield(self):
        inputs = {validation.CONDITION_FIELDS[k][0]: v for k, v in CONDITIONS.items()}
        yields = ml.predict_crop_yields(recommend.get_pipeline(), inputs, ALL)
        self.assertEqual(set(yields), set(ALL))
        self.assertTrue(all(v > 0 for v in yields.values()))

    def test_out_of_range_and_monthly_rainfall_warn(self):
        codes = [w["code"] for w in recommend.condition_warnings(
            {**CONDITIONS, "mean_annual_temperature_c": 35, "annual_rainfall_mm": 110})]
        self.assertEqual(sorted(codes), ["outside_training_range", "rainfall_looks_monthly"])
        self.assertEqual(recommend.condition_warnings(CONDITIONS), [])

    def test_impossible_values_are_rejected(self):
        body = {"season": "kharif", "resources": RESOURCES,
                "conditions": {**CONDITIONS, "soil_ph": 20, "fertilizer_n_kg_per_ha": -1}}
        with self.assertRaises(validation.ValidationError) as caught:
            validation.optimization_request(body)
        self.assertEqual(set(caught.exception.fields),
                         {"conditions.soil_ph", "conditions.fertilizer_n_kg_per_ha"})

    def test_wrong_season_crop_is_rejected(self):
        body = {"season": "rabi", "resources": RESOURCES, "conditions": CONDITIONS,
                "crops": ["rice"]}
        with self.assertRaises(validation.ValidationError):
            validation.optimization_request(body)


class EconomicsTests(unittest.TestCase):
    def test_every_price_names_a_source(self):
        for crop, row in economics.CROPS.items():
            self.assertIn(row["price_source"], economics.ECONOMICS["sources"], crop)

    def test_unit_conversions(self):
        # 2000 kg milled rice -> 2985 kg paddy -> 29.85 quintals x 2441
        terms = economics.crop_terms("rice")
        self.assertAlmostEqual(economics.revenue_per_ha(2000, terms), 2000 / 0.67 / 100 * 2441, 0)
        # 340 kg lint is 1000 kg seed cotton
        terms = economics.crop_terms("cotton")
        self.assertAlmostEqual(economics.revenue_per_ha(340, terms), 10 * 8267, 0)
        # Maize needs no conversion; cost = 1544 per quintal x 28.47 quintals
        self.assertAlmostEqual(economics.cost_per_ha("maize"), 1544 * 28.47, 4)

    def test_overrides_replace_terms(self):
        terms = economics.crop_terms("maize", {"price_inr_per_quintal": 100,
                                               "cost_inr_per_ha": 5})
        self.assertEqual(economics.revenue_per_ha(1000, terms), 1000)
        self.assertEqual(terms["cost_inr_per_ha"], 5)

    def test_run_outputs_add_up(self):
        run = recommend.recommend("kharif", RESOURCES, CONDITIONS)
        self.assertEqual(run["status"], "completed")
        yields = {c["crop"]: c for c in run["crops"]}
        for strategy in run["strategies"]:
            rows, totals = strategy["allocations"], strategy["totals"]
            for name in ("revenue_inr", "cost_inr", "profit_inr", "water_m3"):
                self.assertAlmostEqual(sum(r[name] for r in rows), totals[name], delta=0.1)
            for r in rows:
                crop = yields[r["crop"]]
                self.assertAlmostEqual(r["production_t"],
                                       r["predicted_yield_kg_per_ha"] * r["area_ha"] / 1000, 2)
                self.assertAlmostEqual(
                    r["revenue_inr"],
                    r["market_quantity_t"] * 10 * r["price_inr_per_quintal"], delta=10)
                self.assertAlmostEqual(r["cost_inr"], crop["cost_inr_per_ha"] * r["area_ha"],
                                       delta=10)
                self.assertAlmostEqual(r["profit_inr"], r["revenue_inr"] - r["cost_inr"], 1)
            self.assertTrue(all(c["satisfied"] for c in strategy["constraints"].values()))
        json.dumps(run, allow_nan=False)

    def test_all_loss_making_prices_advise_against_planting(self):
        cheap = {c: {"price_inr_per_quintal": 1} for c in ALL}
        run = recommend.recommend("kharif", RESOURCES, CONDITIONS, overrides=cheap)
        self.assertEqual(run["status"], "no_profitable_crops")
        self.assertTrue(all(s["totals"]["planted_area_ha"] == 0 for s in run["strategies"]))


if __name__ == "__main__":
    unittest.main()
