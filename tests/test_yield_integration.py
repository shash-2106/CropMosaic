import math
import unittest

import numpy as np
import pandas as pd

from ml.yield_prediction import (
    YieldPredictionError,
    map_crop_name,
    predict_crop_yields,
)


class FakePipeline:
    def predict(self, frame):
        return np.array([1000.0 + index * 100.0 for index in range(len(frame))])


class YieldPredictionTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = FakePipeline()
        self.inputs = {
            "nitrogen": 80,
            "phosphorus": 40,
            "potassium": 40,
            "temperature": 28,
            "humidity": 75,
            "ph": 6.5,
            "rainfall": 900,
        }

    def test_predict_multiple_candidate_crops(self):
        predictions = predict_crop_yields(
            self.pipeline, self.inputs, ["rice", "maize", "chickpea"]
        )
        self.assertEqual(set(predictions), {"rice", "maize", "chickpea"})
        self.assertTrue(all(math.isfinite(v) and v >= 0 for v in predictions.values()))

    def test_missing_input(self):
        inputs = dict(self.inputs)
        del inputs["rainfall"]
        with self.assertRaises(YieldPredictionError):
            predict_crop_yields(self.pipeline, inputs, ["rice"])

    def test_invalid_input(self):
        inputs = dict(self.inputs)
        inputs["temperature"] = "invalid"
        with self.assertRaises(YieldPredictionError):
            predict_crop_yields(self.pipeline, inputs, ["rice"])

    def test_unknown_crop(self):
        with self.assertRaises(YieldPredictionError):
            map_crop_name("dragonfruit")

    def test_reject_negative_prediction(self):
        class NegativePipeline:
            def predict(self, frame):
                return np.array([-1.0])

        with self.assertRaisesRegex(RuntimeError, "negative prediction"):
            predict_crop_yields(NegativePipeline(), self.inputs, ["rice"])

    def test_fewer_than_two_candidates_is_supported_by_api_shape(self):
        predictions = predict_crop_yields(
            self.pipeline, self.inputs, ["rice"]
        )
        self.assertEqual(predictions, {"rice": 1000.0})


if __name__ == "__main__":
    unittest.main()
