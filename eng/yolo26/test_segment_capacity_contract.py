"""Check the R-005 fixture's contract transformation before expensive exports."""
import copy
import unittest

from segment_capacity_export import variant_contract


class SegmentCapacityContractTests(unittest.TestCase):
    def test_capacity_changes_preserve_input_and_rank_and_use_checked_payload_bounds(self):
        original = {"maxDetCapacity": 100,
                    "profile": {"images": {"min": [1, 32, 32, 3], "opt": [1, 640, 640, 3],
                                             "max": [1, 2048, 2048, 3]}},
                    "outputs": [
                        {"name": "num_detections", "dtype": "INT32", "shape": [1]},
                        {"name": "boxes", "dtype": "FLOAT", "shape": [1, 100, 4]},
                        {"name": "scores", "dtype": "FLOAT", "shape": [1, 100]},
                        {"name": "class_ids", "dtype": "INT32", "shape": [1, 100]},
                        {"name": "masks", "dtype": "UINT8", "shape": [1, 100, "source_height", "source_width"]}]}
        saved = copy.deepcopy(original)
        expected = [(50, 2048, 209716404), (100, 2048, 419432804),
                    (300, 1280, 491527204), (300, 2048, 1258298404)]
        for capacity, maximum, total in expected:
            with self.subTest(capacity=capacity, maximum=maximum):
                variant = variant_contract(original, capacity, maximum)
                self.assertEqual(total, sum(x["maximumBytes"] for x in variant["outputs"]))
                self.assertEqual([1], variant["outputs"][0]["shape"])
                self.assertEqual([1, capacity, "source_height", "source_width"], variant["outputs"][-1]["shape"])
                self.assertEqual(saved["profile"]["images"]["min"], variant["profile"]["images"]["min"])
                self.assertEqual(saved["profile"]["images"]["opt"], variant["profile"]["images"]["opt"])
                self.assertEqual(total <= 536870912, maximum == 1280 or capacity <= 100)
        self.assertEqual(saved, original)


if __name__ == "__main__":
    unittest.main()
