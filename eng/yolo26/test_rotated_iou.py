import math
import unittest
import numpy as np
from compare import rotated_box_iou


class RotatedBoxComparisonTests(unittest.TestCase):
    def test_large_source_translation_does_not_drop_nearly_identical_corners(self):
        a = np.array([804.34918, 1810.2333, 187.04213, 34.962776, 1.4173949], dtype=np.float32)
        b = np.array([804.34918, 1810.2333, 187.042, 34.962753, 1.4173948], dtype=np.float32)
        self.assertGreater(rotated_box_iou(a, b), .9999)
        offset = np.array([10000, -10000, 0, 0, 0], dtype=np.float32)
        self.assertAlmostEqual(rotated_box_iou(a, b), rotated_box_iou(a + offset, b + offset), places=5)

    def test_known_axis_aligned_intersection_and_equivalent_angle(self):
        a = np.array([0, 0, 4, 2, 0], dtype=np.float32)
        b = np.array([2, 0, 4, 2, 0], dtype=np.float32)
        self.assertAlmostEqual(rotated_box_iou(a, b), 1/3, places=6)
        b[0] = 5
        self.assertEqual(rotated_box_iou(a, b), 0)
        equivalent = np.array([0, 0, 2, 4, math.pi/2], dtype=np.float32)
        self.assertAlmostEqual(rotated_box_iou(a, equivalent), 1, places=6)

    def test_rotated_square_analytic_intersection_and_containment(self):
        first = np.array([0, 0, 2, 2, 0], dtype=np.float64)
        second = np.array([0, 0, 2, 2, math.pi/4], dtype=np.float64)
        self.assertAlmostEqual(rotated_box_iou(first, second), 1 / math.sqrt(2), places=12)
        second = np.array([0, 0, 1, 1, math.pi/6], dtype=np.float64)
        self.assertAlmostEqual(rotated_box_iou(first, second), .25, places=12)


if __name__ == "__main__":
    unittest.main()
