import unittest
import numpy as np
from trt_preflight import physical_weight_copy


class PrecisionWeightCopyTests(unittest.TestCase):
    def test_zero_stride_sdk_view_does_not_repeat_the_first_weight(self):
        original = np.arange(24, dtype=np.float32) / 17
        sdk_view = np.ndarray(original.shape, dtype=original.dtype, buffer=original, strides=(0,))
        self.assertTrue(np.all(sdk_view == original[0]))
        copied = physical_weight_copy(sdk_view)
        np.testing.assert_array_equal(copied, original)
        original[:] = 0
        self.assertTrue(np.any(copied != 0))

    def test_contiguous_half_weights_and_invalid_sizes(self):
        values = np.asarray([.5, -2, 7], dtype=np.float16)
        np.testing.assert_array_equal(physical_weight_copy(values), values)
        with self.assertRaises(ValueError):
            physical_weight_copy(np.empty(0, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
