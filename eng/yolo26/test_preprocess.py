"""Independent pixel regressions against pinned OpenCV/Pillow implementations."""
import unittest
import cv2
import numpy as np
import onnxruntime as ort
from onnx import helper as H, TensorProto as T
from PIL import Image
from torchvision.transforms import Resize, CenterCrop
from onnx_graph import Graph


def session(kind, target):
    g = Graph()
    g.dimensions()
    value = g.classify_preprocess(target) if kind == "classify" else g.letterbox(target)
    g.out("pixels", value)
    model = H.make_model(H.make_graph(g.nodes, kind,
        [H.make_tensor_value_info("images", T.UINT8, [1, "H", "W", 3])],
        [H.make_tensor_value_info("pixels", T.FLOAT, [1, 3, target, target])], initializer=g.initializers),
        opset_imports=[H.make_opsetid("", 20)], ir_version=10)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(model.SerializeToString(), sess_options=options, providers=["CPUExecutionProvider"])


class PreprocessTests(unittest.TestCase):
    def test_opencv_integer_path_and_border_rows(self):
        random = np.random.default_rng(401)
        for target in (640, 768):
            runtime = session("letterbox", target)
            for height, width in ((32, 32), (32, 61), (359, 641), (1080, 810)):
                with self.subTest(target=target, height=height, width=width):
                    image = random.integers(0, 256, (height, width, 3), dtype=np.uint8)
                    ratio = min(target / height, target / width)
                    rh, rw = round(height * ratio), round(width * ratio)
                    top, left = round((target-rh)/2-.1), round((target-rw)/2-.1)
                    expected = cv2.copyMakeBorder(cv2.resize(image, (rw, rh)), top,
                        target-rh-top, left, target-rw-left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
                    actual = runtime.run(None, {"images": image[None]})[0][0].transpose(1, 2, 0)
                    actual = np.round(actual * 255).astype(np.uint8)
                    # OpenCV's CPU SIMD routes can differ by one at a coefficient tie.
                    difference = np.abs(actual.astype(np.int16)-expected.astype(np.int16))
                    self.assertLessEqual(int(difference.max()), 1)
                    self.assertLess(float(np.mean(difference != 0)), .0001)

    def test_pillow_antialias_and_center_crop(self):
        runtime = session("classify", 224)
        random = np.random.default_rng(402)
        for height, width in ((32, 61), (359, 641), (1080, 810)):
            with self.subTest(height=height, width=width):
                image = random.integers(0, 256, (height, width, 3), dtype=np.uint8)
                expected = np.asarray(CenterCrop(224)(Resize(224)(Image.fromarray(image))))
                actual = runtime.run(None, {"images": image[None]})[0][0].transpose(1, 2, 0)
                difference = np.abs(np.round(actual * 255).astype(np.int16)-expected.astype(np.int16))
                self.assertLessEqual(int(difference.max()), 1)
                self.assertLess(float(np.mean(difference != 0)), .005)


if __name__ == "__main__":
    unittest.main()
