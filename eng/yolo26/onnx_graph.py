"""Standard ONNX graph composition for decoded UInt8 images and final task outputs."""
from __future__ import annotations

import math
import numpy as np
import onnx
from onnx import TensorProto as T, helper as H, numpy_helper as N


class Graph:
    def __init__(self):
        self.nodes = []
        self.initializers = []
        self.serial = 0

    def name(self, hint):
        self.serial += 1
        return f"jyppx/{hint}_{self.serial}"

    def c(self, value, dtype=np.int64):
        name = self.name("constant")
        self.initializers.append(N.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def op(self, kind, *inputs, **attrs):
        outputs = [self.name(kind) for _ in range(2 if kind == "TopK" else 1)]
        self.nodes.append(H.make_node(kind, list(inputs), outputs, name=outputs[0], **attrs))
        return tuple(outputs) if kind == "TopK" else outputs[0]

    def f(self, value):
        return self.c(value, np.float32)

    def cast(self, x, dtype=T.FLOAT):
        return self.op("Cast", x, to=dtype)

    def cat(self, *xs, axis=0):
        return self.op("Concat", *xs, axis=axis)

    def gather(self, x, indices, axis=0):
        return self.op("Gather", x, self.c(indices), axis=axis)

    def unsqueeze(self, x, axes):
        return self.op("Unsqueeze", x, self.c(axes))

    def reshape(self, x, shape):
        return self.op("Reshape", x, self.c(shape) if isinstance(shape, list) else shape)

    def slice(self, x, starts, ends, axes):
        return self.op("Slice", x, self.c(starts) if isinstance(starts, list) else starts,
                       self.c(ends) if isinstance(ends, list) else ends, self.c(axes))

    def reduce(self, kind, x, axes, keepdims=0):
        return self.op(kind, x, self.c(axes), keepdims=keepdims)

    def resize(self, x, sizes, antialias=0):
        attrs = dict(mode="linear", coordinate_transformation_mode="half_pixel")
        if antialias:
            attrs["antialias"] = antialias
            attrs["exclude_outside"] = 1
        return self.op("Resize", x, "", "", sizes, **attrs)

    def out(self, name, x):
        # UINT8 is an I/O type in TensorRT 10, so a final Cast must write directly
        # to the public output instead of producing an intermediate UINT8 tensor.
        if self.nodes and list(self.nodes[-1].output) == [x]:
            self.nodes[-1].output[0] = name
        else:
            self.nodes.append(H.make_node("Identity", [x], [name], name="jyppx/output/" + name))

    def dimensions(self):
        shape = self.op("Shape", "images")
        self.hw = self.gather(shape, [1, 2])
        self.wh = self.gather(shape, [2, 1])
        self.h = self.gather(shape, [1])
        self.w = self.gather(shape, [2])
        self.hwf = self.cast(self.hw)
        self.whf = self.cast(self.wh)

    def letterbox(self, target):
        ratio = self.op("Div", self.f([target, target]), self.hwf)
        self.gain = self.reduce("ReduceMin", ratio, [0], keepdims=1)
        resized = self.op("Round", self.op("Mul", self.hwf, self.gain))
        self.resized = self.cast(resized, T.INT64)
        remaining = self.op("Sub", self.f([target, target]), resized)
        half = self.op("Div", remaining, self.f(2))
        self.top_left = self.cast(self.op("Round", self.op("Sub", half, self.f(0.1))), T.INT64)
        bottom_right = self.cast(self.op("Round", self.op("Add", half, self.f(0.1))), T.INT64)
        image = self.op("Transpose", self.cast("images"), perm=[0, 3, 1, 2])
        image = self.opencv_resize(image, self.resized)
        pads = self.cat(self.c([0, 0]), self.top_left, self.c([0, 0]), bottom_right)
        image = self.op("Pad", image, pads, self.f(114), mode="constant")
        return self.op("Div", image, self.f(255))

    def opencv_resize(self, image, size):
        # OpenCV INTER_LINEAR UInt8 uses 11-bit interpolation coefficients and
        # a specialized integer vertical pass. Keep that quantization in the graph.
        def axis(source, destination, dim):
            positions = self.op("Range", self.c(0), self.gather(destination, 0), self.c(1))
            numerator = self.op("Sub", self.op("Mul", self.op("Add", self.op("Mul", positions,
                                      self.c(2)), self.c(1)), source), destination)
            denominator = self.op("Mul", destination, self.c(2))
            integral = self.op("Div", numerator, denominator)
            residual = self.op("Sub", numerator, self.op("Mul", integral, denominator))
            coordinate = self.op("Add", self.cast(integral), self.op("Div", self.cast(residual), self.cast(denominator)))
            floor = self.op("Floor", coordinate)
            fraction = self.op("Sub", coordinate, floor)
            last = self.op("Sub", self.cast(source), self.f(1))
            outside = self.op("Or", self.op("Less", floor, self.f(0)), self.op("GreaterOrEqual", floor, last))
            if dim == 3:
                fraction = self.op("Where", outside, self.f(0), fraction)
            low = self.cast(self.op("Min", self.op("Max", floor, self.f(0)), last), T.INT64)
            high = self.cast(self.op("Min", self.op("Max", self.op("Add", floor, self.f(1)), self.f(0)), last), T.INT64)
            a = self.cast(self.op("Round", self.op("Mul", self.op("Sub", self.f(1), fraction), self.f(2048))), T.INT32)
            b = self.cast(self.op("Round", self.op("Mul", fraction, self.f(2048))), T.INT32)
            shape = [1, 1, -1, 1] if dim == 2 else [1, 1, 1, -1]
            return low, high, self.reshape(a, shape), self.reshape(b, shape)

        lx, hx, ax, bx = axis(self.w, self.gather(size, [1]), 3)
        ly, hy, ay, by = axis(self.h, self.gather(size, [0]), 2)
        image = self.cast(image, T.INT32)
        horizontal = self.op("Add", self.op("Mul", self.op("Gather", image, lx, axis=3), ax),
                             self.op("Mul", self.op("Gather", image, hx, axis=3), bx))
        a = self.op("Div", self.op("Gather", horizontal, ly, axis=2), self.c(16, np.int32))
        b = self.op("Div", self.op("Gather", horizontal, hy, axis=2), self.c(16, np.int32))
        a = self.op("Div", self.op("Mul", a, ay), self.c(65536, np.int32))
        b = self.op("Div", self.op("Mul", b, by), self.c(65536, np.int32))
        return self.cast(self.op("Div", self.op("Add", self.op("Add", a, b), self.c(2, np.int32)), self.c(4, np.int32)))

    def classify_preprocess(self, target):
        # Scalar shortest-edge resize, then a centered crop, as torchvision/PIL.
        minimum = self.reduce("ReduceMin", self.hw, [0], keepdims=1)
        size = self.op("Div", self.op("Mul", self.hw, self.c(target)), minimum)
        start = self.cast(self.op("Round", self.op("Div", self.cast(self.op("Sub", size,
                        self.c([target, target]))), self.f(2))), T.INT64)
        # Pillow uses a separable triangle filter, normalizes truncated boundary taps, and
        # quantizes after each axis. Compute only the center-crop pixels, using standard ops.
        def weights(source, resized, offset):
            positions = self.op("Range", self.c(0), self.gather(source, 0), self.c(1))
            out = self.op("Add", self.c(np.arange(target)), offset)
            a = self.op("Mul", self.op("Add", self.op("Mul", positions, self.c(2)), self.c(1)), resized)
            b = self.op("Mul", self.op("Add", self.op("Mul", out, self.c(2)), self.c(1)), source)
            distance = self.op("Abs", self.op("Sub", self.unsqueeze(a, [1]), self.unsqueeze(b, [0])))
            radius = self.op("Mul", self.op("Max", source, resized), self.c(2))
            raw = self.op("Max", self.op("Sub", radius, distance), self.c(0))
            normalized = self.op("Div", self.cast(raw), self.cast(self.reduce("ReduceSum", raw, [0], keepdims=1)))
            # Pillow's coefficient precision is 22 bits.
            return self.op("Round", self.op("Mul", normalized, self.f(4194304)))

        def filtered(image, coefficients, vertical=False):
            high = self.op("Floor", self.op("Div", coefficients, self.f(256)))
            low = self.op("Sub", coefficients, self.op("Mul", high, self.f(256)))
            def dot(coefficient):
                return self.op("MatMul", coefficient, image) if vertical else self.op("MatMul", image, coefficient)
            # Each partial dot-product is an exactly representable integer in FP32.
            # Recombine in INT32 so GPU accumulation order cannot change pixel rounding.
            high_sum = self.cast(dot(high), T.INT32)
            low_sum = self.cast(dot(low), T.INT32)
            total = self.op("Add", self.op("Mul", high_sum, self.c(256, np.int32)), low_sum)
            total = self.op("Add", total, self.c(2097152, np.int32))
            return self.cast(self.op("Div", total, self.c(4194304, np.int32)))

        wx = weights(self.w, self.gather(size, [1]), self.gather(start, [1]))
        wy = weights(self.h, self.gather(size, [0]), self.gather(start, [0]))
        image = self.op("Transpose", self.cast("images"), perm=[0, 3, 1, 2])
        image = filtered(image, wx)
        image = filtered(image, self.op("Transpose", wy, perm=[1, 0]), vertical=True)
        return self.op("Div", image, self.f(255))

    def restore_boxes(self, boxes, obb=False):
        pad = self.cast(self.gather(self.top_left, [1, 0]))
        if obb:
            pad = self.cat(pad, self.f([0, 0]))
        else:
            pad = self.cat(pad, pad)
        boxes = self.op("Div", self.op("Sub", boxes, pad), self.gain)
        if not obb:
            boxes = self.op("Min", self.op("Max", boxes, self.f(0)), self.cat(self.whf, self.whf))
        return boxes

    def restore_dense(self, x, input_height, input_width):
        gain = self.reduce("ReduceMin", self.op("Div", self.f([input_height, input_width]),
                                               self.hwf), [0], keepdims=1)
        new_hw = self.op("Round", self.op("Mul", self.hwf, gain))
        half_pad = self.op("Div", self.op("Sub", self.f([input_height, input_width]), new_hw), self.f(2))
        start = self.cast(self.op("Round", self.op("Sub", half_pad, self.f(0.1))), T.INT64)
        end = self.op("Sub", self.c([input_height, input_width]), self.cast(self.op("Round",
                        self.op("Add", half_pad, self.f(0.1))), T.INT64))
        cropped = self.slice(x, start, end, [2, 3])
        nc = self.gather(self.op("Shape", x), [0, 1])
        return self.resize(cropped, self.cat(nc, self.hw))

def compose(core, task, target, capacity=100, top_k=5):
    g = Graph()
    g.dimensions()
    preprocessed = g.classify_preprocess(target) if task == "classify" else g.letterbox(target)
    # Letterbox always produces this exact tensor. Make that invariant explicit so
    # TensorRT does not propagate loose source-shape bounds into every convolution.
    preprocessed = g.reshape(preprocessed, [1, 3, target, target])
    g.nodes.append(H.make_node("Identity", [preprocessed], [core.graph.input[0].name], name="jyppx/core_input"))
    g.nodes.extend(core.graph.node)
    g.initializers.extend(core.graph.initializer)
    raw = core.graph.output[0].name
    outputs = []

    def output(name, value, dtype, shape):
        g.out(name, value)
        outputs.append(H.make_tensor_value_info(name, dtype, shape))

    if task == "classify":
        scores, classes = g.op("TopK", raw, g.c([top_k]), axis=1, largest=1, sorted=1)
        output("topk_count", g.c([top_k], np.int32), T.INT32, [1])
        output("class_ids", g.cast(classes, T.INT32), T.INT32, [1, top_k])
        output("scores", scores, T.FLOAT, [1, top_k])
    elif task in ("semantic", "depth"):
        channels = core.graph.output[0].type.tensor_type.shape.dim[1].dim_value
        raw_height = core.graph.output[0].type.tensor_type.shape.dim[2].dim_value
        if raw_height != target:
            raw = g.resize(raw, g.c([1, channels, target, target]))
        restored = g.restore_dense(raw, target, target)
        if task == "semantic":
            value = g.cast(g.op("ArgMax", restored, axis=1, keepdims=0, select_last_index=0), T.INT32)
            output("class_map", value, T.INT32, [1, "source_height", "source_width"])
        else:
            value = g.op("Squeeze", restored, g.c([1]))
            output("depth_map", value, T.FLOAT, [1, "source_height", "source_width"])
    else:
        pred = g.slice(raw, [0], [capacity], [1])
        boxes = g.slice(pred, [0], [4], [2])
        scores = g.gather(pred, 4, axis=2)
        classes = g.gather(pred, 5, axis=2)
        valid = g.op("Greater", scores, g.f(0.25))
        boxes = g.restore_boxes(boxes, obb=task == "obb")
        masks = None
        if task == "segment":
            proto = core.graph.output[1].name
            dims = [d.dim_value for d in core.graph.output[1].type.tensor_type.shape.dim]
            coefficients = g.slice(pred, [6], [6 + dims[1]], [2])
            masks = g.op("MatMul", coefficients, g.reshape(proto, [1, dims[1], -1]))
            masks = g.reshape(masks, [1, capacity, dims[2], dims[3]])
            masks = g.restore_dense(masks, dims[2], dims[3])
            # The default mask threshold is sigmoid(logit)>0.5, exactly logit>0.
            masks = g.op("Greater", masks, g.f(0))
            columns = g.reshape(g.cast(g.op("Range", g.c(0), g.gather(g.w, 0), g.c(1))), [1, 1, 1, -1])
            rows = g.reshape(g.cast(g.op("Range", g.c(0), g.gather(g.h, 0), g.c(1))), [1, 1, -1, 1])
            for axis, position in ((0, columns), (1, rows)):
                low = g.unsqueeze(g.gather(boxes, axis, axis=2), [2, 3])
                high = g.unsqueeze(g.gather(boxes, axis + 2, axis=2), [2, 3])
                mask_axis = g.op("And", g.op("GreaterOrEqual", position, low), g.op("Less", position, high))
                masks = g.op("And", masks, mask_axis)
            nonempty = g.op("Greater", g.reduce("ReduceMax", g.cast(masks, T.INT32), [2, 3]), g.c(0, np.int32))
            valid = g.op("And", valid, nonempty)

        # Repack surviving masks, preserving order for equal scores using ONNX TopK's lower-index tie rule.
        ranked_scores, indices = g.op("TopK", g.op("Where", valid, scores, g.f(0)),
                                     g.c([capacity]), axis=1, largest=1, sorted=1)
        valid = g.op("Greater", ranked_scores, g.f(0))

        def reorder(value, rank):
            index = indices if rank == 2 else g.unsqueeze(indices, list(range(2, rank)))
            index = g.op("Expand", index, g.op("Shape", value))
            return g.op("GatherElements", value, index, axis=1)

        boxes = reorder(boxes, 3)
        classes = reorder(classes, 2)
        output("num_detections", g.reduce("ReduceSum", g.cast(valid, T.INT32), [1]), T.INT32, [1])
        if task == "obb":
            angle = reorder(g.gather(pred, 6, axis=2), 2)
            width, height = g.gather(boxes, [2], 2), g.gather(boxes, [3], 2)
            swap = g.op("Less", width, height)
            angle = g.unsqueeze(angle, [2])
            angle = g.op("Add", angle, g.op("Where", swap, g.f(math.pi / 2), g.f(0)))
            angle = g.op("Sub", angle, g.op("Mul", g.op("Floor", g.op("Div", angle, g.f(math.pi))), g.f(math.pi)))
            boxes = g.cat(g.slice(boxes, [0], [2], [2]), g.op("Max", width, height),
                          g.op("Min", width, height), angle, axis=2)
        output("obb_boxes" if task == "obb" else "boxes",
               g.op("Where", g.unsqueeze(valid, [2]), boxes, g.f(0)), T.FLOAT,
               [1, capacity, 5 if task == "obb" else 4])
        output("scores", ranked_scores, T.FLOAT, [1, capacity])
        output("class_ids", g.op("Where", valid, g.cast(classes, T.INT32), g.c(-1, np.int32)), T.INT32, [1, capacity])
        if task == "pose":
            keypoints = g.reshape(g.slice(pred, [6], [57], [2]), [1, capacity, 17, 3])
            xy = g.slice(keypoints, [0], [2], [3])
            xy = g.op("Div", g.op("Sub", xy, g.cast(g.gather(g.top_left, [1, 0]))), g.gain)
            xy = g.op("Min", g.op("Max", xy, g.f(0)), g.whf)
            keypoints = g.cat(xy, g.slice(keypoints, [2], [3], [3]), axis=3)
            keypoints = reorder(keypoints, 4)
            output("keypoints", g.op("Where", g.unsqueeze(valid, [2, 3]), keypoints, g.f(0)),
                   T.FLOAT, [1, capacity, 17, 3])
        if masks is not None:
            masks = reorder(g.cast(masks), 4)
            output("masks", g.cast(g.op("Where", g.unsqueeze(valid, [2, 3]), masks, g.f(0)), T.UINT8),
                   T.UINT8, [1, capacity, "source_height", "source_width"])

    graph = H.make_graph(g.nodes, f"jyppx.yolo26.e2e.{task}",
                        [H.make_tensor_value_info("images", T.UINT8, [1, "source_height", "source_width", 3])],
                        outputs, initializer=g.initializers)
    model = H.make_model(graph, producer_name="TensorRtSharp4.0/eng/yolo26",
                        opset_imports=list(core.opset_import), ir_version=min(core.ir_version, 10))
    # Antialias is standard since opset 18. All wrappers use a common opset for reproducible parser testing.
    return model
