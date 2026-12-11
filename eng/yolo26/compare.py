"""Task metrics with the approved FP32 thresholds; no threshold relaxation."""
import math
import cv2
import numpy as np


def canonical_obb(boxes):
    boxes = boxes.copy()
    swap = boxes[..., 2] < boxes[..., 3]
    widths, heights = boxes[..., 2].copy(), boxes[..., 3].copy()
    boxes[..., 2] = np.where(swap, heights, widths)
    boxes[..., 3] = np.where(swap, widths, heights)
    boxes[..., 4] = (boxes[..., 4] + np.where(swap, math.pi / 2, 0)) % math.pi
    return boxes


def rotated_box_iou(first, second):
    # Float64 Sutherland-Hodgman clipping avoids OpenCV Float32 point coalescing
    # of nearly coincident rotated corners. Centering also limits cancellation.
    origin = (np.asarray(first[:2], dtype=np.float64) + np.asarray(second[:2], dtype=np.float64)) / 2
    def polygon(box):
        center = np.asarray(box[:2], dtype=np.float64) - origin
        half = np.asarray(box[2:4], dtype=np.float64) / 2
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
        c, s = math.cos(float(box[4])), math.sin(float(box[4]))
        return corners @ np.array([[c, s], [-s, c]]) + center
    def cross(a, b):
        return a[0] * b[1] - a[1] * b[0]
    subject, clip = list(polygon(first)), polygon(second)
    for index in range(4):
        start, end = clip[index], clip[(index + 1) % 4]
        edge = end - start
        source, subject = subject, []
        if not source:
            break
        previous = source[-1]
        previous_side = cross(edge, previous - start)
        for point in source:
            side = cross(edge, point - start)
            if (side >= 0) != (previous_side >= 0):
                subject.append(previous + previous_side / (previous_side - side) * (point - previous))
            if side >= 0:
                subject.append(point)
            previous, previous_side = point, side
    intersection = abs(sum(cross(subject[index], subject[(index + 1) % len(subject)])
                           for index in range(len(subject)))) / 2 if len(subject) >= 3 else 0
    union = float(first[2]) * float(first[3]) + float(second[2]) * float(second[3]) - intersection
    return min(1.0, max(0.0, intersection / union)) if union > 0 else 1.0


def compare(task, actual, expected, class_count, precision="fp32"):
    fp16 = precision == "fp16"
    score_limit = .005 if fp16 else .001
    result = {"shapesAndDtypesMatch": all(k in expected and v.shape == expected[k].shape
              and v.dtype == expected[k].dtype for k, v in actual.items()),
              "allFinite": all(np.isfinite(v).all() for v in actual.values()), "metrics": {}}
    ok = result["shapesAndDtypesMatch"] and result["allFinite"] and actual.keys() == expected.keys()
    m = result["metrics"]
    if not ok:
        result["passed"] = False
        return result
    if task in ("detect", "segment", "pose", "obb", "classify"):
        count_name = "topk_count" if task == "classify" else "num_detections"
        m["countMatches"] = bool(np.array_equal(actual[count_name], expected[count_name]))
        m["classIdsAndOrderMatch"] = bool(np.array_equal(actual["class_ids"], expected["class_ids"]))
        m["maxScoreAbsoluteError"] = float(np.abs(actual["scores"] - expected["scores"]).max(initial=0))
        ok &= m["countMatches"] and m["classIdsAndOrderMatch"] and m["maxScoreAbsoluteError"] <= score_limit
        count = min(int(actual[count_name][0]), int(expected[count_name][0]))
        if task != "classify":
            key = "obb_boxes" if task == "obb" else "boxes"
            a, b = actual[key][0, :count], expected[key][0, :count]
            if task == "obb":
                ious = [rotated_box_iou(aa, bb) for aa, bb in zip(a, b)]
                m["minimumRotatedBoxIoU"] = min(ious, default=1.0)
                error = np.abs(a[:, 4] - b[:, 4]) % math.pi
                m["maximumPeriodicAngleError"] = float(np.minimum(error, math.pi - error).max(initial=0))
                ok &= m["minimumRotatedBoxIoU"] >= (.990 if fp16 else .995) and m["maximumPeriodicAngleError"] <= (.01 if fp16 else .002)
            else:
                intersection = np.maximum(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0).prod(1)
                union = np.maximum(a[:, 2:] - a[:, :2], 0).prod(1) + np.maximum(b[:, 2:] - b[:, :2], 0).prod(1) - intersection
                ious = np.divide(intersection, union, out=np.ones_like(union), where=union > 0)
                m["minimumBoxIoU"] = float(ious.min(initial=1))
                if count:
                    worst = int(ious.argmin())
                    m["worstBox"] = {"index": worst, "actual": a[worst].tolist(), "expected": b[worst].tolist()}
                ok &= m["minimumBoxIoU"] >= (.995 if fp16 else .999)
            m["paddingIsCanonical"] = bool((actual[key][0, count:] == 0).all() and
                         (actual["scores"][0, count:] == 0).all() and (actual["class_ids"][0, count:] == -1).all())
            ok &= m["paddingIsCanonical"]
        if task == "pose":
            a, b = actual["keypoints"][0, :count], expected["keypoints"][0, :count]
            visible = b[..., 2] >= 0.5
            m["maximumVisibleKeypointPixelError"] = float(np.linalg.norm(a[..., :2] - b[..., :2], axis=-1)[visible].max(initial=0))
            m["maximumKeypointConfidenceError"] = float(np.abs(a[..., 2] - b[..., 2]).max(initial=0))
            ok &= m["maximumVisibleKeypointPixelError"] <= (4 if fp16 else 1) and m["maximumKeypointConfidenceError"] <= score_limit
            ok &= bool((actual["keypoints"][0, count:] == 0).all())
        if task == "segment":
            ious = []
            for a, b in zip(actual["masks"][0, :count], expected["masks"][0, :count]):
                union = np.count_nonzero(a | b)
                ious.append(np.count_nonzero(a & b) / union if union else 1.0)
            m["minimumMaskIoU"] = min(ious, default=1.0)
            m["paddingMasksAreZero"] = bool((actual["masks"][0, count:] == 0).all())
            ok &= m["minimumMaskIoU"] >= (.985 if fp16 else .990) and m["paddingMasksAreZero"]
    elif task == "semantic":
        a, b = actual["class_map"], expected["class_map"]
        m["pixelAgreement"] = float(np.mean(a == b))
        per_class = []
        for label in range(class_count):
            aa, bb = a == label, b == label
            union = np.count_nonzero(aa | bb)
            if union:
                per_class.append({"classId": label, "iou": np.count_nonzero(aa & bb) / union})
        m["perClassIoU"] = per_class
        m["meanIoU"] = float(np.mean([x["iou"] for x in per_class])) if per_class else 1.0
        ok &= m["pixelAgreement"] >= (.990 if fp16 else .995) and bool((a >= 0).all() and (a < class_count).all())
    elif task == "depth":
        a, b = actual["depth_map"], expected["depth_map"]
        error = np.abs(a - b)
        relative = error / np.maximum(np.abs(b), 1e-12)
        m.update(maximumAbsoluteMeters=float(error.max()), maximumRelativeError=float(relative.max()),
                 meanAbsoluteMeters=float(error.mean()), rmseMeters=float(np.sqrt(np.mean((a-b)**2))),
                 absRel=float(relative.mean()), p99AbsoluteMeters=float(np.quantile(error, .99)),
                 p99RelativeError=float(np.quantile(relative, .99)))
        ok &= (m["p99AbsoluteMeters"] <= .05 and m["p99RelativeError"] <= .01) if fp16 else (m["maximumAbsoluteMeters"] <= .005 and m["maximumRelativeError"] <= .002)
    result["passed"] = bool(ok)
    return result
