"""Export and inspect seven complete graphs; model generation stays outside runtime packages."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import traceback

from contract import TASKS, LIMITS, WRAPPER_VERSION, UPSTREAM_VERSION, UPSTREAM_COMMIT, canonical_json, digest


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure_task_environment(temporary):
    """Create writable task-local config roots before importing upstream libraries."""
    if not (temporary / "owner.txt").is_file():
        raise ValueError("Task temporary directory ownership marker missing")
    config = temporary / "ultralytics-config"
    (config / "Ultralytics").mkdir(parents=True, exist_ok=True)
    matplotlib = temporary / "matplotlib"
    matplotlib.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config)
    os.environ["MPLCONFIGDIR"] = str(matplotlib)
    os.environ["YOLO_AUTOINSTALL"] = "false"


def graph_io(values):
    import onnx
    return [{"name": x.name, "dtype": onnx.TensorProto.DataType.Name(x.type.tensor_type.elem_type),
             "shape": [d.dim_value if d.HasField("dim_value") else d.dim_param for d in x.type.tensor_type.shape.dim]}
            for x in values]


def upstream_reference(yolo, image, task, target, capacity, top_k):
    import numpy as np
    from compare import canonical_obb
    result = yolo.predict(source=image[..., ::-1].copy(), imgsz=target, rect=False, device="cpu",
                          conf=.25, max_det=capacity, retina_masks=True, verbose=False, save=False)[0]
    h, w = image.shape[:2]
    if task == "semantic":
        return {"class_map": result.semantic_mask.data.numpy().astype(np.int32)[None]}
    if task == "depth":
        return {"depth_map": result.depth.data.numpy().astype(np.float32)[None]}
    if task == "classify":
        ids = np.asarray(result.probs.top5[:top_k], dtype=np.int32)
        return {"topk_count": np.asarray([len(ids)], np.int32), "class_ids": ids[None],
                "scores": result.probs.data.numpy()[ids].astype(np.float32)[None]}
    source = result.obb if task == "obb" else result.boxes
    count = min(len(source), capacity)
    boxes_name = "obb_boxes" if task == "obb" else "boxes"
    boxes = canonical_obb(source.xywhr.numpy()) if task == "obb" else source.xyxy.numpy()
    output = {"num_detections": np.asarray([count], np.int32),
              boxes_name: np.zeros((1, capacity, 5 if task == "obb" else 4), np.float32),
              "scores": np.zeros((1, capacity), np.float32), "class_ids": np.full((1, capacity), -1, np.int32)}
    output[boxes_name][0, :count] = boxes[:count]
    output["scores"][0, :count] = source.conf.numpy()[:count]
    output["class_ids"][0, :count] = source.cls.numpy()[:count]
    if task == "pose":
        output["keypoints"] = np.zeros((1, capacity, 17, 3), np.float32)
        output["keypoints"][0, :count] = result.keypoints.data.numpy()[:count]
    if task == "segment":
        output["masks"] = np.zeros((1, capacity, h, w), np.uint8)
        if count:
            output["masks"][0, :count] = result.masks.data.numpy()[:count]
    return output


def export_task(task, asset, args, environment_hash):
    import numpy as np
    import onnx
    import onnxruntime as ort
    from PIL import Image
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.export.engine import best_onnx_opset
    from onnx_graph import compose
    from compare import compare
    path = args.temporary / "models" / asset["model"]
    if file_hash(path) != asset["sha256"]:
        raise ValueError(f"Untrusted model bytes: {path.name}")
    yolo = YOLO(str(path))
    target = int(yolo.model.args["imgsz"])
    model = copy.deepcopy(yolo.model).cpu().float().eval()
    model.fuse(verbose=False)
    head = model.model[-1]
    sparse = task in ("detect", "segment", "pose", "obb")
    if sparse and not head.end2end:
        raise ValueError("Official model is not native end-to-end")
    for module in model.modules():
        if hasattr(module, "export"):
            module.export = True
            module.format = "onnx"
            module.dynamic = False
    # Restore logits before ArgMax, following the .pt semantic predictor's order.
    if task == "semantic":
        head.format = "jyppx-logits"
    native_path = args.temporary / "onnx" / f"{task}.native.onnx"
    native_path.parent.mkdir(parents=True, exist_ok=True)
    automatic_opset = best_onnx_opset(onnx)
    # PyTorch 2.8's TorchScript symbolics support up to 20, while its published maximum is 23.
    opset = min(automatic_opset, 20)
    sample = torch.zeros((1, 3, target, target))
    names = ["native_predictions", "native_prototypes"] if task == "segment" else ["native_predictions"]
    with torch.inference_mode():
        # Populate anchor caches before tracing, as the pinned official exporter does.
        model(sample)
        model(sample)
        torch.onnx.export(model, sample, str(native_path), input_names=["model_input"], output_names=names,
                          opset_version=opset, dynamo=False, do_constant_folding=True)
    core = onnx.load(str(native_path), load_external_data=False)
    onnx.checker.check_model(core)
    capacity = 100
    graph = compose(core, task, target, capacity=capacity)
    labels = [yolo.model.names[k] for k in sorted(yolo.model.names)]
    outputs = graph_io(graph.graph.output)
    bounds = {"source_height": 2048, "source_width": 2048}
    for output in outputs:
        elements = 1
        for dim in output["shape"]:
            elements *= bounds[dim] if isinstance(dim, str) else dim
        output["maximumElements"] = elements
        output["maximumBytes"] = elements * {"FLOAT": 4, "INT32": 4, "UINT8": 1}[output["dtype"]]
    contract = {"name": "jyppx.yolo26.e2e", "version": 1, "task": task, "modelScale": getattr(args, "scale", "n"),
                "classCount": len(labels), "inputs": graph_io(graph.graph.input), "outputs": outputs,
                "pixels": {"layout": "NHWC", "colorOrder": "RGB", "range": [0, 255], "decoded": True},
                "preprocess": {"type": "resize-center-crop" if task == "classify" else "letterbox",
                    "targetHeight": target, "targetWidth": target, "interpolation": "bilinear",
                    "antialias": task == "classify", "paddingValue": 114,
                    "rounding": "ties-to-even; letterbox half-padding minus/plus 0.1",
                    "mean": [0, 0, 0], "std": [1, 1, 1], "scale": "1/255"},
                "profile": {"images": {"min": [1, 32, 32, 3], "opt": [1, 640, 640, 3], "max": [1, 2048, 2048, 3]}},
                "nmsMode": "none-native-e2e", "scoreThreshold": .25, "maxDetCapacity": capacity,
                "topKCapacity": 5, "maskThreshold": .5, "keypointCount": 17 if task == "pose" else 0,
                "boxFormat": "cxcywh-angle" if task == "obb" else "xyxy", "coordinates": "source-pixel",
                "scoreOrder": "descending; equal final scores retain lower native-head index",
                "padding": {"classId": -1, "score": 0, "other": 0}, "plugins": [], "labels": labels,
                "resourceLimits": LIMITS}
    if task == "depth":
        contract["depth"] = {"unit": "meter", "invalidValues": "none; finite positive required",
                             "calibrationScale": float(head.cal_a.item()), "calibrationLogOffset": float(head.cal_b.item())}
    if task == "semantic":
        contract["semantic"] = {"ignoreIndex": 255, "restore": "bilinear logits before ArgMax"}
    if task == "obb":
        contract["angle"] = {"unit": "radian", "direction": "clockwise", "range": "[0,pi)",
                             "period": "pi", "width": "longer-side",
                             "upstream": "OBB26 raw radians; explicit equivalent-box long-side canonicalization"}
    command = {"task": task, "opset": opset, "target": target, "seed": 0, "wrapper": WRAPPER_VERSION,
               "modelSha256": asset["sha256"], "capacity": capacity, "topK": 5,
               "scale": getattr(args, "scale", "n"), "exporterSourceSha256": file_hash(Path(__file__)),
               "graphComposerSourceSha256": file_hash(Path(__file__).with_name("onnx_graph.py"))}
    metadata = {"jyppx.contract.name": contract["name"], "jyppx.contract.version": "1",
                "jyppx.contract.json": canonical_json(contract).decode(), "jyppx.contract.sha256": digest(contract),
                "jyppx.model.family": "ultralytics-yolo26", "jyppx.model.task": task,
                "jyppx.model.end2end": "true", "jyppx.model.nms_mode": "none-native-e2e",
                "jyppx.upstream.version": UPSTREAM_VERSION, "jyppx.upstream.commit": UPSTREAM_COMMIT,
                "jyppx.export.opset": str(opset), "jyppx.export.wrapper.version": WRAPPER_VERSION,
                "jyppx.export.environment_sha256": environment_hash,
                "jyppx.export.command_sha256": digest(command), "jyppx.labels.sha256": digest(labels)}
    onnx.helper.set_model_props(graph, metadata)
    onnx.checker.check_model(graph, full_check=True)
    e2e_path = args.temporary / "onnx" / f"{task}.e2e.onnx"
    onnx.save(graph, str(e2e_path), save_as_external_data=False)
    signature = sorted({(node.domain or "ai.onnx") + "::" + node.op_type for node in graph.graph.node})
    report = {"task": task, "status": "exported-reference-pending", "modelSha256": asset["sha256"],
              "opset": opset, "upstreamAutomaticOpset": automatic_opset,
              "opsetSelectionReason": "TorchScript supported-symbolic ceiling 20",
              "onnxSha256": file_hash(e2e_path), "sizeBytes": e2e_path.stat().st_size,
              "contractSha256": digest(contract), "graphSignatureSha256": digest(signature),
              "operators": signature, "nodeCount": len(graph.graph.node), "inputs": graph_io(graph.graph.input),
              "outputs": outputs, "onnxChecker": "passed", "references": [],
              "tensorrt": {"status": "pending"}, "operatorConclusion": "pending-parser-preflight"}
    write_json(args.evidence / f"{task}.contract.json", contract)
    write_json(args.evidence / f"{task}.json", report)
    if getattr(args, "skip_reference", False):
        report.update(status="onnx-checked-reference-not-requested", referenceNotRequiredForScalePreflight=True)
        write_json(args.evidence / f"{task}.json", report)
        return report
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(e2e_path), sess_options=options, providers=["CPUExecutionProvider"])
    images = [args.temporary / "boats.jpg"] if task == "obb" else [args.temporary / "upstream" / "ultralytics" / "assets" / "bus.jpg",
              args.temporary / "upstream" / "ultralytics" / "assets" / "zidane.jpg"]
    for index, image_path in enumerate(images):
        image = np.asarray(Image.open(image_path).convert("RGB"))
        # Include a distinct source H/W without downloading another asset.
        if index == 1:
            image = np.asarray(Image.fromarray(image).resize((641, 359), Image.Resampling.BILINEAR))
        actual = dict(zip([x.name for x in session.get_outputs()], session.run(None, {"images": image[None]})))
        expected = upstream_reference(yolo, image, task, target, capacity, 5)
        metrics = compare(task, actual, expected, len(labels))
        identity = {"source": image_path.name, "sourceFileSha256": file_hash(image_path),
                    "decodedRgbSha256": hashlib.sha256(image.tobytes()).hexdigest(), "shape": list(image.shape)}
        report["references"].append({"image": identity, "upstreamPt": metrics})
        case_path = args.temporary / "cases" / f"{task}.{index}.npz"
        case_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(case_path, images=image[None], **actual)
        raw_root = args.temporary / "cases.raw"
        raw_root.mkdir(exist_ok=True)
        raw_manifest = {}
        for name, value in {"images": image[None], **actual}.items():
            filename = f"{task}.{index}.{name}.bin"
            (raw_root / filename).write_bytes(value.tobytes())
            raw_manifest[name] = {"file": filename, "dtype": str(value.dtype), "shape": list(value.shape)}
        write_json(raw_root / f"{task}.{index}.json", raw_manifest)
        write_json(args.evidence / f"{task}.json", report)
    report["status"] = "ort-reference-passed" if all(x["upstreamPt"]["passed"] for x in report["references"]) else "ort-reference-failed"
    write_json(args.evidence / f"{task}.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temporary", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--scale", choices=("n", "s", "m", "l", "x"), default="n")
    parser.add_argument("--skip-reference", action="store_true")
    args = parser.parse_args()
    if not (args.temporary / "owner.txt").is_file():
        parser.error("Temporary directory requires an ownership marker")
    if args.evidence.resolve().is_relative_to(args.temporary.resolve()):
        parser.error("Evidence must be outside task temporary directory")
    configure_task_environment(args.temporary)
    import torch
    import ultralytics
    if ultralytics.__version__ != UPSTREAM_VERSION:
        raise ValueError("Unpinned Ultralytics")
    torch.set_num_threads(4)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    packages = {dist.metadata["Name"].lower(): dist.version for dist in importlib.metadata.distributions()}
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "packages": dict(sorted(packages.items())), "seed": 0,
                   "requirementsLockSha256": file_hash(Path(__file__).with_name("requirements-win-x64-py312.lock"))}
    args.evidence.mkdir(parents=True, exist_ok=True)
    (args.evidence / "environment.json").write_bytes(canonical_json(environment))
    environment_hash = digest(environment)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    failed = []
    for task in args.tasks:
        print("Starting", task, flush=True)
        try:
            assets = manifest.get("models", manifest.get("assets", []))
            report = export_task(task, next(a for a in assets if a["task"] == task and a.get("scale", "n") == args.scale), args, environment_hash)
            print(task, report["status"], flush=True)
            if report["status"] != ("onnx-checked-reference-not-requested" if args.skip_reference else "ort-reference-passed"):
                failed.append(task)
        except Exception as error:
            traceback.print_exc()
            failed.append(task)
            path = args.evidence / f"{task}.json"
            report = json.loads(path.read_text()) if path.exists() else {"task": task}
            report.update(status="failed", failure={"type": type(error).__name__, "message": str(error)})
            write_json(path, report)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
