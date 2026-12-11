"""Generate independent .pt/ORT source-Profile fixtures without changing frozen ONNX bytes."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil

from contract import TASKS
from export import configure_task_environment, file_hash, upstream_reference, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--temporary", type=Path, required=True)
    parser.add_argument("--baseline-evidence", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--extended-only", action="store_true")
    args = parser.parse_args()
    if not (args.source / "owner.txt").is_file():
        parser.error("Source task owner marker is required")
    if args.temporary.exists():
        if (args.temporary / "owner.txt").read_text() != "TensorRtSharp401-input-matrix":
            parser.error("Input-matrix temporary ownership differs")
    else:
        args.temporary.mkdir(parents=True)
        (args.temporary / "owner.txt").write_text("TensorRtSharp401-input-matrix")
    if args.evidence.resolve().is_relative_to(args.temporary.resolve()):
        parser.error("Evidence must survive temporary cleanup")
    configure_task_environment(args.temporary)
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
    import torch
    from ultralytics import YOLO
    from compare import compare
    torch.set_num_threads(2)
    model_names = dict(zip(TASKS, ("yolo26n.pt", "yolo26n-seg.pt", "yolo26n-sem.pt", "yolo26n-depth.pt",
                                 "yolo26n-cls.pt", "yolo26n-pose.pt", "yolo26n-obb.pt")))
    passed = True
    for task in args.tasks:
        print("Profile reference starting", task, flush=True)
        report = copy.deepcopy(json.loads((args.baseline_evidence / f"{task}.json").read_text()))
        contract = json.loads((args.baseline_evidence / f"{task}.contract.json").read_text())
        model, onnx = args.source / "models" / model_names[task], args.source / "onnx" / f"{task}.e2e.onnx"
        if file_hash(model) != report["modelSha256"] or file_hash(onnx) != report["onnxSha256"]:
            raise ValueError("Frozen model/ONNX bytes changed: " + task)
        destination = args.temporary / "onnx" / onnx.name
        destination.parent.mkdir(exist_ok=True)
        shutil.copyfile(onnx, destination)
        write_json(args.evidence / f"{task}.contract.json", contract)
        report.update(status="profile-reference-pending", references=[], tensorrt={"status": "pending"},
                      operatorConclusion="profile-reference-pending", inputMatrix="portrait-landscape-white-noise" if args.extended_only else "min-opt-max-min-zero-opt")
        report["baselineReportSha256"] = file_hash(args.baseline_evidence / f"{task}.json")
        yolo = YOLO(str(model))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(destination), sess_options=options, providers=["CPUExecutionProvider"])
        image_path = args.source / "boats.jpg" if task == "obb" else args.source / "upstream/ultralytics/assets/bus.jpg"
        original = Image.open(image_path).convert("RGB")
        profile = contract["profile"]["images"]
        cases_to_generate = [(0, "min", profile["min"]), (1, "opt", profile["opt"]),
            (2, "max", profile["max"]), (3, "return-min", profile["min"]), (4, "zero", profile["opt"])]
        if args.extended_only:
            cases_to_generate = [(10, "landscape-non32", [1, 35, 67, 3]), (11, "portrait-non32", [1, 67, 35, 3]),
                (12, "white-square-non32", [1, 641, 641, 3]), (13, "noise-non32", [1, 257, 513, 3])]
        for index, kind, shape in cases_to_generate:
            height, width = shape[1:3]
            image = (np.zeros((height, width, 3), dtype=np.uint8) if kind == "zero"
                else np.full((height, width, 3), 255, dtype=np.uint8) if kind == "white-square-non32"
                else np.random.default_rng(20261209).integers(0, 256, (height, width, 3), dtype=np.uint8) if kind == "noise-non32"
                else np.asarray(original.resize((width, height), Image.Resampling.BILINEAR)))
            actual = dict(zip([x.name for x in session.get_outputs()], session.run(None, {"images": image[None]})))
            expected = upstream_reference(yolo, image, task, contract["preprocess"]["targetHeight"],
                                          contract["maxDetCapacity"], contract["topKCapacity"])
            metrics = compare(task, actual, expected, contract["classCount"])
            del expected
            case_name = f"{task}.{index:02d}.{kind}"
            count = actual.get("num_detections")
            report["references"].append({"case": case_name, "inputShape": shape,
                "decodedRgbSha256": hashlib.sha256(image.tobytes()).hexdigest(), "upstreamPt": metrics,
                "actualDetectionCount": int(count[0]) if count is not None else None,
                "zeroImage": kind == "zero", "kind": kind,
                "randomSeed": 20261209 if kind == "noise-non32" else None,
                "sourceFileSha256": None if kind in ("zero", "white-square-non32", "noise-non32") else file_hash(image_path)})
            cases = args.temporary / "cases"
            raw = args.temporary / "cases.raw"
            cases.mkdir(exist_ok=True)
            raw.mkdir(exist_ok=True)
            values = {"images": image[None], **actual}
            np.savez_compressed(cases / f"{case_name}.npz", **values)
            manifest = {}
            for name, value in values.items():
                filename = f"{case_name}.{name}.bin"
                # Dense max-Profile masks can exceed 400 MiB; write storage directly
                # without allocating another payload-sized Python bytes object.
                value.tofile(raw / filename)
                manifest[name] = {"file": filename, "dtype": str(value.dtype), "shape": list(value.shape)}
            write_json(raw / f"{case_name}.json", manifest)
            write_json(args.evidence / f"{task}.json", report)
            print(case_name, "passed" if metrics["passed"] else "failed", flush=True)
            del actual, values
        ok = all(x["upstreamPt"]["passed"] for x in report["references"])
        report["status"] = "ort-reference-passed" if ok else "ort-reference-failed"
        write_json(args.evidence / f"{task}.json", report)
        passed &= ok
        del yolo, session
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
