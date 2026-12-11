"""Prepare official Segment capacity variants and independent CPU references for R-005.

This does not change the default seven-task exports. Capacity 300 uses a smaller
maximum source profile so its full final mask payload fits the existing budget.
The original 2048 profile is retained as an explicit oversized negative fixture.
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.metadata
import json
import platform
from pathlib import Path
from types import SimpleNamespace

from contract import LIMITS, UPSTREAM_VERSION, canonical_json, digest
from export import configure_task_environment, export_task, file_hash, graph_io, upstream_reference, write_json


def variant_contract(base, capacity, maximum):
    contract = copy.deepcopy(base)
    contract["maxDetCapacity"] = capacity
    contract["profile"]["images"]["max"] = [1, maximum, maximum, 3]
    for output in contract["outputs"]:
        if len(output["shape"]) > 1:
            output["shape"][1] = capacity
        elements = 1
        for dimension in output["shape"]:
            elements *= maximum if isinstance(dimension, str) else dimension
        output["maximumElements"] = elements
        output["maximumBytes"] = elements * {"UINT8": 1, "INT32": 4, "FLOAT": 4}[output["dtype"]]
    return contract


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temporary", required=True, type=Path)
    parser.add_argument("--expected-owner", required=True)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    temporary = args.temporary.resolve()
    if (temporary / "owner.txt").read_text(encoding="utf-8-sig").strip() != args.expected_owner:
        parser.error("Task ownership marker mismatch")
    if args.evidence.resolve().is_relative_to(temporary):
        parser.error("Evidence must survive temporary cleanup")
    configure_task_environment(temporary)
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import ultralytics
    from PIL import Image
    from ultralytics import YOLO
    from compare import compare
    from onnx_graph import compose

    if ultralytics.__version__ != UPSTREAM_VERSION:
        raise ValueError("Unpinned Ultralytics")
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    args.evidence.mkdir(parents=True, exist_ok=True)
    environment = {"python": platform.python_version(), "platform": platform.platform(),
                   "packages": dict(sorted((d.metadata["Name"].lower(), d.version)
                                            for d in importlib.metadata.distributions())),
                   "requirementsLockSha256": file_hash(Path(__file__).with_name("requirements-win-x64-py312.lock"))}
    environment_hash = digest(environment)
    (args.evidence / "environment.json").write_bytes(canonical_json(environment))
    asset = next(x for x in json.loads(args.manifest.read_text(encoding="utf-8-sig"))["models"]
                 if x["task"] == "segment")
    base_evidence = args.evidence / "base-export"
    export_task("segment", asset, SimpleNamespace(temporary=temporary, evidence=base_evidence,
                scale="n", skip_reference=True), environment_hash)
    base_contract = json.loads((base_evidence / "segment.contract.json").read_text())
    core = onnx.load(str(temporary / "onnx/segment.native.onnx"), load_external_data=False)
    yolo = YOLO(str(temporary / "models" / asset["model"]))
    image_path = temporary / "upstream/ultralytics/assets/bus.jpg"
    image = Image.open(image_path).convert("RGB")
    output_root = temporary / "capacity"
    records = []
    report = {"schemaVersion": 1, "status": "running", "scope": "R-005 official Segment output capacities",
              "baseCandidate": "4.0.1-dev.20261209.10", "model": asset, "environmentSha256": environment_hash,
              "sourceImage": {"name": image_path.name, "sha256": file_hash(image_path)},
              "runnerSha256": file_hash(Path(__file__)), "variants": records,
              "resourceLimitsUnchanged": LIMITS, "releaseGatesPromoted": False}
    try:
        for capacity in (50, 100, 300):
            maximum = 1280 if capacity == 300 else 2048
            for oversized in ((False, True) if capacity == 300 else (False,)):
                bound = 2048 if oversized else maximum
                name = f"m{capacity}" + ("-oversized" if oversized else "")
                directory = output_root / name
                directory.mkdir(parents=True, exist_ok=False)
                contract = variant_contract(base_contract, capacity, bound)
                graph = compose(core, "segment", 640, capacity=capacity)
                contract["inputs"] = graph_io(graph.graph.input)
                metadata = dict((x.key, x.value) for x in onnx.load(str(temporary / "onnx/segment.e2e.onnx")).metadata_props)
                command = {"purpose": "R-005-segment-capacity", "capacity": capacity, "maximumSourceSize": bound,
                           "exporterSourceSha256": file_hash(Path(__file__)), "modelSha256": asset["sha256"]}
                metadata.update({"jyppx.contract.json": canonical_json(contract).decode(),
                                 "jyppx.contract.sha256": digest(contract),
                                 "jyppx.export.command_sha256": digest(command)})
                onnx.helper.set_model_props(graph, metadata)
                onnx.checker.check_model(graph, full_check=True)
                path = directory / "segment.e2e.onnx"
                onnx.save(graph, str(path), save_as_external_data=False)
                write_json(directory / "contract.json", contract)
                write_json(args.evidence / f"{name}.contract.json", contract)
                row = {"name": name, "capacity": capacity, "maximumSourceSize": bound,
                       "expectedDefaultBudgetRejection": oversized, "onnxSha256": file_hash(path),
                       "contractSha256": digest(contract), "onnxBytes": path.stat().st_size,
                       "maximumFinalOutputBytes": sum(x["maximumBytes"] for x in contract["outputs"]),
                       "cases": [], "onnxChecker": "passed"}
                records.append(row)
                if oversized:
                    row["status"] = "negative-model-prepared-no-runtime-allocation"
                    write_json(args.evidence / "export-summary.json", report)
                    continue
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                options.inter_op_num_threads = 1
                session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
                for label, size in (("min", 32), ("opt", 640), ("max", maximum)):
                    print(f"Segment capacity {capacity}: CPU references {label} {size}", flush=True)
                    pixels = np.asarray(image.resize((size, size), Image.Resampling.BILINEAR)).copy()
                    expected = upstream_reference(yolo, pixels, "segment", 640, capacity, 5)
                    actual = dict(zip([x.name for x in session.get_outputs()], session.run(None, {"images": pixels[None]})))
                    metrics = compare("segment", actual, expected, contract["classCount"])
                    if not metrics["passed"]:
                        raise RuntimeError(f"Capacity {capacity}/{label} ORT/direct PT reference failed: {metrics}")
                    case_path = directory / (label + ".npz")
                    np.savez_compressed(case_path, images=pixels[None], **actual)
                    row["cases"].append({"name": label, "shape": [1, size, size, 3],
                                         "referenceArchiveSha256": file_hash(case_path),
                                         "referenceArchiveBytes": case_path.stat().st_size,
                                         "logicalOutputBytes": sum(x.nbytes for x in actual.values()),
                                         "directPytorchComparison": metrics,
                                         "inputSha256": __import__("hashlib").sha256(pixels.tobytes()).hexdigest()})
                    del actual, expected, pixels
                    gc.collect()
                    write_json(args.evidence / "export-summary.json", report)
                del session
                gc.collect()
                row["status"] = "passed"
            write_json(args.evidence / "export-summary.json", report)
        report["status"] = "passed"
        return 0
    except Exception as error:
        report.update(status="failed", failure=str(error))
        raise
    finally:
        write_json(args.evidence / "export-summary.json", report)


if __name__ == "__main__":
    raise SystemExit(main())
