"""Recompare already hashed engines using an audited comparator without rebuilding them."""
import argparse
import copy
import os
from pathlib import Path
import json
import numpy as np
from export import file_hash, write_json
from compare import compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temporary", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--tensorrt-root", type=Path, required=True)
    parser.add_argument("--cuda-root", type=Path, required=True)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    if not (args.temporary / "owner.txt").is_file():
        parser.error("Temporary task marker is missing")
    if os.name == "nt":
        paths = [args.tensorrt_root / "lib", args.tensorrt_root / "bin", args.cuda_root / "bin"]
        directories = [os.add_dll_directory(str(x)) for x in paths if x.is_dir()]
        os.environ["PATH"] = os.pathsep.join(str(x) for x in paths) + os.pathsep + os.environ.get("PATH", "")
    try:
        import tensorrt as trt
    except ModuleNotFoundError:
        import tensorrt_bindings as trt
    from trt_preflight import Cuda
    cuda = Cuda(args.cuda_root)
    records = []
    precision = "fp16" if args.fp16 else "fp32"
    for task in args.tasks:
        source = args.evidence / f"{task}.json"
        report = json.loads(source.read_text())
        prior = report["tensorrtFp16" if args.fp16 else "tensorrt"]
        path = args.temporary / "engines" / f"{task}.{precision}.engine"
        if file_hash(path) != prior["engineSha256"]:
            raise ValueError("Prior engine hash differs; refusing to attach comparison evidence")
        contract = json.loads((args.evidence / f"{task}.contract.json").read_text())
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(path.read_bytes())
        cases = []
        for fixture in sorted((args.temporary / "cases").glob(f"{task}.*.npz")):
            with np.load(fixture) as values:
                actual = cuda.run(engine, values, trt)
                reference = {name: values[name] for name in values.files if name != "images"}
                cases.append({"case": fixture.stem, "inputShape": list(values["images"].shape),
                              "comparison": compare(task, actual, reference, contract["classCount"], precision)})
        records.append({"task": task, "sourceReportSha256": file_hash(source), "engineSha256": file_hash(path),
                        "precision": precision, "priorStatus": prior["status"], "cases": cases,
                        "status": "passed" if cases and all(x["comparison"]["passed"] for x in cases) else "failed"})
    passed = all(x["status"] == "passed" for x in records)
    write_json(args.output, {"schemaVersion": 1, "scope": "hashed existing engine comparison recheck",
        "comparatorSha256": file_hash(Path(__file__).with_name("compare.py")), "tasks": records,
        "status": "passed" if passed else "failed", "releaseGatesPromoted": False})
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
