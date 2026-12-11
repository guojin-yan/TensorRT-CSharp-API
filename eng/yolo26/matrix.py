"""Aggregate development facts without promoting release gates."""
import argparse
import json
from pathlib import Path
from contract import TASKS, LIMITS, WRAPPER_VERSION, UPSTREAM_VERSION, UPSTREAM_COMMIT
from export import write_json, file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    tasks = []
    for task in TASKS:
        path = args.evidence / f"{task}.json"
        record = json.loads(path.read_text()) if path.is_file() else {"task": task, "status": "pending"}
        tasks.append({"task": task, "onnxChecker": record.get("onnxChecker", "pending"),
                      "upstreamReference": record["status"], "tensorrt": record.get("tensorrt", {"status": "pending"}),
                      "operatorConclusion": record.get("operatorConclusion", "pending"),
                      "onnxSha256": record.get("onnxSha256"), "contractSha256": record.get("contractSha256"),
                      "report": path.name, "reportSha256": file_hash(path) if path.is_file() else None})
    passed = all(t["upstreamReference"] == "ort-reference-passed" and t["tensorrt"].get("status") == "passed" for t in tasks)
    report = {"schemaVersion": 1, "scope": "WP0 Windows x64 FP32 development preflight",
              "status": "development-preflight-passed" if passed else "development-preflight-incomplete",
              "upstream": {"version": UPSTREAM_VERSION, "commit": UPSTREAM_COMMIT},
              "wrapperVersion": WRAPPER_VERSION, "tasks": tasks, "inspectorDefaultLimits": LIMITS,
              "canPromoteSevenTaskReleaseGate": False, "canCreateReleaseTag": False,
              "pending": ["full input and negative matrix", "Windows FP16 actual precision audit",
                          "Linux x64 FP32/FP16", "Tools implementation and independent package consumers",
                          "license review", "WP6 performance/soak/release evidence"]}
    write_json(args.evidence / "yolo26-export-compatibility-matrix.json", report)
    write_json(args.evidence / "inspector-default-limits.json", LIMITS)
    print(report["status"])


if __name__ == "__main__":
    main()
