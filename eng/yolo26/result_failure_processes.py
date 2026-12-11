"""Repeat the real GPU result-failure runner in isolated processes; retain JSON only."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import time
import uuid


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def owned_remove(path, parent, marker):
    path = Path(os.path.abspath(path))
    parent = parent.resolve(strict=True)
    require(path.parent == parent and path.resolve(strict=True) == path, "Cleanup path escaped its parent")
    require((path / "owner.txt").read_text(encoding="utf-8-sig").strip() == marker, "Cleanup owner changed")
    entries = [path]
    for current, directories, files in os.walk(path, followlinks=False):
        entries.extend(Path(current) / name for name in directories + files)
    for item in entries:
        attrs = item.lstat()
        require(not item.is_symlink() and not (getattr(attrs, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT),
                "Cleanup refused a link/reparse point")
    files = [item for item in entries if item.is_file()]
    result = {"path": str(path), "ownerVerified": True, "links": 0, "processExitedBeforeCleanup": True,
              "files": len(files), "bytes": sum(item.stat().st_size for item in files)}
    shutil.rmtree(path)
    result["removed"] = not path.exists()
    return result


def gpu_samples():
    samples = []
    for _ in range(3):
        run = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=15)
        rows = [[item.strip() for item in line.split(",")] for line in run.stdout.strip().splitlines()]
        require(len(rows) == 1, "This sampling report currently requires exactly one visible GPU")
        index, identity, used, total = rows[0]
        samples.append({"timeUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "index": int(index), "uuid": identity, "usedMiB": int(used), "totalMiB": int(total)})
        time.sleep(0.25)
    return samples


def finish_root(root, marker):
    # A worker that failed its own ownership check must survive parent cleanup.
    # Successful workers have already been removed individually.
    remaining = [str(path) for path in root.iterdir() if path.is_dir() or path.is_symlink()]
    if remaining:
        return {"path": str(root), "removed": False, "preservedWorkerDirectories": remaining,
                "reason": "Uncleaned worker paths require their individual ownership checks before parent deletion"}
    return owned_remove(root, root.parent, marker)


def post_exit_within_policy(samples, reference, limit, elapsed, deadline):
    return (len(samples) == 3 and all(item["usedMiB"] <= reference + limit for item in samples)
            and (deadline == 0 or elapsed <= deadline))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--work-root", required=True)
    parser.add_argument("--evidence-directory", required=True)
    parser.add_argument("--warmup-report", required=True)
    parser.add_argument("--processes", type=int, default=5)
    parser.add_argument("--max-post-exit-growth-mib", type=int, default=64)
    parser.add_argument("--post-exit-settle-seconds", type=float, default=0)
    args = parser.parse_args()
    root = Path(os.path.abspath(args.work_root))
    evidence = Path(args.evidence_directory).resolve(strict=True)
    runner = Path(args.runner).resolve(strict=True)
    warmup = Path(args.warmup_report).resolve(strict=True)
    require(not root.exists() and root.parent.is_dir(), "Work root must be a new child of an existing directory")
    require(evidence != root and root not in evidence.parents, "Evidence must survive work-root cleanup")
    require(args.processes >= 5 and args.max_post_exit_growth_mib >= 0 and 0 <= args.post_exit_settle_seconds <= 30,
            "At least five processes, a nonnegative growth limit, and a settle deadline in [0,30] seconds are required")
    warm = json.loads(warmup.read_text(encoding="utf-8-sig"))
    require(warm["status"] == "passed" and any(item["check"] == "blocked-gpu-result-failure-with-concurrent-dispose" for item in warm["checks"]),
            "A successful run of the complete fixture is required before measuring post-exit memory")
    for name in ("TEMP", "TMP", "DOTNET_CLI_HOME", "NUGET_PACKAGES", "NUGET_HTTP_CACHE_PATH", "CUDA_CACHE_PATH"):
        require(Path(os.environ[name]).drive.lower() == root.drive.lower(), "Writable cache must stay on work-root volume: " + name)
    marker = "Yolo26.ResultFailure.ProcessMatrix:" + uuid.uuid4().hex
    root.mkdir()
    (root / "owner.txt").write_text(marker, encoding="utf-8")
    report_path = evidence / "process-repeat.json"
    require(not report_path.exists(), "Do not overwrite existing process evidence")
    report = {"schemaVersion": 1, "status": "running", "runnerSha256": sha(runner), "warmupReport": os.path.relpath(warmup, evidence),
              "warmupReportSha256": sha(warmup), "measuredProcessCount": args.processes,
              "memoryScope": "whole-device nvidia-smi samples after independent process exit; includes other applications; not an exact allocator high-water mark",
              "postExitGrowthLimitMiB": args.max_post_exit_growth_mib, "sampleCountPerCheckpoint": 3,
              "postExitSettleDeadlineSeconds": args.post_exit_settle_seconds,
              "postExitSampling": "Always retain the first three samples; an explicitly nonzero deadline additionally requires three consecutive samples within the same growth limit before that deadline",
              "runs": [], "cleanup": [], "releaseGatesPromoted": False}

    def save():
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    try:
        report["baselineAfterPriorWarmup"] = gpu_samples()
        reference = min(item["usedMiB"] for item in report["baselineAfterPriorWarmup"])
        save()
        for index in range(args.processes):
            work = root / ("worker" + str(index))
            output = evidence / ("process-" + str(index) + ".json")
            require(not output.exists(), "Do not overwrite worker evidence")
            log = root / ("worker" + str(index) + ".log")
            command = ["dotnet", str(runner), "--result-validation-recovery", str(work), str(output)]
            started = time.monotonic()
            with log.open("wb") as stream:
                child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
                try:
                    code = child.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=15)
                    raise
            run = {"index": index, "processId": child.pid, "exitCode": code, "elapsedSeconds": time.monotonic() - started,
                   "logSha256": sha(log), "logBytes": log.stat().st_size, "report": output.name}
            report["runs"].append(run)
            require(output.is_file(), "Worker omitted its result evidence")
            result = json.loads(output.read_text(encoding="utf-8-sig"))
            settle_start = time.monotonic()
            groups = [gpu_samples()]
            while (args.post_exit_settle_seconds > 0 and
                   not all(item["usedMiB"] <= reference + args.max_post_exit_growth_mib for item in groups[-1]) and
                   time.monotonic() - settle_start < args.post_exit_settle_seconds):
                time.sleep(0.25)
                groups.append(gpu_samples())
            elapsed = time.monotonic() - settle_start
            converged = post_exit_within_policy(groups[-1], reference, args.max_post_exit_growth_mib,
                                                elapsed, args.post_exit_settle_seconds)
            run.update({"reportSha256": sha(output), "status": result["status"],
                        "postExitGpuSamples": groups[-1], "postExitSampleGroups": groups,
                        "postExitSamplingElapsedSeconds": elapsed, "postExitConvergedWithinPolicy": converged})
            if code != 0 or result["status"] != "passed":
                run["failureLogTail"] = log.read_bytes()[-8192:].decode("utf-8", errors="replace")
                raise RuntimeError("Real GPU result-failure worker failed")
            report["cleanup"].append(owned_remove(work, root, "Yolo26BuildSmokeRunner.ResultValidationRecoveryChecks"))
            log.unlink()
            require(converged, "Three consecutive post-exit samples did not converge within the declared limit/deadline")
            save()
            print("Result-failure process", index + 1, "passed and cleaned", flush=True)
        values = [min(item["usedMiB"] for item in run["postExitGpuSamples"]) for run in report["runs"]]
        growth = max(values) - reference
        report["postExitMemory"] = {"referenceMiB": reference, "processMiB": values, "maxGrowthMiB": growth,
                                     "withinPredeclaredLimit": growth <= args.max_post_exit_growth_mib}
        require(growth <= args.max_post_exit_growth_mib, "Whole-device post-exit memory exceeded the predeclared growth limit")
        require(len({run["processId"] for run in report["runs"]}) == args.processes, "Expected distinct process IDs")
        report["status"] = "passed"
    except Exception as error:
        report.update({"status": "failed", "failure": str(error)})
    finally:
        report["rootCleanup"] = finish_root(root, marker)
        save()
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
