"""Measure R-005 full Segment outputs with TensorRT and pinned CUDA transfers.

These source-side native measurements supplement the separately recorded C#
Session/allocator runs. They do not claim new PackageReference consumption or
that sampled whole-device memory is an exact allocation high-water mark.
"""
from __future__ import annotations

import argparse
import ctypes as C
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import threading
import time

from export import file_hash, write_json
from trt_preflight import Cuda


class DeviceMemorySampler:
    """Bounded statistics: no sample list and no per-sample file writes."""
    def __init__(self, cuda):
        self.cuda = cuda
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.count = 0
        self.minimum_free = None
        self.maximum_used = 0
        self.total = 0
        self.error = None

    def sample(self):
        while not self.stop_event.is_set():
            free, total = C.c_size_t(), C.c_size_t()
            result = self.cuda.api.cudaMemGetInfo(C.byref(free), C.byref(total))
            if result:
                self.error = result
                return
            self.minimum_free = free.value if self.minimum_free is None else min(self.minimum_free, free.value)
            self.maximum_used = max(self.maximum_used, total.value - free.value)
            self.total = total.value
            self.count += 1
            self.stop_event.wait(.01)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *ignored):
        self.stop_event.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive() or self.error:
            raise RuntimeError("CUDA device memory sampling did not finish cleanly")

    def report(self):
        return {"sampleCount": self.count, "minimumFreeBytes": self.minimum_free,
                "maximumObservedWholeDeviceUsedBytes": self.maximum_used, "totalBytes": self.total,
                "intervalMilliseconds": 10, "exactAllocationHighWaterMark": False,
                "counterScope": "Whole CUDA device; other applications and vendor internal allocations may contribute"}


def configure_cuda(cuda):
    api = cuda.api
    api.cudaHostAlloc.argtypes = [C.POINTER(C.c_void_p), C.c_size_t, C.c_uint]
    api.cudaFreeHost.argtypes = [C.c_void_p]
    api.cudaMemGetInfo.argtypes = [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
    api.cudaEventCreate.argtypes = [C.POINTER(C.c_void_p)]
    api.cudaEventRecord.argtypes = [C.c_void_p, C.c_void_p]
    api.cudaEventSynchronize.argtypes = [C.c_void_p]
    api.cudaEventElapsedTime.argtypes = [C.POINTER(C.c_float), C.c_void_p, C.c_void_p]
    api.cudaEventDestroy.argtypes = [C.c_void_p]
    api.cudaRuntimeGetVersion.argtypes = [C.POINTER(C.c_int)]
    api.cudaDriverGetVersion.argtypes = [C.POINTER(C.c_int)]
    cuda.check(api.cudaFree(C.c_void_p()))


def memory_info(cuda):
    free, total = C.c_size_t(), C.c_size_t()
    cuda.check(cuda.api.cudaMemGetInfo(C.byref(free), C.byref(total)))
    return {"freeBytes": free.value, "totalBytes": total.value, "usedBytes": total.value - free.value}


def quantiles(samples):
    import math
    ordered = sorted(samples)
    return {"samplesMilliseconds": samples, "count": len(samples), "meanMilliseconds": sum(samples) / len(samples),
            "maximumMilliseconds": max(samples),
            "quantiles": [{"probability": p, "milliseconds": ordered[max(0, math.ceil(p * len(samples)) - 1)]}
                          for p in (.5, .9, .95, .99)]}


def measure_case(engine, case_path, contract, cuda, trt, warmup, iterations):
    import numpy as np
    from compare import compare
    with np.load(case_path) as archive:
        image = np.ascontiguousarray(archive["images"])
        expected = {name: archive[name] for name in archive.files if name != "images"}
    context = engine.create_execution_context()
    if context is None or not context.set_input_shape("images", tuple(image.shape)):
        raise RuntimeError("Context or dynamic image shape was rejected")
    if context.infer_shapes():
        raise RuntimeError("Image shape did not resolve all output shapes")
    required_outputs = sum(x.nbytes for x in expected.values())
    budget = contract["resourceLimits"]["maxDeviceOutputBytes"]
    if required_outputs > budget or required_outputs > contract["resourceLimits"]["maxHostResultBytes"]:
        raise RuntimeError("Case exceeds existing output budget before allocations")
    stream = C.c_void_p()
    cuda.check(cuda.api.cudaStreamCreate(C.byref(stream)))
    events = []
    transfers = []
    before = memory_info(cuda)
    try:
        for _ in range(4):
            event = C.c_void_p()
            cuda.check(cuda.api.cudaEventCreate(C.byref(event)))
            events.append(event)
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            shape = tuple(context.get_tensor_shape(name))
            if any(x < 0 for x in shape):
                raise RuntimeError("Unexpected unresolved tensor " + name)
            dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(name)))
            count = __import__("math").prod(shape)
            size = count * dtype.itemsize
            if size > budget:
                raise RuntimeError("Tensor exceeds existing allocation budget")
            host, device = C.c_void_p(), C.c_void_p()
            item = {"name": name, "shape": shape, "bytes": size, "host": host, "device": device,
                    "input": engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT}
            transfers.append(item)
            cuda.check(cuda.api.cudaHostAlloc(C.byref(host), max(size, 1), 0))
            cuda.check(cuda.api.cudaMalloc(C.byref(device), max(size, 1)))
            array = np.ctypeslib.as_array((C.c_ubyte * max(size, 1)).from_address(host.value))[:size].view(dtype).reshape(shape)
            item["array"] = array
            if item["input"]:
                np.copyto(array, image)
            elif name not in expected or expected[name].shape != shape or expected[name].dtype != dtype:
                raise RuntimeError("Reference/engine output shape or dtype differs: " + name)
            if not context.set_tensor_address(name, device.value):
                raise RuntimeError("Tensor address was rejected: " + name)
        allocated = memory_info(cuda)
        samples = [[], [], [], []]
        with DeviceMemorySampler(cuda) as sampler:
            for step in range(-warmup, iterations):
                begin = time.perf_counter_ns()
                cuda.check(cuda.api.cudaEventRecord(events[0], stream))
                for item in transfers:
                    if item["input"]:
                        cuda.check(cuda.api.cudaMemcpyAsync(item["device"], item["host"], item["bytes"], 1, stream))
                cuda.check(cuda.api.cudaEventRecord(events[1], stream))
                if not context.execute_async_v3(stream.value):
                    raise RuntimeError("TensorRT enqueue failed")
                cuda.check(cuda.api.cudaEventRecord(events[2], stream))
                for item in transfers:
                    if not item["input"]:
                        cuda.check(cuda.api.cudaMemcpyAsync(item["host"], item["device"], item["bytes"], 2, stream))
                cuda.check(cuda.api.cudaEventRecord(events[3], stream))
                cuda.check(cuda.api.cudaEventSynchronize(events[3]))
                if step >= 0:
                    for index in range(3):
                        elapsed = C.c_float()
                        cuda.check(cuda.api.cudaEventElapsedTime(C.byref(elapsed), events[index], events[index + 1]))
                        samples[index].append(float(elapsed.value))
                    samples[3].append((time.perf_counter_ns() - begin) / 1e6)
        actual = {x["name"]: x["array"] for x in transfers if not x["input"]}
        reference = compare("segment", actual, expected, contract["classCount"])
        if not reference["passed"]:
            raise RuntimeError("TensorRT vs independently checked ORT reference failed: " + str(reference))
        result = {"status": "passed", "shape": list(image.shape), "outputBytes": required_outputs,
                  "maskBytes": actual["masks"].nbytes, "actualDetections": int(actual["num_detections"][0]),
                  "pinnedHostBytes": sum(x["bytes"] for x in transfers),
                  "explicitDeviceBufferBytes": sum(x["bytes"] for x in transfers),
                  "tensors": [{"name": x["name"], "shape": list(x["shape"]), "bytes": x["bytes"]} for x in transfers],
                  "reference": reference, "memoryBeforeTransfers": before, "memoryAfterTransfersAllocated": allocated,
                  "sampledMemory": sampler.report(), "warmup": warmup, "iterations": iterations,
                  "timing": dict(zip(("h2dCudaEvent", "enqueueCudaEvent", "d2hCudaEvent", "synchronizedCallHost"),
                                     (quantiles(x) for x in samples))),
                  "pinnedTransferArraysReused": True, "outputPayloadReadbackIsFinalMask": True,
                  "outputSha256": {k: hashlib.sha256(v).hexdigest() for k, v in actual.items()}}
    finally:
        cuda.check(cuda.api.cudaStreamSynchronize(stream))
        for item in transfers:
            item.pop("array", None)
            if item["device"].value:
                cuda.check(cuda.api.cudaFree(item["device"]))
            if item["host"].value:
                cuda.check(cuda.api.cudaFreeHost(item["host"]))
        for event in events:
            cuda.check(cuda.api.cudaEventDestroy(event))
        cuda.check(cuda.api.cudaStreamDestroy(stream))
        del context
        gc.collect()
    result["trackedBuffersAfterDispose"] = 0
    result["memoryAfterContextAndTransfersDisposed"] = memory_info(cuda)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temporary", required=True, type=Path)
    parser.add_argument("--expected-owner", required=True)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--tensorrt-root", required=True, type=Path)
    parser.add_argument("--cuda-root", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=256)
    args = parser.parse_args()
    if (args.temporary / "owner.txt").read_text(encoding="utf-8-sig").strip() != args.expected_owner:
        parser.error("Task owner mismatch")
    if args.evidence.resolve().is_relative_to(args.temporary.resolve()) or args.iterations < 100:
        parser.error("Evidence must survive cleanup; use at least 100 short-benchmark iterations")
    native_directories = [p for p in (args.tensorrt_root / "lib", args.tensorrt_root / "bin", args.cuda_root / "bin") if p.is_dir()]
    dll_handles = [os.add_dll_directory(str(p)) for p in native_directories]
    # The Windows TensorRT Python package searches PATH itself before loading
    # DLLs, in addition to Python's native DLL directory registration.
    os.environ["PATH"] = os.pathsep.join(str(p) for p in native_directories) + os.pathsep + os.environ.get("PATH", "")
    import tensorrt as trt
    if trt.__version__ != "10.11.0.33":
        raise ValueError("Expected the pinned TensorRT 10.11.0.33")
    cuda = Cuda(args.cuda_root)
    configure_cuda(cuda)
    runtime_version, driver_version = C.c_int(), C.c_int()
    cuda.check(cuda.api.cudaRuntimeGetVersion(C.byref(runtime_version)))
    cuda.check(cuda.api.cudaDriverGetVersion(C.byref(driver_version)))
    exports = json.loads((args.evidence / "export-summary.json").read_text(encoding="utf-8-sig"))
    if exports["status"] != "passed":
        raise ValueError("Independent CPU reference stage is incomplete")
    gpu_inventory = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"],
                                   capture_output=True, text=True, check=True).stdout.splitlines()
    rows = []
    report = {"schemaVersion": 1, "status": "running", "scope": "R-005 official Segment full-graph TensorRT native measurements",
              "platform": platform.platform(), "tensorRt": trt.__version__, "cudaRuntime": runtime_version.value,
              "cudaDriver": driver_version.value, "gpuInventory": gpu_inventory, "precision": "fp32-tf32-disabled",
              "runnerSha256": file_hash(Path(__file__)), "variants": rows, "releaseGatesPromoted": False,
              "isCSharpSessionRuntimeProof": False, "isPackageConsumerProof": False,
              "supplementsCSharpSessionEvidence": "final-candidate-5/*-public-soak-segment.json and candidate10 actual package matrices"}

    class Logger(trt.ILogger):
        def __init__(self):
            super().__init__()
            self.count = 0
            self.messages = []

        def log(self, severity, message):
            if int(severity) <= int(trt.Logger.WARNING):
                self.count += 1
                if len(self.messages) < 64:
                    self.messages.append({"severity": str(severity), "message": message[:4096]})

    try:
        for exported in exports["variants"]:
            if exported["expectedDefaultBudgetRejection"]:
                continue
            name = exported["name"]
            directory = args.temporary / "capacity" / name
            path = directory / "segment.e2e.onnx"
            if file_hash(path) != exported["onnxSha256"]:
                raise ValueError("Model changed since CPU reference validation")
            contract = json.loads((directory / "contract.json").read_text())
            logger = Logger()
            print("Segment native capacity matrix building " + name, flush=True)
            before = memory_info(cuda)
            build_start = time.perf_counter()
            with DeviceMemorySampler(cuda) as build_sampler:
                builder = trt.Builder(logger)
                builder.max_threads = 2
                network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
                onnx_parser = trt.OnnxParser(network, logger)
                if not onnx_parser.parse(path.read_bytes()):
                    raise RuntimeError("Parser rejected model: " + str([onnx_parser.get_error(i).desc() for i in range(onnx_parser.num_errors)]))
                config = builder.create_builder_config()
                config.clear_flag(trt.BuilderFlag.TF32)
                config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 536870912)
                config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
                config.builder_optimization_level = 3
                profile = builder.create_optimization_profile()
                p = contract["profile"]["images"]
                if profile.set_shape("images", p["min"], p["opt"], p["max"]) is False:
                    raise RuntimeError("Profile rejected")
                config.add_optimization_profile(profile)
                serialized = builder.build_serialized_network(network, config)
                if serialized is None:
                    raise RuntimeError("Engine build failed: " + str(logger.messages))
                engine_path = directory / "segment.engine"
                engine_path.write_bytes(bytes(serialized))
                engine_sha = file_hash(engine_path)
                del serialized, onnx_parser, network, config, profile, builder
                gc.collect()
            runtime = trt.Runtime(logger)
            engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
            if engine is None:
                raise RuntimeError("Engine reload failed")
            row = {"name": name, "capacity": exported["capacity"], "profile": p,
                   "status": "running", "onnxSha256": exported["onnxSha256"], "engineSha256": engine_sha,
                   "buildSeconds": time.perf_counter() - build_start, "buildMemorySampled": build_sampler.report(),
                   "memoryBeforeBuild": before, "memoryAfterReload": memory_info(cuda), "cases": [],
                   "nativeDiagnosticCount": logger.count, "nativeDiagnostics": logger.messages}
            rows.append(row)
            for case in exported["cases"]:
                case_path = directory / (case["name"] + ".npz")
                if file_hash(case_path) != case["referenceArchiveSha256"]:
                    raise ValueError("Reference changed since CPU stage")
                print(f"Segment native {name}/{case['name']}: {case['shape']}", flush=True)
                result = measure_case(engine, case_path, contract, cuda, trt, 16, args.iterations)
                result["name"] = case["name"]
                row["cases"].append(result)
                write_json(args.evidence / "native-runtime-summary.json", report)
                case_bytes = case_path.stat().st_size
                case_path.unlink()
                result["usedReferenceArchiveCleanup"] = {"bytes": case_bytes, "removed": not case_path.exists()}
            del engine, runtime
            gc.collect()
            row["memoryAfterEngineDispose"] = memory_info(cuda)
            row["engineFileBytesBeforeCleanup"] = engine_path.stat().st_size
            engine_path.unlink()
            row["engineFileRemoved"] = not engine_path.exists()
            row["status"] = "passed"
            write_json(args.evidence / "native-runtime-summary.json", report)
        report["status"] = "passed"
        return 0
    except Exception as error:
        report.update(status="failed", failure=str(error))
        raise
    finally:
        write_json(args.evidence / "native-runtime-summary.json", report)


if __name__ == "__main__":
    raise SystemExit(main())
