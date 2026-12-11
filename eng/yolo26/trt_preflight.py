"""Real TensorRT 10.11 parser/build/reload/FP32 checks for the development exports."""
from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import os
import platform
import re
from pathlib import Path
import sys
import traceback

from contract import TASKS
from export import write_json, file_hash


class Cuda:
    def __init__(self, root):
        self.api = C.WinDLL(str(root / "bin" / "cudart64_12.dll")) if os.name == "nt" else C.CDLL(str(root / "lib64" / "libcudart.so"))
        self.api.cudaMalloc.argtypes = [C.POINTER(C.c_void_p), C.c_size_t]
        self.api.cudaFree.argtypes = [C.c_void_p]
        self.api.cudaMemcpyAsync.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_void_p]
        self.api.cudaStreamCreate.argtypes = [C.POINTER(C.c_void_p)]
        self.api.cudaStreamSynchronize.argtypes = [C.c_void_p]
        self.api.cudaStreamDestroy.argtypes = [C.c_void_p]
        self.api.cudaGetErrorString.argtypes = [C.c_int]
        self.api.cudaGetErrorString.restype = C.c_char_p

    def check(self, result):
        if result:
            raise RuntimeError(f"CUDA {result}: {self.api.cudaGetErrorString(result).decode()}")

    def run(self, engine, case, trt):
        import numpy as np
        context = engine.create_execution_context()
        if context is None or not context.set_input_shape("images", tuple(case["images"].shape)):
            raise RuntimeError("Execution context or dynamic input shape rejected")
        missing = context.infer_shapes()
        if missing:
            raise RuntimeError(f"Shape inference missing: {missing}")
        stream = C.c_void_p()
        self.check(self.api.cudaStreamCreate(C.byref(stream)))
        pointers, arrays = {}, {}
        completed = False
        try:
            for i in range(engine.num_io_tensors):
                name = engine.get_tensor_name(i)
                shape = tuple(context.get_tensor_shape(name))
                if any(d < 0 for d in shape):
                    raise RuntimeError(f"Unresolved output {name}: {shape}")
                array = np.ascontiguousarray(case[name]) if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else np.empty(shape, dtype=trt.nptype(engine.get_tensor_dtype(name)))
                if array.shape != shape:
                    raise RuntimeError(f"Engine I/O shape differs for {name}")
                if array.nbytes > 536870912:
                    raise RuntimeError("Preflight I/O exceeds 512 MiB budget")
                pointer = C.c_void_p()
                self.check(self.api.cudaMalloc(C.byref(pointer), max(1, array.nbytes)))
                pointers[name], arrays[name] = pointer, array
                if not context.set_tensor_address(name, pointer.value):
                    raise RuntimeError(f"Tensor address rejected: {name}")
                if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.check(self.api.cudaMemcpyAsync(pointer, C.c_void_p(array.ctypes.data), array.nbytes, 1, stream))
            if not context.execute_async_v3(stream.value):
                raise RuntimeError("TensorRT enqueue failed")
            for name, array in arrays.items():
                if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                    self.check(self.api.cudaMemcpyAsync(C.c_void_p(array.ctypes.data), pointers[name], array.nbytes, 2, stream))
            self.check(self.api.cudaStreamSynchronize(stream))
            completed = True
            return {name: array for name, array in arrays.items() if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT}
        finally:
            if not completed:
                self.check(self.api.cudaStreamSynchronize(stream))
            for pointer in pointers.values():
                self.check(self.api.cudaFree(pointer))
            self.check(self.api.cudaStreamDestroy(stream))


def physical_weight_copy(array):
    """Copy TensorRT's documented contiguous weights, independent of NumPy view strides."""
    import numpy as np
    size = int(array.size) * int(array.dtype.itemsize)
    if size <= 0 or size > 536870912 or not array.ctypes.data:
        raise ValueError("TensorRT weight storage is empty, unavailable or exceeds the copy budget")
    return np.frombuffer(C.string_at(array.ctypes.data, size), dtype=array.dtype).copy()


def explicit_half_convolutions(network, trt, last_model_stage=None, exact_layers=None):
    """Use typed Cast boundaries so layout/fused layers cannot round contract values to Half."""
    import numpy as np
    layers = [network.get_layer(index) for index in range(network.num_layers)]
    head = max((int(match.group(1)) for layer in layers
                for match in re.finditer(r"/model\.(\d+)/", layer.name)), default=-1)
    if head < 0:
        raise ValueError("Cannot identify the pinned upstream backbone/head boundary")
    consumers = {}
    for layer in layers:
        for index in range(layer.num_inputs):
            tensor = layer.get_input(index)
            if tensor is not None:
                consumers.setdefault(tensor.name, []).append((layer, index))
    selected, retained_weights = [], []
    for layer in layers:
        if layer.type != trt.LayerType.CONVOLUTION or layer.name.startswith("jyppx/") or f"/model.{head}/" in layer.name:
            if not exact_layers or layer.name not in exact_layers:
                continue
        if exact_layers and layer.name not in exact_layers:
            continue
        stage = re.search(r"/model\.(\d+)/", layer.name)
        if last_model_stage is not None and (stage is None or int(stage.group(1)) > last_model_stage):
            continue
        layer.__class__ = trt.IConvolutionLayer
        source, output = layer.get_input(0), layer.get_output(0)
        if source.dtype != trt.float32 or output.dtype != trt.float32 or output.is_network_output:
            raise ValueError("Unexpected backbone convolution type/boundary: " + layer.name)
        original_name = output.name
        for index in range(layer.num_inputs):
            tensor = layer.get_input(index)
            if tensor is not None and tensor.dtype == trt.float32:
                before = network.add_cast(tensor, trt.float16)
                before.name = layer.name + f"/precision/input-{index}-fp16"
                layer.set_input(index, before.get_output(0))
        for attribute in ("kernel", "bias"):
            weights = getattr(layer, attribute)
            if weights.size:
                array = weights.numpy() if isinstance(weights, trt.Weights) else weights
                # The pinned Windows binding returns zero-stride NumPy views. Ordinary
                # astype/ascontiguousarray would repeat the first coefficient, losing weights.
                half = np.ascontiguousarray(physical_weight_copy(array), dtype=np.float16)
                if not np.isfinite(half).all():
                    raise ValueError("Convolution weights overflow Half: " + layer.name)
                setattr(layer, attribute, half)
                retained_weights.append(half)
        after = network.add_cast(output, trt.float32)
        after.name = layer.name + "/precision/output-fp32"
        for consumer, index in consumers.get(original_name, []):
            consumer.set_input(index, after.get_output(0))
        selected.append(layer.name)
    if not selected:
        raise ValueError("No backbone convolutions selected for explicit FP16")
    if exact_layers and set(selected) != set(exact_layers):
        raise ValueError("Some exact FP16 convolution layer names were not found")
    # TensorRT weights are borrowed until Build completes.
    return selected, retained_weights


def preflight(task, args, trt, cuda):
    import numpy as np
    import onnx
    from compare import compare
    path = args.temporary / "onnx" / f"{task}.e2e.onnx"
    report_path = args.evidence / f"{task}.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if file_hash(path) != report["onnxSha256"]:
        raise ValueError("ONNX changed since reference validation")
    class RecordingLogger(trt.ILogger):
        def __init__(self):
            super().__init__()
            self.messages = []
            self.discarded = 0

        def log(self, severity, message):
            if int(severity) <= int(trt.Logger.WARNING):
                if len(self.messages) < 128:
                    self.messages.append({"severity": str(severity), "message": message[:8192]})
                else:
                    self.discarded += 1
                print(f"[TensorRT {severity}] {message}", flush=True)

    logger = RecordingLogger()
    builder = trt.Builder(logger)
    builder.max_threads = 4
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if args.explicit_half_convolutions or args.strongly_typed else 0)
    parser = trt.OnnxParser(network, logger)
    parsed = parser.parse(path.read_bytes())
    errors = [{"code": str(parser.get_error(i).code()), "message": parser.get_error(i).desc(),
               "node": parser.get_error(i).node()} for i in range(parser.num_errors)]
    precision = "fp16" if args.fp16 else "fp32"
    evidence = {"version": trt.__version__, "platform": platform.platform(), "status": "parser-passed" if parsed else "parser-failed",
                "parser": "passed" if parsed else "failed", "parserErrors": errors,
                "precision": precision, "tf32": "disabled", "build": "pending", "reload": "pending", "cases": [],
                "runnerSourceSha256": args.runner_source_sha256, "nativeDiagnostics": logger.messages}
    report["tensorrtFp16" if args.fp16 else "tensorrt"] = evidence
    report["operatorConclusion"] = "standard-op-parser-passed-build-pending" if parsed else "standard-op-parser-failed-investigation-required"
    write_json(report_path, report)
    if not parsed or args.parse_only:
        if parsed and args.parse_only:
            evidence["status"] = "parser-passed-build-not-requested"
            write_json(report_path, report)
        return parsed
    precision_weights = []
    if args.explicit_half_convolutions:
        selected, precision_weights = explicit_half_convolutions(network, trt, args.half_through_model, args.half_layer)
        evidence["explicitFp16BackboneConvolutions"] = selected
        evidence["lastFp16ModelStage"] = args.half_through_model
        evidence["requestedFp16Layers"] = args.half_layer
        evidence["networkPrecisionPolicy"] = "strongly-typed-fp32-with-explicit-backbone-convolution-half-casts-v2-physical-weights"
    elif args.strongly_typed:
        evidence["networkPrecisionPolicy"] = "strongly-typed-original-onnx-types"
    config = builder.create_builder_config()
    config.clear_flag(trt.BuilderFlag.TF32)
    if args.fp16 and not args.explicit_half_convolutions:
        config.set_flag(trt.BuilderFlag.FP16)
    pinned = []
    if args.protect_contract_precision or args.protect_head_precision or args.half_convolutions_only:
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        head_index = max((int(match.group(1)) for i in range(network.num_layers)
            for match in re.finditer(r"/model\.(\d+)/", network.get_layer(i).name)), default=-1)
        for index in range(network.num_layers):
            layer = network.get_layer(index)
            protect = args.protect_contract_precision and layer.name.startswith("jyppx/")
            protect |= args.protect_head_precision and f"/model.{head_index}/" in layer.name
            protect |= args.half_convolutions_only and (layer.type != trt.LayerType.CONVOLUTION or layer.name.startswith("jyppx/"))
            if protect:
                float_outputs = [i for i in range(layer.num_outputs) if layer.get_output(i).dtype == trt.float32]
                if float_outputs:
                    layer.precision = trt.float32
                    for output_index in float_outputs:
                        layer.set_output_type(output_index, trt.float32)
                    pinned.append(layer.name)
        evidence["halfConvolutionsOnly"] = args.half_convolutions_only
    evidence["contractFp32PrecisionConstraints"] = pinned
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 536870912)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    profile = builder.create_optimization_profile()
    if profile.set_shape("images", (1, 32, 32, 3), (1, 640, 640, 3), (1, 2048, 2048, 3)) is False or not profile:
        raise RuntimeError("Input profile rejected")
    config.add_optimization_profile(profile)
    config.builder_optimization_level = 3
    data = builder.build_serialized_network(network, config)
    if data is None:
        evidence["discardedNativeDiagnosticCount"] = logger.discarded
        evidence["build"] = "failed"
        evidence["status"] = "build-failed"
        report["operatorConclusion"] = "standard-op-build-failed-investigation-required"
        write_json(report_path, report)
        return False
    engine_path = args.temporary / "engines" / f"{task}.{precision}.engine"
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(data))
    evidence.update(build="passed", engineSha256=file_hash(engine_path), engineBytes=engine_path.stat().st_size)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError("Serialized engine could not reload")
    evidence["reload"] = "passed"
    io = [{"name": engine.get_tensor_name(i), "dtype": str(engine.get_tensor_dtype(engine.get_tensor_name(i))),
           "shape": list(engine.get_tensor_shape(engine.get_tensor_name(i)))} for i in range(engine.num_io_tensors)]
    evidence["engineIo"] = io
    inspector = engine.create_engine_inspector()
    layers = inspector.get_engine_information(trt.LayerInformationFormat.JSON)
    (args.temporary / "engines" / f"{task}.{precision}.layers.json").write_text(layers, encoding="utf-8")
    evidence["layerInfoSha256"] = hashlib.sha256(layers.encode()).hexdigest()
    evidence["layerCount"] = engine.num_layers
    layer_data = json.loads(layers).get("Layers", [])
    fp16_layers, fp16_compute_layers, fp32_layers, integer_layers = [], [], [], []
    for layer in layer_data:
        formats = " ".join(str(output.get("Format/Datatype", "")) for output in layer.get("Outputs", []))
        if "Half" in formats or "FP16" in formats:
            fp16_layers.append(layer.get("Name", ""))
            if layer.get("LayerType") not in ("Reformat", "NoOp", "Shuffle", "Constant"):
                fp16_compute_layers.append({"name": layer.get("Name", ""), "type": layer.get("LayerType", ""), "format": formats})
        elif "Float" in formats or "FP32" in formats:
            fp32_layers.append({"name": layer.get("Name", ""), "type": layer.get("LayerType", ""),
                                "format": formats, "reason": "actual Inspector FP32 output; builder tactic/kernel choice, reason not exposed"})
        else:
            integer_layers.append(layer.get("Name", ""))
    evidence["actualLayerPrecision"] = {"fp16OutputLayers": len(fp16_layers), "fp32OutputLayers": len(fp32_layers),
                                         "fp16ComputeOutputLayers": len(fp16_compute_layers), "fp16ComputeLayers": fp16_compute_layers,
                                         "integerOrOtherLayers": len(integer_layers), "fp32Layers": fp32_layers}
    contract = json.loads((args.evidence / f"{task}.contract.json").read_text())
    for case_path in sorted((args.temporary / "cases").glob(f"{task}.*.npz")):
        with np.load(case_path) as case:
            actual = cuda.run(engine, case, trt)
            expected = {name: case[name] for name in case.files if name != "images"}
            metrics = compare(task, actual, expected, contract["classCount"], precision)
            evidence["cases"].append({"case": case_path.stem, "inputShape": list(case["images"].shape),
                                      "onnxRuntimeComparison": metrics})
            write_json(report_path, report)
    passed = (args.build_only or bool(evidence["cases"])) and all(x["onnxRuntimeComparison"]["passed"] for x in evidence["cases"])
    if args.fp16 and not fp16_compute_layers:
        evidence["precisionAuditFailure"] = "FP16 requested but Inspector reported no Half computation output layer (reformats excluded)"
        passed = False
    evidence["status"] = ("build-reload-passed-reference-not-requested" if args.build_only else "passed") if passed else "reference-failed"
    report["operatorConclusion"] = ("standard-op-build-serialize-reload-verified-runtime-not-requested" if args.build_only
        else "standard-op-build-reload-gpu-verified") if passed else "standard-op-runtime-reference-failed"
    write_json(report_path, report)
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temporary", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--tensorrt-root", type=Path, required=True)
    parser.add_argument("--cuda-root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--parse-only", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--protect-contract-precision", action="store_true")
    parser.add_argument("--protect-head-precision", action="store_true")
    parser.add_argument("--half-convolutions-only", action="store_true")
    parser.add_argument("--explicit-half-convolutions", action="store_true")
    parser.add_argument("--strongly-typed", action="store_true")
    parser.add_argument("--half-through-model", type=int)
    parser.add_argument("--half-layer", action="append")
    args = parser.parse_args()
    args.runner_source_sha256 = file_hash(Path(__file__))
    if args.explicit_half_convolutions and (not args.fp16 or args.protect_contract_precision or args.protect_head_precision or args.half_convolutions_only):
        parser.error("Explicit Half convolutions require --fp16 and cannot be combined with weak precision constraints")
    if args.strongly_typed and args.fp16 and not args.explicit_half_convolutions:
        parser.error("A strongly typed FP16 experiment requires explicit Cast boundaries")
    if args.half_through_model is not None and (not args.explicit_half_convolutions or args.half_through_model < 0):
        parser.error("--half-through-model requires explicit Half convolutions and a nonnegative model stage")
    if args.half_layer and (not args.explicit_half_convolutions or args.half_through_model is not None):
        parser.error("--half-layer requires explicit Half convolutions and cannot combine with --half-through-model")
    if not (args.temporary / "owner.txt").is_file():
        parser.error("Task ownership marker missing")
    dll_directories = []
    if os.name == "nt":
        dll_directories = [os.add_dll_directory(str(path)) for path in (args.tensorrt_root / "bin", args.tensorrt_root / "lib", args.cuda_root / "bin") if path.is_dir()]
        os.environ["PATH"] = os.pathsep.join(str(p) for p in (args.tensorrt_root / "lib", args.tensorrt_root / "bin", args.cuda_root / "bin")) + os.pathsep + os.environ.get("PATH", "")
    try:
        import tensorrt as trt
    except ModuleNotFoundError as error:
        if error.name != "tensorrt":
            raise
        # NVIDIA's platform wheels expose this module without the convenience meta-package.
        import tensorrt_bindings as trt
    if not trt.__version__.startswith("10.11."):
        raise ValueError("Preflight requires the approved TensorRT 10.11 baseline")
    cuda = Cuda(args.cuda_root)
    passed = True
    for task in args.tasks:
        print("TensorRT starting", task, flush=True)
        try:
            ok = preflight(task, args, trt, cuda)
            passed &= ok
            print("TensorRT", task, "passed" if ok else "failed", flush=True)
        except Exception as error:
            traceback.print_exc()
            report_path = args.evidence / f"{task}.json"
            report = json.loads(report_path.read_text())
            report.setdefault("tensorrtFp16" if args.fp16 else "tensorrt", {}).update(status="failed", failure={"type": type(error).__name__, "message": str(error)})
            write_json(report_path, report)
            passed = False
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
