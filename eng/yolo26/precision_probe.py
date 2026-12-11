"""Small typed convolution oracle for investigating precision conversion independently of YOLO."""
import argparse
import json
import os
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tensorrt-root", type=Path, required=True)
    parser.add_argument("--cuda-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if os.name == "nt":
        paths = [args.tensorrt_root / "lib", args.tensorrt_root / "bin", args.cuda_root / "bin"]
        directories = [os.add_dll_directory(str(x)) for x in paths if x.is_dir()]
        os.environ["PATH"] = os.pathsep.join(str(x) for x in paths) + os.pathsep + os.environ.get("PATH", "")
    try:
        import tensorrt as trt
    except ModuleNotFoundError:
        import tensorrt_bindings as trt
    from trt_preflight import Cuda, explicit_half_convolutions, physical_weight_copy
    cuda = Cuda(args.cuda_root)
    records = []
    for mode in ("fp32", "converted-half", "direct-half", "converted-explicit-weights"):
        half = mode != "fp32"
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
        images = network.add_input("images", trt.float32, (1, 3, 16, 16))
        kernel = np.ascontiguousarray(np.arange(12, dtype=np.float32).reshape(4, 3, 1, 1) / 17)
        bias = np.arange(4, dtype=np.float32) - 2
        retained = []
        if mode == "direct-half":
            typed_input = network.add_cast(images, trt.float16).get_output(0)
            retained = [np.ascontiguousarray(kernel, dtype=np.float16), np.ascontiguousarray(bias, dtype=np.float16)]
            conv = network.add_convolution_nd(typed_input, 4, (1, 1), trt.Weights(retained[0]), trt.Weights(retained[1]))
        else:
            conv = network.add_convolution_nd(images, 4, (1, 1), kernel, bias)
        conv.name = "/model.0/conv/Conv"
        conv.get_output(0).name = "conv-output"
        final = network.add_cast(conv.get_output(0), trt.float32) if mode == "direct-half" else network.add_identity(conv.get_output(0))
        final.name = "/model.1/Identity"
        final.get_output(0).name = "result"
        network.mark_output(final.get_output(0))
        if half and mode != "direct-half":
            selected, retained = explicit_half_convolutions(network, trt, 0)
            if mode == "converted-explicit-weights":
                conv.kernel, conv.bias = trt.Weights(retained[0]), trt.Weights(retained[1])
        kernel_view, bias_view = conv.kernel, conv.bias
        weights_observation = {"kernelStrides": list(kernel_view.strides), "kernelShape": list(kernel_view.shape),
            "numpyKernelValues": kernel_view.flatten()[:12].tolist(), "physicalKernelValues": physical_weight_copy(kernel_view)[:12].tolist(),
            "numpyBiasValues": bias_view.flatten().tolist(), "physicalBiasValues": physical_weight_copy(bias_view).tolist()}
        config = builder.create_builder_config()
        config.clear_flag(trt.BuilderFlag.TF32)
        config.builder_optimization_level = 0
        data = builder.build_serialized_network(network, config)
        if data is None:
            raise RuntimeError("Typed convolution probe build failed")
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(data)
        values = np.linspace(-1, 1, 768, dtype=np.float32).reshape(1, 3, 16, 16)
        actual = cuda.run(engine, {"images": values}, trt)["result"]
        expected = np.einsum("oc,nchw->nohw", kernel[:, :, 0, 0], values) + bias.reshape(1, -1, 1, 1)
        error = float(np.max(np.abs(actual - expected)))
        records.append({"mode": mode, "half": half, "maximumAbsoluteError": error,
                        "firstActual": actual.flatten()[:8].tolist(), "firstExpected": expected.flatten()[:8].tolist(),
                        "kernelType": str(conv.kernel.dtype), "inputType": str(conv.get_input(0).dtype),
                        "weightsBeforeBuild": weights_observation,
                        "retainedConvertedWeights": len(retained), "passed": error <= (.005 if half else .000001)})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    passed = all(x["passed"] for x in records)
    args.report.write_text(json.dumps({"scope": "synthetic real GPU typed-convolution precision probe",
        "status": "passed" if passed else "failed", "cases": records, "releaseGatesPromoted": False}, indent=2) + "\n")
    print("Typed convolution probe:", "passed" if passed else "failed")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
