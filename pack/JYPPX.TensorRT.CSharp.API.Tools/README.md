# JYPPX.TensorRT.CSharp.API.Tools

Optional .NET 8 tools for the general C# TensorRT/CUDA library. The core package can be consumed independently. This package adds bounded ONNX inspection, verified Engine Cache mechanics, build diagnostics and `JYPPX.TensorRtSharp.Tools.Models.Yolo26`.

YOLO26 consumes one caller-trusted, self-contained contract ONNX file with decoded UInt8 NHWC pixels and final source-space outputs. It does not load `.pt` weights or reconstruct models. The graph owns preprocessing, task decoding, filtering and coordinate restoration. Seven task result types cover detect, segment, semantic, depth, classify, pose and obb. `Run` completes GPU work and readback before returning independently owned results. Caller Device inputs and Stream remain borrowed through completion.

Choose the matching TensorRT 10.11 Bridge and install its CUDA/vendor dependencies. The package contains managed tooling only; it does not bundle models, images, Python environments, OpenCV or vendor native libraries. Trusted model provenance and upstream model licensing remain the deployer's responsibility. A contract SHA256 is an integrity check, not a publisher signature.

```csharp
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

var inspection = Yolo26OnnxInspector.Inspect("trusted.e2e.onnx");
if (!inspection.IsCompatible)
    throw new InvalidOperationException(inspection.Diagnostics[0].Message);

var built = new Yolo26EngineBuilder().Build("trusted.e2e.onnx",
    new Yolo26EngineBuildOptions { CacheDirectory = "engine-cache" });
using var session = new Yolo26Session(built);
var result = session.Run(new Yolo26ImageInput(decodedRgb, width, height,
    width * 3, Yolo26PixelFormat.Rgb24));
```

Decode image files in the host application. Provide explicit source size and stride; compressed file bytes are not graph input. Controls fixed in the graph cannot be overridden by host filtering. Cache entries are checked under a key lock and published only after their Engine, identity, contract, build report and completion hashes are verified. Timing Cache is a separate artifact with its own environment/hash manifest.

When the contract declares `target_size`, `score_threshold`, `requested_max_detections`, `mask_threshold` or `top_k`, set the corresponding `Yolo26RunOptions` to pass values into the graph. Target height/width must be supplied together and remain within `profile.target_size.min/opt/max` values in `[H,W]` order; the optimum is the embedded preprocessing default. Thresholds must be finite probabilities, and count controls are in `[1,capacity]`. Defaults come from the contract. `MaxInputBytes` includes both pixels and all declared controls. Engine identity schema 3 records the control ranges/defaults, and results are checked against the effective threshold/count. Undeclared overrides are rejected.

Version 4.0.1 adds the optional Tools package. Its recorded YOLO26 qualification uses Windows x64 and Ubuntu 22.04.5 WSL GPU with TensorRT 10.11. FP32 references disable TF32; the explicit mixed-FP16 matrix is qualified for the recorded models. TF32-enabled accuracy is not qualified at the fixed thresholds. See the [4.0.1 release notes](../../docs/releases/4.0.1.md) and [API guide](../../docs/articles/en/04-api/api-008-v401-tensors-and-yolo26.md).

Use a matching 4.0.1 Bridge for the new native entry points. Second-physical-device affinity was not executed because no second GPU test environment was available; multi-GPU operation is not claimed by that test.

`Fp16` uses explicit mixed precision in a strongly typed graph: one model convolution uses Half and its output is cast back to Float32. Pinned n Segment/OBB select a qualified final box convolution, n Classify its final feature convolution, and n Pose a final keypoint branch convolution; the other three tasks select their first model convolution. Other Segment/OBB/Classify/Pose scales require explicitly tested layer names. `Fp16ConvolutionLayers` can select exact names. Layer names, strategy, graph and environment participate in cache identity; the Inspector must report an actual Half convolution. Accuracy remains a separate per-model reference requirement. This setting does not promise full-graph Half execution or a speedup. The matching 4.0.1 Bridge must include the layer-editing entry points.
