# 4.0.1 development: tensors and optional YOLO26

[简体中文](../../zh-cn/04-api/api-008-v401-tensors-and-yolo26.md)

This guide describes unreleased 4.0.1 source. Use an exact local candidate version supplied by the maintainer for Core, Tools and the matching Bridge. The APIs below are not a claim about the currently published stable packages. See the [validation records](../../../validation/v4.0.1/README.md) and [remaining release work](../../../releases/4.0.1-unreleased.md).

## Core without Tools

A general inference consumer needs `JYPPX.TensorRT.CSharp.API` and a Bridge matching its platform, TensorRT and CUDA. It does not need Tools, Python, YOLO metadata or image decoding. Existing Core target frameworks remain available. Upgrade the Bridge with Core when using the new ABI entry points. NVIDIA libraries remain a separate user installation.

Typed `TensorRtInferenceBindings` transfers accept UInt8 (`byte`), Int32 (`int`) and Float32 (`float`) scalar Linear Device tensors. Array capacity may exceed the active prefix; the active count must exactly match the concrete shape. Incorrect dtype, layout, capacity or profile is rejected. Other types retain the existing raw byte APIs. Span overloads are available on .NET Core 3.1 and later.

```csharp
// The caller has created engine, context and stream; inputs are Float32[L,4].
using var bindings = new TensorRtInferenceBindings(engine, context);
var shape = new TensorRtDims(new[] { length, 4 });
bindings.CopyInputFromHost<float>("right", right, length * 4, shape);
bindings.CopyInputFromHost<float>("left", left, length * 4, shape);
bindings.EnsureOutputBuffer("sum");
bindings.EnsureOutputBuffer("difference");
bindings.EnqueueAsync(stream, synchronize: true);
int written = bindings.ReadOutput<float>("sum", reusableSum);
float[] difference = bindings.ReadOutput<float>("difference");
```

Names determine binding, independently of submission order. Buffers retain capacity after a shape shrinks; `written` identifies the active prefix, leaving the destination tail unchanged. Existing explicit `EnqueueAsync(synchronize:false)` still requires caller synchronization before reading or releasing resources.

## Outputs that depend on data

`TensorRtDynamicOutputSession` owns a Context and output allocators for models such as NonZero. `Run` and `RunDevice` complete execution and readback before returning. Returned Host tensors remain independent across subsequent calls and Session disposal.

```csharp
using var session = new TensorRtDynamicOutputSession(engine,
    new TensorRtDynamicOutputSessionOptions(
        maxDeviceOutputBytes: 64L * 1024 * 1024,
        maxHostOutputBytes: 64L * 1024 * 1024));
var outputs = session.Run(new[] {
    TensorRtHostTensor.FromArray("input", input, inputShape)
});
float[] values = outputs["output"].GetValues<float>(); // Match T to the model dtype.
```

For Device inputs, construct `TensorRtDeviceTensor.FromMemory<T>(name, memory, shape)` and call `RunDevice(inputs, stream)`. The caller owns both objects, creates them in the Session's CUDA device/context, keeps them alive and grants exclusive Stream access until completion. Internal leases protect wrapper lifetimes; the caller must not destroy native objects outside the wrappers or enqueue concurrent work on the same borrowed Stream.

`RunMixed(hostInputs, deviceInputs, stream)` combines Host arrays with caller-owned Device tensors. Each input name must appear exactly once across both lists, and their combined active payload shares `MaxInputBytes`. Name, dtype, Shape, budget and device/context checks precede upload. Producers already queued on the caller Stream finish before Host upload; producers on other Streams require caller synchronization.

```csharp
// left is Host Float32[L,4]; deviceRight belongs to the same CUDA Context.
var outputs = session.RunMixed(
    new[] { TensorRtHostTensor.FromArray("left", left, shape) },
    new[] { TensorRtDeviceTensor.FromMemory<float>("right", deviceRight, shape) },
    stream);
float[] difference = outputs["difference"].GetValues<float>();
```

The Core dynamic-output Session also accepts scalar or one-dimensional Int32 Host shape-inference inputs with at most 64 values. Submit them through `Run` or the `hostInputs` list of `RunMixed`. Values must fit the Engine Profile, and their payload counts toward `MaxInputBytes`. Private pinned storage survives until GPU completion; completion failures retain it through retryable Dispose. Typed copies on `TensorRtInferenceBindings` still require Device storage. Tools integration for declared controls is tracked separately.

Concurrent calls on one Session fail explicitly. Disposal from another thread waits for the active call. Budgets include alignment and simultaneous old/new buffers during growth, so the final payload alone does not determine the allocation peak. TensorRT 10.11 async allocator callbacks have been exercised; allocation uses `cudaMalloc/free`, without a `cudaMallocAsync` guarantee.

## Optional seven-task Tools module

`JYPPX.TensorRT.CSharp.API.Tools` targets net8.0 and depends on the exact same Core version. The model namespace is `JYPPX.TensorRtSharp.Tools.Models.Yolo26`. Supply a trusted, self-contained ONNX containing the full graph and embedded contract. Runtime inference needs neither `.pt` nor Python or handwritten network structure. Inspector rejects ordinary raw exports without this contract.

The graph consumes decoded, interleaved UInt8 pixels in `[1,H,W,3]`, never JPEG/PNG compressed bytes. Its contract specifies color order, profile, default controls and final outputs. Preprocessing, inference, filtering and source-image mapping stay in the graph; the host performs no additional NMS. Exports with fixed controls reject corresponding overrides through `Yolo26RunOptions`. Both Host and Device image paths pass graph-declared control inputs into the graph.

```csharp
var inspection = Yolo26OnnxInspector.Inspect(modelPath);
if (!inspection.IsCompatible) throw new InvalidOperationException("Check inspection.Diagnostics.");
var built = new Yolo26EngineBuilder().Build(modelPath,
    new Yolo26EngineBuildOptions { CacheDirectory = cacheDirectory });
using var session = new Yolo26Session(built);
Yolo26Result result = session.Run(new Yolo26ImageInput(
    decodedRgb, width, height, checked(width * 3), Yolo26PixelFormat.Rgb24));
```

Results represent detection, instance segmentation, semantic segmentation, metric depth, classification, pose or oriented boxes. Dense Map `ToArray()` returns a separate copy. Host inputs support explicit row padding. Device inputs must be contiguous; use `Yolo26DeviceImageInput` with a caller-owned `CudaStream`. Reading results or disposing the Session immediately after `Run` is supported.

Set `MaxInputBytes`, `MaxDeviceOutputBytes` and `MaxHostResultBytes` when creating a Session. Invalid color, shape, capacity, device/context, output budgets or result values fail with diagnostic categories. A contract SHA256 establishes integrity/cache identity, not publisher authentication or a hostile-model sandbox.

A declared Int32 `[2]` `target_size` input requires explicit `[H,W]` values in `profile.target_size.min/opt/max`, with positive bounded values in ascending order. Its optimum must match `preprocess.targetHeight/targetWidth`. Supply `TargetHeight` and `TargetWidth` together; this range is independent of source `profile.images`. Builder sets value profiles for Int32 inputs used by shape inference and checks them again after independent cache reload. Device images and caller Streams can be combined with Host controls, whose storage remains valid through synchronous completion.

`ScoreThreshold` and `MaskThreshold` must be finite probabilities in `[0,1]`. `RequestedMaxDetections` and `TopK` must be in `[1,maxDetCapacity]` and `[1,topKCapacity]`. Omitted controls use the embedded thresholds, capacities and target size. Inspector and Session include every control payload in `MaxInputBytes`. Active results must exceed this call's score threshold and respect its requested limit; classification must return exactly the requested Top-K with -1/0 padding. Invalid graph results are rejected without host filtering.

Budget rejection messages include byte requirements and configured limits. For example, `requiredBytes=49152, MaxInputBytes=49151` identifies an input rejected before upload. Tools output preflight reports `outputPayloadBytes`, `MaxHostResultBytes`, `minimumDeviceBytes` and `MaxDeviceOutputBytes`. Here `minimumDeviceBytes` is the minimum budget accepted by preflight, including its 1024-byte allowance per output; it is not an exact GPU allocation peak. A native allocation rejection separately reports `requestedBytes`, `alignmentBytes`, `allocationBytes`, `liveBytes`, `peakBytes` and `limitBytes` to identify alignment or overlapping old/new allocations during growth. Core `requiredAtLeastBytes` is the output payload accumulated up to the rejected tensor. Exception categories retain their existing contract, and byte values use culture-independent decimal formatting.

## Seven task result examples

All seven tasks use the Inspector, Builder and synchronous Session flow above. Supply the contract ONNX for the task and identify results through `result.Task` and the concrete result type. These methods consume final results after `Run`; use the `System` and `JYPPX.TensorRtSharp.Tools.Models.Yolo26` namespaces. They leave graph filtering and task semantics intact. See the [current candidate report](../../../validation/v4.0.1/tf32-audit-10/README.md) for the recorded accuracy, memory and platform scope.

### Detect: source-image horizontal boxes

`Detections` contains only valid items in graph score order. `Box` uses source-image pixel coordinates `[x1,y1,x2,y2]`; `ClassId` refers to the contract label table. Pass these results to display or application code.

```csharp
static void PrintDetections(Yolo26DetectionResult result)
{
    foreach (var item in result.Detections)
        Console.WriteLine($"{item.ClassId}: {item.Score:F3} [{item.Box.X1}, {item.Box.Y1}, {item.Box.X2}, {item.Box.Y2}]");
}
```

### Segment: final instance masks

Each instance contains a detection and a source-size binary `Mask`. `Mask[x,y]` is a final UInt8 pixel; `ToArray()` returns an independent row-major copy. Configure output budgets before running, since output memory grows with contract capacity and source H/W.

```csharp
static void PrintInstances(Yolo26InstanceSegmentationResult result)
{
    foreach (var item in result.Instances)
    {
        byte[] pixels = item.Mask.ToArray();
        Console.WriteLine($"{item.Detection.ClassId}: mask {item.Mask.Width}x{item.Mask.Height}, {pixels.Length} pixels");
    }
}
```

### Semantic: one class per source pixel

`ClassMap` already includes graph argmax and source-space mapping. Its shape matches source H/W. Read labels and ignore rules from the contract; colors and palettes belong to display code. Obtain an independent Int32 array for storage or bulk access.

```csharp
static int[] CopySemanticClasses(Yolo26SemanticSegmentationResult result)
{
    Console.WriteLine($"class map {result.ClassMap.Width}x{result.ClassMap.Height}");
    return result.ClassMap.ToArray();
}
```

### Depth: metric values and validity

`DepthMap` contains source-space Float32 values in meters, as verified by the contract. Check `ValidMask` when the contract provides one. This example reads the top-left pixel; use `ToArray()` or `CopyTo` for the whole map.

```csharp
static void PrintDepth(Yolo26DepthResult result)
{
    bool valid = result.ValidMask == null || result.ValidMask[0, 0] != 0;
    if (valid) Console.WriteLine($"depth[0,0]={result.DepthMap[0, 0]:G6} m");
}
```

### Classify: graph-selected top-K probabilities

`Classes` contains ordered class IDs and probabilities. The contract determines top-K. Look up labels by class ID; host softmax or reordering is unnecessary.

```csharp
static void PrintClasses(Yolo26ClassificationResult result)
{
    foreach (var item in result.Classes)
        Console.WriteLine($"class {item.ClassId}: {item.Score:F4}");
}
```

### Pose: source-image keypoints

Each pose contains a detection and keypoints in contract skeleton order. Coordinates are source-image pixels and confidence comes from the graph. The contract defines keypoint dimensions and skeleton metadata.

```csharp
static void PrintPoses(Yolo26PoseResult result)
{
    foreach (var pose in result.Poses)
        for (int index = 0; index < pose.Keypoints.Count; index++)
        {
            var point = pose.Keypoints[index];
            Console.WriteLine($"class {pose.Detection.ClassId}, point {index}: ({point.X}, {point.Y}), {point.Confidence:F3}");
        }
}
```

### OBB: canonical oriented boxes

`Boxes` uses source-space centers, long-side Width, short-side Height and a clockwise angle in `[0,pi)` radians. Geometric comparisons use a 180-degree period. Display code can draw the corresponding rotated rectangle.

```csharp
static void PrintOrientedBoxes(Yolo26ObbResult result)
{
    foreach (var box in result.Boxes)
        Console.WriteLine($"class {box.ClassId}: ({box.CenterX}, {box.CenterY}), {box.Width}x{box.Height}, {box.Angle:F6} rad");
}
```

## Caches, precision and offline use

Engine cache identity includes model, canonical contract, profile, configuration, GPU, runtime and assembly/Bridge fingerprints. Every hit revalidates the manifest, completion marker and file hashes. A per-key process lock and staging publication coordinate builders. `ReadOnly` rejects corruption without repairing it; `Rebuild` explicitly rebuilds. Timing Cache is a separate asset requiring a sidecar, expected SHA256 and matching environment.

Engine identity schema 3 adds explicit control ranges/defaults to the structured TensorRT API line, infer-library version, major/minor/patch/build and parser version. Timing manifests retain schema 2. Process-global Logger presence remains diagnostic data and does not change the key. Older development caches use a different identity and require rebuilding; `ReadOnly` does not migrate them or accept a previous timing fingerprint.

Published cache entries retain an internal ownership marker. Read/write access collects staging and retired entries for the same key under its lock, including after interrupted publication. Successful rebuilds release the old owned Engine files. ReadOnly performs no collection. Unowned retired directories or directories with unknown files remain available for caller review; an intact legacy entry can be verified before it receives an ownership marker during rebuild.

FP32 disables TF32 by default. `Fp16=true` uses explicit mixed precision in a strongly typed graph: one qualified convolution runs in Half and returns to Float; other layers retain their types. The n Segment/OBB policy selects a specific final box convolution, n Classify selects its final feature convolution, n Pose selects a final keypoint branch convolution, and the other three tasks select the first model convolution. Exact `Fp16ConvolutionLayers` require new model-specific accuracy evidence. Other Segment/OBB/Classify/Pose scales have no default precision qualification. Inspector reports actual Half/Float layers. This option promises neither full-graph FP16 nor a speedup.

`Tf32=true` permits TensorRT to select reduced-input-mantissa TF32 arithmetic for Float32 tensors. A Float output type does not prove full FP32 arithmetic. `build-report.json` records the request, Float/Half output layers, and `tf32NamedTacticLayerCount` / `tf32NamedTactics` separately. Tactic precision is inferred from Inspector names; missing names do not prove the absence of TF32 execution, and accumulator precision remains unexposed. Qualify model accuracy against independent references; enabling TF32 does not inherit the default FP32 accuracy qualification.

Set `NVIDIA_TF32_OVERRIDE` before starting the process. Its raw value is recorded in `precisionPolicy` and participates in Engine and Timing Cache compatibility fingerprints. Different settings use different identities. A successful build or verified cache hit establishes build/integrity checks, with accuracy evaluated separately.

Prepare the local Core/optional Tools/Bridge packages, trusted model, reference inputs and separately installed NVIDIA runtimes before disconnecting. Record asset sizes and SHA256, then restore/build with an empty isolated NuGet cache and only local feeds. Run numeric and visual regressions while networking is disabled. Copying a development `bin` directory does not verify package consumption. Do not reuse Engines across incompatible GPU/TensorRT identities.

YoloVision provides `--yolo26 --onnx model.e2e.onnx --image input.jpg --cache cache --output result.json`, optionally `--fp16` and `--visualization result.svg`. `--preflight` only inspects the contract. Existing model paths retain the `legacy-host-postprocess` label; the new path reports `yolo26-contract-onnx`.

Ultralytics models/export tooling require AGPL-3.0 compliance or an applicable commercial license. This project's Apache-2.0 license does not grant model redistribution rights. The Tools package contains no weights, ONNX, Engines or NVIDIA vendor libraries.
