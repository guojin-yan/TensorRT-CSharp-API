# 4.0.1 开发版：通用张量与可选 YOLO26

[English](../../en/04-api/api-008-v401-tensors-and-yolo26.md)

本文对应尚未发布的 4.0.1 源码。安装时应使用维护者提供的同一精确候选版本与本地源；不能把下列 API 当作当前公开稳定包已经提供的能力。[阶段证据](../../../validation/v4.0.1/README.md)与[发布前状态](../../../releases/4.0.1-unreleased.md)分别记录实际验证范围和剩余工作。

## 只使用核心包

通用推理项目只需 `JYPPX.TensorRT.CSharp.API` 和匹配平台、TensorRT、CUDA 的 Bridge 包。它不需要 Tools、Python、YOLO 合同或图像解码库。原有托管目标框架保持不变，Bridge 仍不携带 NVIDIA 厂商库。升级时须同时采用包含新增 ABI 入口的匹配 Bridge，不能混用旧 Bridge。

`TensorRtInferenceBindings` 的类型化接口支持 UInt8 (`byte`)、Int32 (`int`) 和 Float32 (`float`) 的标量 Linear Device Tensor。数组容量可以大于有效元素数；有效前缀必须与具体 Shape 完全相符。目标过短、dtype 不符、非标量布局或 Profile 越界会被拒绝。其他 dtype 继续使用已有原始字节接口。.NET Core 3.1 及更新目标另提供 Span 重载。

```csharp
// engine、context、stream 已由调用方创建；left/right 是 Float32[L,4]。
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

绑定按名称匹配 Tensor，与提交顺序无关。Shape 缩小时缓冲保留容量；`written` 表示本次有效前缀，目标尾部不会被覆盖。显式 `EnqueueAsync(synchronize:false)` 保留调用方的完成责任，读取和释放前仍须同步。

## 数据相关的动态输出

`TensorRtDynamicOutputSession` 适用于 NonZero 等输出长度依赖实际输入值的模型。它拥有自己的 Context 与输出分配器，`Run`/`RunDevice` 返回前完成执行和读回，返回的 Host Tensor 在后续 Run 或 Dispose 后仍独立有效。

```csharp
using var session = new TensorRtDynamicOutputSession(engine,
    new TensorRtDynamicOutputSessionOptions(
        maxDeviceOutputBytes: 64L * 1024 * 1024,
        maxHostOutputBytes: 64L * 1024 * 1024));
var outputs = session.Run(new[] {
    TensorRtHostTensor.FromArray("input", input, inputShape)
});
float[] values = outputs["output"].GetValues<float>(); // 按实际模型 dtype 选择 T。
```

Device 路径使用 `TensorRtDeviceTensor.FromMemory<T>(name, memory, shape)`，再调用 `RunDevice(inputs, stream)`。内存及 Stream 始终属于调用方，须在同一 CUDA device/context 创建，在调用期间保持存活并独占使用。Session 不取得其所有权。内部租约防止本次执行期间释放包装器；调用方不得绕过包装器销毁 native 对象或并发向同一 Stream 排队。

`RunMixed(hostInputs, deviceInputs, stream)` 可组合 Host 数组与调用方 Device 张量，例如一个输入保留在设备上，另一个来自 CPU。所有输入名称在两个列表中合计恰好出现一次，合计有效载荷受 `MaxInputBytes` 限制。名称、类型、Shape、预算和 device/context 检查发生在上传前；调用方 Stream 上已有的生产工作完成后才上传 Host 数据。其他 Stream 的生产仍须由调用方同步。

```csharp
// left 为 Host Float32[L,4]；deviceRight 为同 Context 的调用方设备内存。
var outputs = session.RunMixed(
    new[] { TensorRtHostTensor.FromArray("left", left, shape) },
    new[] { TensorRtDeviceTensor.FromMemory<float>("right", deviceRight, shape) },
    stream);
float[] difference = outputs["difference"].GetValues<float>();
```

Core 动态输出 Session 也支持标量或一维、最多 64 个值的 Int32 Host shape-inference 输入。通过 `Run` 的 Host 列表或 `RunMixed` 的 `hostInputs` 提交；输入值须在 Engine Profile 范围内，合计计入 `MaxInputBytes`。Session 使用私有锁页缓冲，GPU 完成前保留，完成失败时由可重试的 Dispose 继续持有。原 `TensorRtInferenceBindings` 类型化复制仍要求 Device 存储；Tools 声明控制输入的接入另行跟踪。

同一 Session 的并发 Run 明确失败；从其他线程 Dispose 会等待当前 Run 完成。预算包含输出增长、对齐和旧/新缓冲同时存活的峰值，因此可以早于最终输出字节总数触发。真实 TensorRT 10.11 异步 allocator 回调已验证；底层内存使用 `cudaMalloc/free`，这不是 `cudaMallocAsync` 的承诺。

## 可选 Tools 七任务

`JYPPX.TensorRT.CSharp.API.Tools` 是独立 net8.0 包，精确依赖同版本 Core。模型模块位于 `JYPPX.TensorRtSharp.Tools.Models.Yolo26`。用户提供可信、自包含、带合同的完整端到端 ONNX；运行时不需要 `.pt`、Python 或手写网络结构。普通 raw ONNX 会被 Inspector 拒绝。

输入是已解码、交错三通道 UInt8 像素，图内输入为 `[1,H,W,3]`。JPEG/PNG 压缩字节不能直接传入。颜色、Profile、默认控制值与任务输出取自嵌入合同。图完成预处理、推理、筛选和原图映射；宿主不再次 NMS。固定控制值的导出仍拒绝对应的 `Yolo26RunOptions` 覆盖。图中声明控制输入时，Host 和 Device 图像入口均把控制值传入图内。

```csharp
var inspection = Yolo26OnnxInspector.Inspect(modelPath);
if (!inspection.IsCompatible) throw new InvalidOperationException("Check inspection.Diagnostics.");
var built = new Yolo26EngineBuilder().Build(modelPath,
    new Yolo26EngineBuildOptions { CacheDirectory = cacheDirectory });
using var session = new Yolo26Session(built);
Yolo26Result result = session.Run(new Yolo26ImageInput(
    decodedRgb, width, height, checked(width * 3), Yolo26PixelFormat.Rgb24));
```

`Yolo26Result` 按任务返回检测、实例分割、语义分割、米制深度、分类、姿态或旋转框结果。Dense Map 的 `ToArray()` 返回独立副本。Host 图像可声明行 padding；Device 图像必须连续，配合 `Yolo26DeviceImageInput` 和 caller-owned `CudaStream`。`Run` 返回后即可读取结果或 Dispose Session。

构造 Session 时可设置 `MaxInputBytes`、`MaxDeviceOutputBytes` 和 `MaxHostResultBytes`。错误的颜色、Shape、容量、device/context、输出预算和输出数值以结构化异常类别报告。合同 SHA256 只用于完整性与缓存身份，不证明模型发布者身份，也不构成恶意模型沙箱。

可选输入 `target_size` 使用 Int32 `[2]`，合同必须提供 `profile.target_size.min/opt/max` 的 `[H,W]` 值，满足正数、有界和逐项排序；`opt` 必须等于 `preprocess.targetHeight/targetWidth`。`TargetHeight` 和 `TargetWidth` 同时设置，值域独立于源图 `profile.images`。Builder 为实际参与形状推导的 Int32 输入设置值 Profile，缓存独立重载后再次核对。运行时可以混合借用 Device 图像、调用方 Stream 和 Host 控制张量；同步返回前所有输入存储均有效。

`ScoreThreshold` 和 `MaskThreshold` 必须为 `[0,1]` 内有限概率；`RequestedMaxDetections`、`TopK` 在 `[1,maxDetCapacity]`、`[1,topKCapacity]` 内。未设置时使用合同阈值、容量和目标尺寸默认值。`MaxInputBytes` 按图像与全部控制输入的合计载荷检查，Inspector 的最大 Profile 预检采用相同规则。图内活动结果必须超过本次分数阈值，数量不得超过请求上限；分类结果必须恰好返回本次 Top-K，其余槽位填 -1/0。校验失败直接报错，不在 CPU 重新筛选。

预算拒绝消息同时给出预计字节和配置上限。例如 `requiredBytes=49152, MaxInputBytes=49151` 表示输入在上传前已被拒绝。Tools 输出预检报告 `outputPayloadBytes`、`MaxHostResultBytes`、`minimumDeviceBytes` 和 `MaxDeviceOutputBytes`；其中 `minimumDeviceBytes` 是预检要求的最低预算，包含每个输出 1024 字节余量，不是精确 GPU 分配峰值。实际 native 分配拒绝另报告 `requestedBytes`、`alignmentBytes`、`allocationBytes`、`liveBytes`、`peakBytes` 和 `limitBytes`，可以定位对齐或旧/新缓冲同时存活造成的预算不足。Core 的 `requiredAtLeastBytes` 表示截至当前输出已累计的载荷下界。异常类别保持原有合同，数值使用与系统区域无关的十进制格式。

## 七任务结果示例

七项任务共用上面的 Inspector、Builder 和同步 Session 调用；选择对应任务的合同 ONNX，由 `result.Task` 和具体结果类型识别任务。下面的方法在 `Run` 返回后展示最终结果，使用 `System` 与 `JYPPX.TensorRtSharp.Tools.Models.Yolo26` 命名空间。示例不修改图内筛选和任务语义。参考精度、内存与平台范围见[当前候选报告](../../../validation/v4.0.1/tf32-audit-10/README.md)。

### Detect：原图水平框

`Yolo26DetectionResult.Detections` 只包含有效前缀，按图内分数顺序排列。`Box` 为原图像素坐标 `[x1,y1,x2,y2]`，`ClassId` 对应合同类别表；可直接交给显示或业务层。

```csharp
static void PrintDetections(Yolo26DetectionResult result)
{
    foreach (var item in result.Detections)
        Console.WriteLine($"{item.ClassId}: {item.Score:F3} [{item.Box.X1}, {item.Box.Y1}, {item.Box.X2}, {item.Box.Y2}]");
}
```

### Segment：最终实例 Mask

每个 `Instance` 同时提供检测结果和原图大小的二值 `Mask`。`Mask[x,y]` 是最终 UInt8 像素；`ToArray()` 返回独立的逐行副本。输出内存随合同容量和源图 H/W 增长，运行前应配置输出预算。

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

### Semantic：逐像素类别图

`ClassMap` 已完成图内 argmax 和原图空间映射，Shape 为源图 H/W。类别表及 ignore 规则来自合同；颜色和 palette 属于展示层。需要保存或批量访问时，可取得独立 Int32 数组。

```csharp
static int[] CopySemanticClasses(Yolo26SemanticSegmentationResult result)
{
    Console.WriteLine($"class map {result.ClassMap.Width}x{result.ClassMap.Height}");
    return result.ClassMap.ToArray();
}
```

### Depth：米制深度与有效性

`DepthMap` 是合同确认的原图空间米制 Float32 深度。合同提供 `ValidMask` 时，应先检查相应像素是否有效。下面读取左上角；全图可通过 `ToArray()` 或 `CopyTo` 复制到调用方缓冲。

```csharp
static void PrintDepth(Yolo26DepthResult result)
{
    bool valid = result.ValidMask == null || result.ValidMask[0, 0] != 0;
    if (valid) Console.WriteLine($"depth[0,0]={result.DepthMap[0, 0]:G6} m");
}
```

### Classify：图内 Top-K 概率

`Classes` 提供图内排序后的类别 ID 和概率，Top-K 由合同确定。按类别 ID 查询合同标签即可展示；不需要在宿主重新 softmax 或重排。

```csharp
static void PrintClasses(Yolo26ClassificationResult result)
{
    foreach (var item in result.Classes)
        Console.WriteLine($"class {item.ClassId}: {item.Score:F4}");
}
```

### Pose：原图关键点

`Poses` 的每项包含检测和按合同 skeleton 顺序排列的关键点，坐标单位为原图像素，Confidence 由图给出。关键点维度与骨架信息取自合同。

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

### OBB：规范化旋转框

`Boxes` 使用原图空间中心点、长边 Width、短边 Height，以及顺时针 `[0,pi)` 弧度角。几何比较按 180 度周期处理；展示层可据此绘制旋转矩形。

```csharp
static void PrintOrientedBoxes(Yolo26ObbResult result)
{
    foreach (var box in result.Boxes)
        Console.WriteLine($"class {box.ClassId}: ({box.CenterX}, {box.CenterY}), {box.Width}x{box.Height}, {box.Angle:F6} rad");
}
```

## 缓存、精度与离线部署

Engine Cache 按模型、规范化合同、Profile、构建选项、GPU、运行库与程序集/Bridge 指纹生成 key。命中时重新检查 Manifest、完成标记及每个资产哈希。并发构建同 key 使用跨进程锁和 staging 原子发布；`ReadOnly` 不修复损坏，`Rebuild` 显式重建。Timing Cache 是独立文件，导入必须同时提供 sidecar 和预期 SHA256，并匹配环境。

Engine 缓存身份 schema 3 在原结构化 TensorRT API line、infer library packed version、major/minor/patch/build 和 Parser 版本基础上，明确记录控制值范围和默认值。Timing manifest 仍使用 schema 2。进程全局 Logger 状态只进入诊断，不影响 key。旧开发缓存使用不同身份，需要重新构建；`ReadOnly` 不迁移旧缓存，也不接受旧 Timing 指纹。

发布后的缓存条目保留内部归属标记。读写策略在同一 key 锁内回收本库拥有的 staging 和 retired 条目，包括发布中断后留下的副本；成功重建后释放旧 Engine 文件。ReadOnly 不执行回收。无归属证明或含未知文件的旧目录保留供调用方检查；完整的旧版条目可先验证，再在重建时取得归属标记。

FP32 默认禁用 TF32。`Fp16=true` 使用强类型图内显式混合精度：默认仅一个经过本模型参考验证的卷积为 Half，输出转回 Float，其余保留原类型。n Segment/OBB 使用指定的最终框卷积，n Classify 使用最终特征卷积，n Pose 使用最终关键点分支卷积，其他三项使用首个模型卷积。`Fp16ConvolutionLayers` 可指定精确层名，但新模型必须自行验证正确性；其他规模的 Segment/OBB/Classify/Pose 没有默认精度资格。Inspector 记录实际 Half/Float 层。该选项不承诺全图 FP16 或性能提升。

`Tf32=true` 允许 TensorRT 为 Float32 张量选用减少输入尾数位数的 TF32 计算。Float 输出类型不能证明内部计算保留了完整 FP32 精度。`build-report.json` 分别记录请求、Float/Half 输出层和 `tf32NamedTacticLayerCount` / `tf32NamedTactics`。后两者来自 Inspector 的 tactic 名称；没有相关名称也不能证明硬件完全没有使用 TF32，累加器精度仍标为未暴露。模型正确性须使用独立参考结果验收，TF32 结果不会自动取得默认 FP32 的精度资格。

在进程启动前固定 `NVIDIA_TF32_OVERRIDE`。其原始值保存在 `precisionPolicy` 中，并参与 Engine 与 Timing Cache 的兼容指纹；不同设置使用不同身份。构建成功与缓存命中只证明构建和完整性，不代表通过精度阈值。

离线部署应准备 Core、可选 Tools、匹配 Bridge 包、可信模型、参考输入及用户安装的 CUDA/TensorRT 运行库。在联网阶段核对这些资产的大小与 SHA256，随后用空的隔离 NuGet 缓存、仅本地源完成 restore/build，并在禁网环境运行数值与视觉回归。不要复制开发机 `bin` 来替代包消费验证。Engine 不应跨 GPU/TensorRT 身份复用。

YoloVision 新入口为 `--yolo26 --onnx model.e2e.onnx --image input.jpg --cache cache --output result.json`，可选 `--fp16`、`--visualization result.svg`；`--preflight` 只检查合同。旧模型入口仍标注 `legacy-host-postprocess`，新入口的输出标注 `yolo26-contract-onnx`。

上游模型和导出工具须遵守 Ultralytics 的 AGPL-3.0 或适用商业许可。项目 Apache-2.0 许可不自动授予模型再分发权；Tools 包不包含权重、ONNX、Engine 或 NVIDIA 厂商库。
