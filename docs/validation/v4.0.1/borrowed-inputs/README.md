# 4.0.1 第三批：调用方 Device 输入与 Stream

后续进展见[第四批：实际异步回调与 CUDA 边界故障注入](../output-faults/README.md)。本页保留第三批结束时的证据。

2026-12-07 继续 WP1。`TensorRtDynamicOutputSession` 新增 `Run(hostInputs, stream)` 和 `RunDevice(deviceInputs, stream)`，调用方可以按名称提交 UInt8、Int32、Float32 Device 输入并指定 Stream。输出仍同步完成 D2H，返回独立托管数组。核心包保持独立消费。

## 合同与实现

```csharp
using var session = new TensorRtDynamicOutputSession(engine);
using var callerStream = new CudaStream();
using var device = new CudaMemory(values.Length * sizeof(float));
using var pinned = new CudaPinnedMemory(values.Length * sizeof(float));
pinned.CopyFrom(values);
device.CopyFromAsync(pinned, device.SizeInBytes, callerStream);

var inputs = new[] {
    TensorRtDeviceTensor.FromMemory<float>("values", device,
        new TensorRtDims(new[] { values.Length }))
};
var outputs = session.RunDevice(inputs, callerStream);
int[] indices = outputs["indices"].GetValues<int>();
```

`TensorRtDeviceTensor` 复制 Shape 描述并记录 dtype、有效元素数和字节数，保留调用方 `CudaMemory` 引用，不转移所有权。调用方保证数据类型和内容；Session 在任何 Shape 修改或 Enqueue 前检查名称、dtype、Profile、长度、容量、存活状态、实际 Device 与 Context。分配类型限于普通 Device 内存，Unified/managed 内存明确拒绝。本批 API 一次提交完整 Host 输入或完整 Device 输入，不接收混合列表。

Stream 和 Device 分配使用 SafeHandle 租约保护至执行与 D2H 完成；在 Run 已经开始之后调用方 Dispose 包装器，不会提前释放 native 资源。正常返回后 Session 不保存借用输入描述，也不释放调用方资源。Host/Device 路径交替运行时不会沿用已释放输入或借用容量。

实际 Context 校验使用 CUDA Driver 的 `cuStreamGetCtx`、`cuPointerGetAttribute(CONTEXT/MEMORY_TYPE/DEVICE_ORDINAL)`，同时核对当前线程 Context。只比较 GPU ordinal 无法发现同 GPU 的独立 Context；相关负向测试已覆盖。新增两项 ABI 纳入 Manifest 和生成器，完整生成器验证为 4,054 条 API、215 份 Manifest。

RunDevice 在同一调用方 Stream 上排入推理，因此已排队 H2D 无需额外同步；若输入由其他 Stream 生产，调用方须先建立完成顺序。Host Run 在上传前完成调用方 Stream 既有工作。Run 期间调用方不能并发修改输入、在同一 Stream 提交其他工作或改变 capture 状态。

同步 API 拒绝正在 capture 的 Stream。验证中发现若先调用其他 CUDA 查询可能使 capture 失效，已调整为首先查询 capture 并直接拒绝，检查拒绝后 capture 可正常结束。未将 CUDA host callback 的既有 deferred 公共接口升级；测试中的阻塞夹具仍是私有 Windows P/Invoke。

失败清理新增资源保留：若 Enqueue 可能已提交工作，而重试同步仍失败，Session 保存本次资源租约，后续 Dispose 必须先成功同步才会释放。该分支尚未用真实 CUDA 同步失败注入验证，不能据此晋级失败恢复门禁。

## 实际验证

Windows x64、RTX 3060 Laptop GPU、TensorRT 10.11、CUDA 12.9。候选核心包与 Bridge 为 `4.0.1-dev.20261207.3`，仅本地 Feed 验证。

| 用例 | 实际结果 |
| --- | --- |
| NonZero Device 输入 | L=8、32、1024、8；异步 H2D 后直接 RunDevice，全部索引与 Host 结果一致；Host/Device 交替成功 |
| 命名双输入数值 | `right/left` 反序提交，L=1、2、8、1，两个输出与 CPU 公式及 Host 输出零差异 |
| 三种 dtype 与标量 | UInt8、Int32、Float32，含 rank 0 Float32 标量，Device 路径与 Host 一致 |
| caller-owned 生命周期 | Session Dispose 后调用方内存、Stream 仍可使用；阻塞真实 GPU 工作期间 Dispose 调用方包装器，结果正确，输出释放后存活字节为 0 |
| 亲和性负向 | 同一 GPU 的另一真实 Context 创建的 Device 内存与 Stream 分别被拒绝；拒绝后 Session 仍可运行 |
| 参数与状态负向 | 缺少/重复输入、错误 dtype、容量不足、已释放内存/Stream、Unified 内存、capturing Stream 被拒绝 |
| 原有生命周期回归 | 1,000 次分配稳定、并发 Run 拒绝、Session Dispose 等待、输出独立数组和预算拒绝仍通过 |
| 定向托管/GPU 测试 | 34 项通过、0 失败、0 跳过，包含显式启用的 native 读回负向 GPU 测试 |
| 独立包消费 | 空隔离包缓存、仅本地源、两个 PackageReference（核心 + 新 Bridge），数值与上述动态路径全部通过 |
| 包与文档 | 包含全部 15 个原有框架；包内容门禁、CS1591 和双语 XML 文档检查通过 |

源码运行见 `dynamic-output-runtime.json`，独立消费者见 `dynamic-output-package-consumer.json`，native 构建见 `dynamic-output-build.json`，定向测试见 `borrowed-io.trx`，代码与清理指纹见 `stage-report.json`。native 构建仍记录 38 条既有绑定或 SDK 警告，不是 native 零警告。

## 复现与后续

```powershell
./eng/Test-DynamicOutputRuntime.ps1 `
  -TensorRtRoot '<TensorRT-10.11>' -CudaRoot '<CUDA-12.9>' `
  -TemporaryRoot '<temp>/borrowed-input-check' `
  -EvidenceDirectory './artifacts/v4.0.1/borrowed-inputs' `
  -CandidateVersion '4.0.1-dev.20261207.3' `
  -NativeGenerator 'Visual Studio 18 2026' -IncludePackageConsumer
```

TemporaryRoot 必须不存在，脚本先验证归属，完成后清理本轮 native/managed 构建、候选包、Feed、缓存和日志。保留代码、验收 JSON/TRX、原有文件和六个副本，未修改用户 NuGet 配置。

持续目标仍 active。接下来优先补实际 vendor `reallocateOutputAsync` 生命周期、分配/D2H/同步失败注入；单 GPU 无法证明错误 GPU 的拒绝，Linux、视觉 Dense 最大输出预算及七任务合同导出也仍 pending。24 项正式发布门禁保持 pending，未创建 Tag 或发布包。
