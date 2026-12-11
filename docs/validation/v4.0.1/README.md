# 4.0.1 第一批通用 I/O 验证（2026-12-07）

后续进展见[通用动态输出](dynamic-output/README.md)、[借用 Device 输入与 Stream](borrowed-inputs/README.md)、[输出故障注入](output-faults/README.md)、[七任务完整导出](yolo26-export/README.md)、[Tools 合同、缓存与候选包](yolo26-contract/README.md)、[Linux 首轮实测](linux-runtime/README.md)及 [FP16 精度调查](yolo26-precision/README.md)。本页及配套 JSON 保留第一批结束时的历史证据。

2026-12-09 后续另见[规模覆盖](yolo26-scale-preflight/README.md)、[原图与稳定性输入矩阵](yolo26-input-matrix/README.md)，以及 `final-candidate-3/` 中候选 `4.0.1-dev.20261209.3` 的实际包、平台运行、生命周期、长测和文档报告。各项以完成的结构化报告为准，运行中的矩阵不能提前算通过。

完整精度矩阵候选见 [4.0.1-dev.20261209.10 精度、缓存与独立消费验证](tf32-audit-10/README.md)：两平台七任务 FP32/显式混合 FP16 共 252 组通过，TF32 独立观测有 36 组固定阈值失败，完整质量测试与最终清理以该目录的实际报告为准。用户已免除本轮额外人工资产许可评审；2026-12-10 又明确[豁免第二物理 GPU 测试子项](completion-audit/second-device-user-waiver.json)，该项未执行，不再作为外部阻断。

后续[公共 API 与七任务文档补验](api-baseline-10/README.md)完成了实际 4.0.0 基线对比（15 框架、45 程序集）、删除成员负向控制、七项双语结果示例编译和更新的 DocFX 构建；产品源码未改变。

[Segment 容量资源补验](segment-capacity-10/README.md)另完成容量 50/100/300 的九组真实内存/D2H 测量和直接参考，默认预算下的 300×2048 Profile 在 native 工作前拒绝；额外 1280 Profile 独立记录。该原生测量不替代 C# 包消费，默认导出与产品代码保持不变。

[GPU 结果校验失败回收补验](result-failure-10/README.md)通过合成图触发真实 GPU/D2H 后的公共结果校验错误，补齐同 Session 恢复、借用资源、并发 Dispose 与独立进程证据。最终 5 进程共 640 次预期失败及 640 次恢复通过；首轮整卡立即采样失败与后续同阈值通过分别保留，产品源码未变，本轮临时根已清理。

[预算字节诊断修复](budget-diagnostics-11/README.md)先复现 11 条错误缺少预计/上限字节，再完成 12 条严格 GPU/预检验证、130 项专项测试、45 程序集 API 比较和独立包消费。最新候选为 `4.0.1-dev.20261210.12`，修正后的许可评审文案已进入实际包；该目录保留 Windows 阶段证据，Linux 后续结果见下文，旧候选的完整精度矩阵保留原范围。

后续 [`.12` Linux 定向回归](budget-linux-12/README.md)已完成当前 native 生产/测试库构建、相同托管包的独立消费、12 条预算诊断、结果失败恢复及 130 项实际 GPU/故障测试。SDK、厂商库、包缓存、临时 Engine 和本轮容器已清理，先前保留的两个托管包也已使用完成并删除；该定向回归继续保持与旧候选完整精度矩阵的范围区分。

此前 [`.13` 混合输入验证](mixed-inputs-13/README.md)增加通用 `RunMixed`，Windows 实际独立包完成八组 Host/Device Add/Sub、所有权/预算/故障回归、131 项专项测试及 15 框架 API 比较。本机成功运行显式配置了厂商 DLL 搜索目录，初始 loader 失败单独保留；未重跑 Linux 和官方精度矩阵。约 2.56 GB 本轮临时产物已清理。另发现并明确记录 Tools 合同声明的可选控制输入实现缺口，继续本地开发，无新增用户决定。

此前 [`.14` Host shape 输入](host-shapes-14/README.md)补齐通用 Int32 Host shape-inference 绑定，实际 Core 包完成 legacy/V2 Profile 的 16 组 Reshape、值域/预算拒绝和锁页故障生命周期验证；134 项专项测试、15 框架 API 比较及原 Core/Tools 回归通过。两处临时根共约 4.01 GB 已清理。该阶段尚未接入 Tools 控制，不新增 Linux 或官方精度通过声明。

最新 [`.15` 图内可选控制输入](tools-controls-15/README.md)接入五类合同声明的控制、有界目标值 Profile、schema 3 缓存身份和有效控制结果校验。Windows 实际独立包完成七种合成任务布局的 81 次 GPU 运行、128 次上传前拒绝及失败恢复，186 项专项测试和原 Core/Tools 回归通过。Core 833 个源文件与 `.14` 相同，其 API 比较保留原范围；当前候选的 Linux 和官方七任务精度补验仍是后续本地工作，无新增用户决定。

历史完整候选见 [4.0.1-dev.20261209.5 验收](final-candidate-5/README.md)。`.3` Classify 和 `.4` Pose 的精度失败历史继续保留，不能与 `.5` 已完成的直接参考矩阵混淆。

后续缓存初始化顺序修复及 `.6` 的定向实际包验证见[缓存兼容性回归](cache-compatibility/README.md)。其中单独记录新包的验证范围、完整质量测试及同盘临时产物清理；`.5` 的完整七任务矩阵继续保留其版本边界。

`.7` 另修复重建时 `.replaced-*` 累积的问题，完成 Windows/Linux 实际包缓存测试和 Windows GPU 回归，见[旧缓存回收](cache-retirement/README.md)。

`.8` 补齐更新 README 的实际打包、编译文档及 WP9 Core/官方 Detect 禁网 GPU 消费，见[离线候选验证](offline-candidate-8/README.md)和 [offline-consumer-diagnostics.json](offline-consumer-diagnostics.json)。同轮 TF32 实测未通过固定 score 阈值，失败单独保留，不能据此宣称 TF32 已验收。`.5` 的完整七任务矩阵仍按其原版本引用。

本批从源码基线 `c2329392` 开始，交付锁页 Float32 复制优化、兼容扩展的通用类型化 I/O、动态 Shape 数值回归和核心包独立消费验证。环境为 Windows x64、RTX 3060 Laptop GPU、驱动 576.02、TensorRT 10.11.0、CUDA 12.9、.NET 8.0.31 / SDK 10.0.401。原有 15 个托管目标框架保留；新增 API 未增加包依赖。

这是阶段证据。YOLO26 七任务、完整动态输出所有权和 4.0.1 发布条件均尚未通过，机器计划中的 24 个发布门禁保持 pending。

## 已验证的行为

| 阶段 | 结果 | 证据 |
| --- | --- | --- |
| WP7 锁页复制 | 预热 32 次后测量 256 次往返；逐位正确，含 NaN、正负零、Infinity、非整除容量尾部；检查空数组、null、越界、溢出、Dispose、重复 Dispose | `pinned-float32-before.json`、`pinned-float32-after.json`、`tensor-io-reuse.json` |
| WP1 类型化 I/O | UInt8、Int32、Float32 数组及 Span 同步传输通过真实 GPU 验证；另验证 UInt8 Tensor、Int32 控制 Tensor 和 rank 0 Float32 标量；明确拒绝其他 dtype、打包或向量化布局及 Host Tensor | `tensor-io-reuse.json` |
| WP1 输入决定的动态输出 | `left/right: Float32[L,4]`，L=1、2、8、1；反序按名称提交输入；`sum/difference` 全部与 CPU 公式零差异；短缓冲、错误类型、缺少输入、L=9 被拒绝 | `tensor-io-reuse.json` |
| WP1 数据相关输出预检 | NonZero 实际输出为 `[1,2]`、`[1,8]`、`[1,1]`、`[1,0]`；触发真实回调，一次分配、三次复用；detach 后存活分配和字节均为 0；安全读回仍待实现 | `dynamic-output-preflight.json` |
| 核心包本地 Feed | 候选 `4.0.1-dev.20261207.1` + 既有 ABI Bridge `4.0.0`；空隔离包缓存、仅本地源、两个 PackageReference，真实 GPU 数值回归通过；不依赖 Tools 或 YOLO 元数据 | `core-package-consumer.json` |
| WP0 上游预检 | 注释标签对象和提交与计划一致；七个官方 n 模型均实际下载，文件大小、SHA256 与官方 Release 声明一致；下载完成后逐个清理 | `yolo26-upstream-preflight.json` |

锁页 Float32 往返的托管分配如下，源、目标数组均在测量前创建：

| 单方向载荷 | 原实现每次往返 | 优化后每次往返 |
| --- | ---: | ---: |
| 4 B | 64 B | 0 B |
| 1 KiB | 2,096 B | 0 B |
| 64 KiB | 131,120 B | 0 B |
| 1 MiB | 2,097,200 B | 0 B |

原有 `CudaPinnedMemory.CopyFrom(float[])` / `CopyTo(float[])` 直接调用 `Marshal.Copy`，保留签名、检查顺序与生命周期行为。没有新增不安全的公共指针或借用句柄。

完整数值调用另行测量：每个 Shape 预热 8 次、测量 64 次，包含两次 H2D、同步 Enqueue/就绪检查、两次 D2H 和 CPU 逐项校验。四个阶段均为每次 23,808 字节当前线程托管分配，主要诊断路径尚未优化；这不代表完整推理零分配。绑定拥有的设备缓冲分配事件依次累计为 4、8、12、12；回到 L=1 时容量仍为 128 字节，有效长度为 16 字节，预分配目标尾部保持原值。

## API 用法与边界

```csharp
// engine、context 和 stream 由调用方创建；stream 上已有异步工作须按原合同管理。
using var bindings = new TensorRtInferenceBindings(engine, context);
var shape = new TensorRtDims(new[] { length, 4 });
bindings.CopyInputFromHost<float>("right", right, length * 4, shape);
bindings.CopyInputFromHost<float>("left", left, length * 4, shape);
bindings.EnsureOutputBuffer("sum");
bindings.EnsureOutputBuffer("difference");
bindings.EnqueueAsync(stream, synchronize: true);
int count = bindings.ReadOutput<float>("sum", reusableDestination);
float[] difference = bindings.ReadOutput<float>("difference");
```

对 `byte[]` 和 `float[]` 显式指定泛型参数，选择新增的 dtype/布局/实际 Shape 校验。原有非泛型数组与原始字节 API 继续保留其既有含义。类型化输入允许数组容量大于有效前缀；有效元素数必须恰好匹配 Shape。目标容量不足时，在任何写入前拒绝；借用缓冲不足时，不释放它，也不修改输入 Shape。

`CudaMemory.CopyFrom<T>(array, elementCount)`、`CopyTo<T>(array, elementCount)` 提供无中间数组的同步底层传输。所有原有框架支持数组路径；.NET Core 3.1 及更新版本另有 `ReadOnlySpan<T>` / `Span<T>` 重载，可使用 `Memory<T>.Span` 或数组切片。UInt8 不等同于 Int8；Half/BFloat16 等类型继续使用原始字节接口。类型化路径要求小端、标量 Linear Device 布局。

`EnsureOutputBuffer` 支持由输入 Shape 推断出的具体输出。数据相关 NonZero 输出在 Enqueue 后查询 Context 仍为 `[1,-1]`，真实长度来自 allocator 的 Shape 通知。本批没有暴露 native-owned 输出指针，也没有新增结果租约或此类输出的正式读回 API。预检中的 `LastHadStream=false` 不构成 async reallocate 生命周期证据。

同步传输不改变既有 `EnqueueAsync(synchronize:false)` 的完成责任；读取前须等待显式异步执行完成。同一绑定集的并发调用、执行中 Dispose、错误 device/context、Host/Device 硬预算、动态输出安全读回和故障注入仍待 WP1 后续实现与验证。

## 验证与复现

`stage-report.json` 记录构建、定向测试、代码指纹与清理结果。定向托管测试共 26 项通过，未执行整个 ProjectQuality 测试集。15 个框架编译零警告、零错误。核心候选包还执行现有的包内容门禁、CS1591 编译文档门禁和双语 XML 文档门禁。

下列脚本的临时目录必须不存在，且应放在有足够空间的盘。脚本先核对绝对路径和自身所有权标记，结束后删除临时目录。证据目录须位于临时目录之外。

```powershell
# 在仓库根目录运行；路径按本机安装位置填写。
./eng/Test-TensorIoRuntime.ps1 `
  -BridgePath '<installed-bridge>/jyppxtrtbridge.dll' `
  -TensorRtRoot '<TensorRT-10.11>' -CudaRoot '<CUDA-12.9>' `
  -TemporaryRoot '<temp>/tensor-io-runtime' -EvidenceDirectory './artifacts/v4.0.1'

./eng/Test-TensorIoPackageConsumer.ps1 `
  -BridgePackagePath '<installed-bridge-package>.nupkg' `
  -TensorRtRoot '<TensorRT-10.11>' -CudaRoot '<CUDA-12.9>' `
  -TemporaryRoot '<temp>/tensor-io-package' `
  -OutputPath './artifacts/v4.0.1/core-package-consumer.json'

./eng/Test-Yolo26UpstreamPreflight.ps1 `
  -PlanPath '../ReleasePlan/V4.0.1Plan/release-gates.json' `
  -TemporaryRoot '<temp>/yolo26-upstream' `
  -OutputPath './artifacts/v4.0.1/yolo26-upstream-preflight.json'
```

托管测试使用 `JYPPX_TEST_REPOSITORY_ROOT` 指向仓库根目录，可将 `--artifacts-path` 与 TRX 目录放到仓库外。使用本轮独立 NuGet 配置，避免用户配置中失效的本地源；未修改用户配置。

## 保持 pending 的工作

WP7 的视觉对照依赖 YOLO26 Detect，WP1 的动态输出完整所有权依赖安全读回、租约、设备亲和性、预算和竞争验证。WP0 仍缺 Python/PyTorch/ONNX/ORT 环境锁、七任务 UInt8 NHWC 完整端到端 Wrapper、checker/ORT 参考及 TensorRT Parser/Build/Reload 证据。WP2、WP3 和 Tools 包的 WP5 尚未实现；WP8 长测和 WP9 真正禁网的离线部署未开始。

本轮数值模型由核心 Builder 构图，不是 ONNX Parser 证据；本地候选消费者不是发布后消费证据。七任务、Linux、FP16 实际层精度、完整资源预算与发布许可均不能由本批结果晋级。
