# 4.0.1 第二批：通用动态输出同步读回

后续进展见[第三批：调用方 Device 输入与 Stream](../borrowed-inputs/README.md)。本页和配套 JSON 保留第二批结束时的历史证据。

2026-12-07 在第一批通用 I/O 上继续实现 WP1。新增 `TensorRtDynamicOutputSession`，从引擎按名称读取张量元数据，私有持有 Context、Stream、输入缓冲和每个输出的 allocator。同步 `Run` 返回前完成 Enqueue、D2H 和有效长度检查，结果是独立托管数组。核心包不依赖 Tools 或 YOLO 元数据。

本批验证范围为 Windows x64、RTX 3060 Laptop GPU、TensorRT 10.11、CUDA 12.9。候选核心包和 Bridge 均使用本地版本 `4.0.1-dev.20261207.2`，没有执行发布。正式计划的 24 项门禁仍为 pending。

## 实现与公共合同

```csharp
using var session = new TensorRtDynamicOutputSession(
    engine,
    new TensorRtDynamicOutputSessionOptions(
        maxDeviceOutputBytes: 16 * 1024 * 1024,
        maxHostOutputBytes: 16 * 1024 * 1024));

var outputs = session.Run(new[] {
    TensorRtHostTensor.FromArray("values", values, new TensorRtDims(new[] { values.Length }))
});
int[] indices = outputs["indices"].GetValues<int>();
TensorRtDims actualShape = outputs["indices"].Shape;
```

- `TensorRtHostTensor` 支持 UInt8、Int32、Float32 数组，复制 Shape 描述，保留调用方的输入数组直至 Run 返回。标量输入使用 rank 0；输入维度须为正，数据相关输出可以有零维度 extent。其他 dtype、非标量 Linear Device 布局明确拒绝。
- Session 默认使用 Profile 0，限制 1–64 个输入、1–64 个输出。所有输入必须一次提供，按名称绑定；检查名称、重复、dtype、Shape、Profile 和有效长度后才上传。纯参数错误不会使 Session 失效。
- 每次 Run 使用新的 native 运行代次。实际 Shape 独立保存于 allocator 的 Shape 通知状态，不依赖仍为 `-1` 的 Context Shape 查询，也不使用会被后续回调覆盖的“最后一次诊断”字段。
- native 读回核对代次、有效字节数和当前存活分配，拒绝短目标、旧代次和 detach 后读取。GPU 输出不通过公共指针或无租约 `CudaMemory` 暴露；复制后的托管结果在后续 Run 和 Dispose 后仍有效。
- 同 Session 并发或重入 Run 会拒绝。Dispose 等待已开始的 Run 完成；清理顺序为 Context/detach、输入缓冲、allocator、Stream 和引擎租约。Session 的引擎租约在调用方先 Dispose 引擎时保持 native 生命周期。
- Run 校验创建时的 CUDA device/context；工作线程尚未初始化主上下文时先初始化。Dispose 临时进入捕获的 Context 并恢复调用方原 Context。执行、分配、Host 预算或 D2H 失败后，Session 进入 faulted 状态，须 Dispose 后重建。

本 API 接受 Host 输入并使用私有 Stream。调用方 Device 输入、调用方 Stream、带租约的公开异步结果均不在本批合同内；原有显式异步 API 的语义保持不变。

## 资源预算

Device 总预算分配为每个输出的硬上限；可用不可变 `deviceOutputBudgets` 指定命名预算，其余输出均分剩余预算。所有输出分额之和不超过总预算。native 在 `cudaMalloc` 前检查现有分配、此次新分配、对齐空间和扩容时的新旧分配峰值，超限返回失败，保留账本供诊断和清理。

Host 预算检查所有输出的实际 Shape、checked 元素数与总载荷字节，然后才创建任何结果数组。另检查每次 Run 的总有效输入载荷。Host 预算指有效数组载荷；Device ledger 指本库申请的输出字节，不包含 TensorRT Context/workspace、驱动保留内存或调用方持有的历史结果。

## 实际验证结果

| 验证 | 结果 | 证据 |
| --- | --- | --- |
| 数据相关 NonZero | 输入长度 8、32、1024、8、8；逐项核对非连续索引，包含 `[1,0]` 空输出；两次分配、三次复用；扩容峰值 5,630 B，稳态持有 4,607 B；Dispose 后两次分配全部释放 | `dynamic-output-runtime.json` |
| 连续运行 | 1,000 次，全部输出与 CPU 公式一致；native 分配总数保持 2，持有字节保持 4,607 B | 同上 |
| 通用命名数值模型 | 反序输入 `right/left`，L=1、2、8、1，`sum/difference` 全部零差异；两组输出各自读回并释放 | 同上 `namedNumeric` |
| dtype 与标量 | UInt8、Int32、Float32 输出和 rank 0 Float32 标量均由新 Session 真实读回，重复两次一致 | 同上 `typedControls` |
| 参数与预算拒绝 | 缺少/重复/未知输入、错误 dtype、Profile 越界、输入预算；Device 128 B 无法容纳对齐分配时拒绝；Host 预算在创建结果数组前拒绝；失败后拒绝再次 Run | 同上 `validationFailures` |
| Context 亲和性 | 同一 GPU 的另一真实 CUDA Context 中 Run 被拒绝；恢复后 Run 正常；在另一 Context 中 Dispose 正确清理并恢复调用方 Context | 同上 `affinity` |
| Run/Dispose 竞争 | 用私有 Windows CUDA 测试夹具阻塞真实 GPU Stream；并发 Run 拒绝，Dispose 等待；解除阻塞后结果正确且存活输出字节为 0 | 同上 `concurrency` |
| native 读回负向测试 | 初次执行前、短目标、空目标指针、旧运行代次、detach 后读取均拒绝，拒绝时目标不变 | `dynamic-output-tests.trx` |
| 托管与 ABI 定向测试 | 19 项通过、0 跳过，含 1 项显式启用的 GPU native 负向测试 | 同上 |
| 本地 Feed 消费 | 空隔离包缓存，只含核心包和匹配的新 Bridge 两个 PackageReference；数值、动态输出、1,000 次运行及生命周期验证通过 | `dynamic-output-package-consumer.json` |
| 既有 Bridge 兼容性 | 既有 4.0.0 Bridge 的锁页/类型化 I/O、动态数值回归通过；新 Session 明确拒绝缺少 4.0.1 动态读回 ABI 的 Bridge | `old-bridge-compatibility.json` |
| 构建与生成器 | 15 个托管框架编译；包内容、CS1591 和双语 XML 文档门禁通过；生成器验证 4,052 条 API、215 份 Manifest，输出可重复 | `stage-report.json` |
| native 兼容编译 | TensorRT 8.6、10.11、11.0 头文件配置全部编译通过；8/11 未运行新增 Session | 同上 |

Windows 生命周期夹具使用测试代码私有的 CUDA P/Invoke 创建独立 Context 和阻塞函数，所有资源在夹具内清理。它没有把此前 deferred 的 CUDA host callback 功能升级成公共 API。

native TensorRT 10 构建有 38 条来自 SDK 头文件或既有绑定路径的编译警告，不能宣称 native 零警告。隔离候选包验证发现长包名在临时目录形成 260 字符的中间路径；工程脚本通过 `ArtifactsProjectName=Bridge` 缩短输出路径后通过。失败轮次的结构化摘要保留于 `dynamic-output-build.failed-pack-path.json`，对应临时文件已清理。

## 复现

```powershell
# 在仓库根目录运行，填写本机 SDK 绝对路径，TemporaryRoot 必须尚不存在。
./eng/Test-DynamicOutputRuntime.ps1 `
  -TensorRtRoot '<TensorRT-10.11>' -CudaRoot '<CUDA-12.9>' `
  -TemporaryRoot '<temp>/dynamic-output-check' `
  -EvidenceDirectory './artifacts/v4.0.1/dynamic-output' `
  -NativeGenerator 'Visual Studio 18 2026' -IncludePackageConsumer
```

脚本构建真实 Bridge，在源码和隔离本地 Feed 中验证，然后清理 native/managed 构建、候选包、包缓存和原始临时日志，保留 JSON。GPU 原生负向测试用 `JYPPX_RUN_DYNAMIC_OUTPUT_GPU_TESTS=1` 显式启用，并指定候选 Bridge、TensorRT/CUDA 路径；缺少该开关时测试明确标记 skipped。

## 尚未通过的范围

单 GPU 环境未验证错误 GPU ordinal。实际 `reallocateOutputAsync` 的 vendor 回调路径、CUDA 分配/D2H/同步失败注入、caller-owned Device input/Stream、Linux、视觉 Dense 输出与完整最大 Profile 资源矩阵仍待验证。1,000 次 native 账本稳定不是 WP8 的完整 10,000 次长测与进程/设备内存趋势证据。七任务 ONNX 导出和 YOLO26 参考验证尚未推进，Tools 包与正式发布仍 pending。

额外的完整“无 TensorRT/CUDA SDK” native 构建检查失败，已在未修改的 `c2329392` 归档基线上复现：`validate_profile_selector`、`get_payload`、`create_handle_with_payload` 位于既有条件编译之外。新增 Driver helper 的无 SDK 编译探针通过。该既有完整构建问题单独记录，不作为动态输出运行通过证据，也未在本批改写相关旧模块。
