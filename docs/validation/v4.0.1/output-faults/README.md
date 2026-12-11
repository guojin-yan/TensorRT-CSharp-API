# 4.0.1 第四批：实际异步回调与 CUDA 边界故障注入

2026-12-07 继续 WP1，新增实际分配方法计数、统一同步完成入口以及仅用于测试构建的 CUDA 调用边界故障注入。正常核心包与 Bridge 候选版本为 `4.0.1-dev.20261207.4`；正式发布门禁仍 pending。

## 实际异步方法证据

TensorRT 10.11 在本轮 NonZero 模型的 1,005 次分配请求中，调用 `reallocateOutputAsync` 1,005 次，均传入非空 Stream；`reallocateOutput` 为 0 次。输出索引正确，扩容、复用、1,000 次连续运行和释放验证仍通过。

新增 `GetOutputCallbackCounts()` 按输出名称返回 `Synchronous`、`Asynchronous`、`NondefaultAsyncStreams` 三个独立累计计数。此前 `TensorRtOutputAllocatorRuntimeSnapshot.LastHadStream=false` 是最后一次 `notifyShape` 覆盖分配诊断后的值，不能代表未调用异步分配。本批保留原诊断结构 ABI，另加两个 readback ABI 及新的无指针计数类型。

异步回调接收到 Stream 后校验其实际 CUDA Context；底层仍采用已有 `cudaMalloc/cudaFree` 分配策略。这里的“异步回调”指实际 vendor `IOutputAllocator::reallocateOutputAsync`，不声称使用了 `cudaMallocAsync`，也没有新增无完成租约的公共异步结果 API。

## 故障注入及修复

新增 CMake `JYPPX_DYNAMIC_OUTPUT_TEST_HOOKS`，默认 OFF。仅显式 ON 的测试 Bridge 导出 owner-scoped 注入函数，允许在四个 CUDA 调用边界返回预设失败码。测试不制造硬件故障，不清空显存，也不改变生产 Session 的公开选项。普通 Bridge 编译后自动核对注入符号不存在，候选包只消费普通 Bridge。

| 故障边界 | 已执行的检查 |
| --- | --- |
| `cudaMalloc` 返回失败码 | 首次分配被拒绝，成功分配数和存活字节均为 0；Session 进入 faulted，拒绝复用 |
| D2H 返回失败码 | 不返回不完整结果；先前独立托管结果不变；Dispose 后输出字节归零 |
| 完成同步连续失败 | 依次使 Run 完成、异常重试、第一次 Dispose 同步失败；借用内存及 Stream 的租约持续保留；调用方 Dispose 包装器后，下一次 Dispose 成功完成并释放 |
| detach 同步失败 | 第一次 Dispose 返回失败、Session 保持未释放、输出账本字节不变；再次 Dispose 后分配释放，历史托管结果仍可读 |

注入暴露并修正了 detach 的结果语义：只有同步与释放完成才设置 `out_detached=true`。此前若在已经清除 vendor allocator 后同步失败，保留账本却可能提前报告已解除绑定；现在 Context 与 Session 可保留 owner 并重试清理。

Run、异常重试和延迟清理使用同一个 native 完成入口；失败时不解除尚可能被 GPU 使用的资源租约。查询 notified Shape 的 GPU 同步在 state mutex 外执行，以免等待需获取同一锁的回调。

## 验证证据

环境：Windows x64、RTX 3060 Laptop GPU、TensorRT 10.11、CUDA 12.9。

- `dynamic-output-faults.json` / `dynamic-output-faults.trx`：测试 Bridge 的 35 项定向检查通过、0 跳过，包含真实 GPU 路径与四类 owner-scoped 返回码注入。
- `dynamic-output-runtime.json`：普通 Bridge 下的实际 async 方法次数、NonZero 正确性、连续 1,000 次分配稳定、caller-owned Device/Stream、Context 负向和生命周期竞争验证。
- `dynamic-output-package-consumer.json`：空隔离包缓存、仅本地 Feed、核心包 + 普通 Bridge 两个 PackageReference，数值与完整动态测试通过；原有 15 个框架包内容、CS1591 和双语 XML 文档门禁通过。
- `dynamic-output-build.json`：普通 Bridge 构建指纹、测试入口缺失检查、native 编译警告数及本轮脚本清理结果。
- `stage-report.json`：源码指纹、生成器、兼容编译、测试与清理复核。

本轮普通 Bridge 仍有既有 SDK 或绑定路径警告，不宣称 native 零警告。生成器完整验证 4,056 条 API、215 份 Manifest。TensorRT 8/11 仅验证兼容编译，新增 Session 的 runtime 证据仍属于 TensorRT 10.11。

## 复现

```powershell
# 普通 Bridge + 核心包消费者；自动拒绝带注入入口的 Bridge。
./eng/Test-DynamicOutputRuntime.ps1 `
  -TensorRtRoot '<TensorRT-10.11>' -CudaRoot '<CUDA-12.9>' `
  -TemporaryRoot '<temp>/dynamic-prod' `
  -EvidenceDirectory './artifacts/v4.0.1/output-faults' `
  -CandidateVersion '4.0.1-dev.20261207.4' `
  -NativeGenerator 'Visual Studio 18 2026' -IncludePackageConsumer

# 单独构建显式启用测试入口的 Bridge，执行后删除；不会打包该 Bridge。
./eng/Test-DynamicOutputFaults.ps1 `
  -TensorRtRoot '<TensorRT-10.11>' -CudaRoot '<CUDA-12.9>' `
  -TemporaryRoot '<temp>/dynamic-fault-tests' `
  -EvidenceDirectory './artifacts/v4.0.1/output-faults' `
  -NativeGenerator 'Visual Studio 18 2026'
```

临时目录必须尚不存在。脚本核对绝对路径和自身标记，完成后移除 Bridge、构建目录、Feed、包缓存及原始日志，保留验收 JSON/TRX。本轮六个原有副本保持不变。

持续目标保持 active。WP1 的 Windows 通用路径已有这批 async/失败恢复证据；多 GPU 错配、Linux、视觉 Dense 最大 Profile 与完整预算矩阵仍缺证据，不能晋级完整动态输出发布门禁。随后按依赖继续 WP0 七任务端到端导出合同、WP2 合同检查与缓存、Tools 模块及包消费。
