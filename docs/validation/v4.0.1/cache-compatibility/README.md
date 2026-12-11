# 缓存初始化顺序修复：4.0.1-dev.20261209.6

本阶段修复相同模型、Profile、构建配置和运行库因 global Logger 状态不同而选出不同缓存 key 的问题。此前失败及 `.5` 的初始化顺序限制仍保留在相邻候选报告中。此候选没有发布，机器门禁继续保持 pending。

缓存身份 schema 2 使用结构化的 TensorRT API line、packed infer version、major/minor/patch/build 和 Parser 版本。Logger 状态单独进入 `build-report.json` 的 `runtimeDiagnostics`；Core 公开 `TensorRtGlobalRuntimeVersion.ToString()` 的旧诊断格式保持不变。schema 1 开发缓存和旧 Timing 指纹需要重建，ReadOnly 不迁移或降级接受。

| 验证 | 实际证据 |
| --- | --- |
| 定向托管回归 | 源码和实际 `.6` 包各 59 项通过，无跳过；其中新增 9 项验证 Logger 无关性及全部稳定版本字段的失效行为 |
| 完整 ProjectQuality | 共 2368 项；完整轮次 2362 通过、4 项环境失败、2 跳过；同一程序集修正宿主环境后定向补验 4 项全部通过，汇总为 2366 通过、2 跳过，没有未解决的失败 |
| 实际包缓存 | Windows x64，13 项检查、14 个独立进程；10 次 GPU 推理通过，4 次预期拒绝；两种 Logger 状态互相 ReadOnly 命中，原始缓存资产未改变 |
| Timing 与完整性 | 冷状态生成的 Timing Cache 在已有 Runtime 时真实导入/导出；另一状态 ReadOnly 命中；配置变更和篡改在两种状态下均正确拒绝，修复后可命中 |
| 独立 Core 消费 | 空缓存、本地 Feed、2 个包，无 Tools；命名 `left/right` 的 Add/Sub 在 L=1、2、8、1 全元素精确；动态输出 Host/Device 与 caller Stream 回归通过，Dispose 后输出 live count/bytes 为 0 |
| 包与来源 | Core 15 框架、Tools net8.0、精确 Core 依赖、文档/符号和包内容检查通过；940 个产品文件与候选快照哈希一致；托管打包和消费者编译零警告 |

缓存专项使用 4182 字节、依赖图像输入的合成 ONNX，在真实 TensorRT 10.11.0.33/CUDA 12.9/RTX 3060 Laptop GPU 上经过 Parser、Builder、Serialize、Reload 和执行。这不代表官方 YOLO 模型正确性验收；七任务、Linux、精度、长测和性能的完整矩阵仍按 [`.5` 证据](../final-candidate-5/README.md)限定版本。`.6` 没有重复下载官方模型，也没有把旧候选的执行结果当作新包实测。GPU 消费者运行时为 .NET 8.0.31，其他 Core 框架是编译证据。

完整 ProjectQuality 结果及首次宿主路径失败记录单独保留。部分旧测试从 `AppContext.BaseDirectory` 查找仓库；分片清单还要求默认 Debug 位置的实际程序集和还原属性。临时同盘 Junction 均指向本轮编译输出，不使用旧 DLL。另有两个部署扫描测试将其祖先目录中的本轮 restore-only NuGet.Config 正确识别为本地源，恢复完成后移除该配置即可通过。测试源码和程序集未因补验而改变；未将完整轮次与定向补验表述为一次全绿运行。见 `project-quality-summary.json` 及各 TRX。

最终汇总与清理状态见 `stage-summary.json`、`final-cleanup-and-git-recheck.json`。本次原生桥构建另有 38 行既有 C4100/C4244/C4702/C4996 警告，未把托管零警告扩大为原生零警告。

所有本阶段构建、包缓存、临时 ONNX/Engine、日志和消费者都使用 E: 盘明确归属的临时目录。逐批记录绝对路径、所有权、文件数、字节和链接检查后清理；另核对并删除 100 个旧 `bin/obj`，总计删除 4298594610 字节（约 4.00 GiB）。三个本轮 Junction 与两个临时根均移除，产品目录未遗留 `bin/obj`。源码、tracked artifacts、验收证据和六个用户副本保留。此前强制删除及一次组合清理被自动审批拒绝，拆分为核对、普通非递归移除精确链接、普通删除已核对目录后完成，没有遗留该项阻塞。

复现专项可运行 `eng/Test-Yolo26CacheMatrix.ps1 -InitializationOrderOnly`，提供匹配 Bridge、TensorRT/CUDA 路径、新建的同盘 TemporaryRoot 和其外的 EvidenceDirectory；它隔离构建、NuGet 与 CLI 缓存并清理自己的临时目录。实际包专项入口为 `Yolo26BuildSmokeRunner --cache-initialization <new-temporary-root> <report.json>`；调用方负责清理该根目录。

另一物理 CUDA device 的负向运行按用户本轮确认保留 pending：目前没有可用的双 GPU 环境。上游资产许可/处置的维护者审查，以及正式发布配置/授权仍待外部条件。未创建 Tag、上传正式包或执行发布后消费。源码仍未提交；Git HEAD 是基线，实际候选来源由 `candidate-build.json` 标识。
