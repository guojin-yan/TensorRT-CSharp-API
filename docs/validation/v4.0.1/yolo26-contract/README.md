# WP2/WP3 与本地 Tools 包验证

2026-12-08，接续 [WP0 七任务完整导出](../yolo26-export/README.md)。Windows x64 / RTX 3060 Laptop GPU / TensorRT 10.11.0.33 / CUDA 12.9，FP32 禁用 TF32。

## 已执行的事实

- C# `Yolo26OnnxInspector` 对七个真实完整 ONNX 全部接受，无 Python/native Parser 依赖。直接读取有界 protobuf，校验规范化 JSON/SHA256、dtype/rank/Shape、任务输出、Profile、输出预算、external data 和自定义 domain。新增图中第二次 NMS 的明确拒绝。
- 规范化、损坏 protobuf/JSON、版本/哈希/dtype/Profile/预算拒绝、缓存完整性和应用引用回归共 43 项通过，0 失败/跳过；见 `inspector-cache-tests.trx`。
- 通用 `EngineArtifactCache` 的四进程同 key 争用只执行一次 build；构建进程退出码 19 中断后，下次恢复删除匹配 owner 的 staging，未把部分 Engine 作为命中。此项使用明确标记的合成缓存载荷，见 `cache-cross-process.json`。
- `Yolo26EngineBuilder` 复用通用 `OnnxEngineBuildService`，在 Parser、Build 和独立 Reload 后校验 I/O。缓存 key 包含模型/合同、Profile、精度/TF32/Workspace、GPU/CUDA/TensorRT、Core/Tools 实际程序集及实际加载的 Bridge SHA256。Engine Cache 的全部资产经哈希/完成标记检查后原子发布；Timing Cache 有独立文件、环境与输入/输出哈希 Manifest。
- 七任务 `Yolo26Session` 从最终 UInt8 输入完成 Enqueue、D2H 和输出校验，返回独立结果类型。Host 与 caller-owned Device/Stream、带 padding 行、两次源图尺寸、先前结果不随下一次 Run/Dispose 改变、颜色/Shape/控制项/Host 预算拒绝均通过。每项结果指标见 `managed-seven-runtime.json`。OBB 运行摘要额外使用更严格的坐标差检查；正式旋转 IoU 指标仍以 WP0/Python 原始图对照为据。
- 新 Tools 包 `4.0.1-dev.20261208.1` 及 `.snupkg` 已在本地生成，内容只有 Tools DLL/XML/PDB/README，依赖只有同版本核心包。核心包的原有 15 个目标框架内容、XML 及中英双语门禁通过。
- 仓库外消费者从空包缓存、单一本地 Feed 还原三个精确版本包（Tools、Core、Bridge），没有 ProjectReference、没有开发探针或 Bridge 路径覆盖。七项真实 GPU 结果全部通过，见 `package-seven-runtime.json`、`package-consumer-isolation.json` 和 `local-package-manifest.json`。
- YoloVision 引用真实 Tools 项目，新增 `--yolo26` 命令，支持全部七任务、结果 JSON、Dense 二进制侧车和 SVG。七条实际命令均命中已验证候选缓存并完成，日志均记录 `HostModelSemantics=False AdditionalNms=False`；见 `application-seven-runtime.json`。旧命令标记 `legacy-host-postprocess`。

`package-build-evidence.json` 保存候选 Engine Manifest、Parser/Engine I/O、层信息摘要/哈希、Timing Cache 和环境指纹；Engine/大层信息/大输出留在任务临时目录，后续使用结束即删除。

## 仍待验证的边界

本批证明 Windows FP32 的开发与隔离本地包路径。完整 min/opt/max/空结果/阈值边界、真实 Engine 缓存损坏/配置失效/Timing import 矩阵、FP16 实际层精度、Linux、长测与离线完整验收仍在后续工作中。没有改变计划的发布门禁状态，没有创建 Tag 或上传正式包。

首批固定在图内的控制值已支持；可选控制输入的 Builder Profile/Session 绑定当前明确拒绝，需要后续闭环。Device 图像入口目前接受连续 NHWC，Host 入口支持行 padding。Parser 失败与完成错误已有诊断，但完整故障分类和 API 文档还需在发布前矩阵中核验。

独立 Tools 的候选打包 workflow 已新增。原整套发布流程仍按其历史 Core/18 Bridge 清单处理；4.0.1 的正式 Tools 发布入口、Trusted Publishing 新包 ID 授权及完整发布汇总不得由候选包成功替代。

2026-12-08 后续：`real-cache-matrix.json` 对真实 Detect Engine 完成四进程只构建一次、磁盘损坏后只读拒绝且不写入、已返回 Engine 字节不被后续磁盘修改影响、读写自动重建、显式重建、Profile/Workspace/FP16/TF32/优化级别/模型字节改变导致 miss，以及 Timing 输入哈希/环境不符拒绝。真实 Timing import 与新 Profile Build 后再次执行参考验证，输出 manifest 保持 `ignoreMismatch=false`。其构建缓存已删除，见 `cache-matrix-cleanup.json`；首次清理遇到编译服务器锁，停止本机编译服务器后完成清理，脚本已禁用共享编译并在失败时保留 owner 标记。

`release-entry-contract-cache-tests.trx` 的 68 项回归通过，构建及日志已清理。`package-tools.yml` 已补齐默认关闭的独立 Tools 发布路径；实际发布前必须经 `production-release`、显式授权、当前源提交的 22 项完整发布前证据及 SHA256 检查，再执行 OIDC 登录。新 ID 的账户侧 Trusted Publishing 配置和实际登录尚未验证，没有运行发布步骤。历史 Core/18 Bridge 整套集合保持其原范围。

Linux 七任务 FP32 首轮已完成，见 `../linux-runtime/README.md`。FP16 的 Python SDK 权重视图、严格图类型转换、实际计算层和参考验证见 `../yolo26-precision/README.md`，不能仅使用 FP16 flag 或 Half 重排数量证明。

源码在候选 `.1` 验证后补充了 Timing Cache 默认 sidecar 文件名的直接导入兼容，尚需纳入下一候选验证。所有阶段状态均按实际测试证据区分，不能把 `.1` 的消费结果当作未来源码/候选的自动证明。

已删除 WP0 的下载缓存/Engine/历史日志及完成用途的源 smoke 构建和合成缓存。活动任务仍需要 ONNX、参考张量、依赖环境与候选包；最终清理见阶段 cleanup 记录。六个原有副本文件哈希不变，Git diff check 通过。
