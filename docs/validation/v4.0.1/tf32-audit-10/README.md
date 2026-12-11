# 4.0.1-dev.20261209.10 精度、缓存与独立消费验证

本候选修正 Inspector 将 BFloat16 误记为 Float32 的问题，并区分输出 dtype、名称含 TF32 的 tactic 与未公开的内部累加精度。Engine/Timing 兼容指纹加入 TF32 策略和原始 `NVIDIA_TF32_OVERRIDE`。默认 FP32 继续禁用 TF32，现有 Tf32 选项与固定参考阈值保留。

源码基线 HEAD 为 `c2329392ff4871696a5a49fda9b1d4aba4629f24`，实际被测修改由 [candidate-build.json](candidate-build.json) 的 940 个产品源码 SHA256 标识。它们与本轮源码一致。代码仍在工作树中，未创建 Tag、正式包或公开 Release。

## 当前候选的实际结果

| 独立消费者与精度 | 任务 / 输入组 | 实际结果 |
| --- | --- | --- |
| Windows FP32，禁用 TF32 | 7 / 63 | 63 通过 |
| Linux FP32，禁用 TF32 | 7 / 63 | 63 通过 |
| Windows 显式混合 FP16 | 7 / 63 | 63 通过 |
| Linux 显式混合 FP16 | 7 / 63 | 63 通过 |
| Windows TF32 独立观测 | 7 / 63 | 45 通过、18 精度失败 |
| Linux TF32 独立观测 | 7 / 63 | 45 通过、18 精度失败 |

每组分别比较 ONNX Runtime 和固定 Ultralytics 8.4.120 的直接 `.pt` 参考，Host、caller-owned Device/Stream 与有行 padding 的输出逐项一致。TF32 的 Semantic 九组通过，其他六个任务各有输入未达到固定 FP32 阈值；未放宽阈值，未把这些失败计入通过的 FP32/FP16 组。详见 [precision-matrix-summary.json](precision-matrix-summary.json) 及其中链接的六份原始运行报告。

FP16 Inspector 在每个任务中报告实际 Half 卷积，同时记录 Float 层、其他 dtype、保留 Float 的原因及 layer-info SHA256。它是显式混合策略，不代表全图 FP16 或性能改善。名称含 TF32 的 tactic 单独计数；零个此类名称不证明内部未使用 TF32。Build 报告的 `runtimeAccuracyValidated=false` 保留其构建阶段含义，运行参考比较由独立报告给出。

Core 只引用核心包和匹配 Bridge，在两平台按名称提交 `left/right: Float32[L,4]`，L=1、2、8、1 的 `sum/difference` 全元素精确。四种 Float32 锁页复制载荷的热路径临时分配均为零；整次推理仍有托管封装分配。见 [Windows](windows-core-numeric.json) / [Linux](linux-core-numeric.json)。

| 其他验证 | 证据与范围 |
| --- | --- |
| 实际包静态测试 | Windows 92 通过、Linux 81 通过，均使用实际 `.10` 包 |
| 完整源码质量套件 | 单次 2,388 通过、0 失败、2 个 native/fault opt-in 跳过，见 [摘要](project-quality-summary.json) / [TRX](project-quality-final.trx) |
| 包来源 | Core 15 个 TFM、Tools net8.0、Tools snupkg、专用 README、XML 与四个消费者的 DLL/Bridge 字节一致；Core 不依赖 Tools/YOLO |
| 编译文档 | `.10` DLL/XML 与 DocFX 构建通过；后续验收说明的本地链接另作检查 |
| Linux 离线 | Ubuntu 22.04.5 GPU 容器，仅回环网络、只读 root、单一本地 Feed、空初始包缓存、无 ProjectReference |
| 缓存与诊断 | 两平台 override0 冷构建/第二进程命中、默认 FP32 独立命中与 Timing 环境不匹配拒绝；Linux 损坏/配置不匹配只读不变、损坏读写重建及三种依赖故障通过 |

Linux 私有 Bridge 包 ID 为 `linux-x64.ubuntu22.04.trt10.11.cuda12.9.cudnn9.22.Bridge`，与本轮实际系统一致。本轮不声称 Ubuntu 24.04、未测裸机或其他 TensorRT 版本通过。Linux 原生编译保留 375 条 warning，静态测试构建保留 65 行 NETSDK1188 locale warning；Windows 本轮打包与完整质量套件编译为零警告、零错误。

`NVIDIA_TF32_OVERRIDE=0` 在独立进程中产生不同 Engine key，拒绝导入 unset 策略的 Timing Cache，且缓存快照不变。override0 的 Detect 九组通过属于策略/兼容性证据，不构成 TF32-enabled 精度资格。见 [Windows](windows-override-cache-summary.json) / [Linux](linux-override-cache-summary.json)、[Linux 运行与缓存汇总](linux-runtime-and-cache-summary.json) 和 [WP9 最新报告](../offline-consumer-diagnostics.json)。

## 来源、历史与限制

七个 ONNX 和 63 组 ORT/直接 `.pt` 参考在 `.9` 生成，数学图与固定上游未变；本轮重核对 610 个唯一文件及原始参考清单哈希后复用。见 [reference-provenance-audit.json](reference-provenance-audit.json)。

`.9` Windows FP32 与 TF32 七任务观测完整保留；BFloat16 新回归针对旧包出现一项预期失败后，主动中断了尚未完成的 FP16 流程。`.9` 未运行 Linux GPU，不能将其部分结果与 `.10` 合并为一次全通过。见 [上一候选摘要](../tf32-audit-9/stage-summary.json)。

与 `.5` 相比，940 文件清单仅 README、EngineArtifactCache、Yolo26EngineBuilder 三处变化；Core、Session 和所核对的动态输出 native 源码保持一致。[连续性审计](historical-source-continuity.json) 不表示重新执行历史测试：长测、规模、迁移、生命周期与故障注入仍引用各自原版本。完整托管套件中的两个 GPU/fault opt-in 跳过也不替代真实故障运行。

第二物理 GPU 亲和性负向测试按用户确认保留 pending。用户在本任务明确回复“无需评审”，本轮额外人工资产许可评审已免除并[单独记录](upstream-asset-owner-review.md)；四个本地包的 Apache-2.0 声明与 payload 排除检查通过。发布级门禁骨架保持 pending，正式发布及发布后消费者未执行。

## 清理

所有本轮新下载、包提取、构建、日志、Engine 和参考数据集中在 E 盘任务临时根。清理前核对绝对路径、owner 和链接；Windows 已用完的 11 处目录及 Linux 运行/参考目录已移除，五个 LX symlink 先经 tag/目标核对后逐个非递归删除。质量测试结束后恢复全部 2,281 个原有验收文件，移除五个任务 Junction；最后删除剩余 6,256 个临时文件和任务根，含包缓存、构建输出、日志及原文件备份副本。

见 [原文件恢复](project-quality-original-artifact-restoration.json)、[最终临时根清理](final-owned-root-cleanup.json)及 [源码、Git 与目录复查](final-source-git-and-preservation-audit.json)。代码、验收证据和六个用户副本保留；本次任务容器及常规源码范围内 bin/obj 均为零。各阶段 `*cleanup*.json` 的字节数按逻辑文件量统计。
