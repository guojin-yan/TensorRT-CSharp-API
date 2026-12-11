# Windows FP16 精度调查

本目录及相邻 `yolo26-precision-*` 目录保留开发试验，均按计划原始阈值比较，没有放宽误差阈值。`investigation-matrix.json` 汇总完成的弱类型精度约束试验及逐项参考指标，未测或中断的任务不能视为通过。

只设置 FP16 Flag 时 Detect 未通过。保护图内前后处理 Float32 后，Semantic、Depth、Pose 通过，Detect、Segment、Classify、OBB 未通过。进一步保护 head 与非卷积计算后，Detect 和 Classify 的两张参考图通过；Segment 最小框 IoU 为 0.994985461，小于要求的 0.995，仍失败，其 mask IoU 通过。

实际 Inspector 显示弱类型配置下仍存在 Shape 参数和坐标中间值的 Half 重排/融合。`fp16OutputLayers` 是输出类型统计，不能直接解释为卷积数量或累加器精度；后续报告另外列出剔除 Reformat/NoOp 后的计算层，不能仅因 Flag 或 Half 重排存在而认定 FP16 验收通过。

`yolo26-precision-explicit/` 保留强类型 Cast 首次试验的 Build 拒绝：卷积输入已转 Half，权重仍为 Float。后续试验同时转换权重，并保持借用权重到 Build 完成；结果另存 `yolo26-precision-typed/`。这一策略仍在验证，尚未落为正式 C# Builder 的准确性声明。

所有精度策略使用独立证据，FP32 禁 TF32 基线不被 FP16 结果覆盖。生产 C# FP16 策略、七任务完整矩阵、两平台实际精度审计与新候选消费均待完成，发布门禁保持 pending。

后续定位发现 pinned Windows TensorRT 10.11.0.33 / NumPy 2.2.6 的 `Weights.numpy()` 返回 stride `[0]` 视图，普通 `astype` 会把第一个权重重复到全部元素，导致转换实验失真。`python-weight-view.json` 保存 12 个系数的直接复现；`typed-convolution-probe-zero-stride.json` 保存失败，修复后 `typed-convolution-probe.json` 的直接创建、转换、显式 Weights 三条 Half 路径全部通过。仅按 SDK 约定的连续存储复制，检查数量/预算，不修改原模型和 ONNX。

`yolo26-precision-physical/` 的全骨干 Half 实验中 Detect/Classify 通过，Segment 仍因结果顺序变化失败；`yolo26-precision-early/` 的首层 Half 策略中 Detect、Segment、Semantic、Depth、Pose、Classify 通过，OBB 对早期特征精度敏感仍失败。`yolo26-precision-obb-head/` 仅选固定 n 模型最后一个框卷积后，原图 IoU 为 0.998736、score 最大误差约 0.0000114、周期角误差约 0.0000125，按既有阈值通过。

当前 C# 实现显式保留这些混合精度边界，默认仅第一模型卷积为 Half，固定 n OBB 使用经测最终框卷积；可提供精确层名且必须重新验证模型准确性。这是明确且记录在缓存 key 中的混合精度策略，不代表全图 FP16 或特定性能增益。`managed-layer-editing.json` 为通用接口的真实 GPU 探针，Half 最大误差约 0.000781，权重复制和源数组隔离通过；七任务 C# 精度验证仍按独立运行报告推进。

2026-12-09 后续扩展矩阵修正了策略边界：n Segment/OBB 选择最终框卷积；Classify 首层 Half 在 Windows 非方图上 score 误差 0.0054713786，超过固定 0.005，失败记录保留在 `../final-candidate-3/`。独立比较最终特征卷积后，两平台九个 Profile/扩展输入均通过，最大误差分别为 0.00090393424 和 0.0006543398。新的 n Classify 默认选择 `/model.10/conv/conv/Conv`，其他四项仍用首卷积；其他规模的 Segment/OBB/Classify 必须提供自行验收的精确层名。候选 `.4` 重新验证该策略，不能沿用 `.3` 的失败结果宣称通过。

候选 `.4` 的一次 Windows Pose 重建又发现首层 Half 使 67×35 竖图出现 score=0.2511448 的额外检测，参考数量为零。改为固定 n 最终关键点分支 `/model.23/one2one_cv4_kpts.0/Conv` 后，两平台各九个 Profile/扩展输入均通过，关键点最大误差约 0.0011px。候选 `.5` 从实际包重新完成两平台七任务两精度各 63 例直接 ORT/`.pt` 比较。当前默认策略为 Segment/OBB 最终框卷积、Classify 最终特征卷积、Pose 最终关键点分支，其余三项首卷积；其他规模的这四项必须显式提供经验证层名。所有历史失败及原阈值保留。
