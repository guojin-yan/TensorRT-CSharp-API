# 原图 Profile 与稳定性输入矩阵

固定模型/ONNX 及任务阈值沿用 `../yolo26-export/`。

第一组每任务 5 例：32×32、640×640、2048×2048、回到 32×32、全黑 640×640，共 35 例。`detect.json` 等报告保存 `.pt` 与 ONNX Runtime 的全部最终输出对照，四个稀疏任务的全黑输入实际得到 0 项结果。Windows 候选 `.2` 的 FP32 与混合 FP16 35 例均通过，见 `windows-package-fp32-2.json`、`windows-package-fp16-2.json`；运行包含 Host、caller-owned Device/Stream、行 padding 和前次结果保留。

第二组 `extended-reference/` 每任务 4 例，共 28 例：35×67 横图、67×35 竖图、641×641 全白和固定 seed=20261209 的 257×513 随机噪声。所有尺寸含非 32 倍数边界，`.pt`/ORT 参考比较均通过。该组 GPU 证据仍须另行完成，CPU 成功不代表 TensorRT 精度通过。

`.3` 是后续源码的独立候选，实际包消费证据写入 `../final-candidate-3/`，不能由 `.2` 自动继承。语义分割记录逐类 IoU/mean IoU；Depth 额外验证 valid mask 并报告 MAE、RMSE、AbsRel、最大值和 P99。所有任务沿用原计划阈值，未放宽。

大型图片、参考张量、ONNX 和输出保存在本任务有 owner 标记的临时目录，供正在运行的 `.3`、应用和长测使用；完成这些用途后再清理，Git 只保留小型摘要与验收记录。
