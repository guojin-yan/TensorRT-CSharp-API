# 4.0.1 上游资产许可处理记录

状态：`additional-review-waived-by-user`。2026-12-09 用户在本任务中明确回复“无需评审”，本轮不再等待额外人工评审。该决定不包含正式发布授权；未记录一次已执行的人工评审。

已核对四个 `.10` 本地包的项目许可证声明与现有 Apache-2.0 政策一致，Core/Tools 没有模型、图片、ONNX、Engine 或 NVIDIA 运行库 payload。该技术检查不能替代上游代码、权重及图片的使用和再分发评审。

上游固定为 Ultralytics `8.4.120`，提交 `b103ba8d0944bfd8de69bfded9778ac5daadd956`；原始资产记录将其条款列为 AGPL-3.0 / Ultralytics commercial licensing。用户决定免除本轮额外评审，原始条款与来源事实保留。当前导出与参考环境使用这些资产进行开发验证；C# 运行消费者不依赖 Python/Ultralytics。

| 任务 | 官方模型与来源 | SHA256 |
| --- | --- | --- |
| detect | [yolo26n.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt) | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` |
| segment | [yolo26n-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt) | `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f` |
| semantic | [yolo26n-sem.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-sem.pt) | `f3f293cca764de1f93044030d8d5612de9c5ffbf37c9c8ea1b69418b73038999` |
| depth | [yolo26n-depth.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-depth.pt) | `befed1b8561d8b2eaa66274b070cdfc9c44853bda6d6d62a04759f9383af74e9` |
| classify | [yolo26n-cls.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-cls.pt) | `0dd6f8dbc448870ac98a3cbb7156f923f7ce21fed3755d4019169ffffd279e81` |
| pose | [yolo26n-pose.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-pose.pt) | `eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9` |
| obb | [yolo26n-obb.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-obb.pt) | `6f51c78197aacda4a33be77294065a9001675fb893f56227a179731b53dbd2b0` |

此前准备的审查主题（代码/模型及图片使用、导出 ONNX 或参考数据分发限制）保存在结构化材料中作为技术背景；按用户最新决定不再列为本轮外部等待项。项目包的 Apache-2.0 声明与 payload 排除检查仍按实测记录，发布门禁骨架未修改。

相关证据：[结构化评审材料](upstream-asset-owner-review.json)、[包许可证检查](package-license-readiness.json)、[包来源与 payload 审计](package-provenance-audit.json)、[本轮参考来源](reference-provenance-audit.json)。
