# 4.0.1 公共 API 与七任务文档补验

本轮补齐计划要求的公共 API 基线对比，并完善 YoloVision 中文入口和七任务双语结果章节。产品源码仍匹配 `.10` 的 940 文件清单；本轮不新增 GPU 或包消费结论。

| 验证 | 结果与范围 |
| --- | --- |
| Core API 兼容 | 实际缓存的 `JYPPX.TensorRT.CSharp.API 4.0.0`，对比从冻结 `.10` 源码重建的 15 个框架、45 个程序集，全部通过 |
| 检查规则 | SDK 10.0.401 ApiCompat；公开 API、参数名及属性，允许兼容扩展，无抑制文件 |
| 负向样例 | 同名程序集删除 `Probe.Value` 后必须失败并报告 `CP0002`，已通过 |
| 七任务示例 | 中英文的七个结果方法一致，实际编译零警告、零错误 |
| API/文章站点 | 重建四个程序集的 XML，DocFX metadata/build 成功，临时站点已清理 |

API 比较证明既有公开元数据兼容；方法行为与 native ABI 仍由各自运行证据限定。重建 DLL 的路径和 MVID 可与原始包不同，不将此编译当作新的独立包消费。新增 Tools 包没有先前公开包基线，其公共结果示例通过当前源码编译验证。

第一轮 ApiCompat 运行错误地将每个引用路径作为单独的数组项，导致框架类型及编译器属性无法在对应程序集的引用集中解析。该无效配置记录在 [初次运行](attempt1-initial-task-configuration.json)。已按 SDK 同版本源码的约定改为每个程序集对应一组逗号分隔的引用文件，完成全部正向比较和负向样例；未修改产品源码以消除工具配置错误。

证据：[API 比较](public-api-compatibility.json)、[示例编译](seven-task-documentation-examples.json)、[XML 与 DocFX](documentation-and-cleanup.json)。源码入口为 [Test-V401PublicApiCompatibility.ps1](../../../../eng/Test-V401PublicApiCompatibility.ps1)。

```powershell
./eng/Test-V401PublicApiCompatibility.ps1 `
  -TemporaryRoot 'E:/task-temp/api-baseline' `
  -BaselinePackage '<只读的 4.0.0 Core.nupkg>' `
  -ReferencePackageCache '<已有 NuGet archive 缓存>' `
  -CandidateManifest './docs/validation/v4.0.1/tf32-audit-10/candidate-build.json' `
  -EvidenceDirectory './docs/validation/v4.0.1/api-baseline-10'
```

执行路径须按本机仓库所在盘填写，临时目录必须尚不存在。所有新增 restore、编译与日志留在该任务目录；SDK 和基线包只读使用。最后的目录、Git 与副本复查见本目录的清理报告。正式发布与发布后门禁未执行，计划门禁未晋级。
