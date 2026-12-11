using System.Text.Json;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

if (args.Length < 2) throw new ArgumentException("Usage: <owned-onnx-directory> <evidence-json> [tasks...]");
var records = new List<object>();
bool passed = true;
string[] tasks = args.Length == 2 ? new[] { "detect", "classify", "semantic", "depth", "pose", "obb", "segment" } : args.Skip(2).ToArray();
foreach (string task in tasks)
{
    string path = Path.Combine(args[0], task + ".e2e.onnx");
    Yolo26OnnxInspectionResult result = Yolo26OnnxInspector.Inspect(path);
    bool exactTask = result.Contract?.Task == task;
    passed &= result.IsCompatible && exactTask;
    records.Add(new { task, result.IsCompatible, exactTask, result.OnnxSha256, contractSha256 = result.Contract?.Sha256,
        result.Diagnostics, result.Opsets, operatorCount = result.Operators.Count,
        maximumOutputBytes = result.Contract?.Outputs.Sum(x => x.MaximumBytes) });
    Console.WriteLine(task + " " + result.IsCompatible + " " + string.Join("; ", result.Diagnostics.Select(x => x.Code + ": " + x.Message)));
}
File.WriteAllText(args[1], JsonSerializer.Serialize(new { status = passed ? "passed" : "failed", tasks = records,
    nativeParserExecuted = false, pythonRequiredByInspector = false, canPromoteReleaseGate = false }, new JsonSerializerOptions { WriteIndented = true }));
return passed ? 0 : 1;
