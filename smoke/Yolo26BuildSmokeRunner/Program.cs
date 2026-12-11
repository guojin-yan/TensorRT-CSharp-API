using System.Text.Json;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp.Tools;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

if (args.Length > 0 && args[0] == "--cache-worker") return CacheMatrix.Worker(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--offline-worker") return OfflineConsumerChecks.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--precision-observations") return PrecisionObservations.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--timing-environment-rejection") return TimingEnvironmentChecks.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--cache-initialization-worker") return CacheInitializationOrderChecks.Worker(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--cache-initialization") return CacheInitializationOrderChecks.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--cache-matrix") return CacheMatrix.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--classification-precision-sweep") return ClassificationPrecisionSweep.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--task-precision-sweep") return TaskPrecisionSweep.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--performance-matrix") return PerformanceMatrix.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--soak") return RuntimeSoak.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--public-soak") return PublicSessionSoak.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--lifecycle") return SessionLifecycleChecks.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--result-validation-recovery") return ResultValidationRecoveryChecks.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--budget-diagnostics") return BudgetDiagnosticChecks.Run(args.Skip(1).ToArray());
if (args.Length > 0 && args[0] == "--controls") return ControlInputChecks.Run(args.Skip(1).ToArray());
if (args.Length < 3) throw new ArgumentException("Usage: <onnx-directory> <owned-cache-root> <evidence-json> [tasks...]");
string[] tasks = args.Length == 3 ? new[] { "detect", "classify", "semantic", "depth", "pose", "obb", "segment" } : args.Skip(3).ToArray();
var evidence = new List<object>();
bool passed = true;
bool fp16 = string.Equals(Environment.GetEnvironmentVariable("JYPPX_YOLO26_SMOKE_FP16"), "1", StringComparison.Ordinal);
foreach (string task in tasks)
{
    Console.WriteLine("Managed build starting " + task);
    try
    {
        var options = new Yolo26EngineBuildOptions { CacheDirectory = Path.Combine(args[1], task), Fp16 = fp16 };
        string? halfLayer = Environment.GetEnvironmentVariable("JYPPX_YOLO26_SMOKE_HALF_LAYER");
        if (fp16 && !string.IsNullOrEmpty(halfLayer)) options.Fp16ConvolutionLayers = new[] { halfLayer };
        var first = new Yolo26EngineBuilder().Build(Path.Combine(args[0], task + ".e2e.onnx"), options);
        var second = new Yolo26EngineBuilder().Build(Path.Combine(args[0], task + ".e2e.onnx"), options);
        bool ok = second.Cache.CacheHit && first.CacheKey == second.CacheKey;
        object? runtime = null;
        string fixtures = Environment.GetEnvironmentVariable("JYPPX_YOLO26_SMOKE_FIXTURES") ?? Path.Combine(Path.GetDirectoryName(args[0])!, "cases.raw");
        if (Directory.Exists(fixtures))
        {
            runtime = RuntimeChecks.Run(second, fixtures, task);
        }
        if (runtime == null) throw new InvalidOperationException("Raw reference fixtures are required for this seven-task runtime verifier.");
        passed &= ok;
        evidence.Add(new { task, passed = ok, firstHit = first.Cache.CacheHit, secondHit = second.Cache.CacheHit,
            first.CacheKey, first.Cache.EngineSha256, first.RuntimeEligible, runtime, accuracyValidated = runtime != null });
        Console.WriteLine("Managed build " + task + " " + ok);
    }
    catch (Exception error)
    {
        Console.WriteLine(error);
        passed = false;
        evidence.Add(new { task, passed = false, error = error.ToString() });
    }
    File.WriteAllText(args[2], JsonSerializer.Serialize(new { status = !passed ? "failed" : evidence.Count == tasks.Length ? "passed" : "running",
        expectedTaskCount = tasks.Length, completedTaskCount = evidence.Count, tasks = evidence,
        canPromoteReleaseGate = false }, new JsonSerializerOptions { WriteIndented = true }));
}
return passed ? 0 : 1;
