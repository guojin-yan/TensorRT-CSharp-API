using System.Text.Json;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class TaskPrecisionSweep
{
    internal static int Run(string[] args)
    {
        if (args.Length < 6)
            throw new ArgumentException("--task-precision-sweep <onnx> <cache> <profile-fixtures> <extended-fixtures> <report> <default|exact-layer> [...]");
        var records = new List<object>();
        foreach (string requested in args.Skip(5))
        {
            Console.WriteLine("Task precision sweep: " + requested);
            var built = new Yolo26EngineBuilder().Build(args[0], new Yolo26EngineBuildOptions {
                CacheDirectory = args[1], Fp16 = true,
                Fp16ConvolutionLayers = requested == "default" ? Array.Empty<string>() : new[] { requested } });
            using var session = new Yolo26Session(built);
            var cases = new List<object>();
            bool passed = true;
            foreach (string root in new[] { args[2], args[3] })
                foreach (string path in Directory.GetFiles(root, built.Contract.Task + ".*.json").OrderBy(x => x, StringComparer.Ordinal))
                {
                    using var fixture = JsonDocument.Parse(File.ReadAllBytes(path));
                    JsonElement image = fixture.RootElement.GetProperty("images");
                    int height = image.GetProperty("shape")[1].GetInt32(), width = image.GetProperty("shape")[2].GetInt32();
                    byte[] pixels = File.ReadAllBytes(Path.Combine(root, image.GetProperty("file").GetString()!));
                    var result = session.Run(new Yolo26ImageInput(pixels, width, height, width * 3, Yolo26PixelFormat.Rgb24));
                    object? metrics = null;
                    string? failure = null;
                    try { metrics = RuntimeChecks.Validate(result, fixture.RootElement, root, true); }
                    catch (Exception error) { passed = false; failure = error.Message; }
                    cases.Add(new { fixture = Path.GetFileName(path), shape = new[] { height, width },
                        status = failure == null ? "passed" : "failed", metrics, failure,
                        detections = result is Yolo26PoseResult pose ? pose.Poses.Select(x => new { x.Detection.ClassId, x.Detection.Score }).ToArray() : null,
                        expectedCount = fixture.RootElement.TryGetProperty("num_detections", out var count)
                            ? (int?)BitConverter.ToInt32(File.ReadAllBytes(Path.Combine(root, count.GetProperty("file").GetString()!)), 0) : null });
                }
            using var identity = JsonDocument.Parse(built.CanonicalIdentityJson);
            using var build = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Path.GetDirectoryName(built.Cache.EnginePath)!, "build-report.json")));
            records.Add(new { requested, task = built.Contract.Task, status = passed ? "passed" : "failed", built.CacheKey,
                built.Cache.EngineSha256, built.Cache.CacheHit, identity = identity.RootElement.Clone(), build = build.RootElement.Clone(), cases });
            File.WriteAllText(args[4], JsonSerializer.Serialize(new { schemaVersion = 1, status = "observations-recorded",
                recordedAtUtc = DateTimeOffset.UtcNow, scope = "Exact-layer mixed FP16 qualification with unchanged per-task thresholds",
                variants = records, releaseGatesPromoted = false }, new JsonSerializerOptions { WriteIndented = true }));
        }
        return 0;
    }
}
