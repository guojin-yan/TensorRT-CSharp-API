using System.Net.NetworkInformation;
using System.Security.Cryptography;
using System.Text.Json;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class PrecisionObservations
{
    internal static int Run(string[] args)
    {
        if (args.Length < 5 || args[4] is not ("fp32" or "tf32" or "fp16"))
            throw new ArgumentException("--precision-observations <onnx-directory> <cache-root> <fixtures> <report> <fp32|tf32|fp16> [tasks...]");
        string[] tasks = args.Length == 5 ? new[] { "detect", "segment", "semantic", "depth", "classify", "pose", "obb" } : args.Skip(5).ToArray();
        var records = new List<object>();
        bool infrastructure = true, accuracy = true;
        foreach (string task in tasks)
        {
            try
            {
                var options = new Yolo26EngineBuildOptions { CacheDirectory = Path.Combine(args[1], task),
                    Tf32 = args[4] == "tf32", Fp16 = args[4] == "fp16" };
                string onnx = Path.Combine(args[0], task + ".e2e.onnx");
                var built = new Yolo26EngineBuilder().Build(onnx, options);
                var second = new Yolo26EngineBuilder().Build(onnx, options);
                if (!second.Cache.CacheHit || second.CacheKey != built.CacheKey) throw new InvalidOperationException("Verified second build did not hit the same key.");
                using var session = new Yolo26Session(second);
                var cases = new List<object>();
                bool taskAccuracy = true;
                foreach (string path in Directory.GetFiles(args[2], task + ".*.json").OrderBy(x => x, StringComparer.Ordinal))
                {
                    using var fixture = JsonDocument.Parse(File.ReadAllBytes(path));
                    var data = fixture.RootElement;
                    var image = data.GetProperty("images");
                    int height = image.GetProperty("shape")[1].GetInt32(), width = image.GetProperty("shape")[2].GetInt32();
                    byte[] pixels = File.ReadAllBytes(Path.Combine(args[2], image.GetProperty("file").GetString()!));
                    var result = session.Run(new Yolo26ImageInput(pixels, width, height, width * 3, Yolo26PixelFormat.Rgb24));
                    string fingerprint = RuntimeChecks.Snapshot(result);
                    object ort = RuntimeChecks.MeasureReference(result, data, args[2], options.Fp16, out bool ortPassed);
                    using var ptFixture = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(args[2], "pytorch", Path.GetFileName(path))));
                    object pt = RuntimeChecks.MeasureReference(result, ptFixture.RootElement, args[2], options.Fp16, out bool ptPassed);
                    using var memory = new CudaMemory(pixels.Length);
                    using var stream = new CudaStream();
                    memory.CopyFrom<byte>(pixels, pixels.Length);
                    var device = session.Run(new Yolo26DeviceImageInput(memory, width, height, Yolo26PixelFormat.Rgb24), stream);
                    byte[] padded = new byte[(width * 3 + 7) * height];
                    for (int row = 0; row < height; row++) pixels.AsSpan(row * width * 3, width * 3).CopyTo(padded.AsSpan(row * (width * 3 + 7)));
                    var stride = session.Run(new Yolo26ImageInput(padded, width, height, width * 3 + 7, Yolo26PixelFormat.Rgb24));
                    bool equivalent = fingerprint == RuntimeChecks.Snapshot(device) && fingerprint == RuntimeChecks.Snapshot(stride);
                    if (!equivalent) throw new InvalidOperationException("Host, Device and padded-row outputs differ.");
                    bool passed = ortPassed && ptPassed;
                    taskAccuracy &= passed;
                    cases.Add(new { fixture = Path.GetFileName(path), shape = new[] { height, width }, passed,
                        onnxRuntime = ort, directPytorch = pt, hostDevicePaddedExact = true, outputSha256 = fingerprint });
                }
                if (cases.Count == 0) throw new InvalidOperationException("Missing fixtures for requested task " + task);
                using var identity = JsonDocument.Parse(built.CanonicalIdentityJson);
                using var build = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Path.GetDirectoryName(built.Cache.EnginePath)!, "build-report.json")));
                records.Add(new { task, infrastructureSucceeded = true, allFixedAccuracyThresholdsPassed = taskAccuracy,
                    firstHit = built.Cache.CacheHit, secondHit = true, built.CacheKey, built.Cache.EngineSha256,
                    identity = identity.RootElement.Clone(), build = build.RootElement.Clone(), cases });
                accuracy &= taskAccuracy;
                Console.WriteLine("Precision observations " + args[4] + " " + task + ": " + (taskAccuracy ? "passed" : "failed-accuracy"));
            }
            catch (Exception error)
            {
                infrastructure = false;
                records.Add(new { task, infrastructureSucceeded = false, failure = error.ToString() });
                Console.WriteLine(error);
            }
            File.WriteAllText(args[3], JsonSerializer.Serialize(new {
                schemaVersion = 1, recordedAtUtc = DateTimeOffset.UtcNow,
                status = !infrastructure ? "failed-runtime" : records.Count != tasks.Length ? "running" : accuracy ? "passed" : "failed-accuracy",
                precision = args[4], nvidiaTf32Override = Environment.GetEnvironmentVariable("NVIDIA_TF32_OVERRIDE"),
                platform = System.Runtime.InteropServices.RuntimeInformation.OSDescription,
                networkInterfaces = NetworkInterface.GetAllNetworkInterfaces().Select(x => x.Name).ToArray(),
                coreAssemblySha256 = Hash(typeof(TensorRtEngine).Assembly.Location),
                toolsAssemblySha256 = Hash(typeof(Yolo26EngineBuilder).Assembly.Location),
                expectedTasks = tasks.Length, completedTasks = records.Count, tasks = records,
                thresholdsUnchanged = true, runtimeInfrastructureSucceeded = infrastructure,
                allFixedAccuracyThresholdsPassed = accuracy && infrastructure,
                releaseGatesPromoted = false }, new JsonSerializerOptions { WriteIndented = true }));
        }
        return !infrastructure ? 1 : accuracy ? 0 : 2;
    }

    private static string Hash(string path)
    {
        using var file = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(file)).ToLowerInvariant();
    }
}
