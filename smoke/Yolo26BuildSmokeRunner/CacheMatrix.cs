using System.Diagnostics;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using JYPPX.TensorRtSharp.Tools;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class CacheMatrix
{
    private static string Hash(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    private static string HashFile(string path) => Hash(File.ReadAllBytes(path));
    private static void Require(bool value, string message) { if (!value) throw new InvalidOperationException(message); }

    internal static int Worker(string[] args)
    {
        if (args.Length != 3) throw new ArgumentException("--cache-worker <onnx> <cache> <report>");
        var result = new Yolo26EngineBuilder().Build(args[0], new Yolo26EngineBuildOptions { CacheDirectory = args[1] });
        File.WriteAllText(args[2], JsonSerializer.Serialize(new { result.Cache.CacheHit, result.CacheKey, result.Cache.EngineSha256 }));
        return 0;
    }

    internal static int Run(string[] args)
    {
        if (args.Length != 3) throw new ArgumentException("--cache-matrix <onnx-directory> <new-owned-temporary> <report>");
        string onnx = Path.Combine(Path.GetFullPath(args[0]), "detect.e2e.onnx");
        string temporary = Path.GetFullPath(args[1]);
        if (Directory.Exists(temporary)) throw new IOException("Matrix temporary directory must be new.");
        Directory.CreateDirectory(temporary);
        File.WriteAllText(Path.Combine(temporary, "owner.txt"), "Yolo26BuildSmokeRunner.CacheMatrix");
        var checks = new List<object>();
        string cache = Path.Combine(temporary, "engine-cache");
        var options = new Yolo26EngineBuildOptions { CacheDirectory = cache };
        void Save(string status, Exception? error = null) => File.WriteAllText(args[2], JsonSerializer.Serialize(new {
            schemaVersion = 1, recordedAtUtc = DateTimeOffset.UtcNow, status, scope = "real TensorRT FP32 engine and timing cache",
            platform = System.Runtime.InteropServices.RuntimeInformation.OSDescription, temporary, checks,
            failure = error?.ToString(), canPromoteReleaseGate = false }, new JsonSerializerOptions { WriteIndented = true }));
        void Check(string name, Action action)
        {
            Console.WriteLine("Cache matrix starting " + name);
            action();
            checks.Add(new { name, passed = true });
            Save("running");
        }
        void Reject(string name, string code, string model, Yolo26EngineBuildOptions configuration)
            => Check(name, () => {
                string before = Snapshot(cache);
                try { new Yolo26EngineBuilder().Build(model, configuration); throw new InvalidOperationException("Expected rejection: " + name); }
                catch (EngineArtifactCacheException error) {
                    Require(error.Code == code, name + ": " + error);
                    checks.Add(new { name = name + "-diagnostic", stage = "EngineCacheValidation", error.Code,
                        error.Message, expectedCode = code, containsInputPayload = false,
                        nextAction = code == "EngineCacheCorrupted"
                            ? "Restore the matching intact cache assets or permit an explicit verified rebuild; read-only mode performs no repair."
                            : "Use the cache matching this model, Profile, precision and runtime fingerprint, or rebuild for the requested configuration." });
                }
                Require(Snapshot(cache) == before, name + " changed the engine cache.");
            });
        try
        {
            Check("four-process-real-build-single-publication", () => {
                var workers = new List<(Process Process, Task<string> Output, Task<string> Error, string Report)>();
                for (int i = 0; i < 4; i++)
                {
                    string report = Path.Combine(temporary, "worker-" + i + ".json");
                    var start = new ProcessStartInfo(Environment.ProcessPath!) { UseShellExecute = false,
                        RedirectStandardOutput = true, RedirectStandardError = true, CreateNoWindow = true };
                    if (string.Equals(Path.GetFileNameWithoutExtension(Environment.ProcessPath), "dotnet", StringComparison.OrdinalIgnoreCase))
                        start.ArgumentList.Add(Assembly.GetExecutingAssembly().Location);
                    foreach (string item in new[] { "--cache-worker", onnx, cache, report }) start.ArgumentList.Add(item);
                    var process = Process.Start(start)!;
                    workers.Add((process, process.StandardOutput.ReadToEndAsync(), process.StandardError.ReadToEndAsync(), report));
                }
                try
                {
                    int builds = 0;
                    string? key = null;
                    var observations = new List<JsonElement>();
                    foreach (var worker in workers)
                    {
                        var process = worker.Process;
                        if (!process.WaitForExit(900000)) throw new TimeoutException("Real cache worker exceeded 15 minutes.");
                        File.WriteAllText(worker.Report + ".log", worker.Output.GetAwaiter().GetResult() + worker.Error.GetAwaiter().GetResult());
                        Require(process.ExitCode == 0, "Real cache worker failed; inspect " + worker.Report + ".log");
                        using var report = JsonDocument.Parse(File.ReadAllBytes(worker.Report));
                        observations.Add(report.RootElement.Clone());
                        if (!report.RootElement.GetProperty("CacheHit").GetBoolean()) builds++;
                        string current = report.RootElement.GetProperty("CacheKey").GetString()!;
                        key ??= current;
                        Require(key == current, "Contending processes used different identities.");
                    }
                    Require(builds == 1, "Expected exactly one real build, observed " + builds);
                    checks.Add(new { name = "contention-observations", buildCount = builds, workerCount = workers.Count, workers = observations });
                }
                finally
                {
                    foreach (var worker in workers)
                    {
                        if (!worker.Process.HasExited) worker.Process.Kill(true);
                        worker.Process.Dispose();
                    }
                }
            });
            var first = new Yolo26EngineBuilder().Build(onnx, options);
            Require(first.Cache.CacheHit, "Parent did not hit worker-published engine.");
            string entry = Path.GetDirectoryName(first.Cache.EnginePath)!;
            using (var identity = JsonDocument.Parse(first.CanonicalIdentityJson))
            using (var manifest = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(entry, "engine-manifest.json"))))
            using (var buildReport = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(entry, "build-report.json"))))
                checks.Add(new { name = "real-build-provenance", first.Cache.EngineSha256, identity = identity.RootElement.Clone(),
                    manifest = manifest.RootElement.Clone(), build = buildReport.RootElement.Clone() });
            string fixtures = Path.Combine(Path.GetDirectoryName(args[0])!, "cases.raw");
            Check("input-shape-profile-offline-diagnostic", () => {
                using var session = new Yolo26Session(first);
                try { session.Run(new Yolo26ImageInput(new byte[3], 1, 1, 3, Yolo26PixelFormat.Rgb24));
                    throw new InvalidOperationException("Expected an out-of-Profile diagnostic."); }
                catch (Yolo26Exception error) {
                    Require(error.Code == "InputShapeOutsideProfile", "Unexpected Shape rejection: " + error.Code);
                    Require(session.GetOutputCallbackCounts().Values.All(x => x.Synchronous == 0 && x.Asynchronous == 0),
                        "Out-of-Profile input reached enqueue callbacks.");
                    checks.Add(new { name = "input-shape-profile-diagnostic", stage = "InputValidation", error.Code,
                        error.Message, tensorName = "images", actualShape = new[] { 1, 1, 1, 3 },
                        expectedMinimumShape = first.Contract.MinimumImageShape,
                        expectedOptimumShape = first.Contract.OptimumImageShape,
                        expectedMaximumShape = first.Contract.MaximumImageShape,
                        rejectedBeforeEnqueue = true, containsInputPayload = false,
                        nextAction = "Provide decoded UInt8 image dimensions inside the verified engine Profile; rebuild if a different supported Profile is required." });
                }
            });
            Check("verified-reload-host-device-reference", () => checks.Add(new { name = "reference", result = RuntimeChecks.Run(first, fixtures, "detect") }));
            byte[] stable = first.Cache.GetEngineBytes();
            using (var file = new FileStream(first.Cache.EnginePath, FileMode.Open, FileAccess.ReadWrite))
            { file.Position = file.Length - 1; int last = file.ReadByte(); file.Position--; file.WriteByte((byte)(last ^ 1)); file.Flush(true); }
            Reject("corrupt-engine-readonly-rejected-without-write", "EngineCacheCorrupted", onnx,
                new Yolo26EngineBuildOptions { CacheDirectory = cache, CachePolicy = EngineArtifactCachePolicy.ReadOnly });
            Require(Hash(first.Cache.GetEngineBytes()) == Hash(stable), "Returned engine bytes changed after disk corruption.");
            Check("corrupt-engine-readwrite-rebuilt", () => {
                var rebuilt = new Yolo26EngineBuilder().Build(onnx, options);
                Require(!rebuilt.Cache.CacheHit && rebuilt.Cache.Reason == "corrupt-entry-rebuilt", "Corrupt cache was reused.");
                RuntimeChecks.Run(rebuilt, fixtures, "detect");
            });
            Check("explicit-rebuild", () => {
                var rebuilt = new Yolo26EngineBuilder().Build(onnx,
                    new Yolo26EngineBuildOptions { CacheDirectory = cache, CachePolicy = EngineArtifactCachePolicy.Rebuild });
                Require(!rebuilt.Cache.CacheHit && rebuilt.Cache.Reason == "explicit-rebuild", "Explicit rebuild did not run.");
            });
            Reject("profile-change-invalidates-key", "EngineCacheIncompatible", onnx, new Yolo26EngineBuildOptions {
                CacheDirectory = cache, CachePolicy = EngineArtifactCachePolicy.ReadOnly, OptimumHeight = 576 });
            Reject("workspace-change-invalidates-key", "EngineCacheIncompatible", onnx, new Yolo26EngineBuildOptions {
                CacheDirectory = cache, CachePolicy = EngineArtifactCachePolicy.ReadOnly, WorkspaceBytes = 268435456 });
            Reject("precision-change-invalidates-key", "EngineCacheIncompatible", onnx, new Yolo26EngineBuildOptions {
                CacheDirectory = cache, CachePolicy = EngineArtifactCachePolicy.ReadOnly, Fp16 = true });
            Reject("tf32-change-invalidates-key", "EngineCacheIncompatible", onnx, new Yolo26EngineBuildOptions {
                CacheDirectory = cache, CachePolicy = EngineArtifactCachePolicy.ReadOnly, Tf32 = true });
            Reject("optimization-change-invalidates-key", "EngineCacheIncompatible", onnx, new Yolo26EngineBuildOptions {
                CacheDirectory = cache, CachePolicy = EngineArtifactCachePolicy.ReadOnly, BuilderOptimizationLevel = 2 });
            string modified = Path.Combine(temporary, "metadata-change.onnx");
            byte[] annotation = Encoding.UTF8.GetBytes("cache-key-only-model-documentation-change");
            using (var output = File.Create(modified))
            { output.Write(File.ReadAllBytes(onnx)); output.WriteByte(50); output.WriteByte((byte)annotation.Length); output.Write(annotation); }
            Reject("model-bytes-change-invalidates-key", "EngineCacheIncompatible", modified, new Yolo26EngineBuildOptions {
                CacheDirectory = cache, CachePolicy = EngineArtifactCachePolicy.ReadOnly });
            string timing = Path.Combine(entry, "timing.cache"), timingHash = HashFile(timing);
            Reject("timing-input-hash-mismatch", "EngineCacheCorrupted", onnx, new Yolo26EngineBuildOptions {
                CacheDirectory = cache, TimingCacheInputPath = timing, TimingCacheInputSha256 = new string('0', 64) });
            Reject("timing-environment-mismatch", "EngineCacheIncompatible", onnx, new Yolo26EngineBuildOptions {
                CacheDirectory = cache, TimingCacheInputPath = timing, TimingCacheInputSha256 = timingHash, WorkspaceBytes = 268435456 });
            Check("real-timing-import-export-and-profile-build", () => {
                var imported = new Yolo26EngineBuilder().Build(onnx, new Yolo26EngineBuildOptions {
                    CacheDirectory = cache, TimingCacheInputPath = timing, TimingCacheInputSha256 = timingHash, OptimumHeight = 576 });
                Require(!imported.Cache.CacheHit && imported.CacheKey != first.CacheKey, "Timing/profile build reused incompatible entry.");
                string importedEntry = Path.GetDirectoryName(imported.Cache.EnginePath)!;
                using var report = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(importedEntry, "build-report.json")));
                var artifact = report.RootElement.GetProperty("TimingCacheArtifact");
                Require(artifact.GetProperty("InputRequested").GetBoolean() && artifact.GetProperty("InputApplied").GetBoolean() &&
                    artifact.GetProperty("OutputWritten").GetBoolean() && artifact.GetProperty("InputSha256").GetString() == timingHash,
                    "Native timing-cache import/export was not applied.");
                using var manifest = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(importedEntry, "timing-cache.manifest.json")));
                Require(!manifest.RootElement.GetProperty("ignoreMismatch").GetBoolean(), "Timing mismatch was ignored.");
                checks.Add(new { name = "timing-import-build-evidence", imported.CacheKey, timing = artifact.Clone(), manifest = manifest.RootElement.Clone() });
                RuntimeChecks.Run(imported, fixtures, "detect");
            });
            Save("passed");
            return 0;
        }
        catch (Exception error) { Save("failed", error); Console.WriteLine(error); return 1; }
    }

    private static string Snapshot(string directory) => Hash(Encoding.UTF8.GetBytes(string.Join("\n",
        Directory.EnumerateFiles(directory, "*", SearchOption.AllDirectories).OrderBy(x => x, StringComparer.Ordinal)
            .Select(path => Path.GetRelativePath(directory, path) + ":" + HashFile(path)))));
}
