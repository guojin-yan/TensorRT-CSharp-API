using System.Diagnostics;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp.Tools;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class CacheInitializationOrderChecks
{
    private static void Require(bool value, string message) { if (!value) throw new InvalidOperationException(message); }
    private static string Hash(string path) { using var input = File.OpenRead(path); return Convert.ToHexString(SHA256.HashData(input)).ToLowerInvariant(); }
    private static string Snapshot(string path) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(string.Join("\n",
        Directory.EnumerateFiles(path, "*", SearchOption.AllDirectories).OrderBy(x => x, StringComparer.Ordinal)
            .Select(x => Path.GetRelativePath(path, x) + ":" + Hash(x)))))).ToLowerInvariant();

    internal static int Worker(string[] args)
    {
        if (args.Length != 6) throw new ArgumentException("--cache-initialization-worker <onnx> <cache> <cold|warm> <write|rebuild|readonly|workspace> <timing-or-empty> <report>");
        using var logger = args[2] == "warm" ? new TensorRtLogger(TensorRtApiLine.TensorRt10) : null;
        using var runtime = logger == null ? null : new TensorRtRuntime(logger);
        var version = TensorRtEnvironmentProbe.GetGlobalRuntimeVersion(TensorRtApiLine.TensorRt10);
        Require(version.HasGlobalLogger == (args[2] == "warm"), "Worker did not observe the requested native global logger state.");
        var options = new Yolo26EngineBuildOptions { CacheDirectory = args[1],
            CachePolicy = args[3] switch { "write" => EngineArtifactCachePolicy.ReadWrite,
                "rebuild" => EngineArtifactCachePolicy.Rebuild, _ => EngineArtifactCachePolicy.ReadOnly },
            WorkspaceBytes = args[3] == "workspace" ? 268435456UL : 536870912UL };
        if (args[4].Length != 0) { options.TimingCacheInputPath = args[4]; options.TimingCacheInputSha256 = Hash(args[4]); }
        try
        {
            var result = new Yolo26EngineBuilder().Build(args[0], options);
            string entry = Path.GetDirectoryName(result.Cache.EnginePath)!;
            using var identity = JsonDocument.Parse(result.CanonicalIdentityJson);
            using var report = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(entry, "build-report.json")));
            using var timing = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(entry, "timing-cache.manifest.json")));
            Require(identity.RootElement.GetProperty("schemaVersion").GetInt32() == 2, "Expected revised cache identity schema.");
            Require(identity.RootElement.GetProperty("environment").GetProperty("tensorRt").ValueKind == JsonValueKind.Object,
                "Runtime compatibility must be structured.");
            Require(!result.CanonicalIdentityJson.Contains("Logger", StringComparison.OrdinalIgnoreCase), "Logger state leaked into compatibility.");
            Require(report.RootElement.GetProperty("runtimeDiagnostics").GetProperty("HasGlobalLogger").ValueKind is JsonValueKind.True or JsonValueKind.False,
                "Build-time logger diagnostics were not retained independently.");
            using var session = new Yolo26Session(result);
            var inference = (Yolo26DetectionResult)session.Run(new Yolo26ImageInput(new byte[64 * 64 * 3], 64, 64, 192, Yolo26PixelFormat.Rgb24));
            Require(inference.Detections.Count == 0, "Synthetic zero-image fixture produced a detection.");
            File.WriteAllText(args[5], JsonSerializer.Serialize(new { status = "passed", loggerInitialized = version.HasGlobalLogger,
                runtimeDiagnostic = version.ToString(), result.Cache.CacheHit, result.Cache.Reason, result.CacheKey, result.Cache.EnginePath, result.Cache.EngineSha256,
                identity = identity.RootElement.Clone(), buildDiagnostics = report.RootElement.GetProperty("runtimeDiagnostics").Clone(),
                timingArtifact = report.RootElement.GetProperty("TimingCacheArtifact").Clone(), timingManifest = timing.RootElement.Clone(),
                syntheticGpuInference = new { passed = true, shape = new[] { 1, 64, 64, 3 }, detections = inference.Detections.Count } }));
        }
        catch (EngineArtifactCacheException error)
        {
            File.WriteAllText(args[5], JsonSerializer.Serialize(new { status = "rejected", error.Code, error.Message,
                loggerInitialized = version.HasGlobalLogger, runtimeDiagnostic = version.ToString() }));
        }
        return 0;
    }

    internal static int Run(string[] args)
    {
        if (args.Length != 2) throw new ArgumentException("--cache-initialization <new-owned-temporary> <report>");
        string root = Path.GetFullPath(args[0]);
        if (Directory.Exists(root)) throw new IOException("Temporary directory must be new.");
        Directory.CreateDirectory(root);
        File.WriteAllText(Path.Combine(root, "owner.txt"), "Yolo26BuildSmokeRunner.CacheInitializationOrderChecks");
        string onnx = Path.Combine(root, "synthetic-cache-fixture.onnx");
        File.WriteAllBytes(onnx, CacheInitializationFixture.Create());
        var checks = new List<object>();
        var runs = new List<JsonElement>();
        void Save(string status, Exception? error = null) => File.WriteAllText(args[1], JsonSerializer.Serialize(new {
            schemaVersion = 1, recordedAtUtc = DateTimeOffset.UtcNow, status,
            scope = "real TensorRT Parser/Builder/Serialize/Reload using a small synthetic cache fixture; not official YOLO correctness or accuracy",
            onnxSha256 = Hash(onnx), onnxBytes = new FileInfo(onnx).Length,
            platform = System.Runtime.InteropServices.RuntimeInformation.OSDescription, checks, runs,
            failure = error?.ToString(), canPromoteReleaseGate = false }, new JsonSerializerOptions { WriteIndented = true }));
        JsonElement Launch(string cache, string state, string policy, string timing = "")
        {
            string report = Path.Combine(root, "worker-" + runs.Count + ".json");
            var start = new ProcessStartInfo(Environment.ProcessPath!) { UseShellExecute = false,
                RedirectStandardOutput = true, RedirectStandardError = true, CreateNoWindow = true };
            if (string.Equals(Path.GetFileNameWithoutExtension(Environment.ProcessPath), "dotnet", StringComparison.OrdinalIgnoreCase))
                start.ArgumentList.Add(Assembly.GetExecutingAssembly().Location);
            foreach (string item in new[] { "--cache-initialization-worker", onnx, cache, state, policy, timing, report }) start.ArgumentList.Add(item);
            using var process = Process.Start(start)!;
            Task<string> output = process.StandardOutput.ReadToEndAsync(), error = process.StandardError.ReadToEndAsync();
            if (!process.WaitForExit(300000)) { process.Kill(true); throw new TimeoutException("Cache worker exceeded five minutes."); }
            File.WriteAllText(report + ".log", output.GetAwaiter().GetResult() + error.GetAwaiter().GetResult());
            Require(process.ExitCode == 0, "Cache worker failed: " + File.ReadAllText(report + ".log"));
            using var document = JsonDocument.Parse(File.ReadAllBytes(report));
            JsonElement result = document.RootElement.Clone();
            runs.Add(result);
            return result;
        }
        void Check(string name, Action action)
        {
            Console.WriteLine("Cache initialization " + name);
            action(); checks.Add(new { name, passed = true }); Save("running");
        }
        void Hit(JsonElement result, string key)
        {
            Require(result.GetProperty("status").GetString() == "passed", result.ToString());
            Require(result.GetProperty("CacheHit").GetBoolean(), "Read-only cache lookup missed.");
            Require(result.GetProperty("CacheKey").GetString() == key, "Logger initialization changed the key.");
        }
        try
        {
            foreach (string initial in new[] { "cold", "warm" })
            {
                string cache = Path.Combine(root, initial + "-cache");
                JsonElement first = default;
                Check(initial + "-initial-build", () => {
                    first = Launch(cache, initial, "write");
                    Require(first.GetProperty("status").GetString() == "passed" && !first.GetProperty("CacheHit").GetBoolean(), first.ToString());
                    Require(first.GetProperty("buildDiagnostics").GetProperty("HasGlobalLogger").GetBoolean() == (initial == "warm"),
                        "Build report lost its original logger state.");
                });
                string key = first.GetProperty("CacheKey").GetString()!;
                foreach (string state in new[] { "cold", "warm" })
                    Check(initial + "-build-" + state + "-readonly-hit-without-write", () => {
                        string before = Snapshot(cache); Hit(Launch(cache, state, "readonly"), key);
                        Require(before == Snapshot(cache), "Read-only cache hit changed assets.");
                    });
                if (initial != "cold") continue;
                string timing = Path.Combine(Path.GetDirectoryName(first.GetProperty("EnginePath").GetString())!, "timing.cache");
                JsonElement imported = default;
                Check("cold-timing-import-with-existing-runtime", () => {
                    imported = Launch(cache, "warm", "write", timing);
                    Require(imported.GetProperty("status").GetString() == "passed" && !imported.GetProperty("CacheHit").GetBoolean(), imported.ToString());
                    var artifact = imported.GetProperty("timingArtifact");
                    Require(artifact.GetProperty("InputApplied").GetBoolean() && artifact.GetProperty("OutputWritten").GetBoolean(), "Real timing import/export not applied.");
                });
                Check("warm-timing-build-cold-readonly-hit", () => Hit(Launch(cache, "cold", "readonly", timing), imported.GetProperty("CacheKey").GetString()!));
                foreach (string state in new[] { "cold", "warm" })
                    Check(state + "-workspace-change-rejected-without-write", () => {
                        string before = Snapshot(cache); var rejected = Launch(cache, state, "workspace");
                        Require(rejected.GetProperty("status").GetString() == "rejected" && rejected.GetProperty("Code").GetString() == "EngineCacheIncompatible", rejected.ToString());
                        Require(before == Snapshot(cache), "Rejected configuration changed cache assets.");
                    });
                string engine = first.GetProperty("EnginePath").GetString()!;
                using (var file = new FileStream(engine, FileMode.Open, FileAccess.ReadWrite))
                { file.Position = file.Length - 1; int last = file.ReadByte(); file.Position--; file.WriteByte((byte)(last ^ 1)); file.Flush(true); }
                foreach (string state in new[] { "cold", "warm" })
                    Check(state + "-corruption-rejected-without-write", () => {
                        string before = Snapshot(cache); var rejected = Launch(cache, state, "readonly");
                        Require(rejected.GetProperty("status").GetString() == "rejected" && rejected.GetProperty("Code").GetString() == "EngineCacheCorrupted", rejected.ToString());
                        Require(before == Snapshot(cache), "Read-only corruption check changed cache assets.");
                    });
                Check("warm-state-corruption-rebuild-cold-state-hit", () => {
                    var repaired = Launch(cache, "warm", "write");
                    Require(repaired.GetProperty("status").GetString() == "passed" && !repaired.GetProperty("CacheHit").GetBoolean(), repaired.ToString());
                    Hit(Launch(cache, "cold", "readonly"), key);
                });
                Check("repeated-real-rebuild-releases-owned-retired-assets", () => {
                    foreach (string state in new[] { "cold", "warm", "cold" })
                    {
                        var rebuilt = Launch(cache, state, "rebuild");
                        Require(rebuilt.GetProperty("status").GetString() == "passed" && !rebuilt.GetProperty("CacheHit").GetBoolean() &&
                            rebuilt.GetProperty("Reason").GetString() == "explicit-rebuild" && rebuilt.GetProperty("CacheKey").GetString() == key,
                            "Explicit rebuild did not preserve identity: " + rebuilt);
                        Require(!Directory.EnumerateDirectories(cache, "." + key + ".replaced-*").Any(), "Rebuild retained an owned old Engine.");
                    }
                });
                string currentEntry = Path.Combine(cache, key);
                string retiredEntry = Path.Combine(cache, "." + key + ".replaced-interrupted-publication-state");
                Directory.Move(currentEntry, retiredEntry);
                Directory.CreateDirectory(currentEntry);
                foreach (string file in Directory.EnumerateFiles(retiredEntry))
                    File.Copy(file, Path.Combine(currentEntry, Path.GetFileName(file)));
                Check("reconstructed-retirement-state-readonly-preserved", () => {
                    string before = Snapshot(cache);
                    Hit(Launch(cache, "warm", "readonly"), key);
                    Require(Directory.Exists(retiredEntry) && before == Snapshot(cache), "ReadOnly collected retirement assets.");
                });
                Check("reconstructed-retirement-state-collected-before-verified-hit", () => {
                    Hit(Launch(cache, "cold", "write"), key);
                    Require(!Directory.Exists(retiredEntry), "ReadWrite did not recover the owned retired Engine.");
                    Require(File.ReadAllText(Path.Combine(currentEntry, ".owner")) == key, "Published ownership marker was lost.");
                });
            }
            Save("passed"); return 0;
        }
        catch (Exception error) { Save("failed", error); Console.WriteLine(error); return 1; }
    }
}
