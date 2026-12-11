using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using JYPPX.TensorRtSharp.Tools;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class TimingEnvironmentChecks
{
    internal static int Run(string[] args)
    {
        if (args.Length != 4) throw new ArgumentException("--timing-environment-rejection <onnx> <cache-root> <source-engine-entry> <report>");
        string? setting = Environment.GetEnvironmentVariable("NVIDIA_TF32_OVERRIDE");
        if (setting != "0") throw new InvalidOperationException("Start a fresh process with NVIDIA_TF32_OVERRIDE=0 for this negative fixture.");
        string timing = Path.Combine(args[2], "timing.cache");
        string before = Snapshot(args[1]);
        using var identity = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(args[2], "identity.json")));
        var sourceSetting = identity.RootElement.GetProperty("environment").GetProperty("precisionPolicy").GetProperty("nvidiaTf32Override");
        if (sourceSetting.ValueKind != JsonValueKind.Null) throw new InvalidOperationException("The source timing cache must use the unset override baseline.");
        try
        {
            new Yolo26EngineBuilder().Build(args[0], new Yolo26EngineBuildOptions {
                CacheDirectory = args[1], CachePolicy = EngineArtifactCachePolicy.ReadOnly, Tf32 = true,
                TimingCacheInputPath = timing, TimingCacheInputSha256 = Hash(timing) });
        }
        catch (EngineArtifactCacheException error) when (error.Code == "EngineCacheIncompatible" &&
            error.Message.Contains("Timing cache environment/hash mismatch", StringComparison.Ordinal))
        {
            bool unchanged = Snapshot(args[1]) == before;
            File.WriteAllText(args[3], JsonSerializer.Serialize(new {
                schemaVersion = 1, status = unchanged ? "passed" : "failed", stage = "TimingCacheValidation",
                sourceOverride = (string?)null, requestedOverride = setting, error.Code, error.Message,
                cacheUnchanged = unchanged, timingSha256 = Hash(timing),
                sourceIdentity = identity.RootElement.Clone(), freshProcessId = Environment.ProcessId,
                containsInputPayload = false, precisionQualification = false,
                nextAction = "Use a Timing Cache matching this process precision policy, or build a fresh cache.",
                releaseGatesPromoted = false }, new JsonSerializerOptions { WriteIndented = true }));
            return unchanged ? 0 : 1;
        }
        throw new InvalidOperationException("A timing cache from a different NVIDIA TF32 override was accepted.");
    }

    private static string Snapshot(string root)
    {
        string[] files = Directory.GetFiles(root, "*", SearchOption.AllDirectories).OrderBy(x => x, StringComparer.Ordinal)
            .Select(x => Path.GetRelativePath(root, x) + ":" + File.GetLastWriteTimeUtc(x).Ticks + ":" + Hash(x)).ToArray();
        string[] directories = Directory.GetDirectories(root, "*", SearchOption.AllDirectories).OrderBy(x => x, StringComparer.Ordinal)
            .Select(x => Path.GetRelativePath(root, x)).ToArray();
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(string.Join("\n", files.Concat(directories)))));
    }

    private static string Hash(string path)
    {
        using var file = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(file)).ToLowerInvariant();
    }
}
