using System.Net.NetworkInformation;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Tools;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

// One invocation is one process, so a cold build and a verified hit can be
// attested independently while the surrounding runner disables networking.
internal static class OfflineConsumerChecks
{
    internal static int Run(string[] args)
    {
        if (args.Length != 6 || args[4] is not ("fp32" or "tf32") ||
            args[5] is not ("cold" or "hit" or "corrupt-readonly" or "repair" or "fingerprint-readonly"))
            throw new ArgumentException("--offline-worker <onnx> <cache> <fixtures> <report> <fp32|tf32> <cold|hit|corrupt-readonly|repair|fingerprint-readonly>");
        var options = new Yolo26EngineBuildOptions { CacheDirectory = args[1], Tf32 = args[4] == "tf32" };
        bool readOnly = args[5].EndsWith("readonly", StringComparison.Ordinal);
        if (readOnly) options.CachePolicy = EngineArtifactCachePolicy.ReadOnly;
        if (args[5] == "fingerprint-readonly") options.WorkspaceBytes = 268435456;
        string before = Snapshot(args[1]);
        var report = new Dictionary<string, object?> {
            ["schemaVersion"] = 1, ["recordedAtUtc"] = DateTimeOffset.UtcNow,
            ["status"] = "failed", ["mode"] = args[5], ["precision"] = args[4],
            ["processId"] = Environment.ProcessId,
            ["platform"] = System.Runtime.InteropServices.RuntimeInformation.OSDescription,
            ["runtime"] = System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription,
            ["networkInterfaces"] = NetworkInterface.GetAllNetworkInterfaces().Select(x => new {
                x.Name, type = x.NetworkInterfaceType.ToString(), addresses = x.GetIPProperties().UnicastAddresses.Select(a => a.Address.ToString()).ToArray() }).ToArray(),
            ["coreAssemblySha256"] = HashFile(typeof(TensorRtEngine).Assembly.Location),
            ["toolsAssemblySha256"] = HashFile(typeof(Yolo26EngineBuilder).Assembly.Location),
            ["onnxSha256"] = HashFile(args[0]), ["releaseGatesPromoted"] = false
        };
        int code = 1;
        try
        {
            var built = new Yolo26EngineBuilder().Build(args[0], options);
            report["cacheKey"] = built.CacheKey;
            report["cacheHit"] = built.Cache.CacheHit;
            report["cacheReason"] = built.Cache.Reason;
            report["engineSha256"] = built.Cache.EngineSha256;
            string entry = Path.GetDirectoryName(built.Cache.EnginePath)!;
            using var identity = JsonDocument.Parse(built.CanonicalIdentityJson);
            using var build = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(entry, "build-report.json")));
            report["identity"] = identity.RootElement.Clone();
            report["build"] = build.RootElement.Clone();
            if (readOnly) throw new InvalidOperationException("Expected cache rejection was not raised.");
            if (built.Cache.CacheHit != (args[5] == "hit")) throw new InvalidOperationException("Unexpected cold/hit/repair cache disposition.");
            if (args[5] == "repair" && built.Cache.Reason != "corrupt-entry-rebuilt")
                throw new InvalidOperationException("Corrupt cache was not explicitly rebuilt.");
            report["runtimeValidation"] = RuntimeChecks.Run(built, args[2], built.Contract.Task);
            report["retiredDirectories"] = Directory.GetDirectories(args[1], ".*.replaced-*", SearchOption.TopDirectoryOnly).Select(Path.GetFileName).ToArray();
            report["status"] = "passed";
            code = 0;
        }
        catch (EngineArtifactCacheException error) when (readOnly)
        {
            string expected = args[5] == "corrupt-readonly" ? "EngineCacheCorrupted" : "EngineCacheIncompatible";
            bool unchanged = Snapshot(args[1]) == before;
            report["diagnostic"] = new { stage = "EngineCacheValidation", error.Code, error.Message,
                expectedCode = expected, readOnlyCacheUnchanged = unchanged, containsInputPayload = false,
                nextAction = error.Code == "EngineCacheCorrupted"
                    ? "Restore intact matching cache assets or explicitly permit a verified rebuild."
                    : "Use a matching model, Profile, precision and runtime fingerprint, or rebuild for this configuration." };
            if (error.Code == expected && unchanged) { report["status"] = "passed"; code = 0; }
        }
        catch (Exception error) { report["failure"] = error.ToString(); }
        File.WriteAllText(args[3], JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine("Offline consumer " + args[4] + " " + args[5] + ": " + report["status"]);
        return code;
    }

    private static string Snapshot(string root)
    {
        if (!Directory.Exists(root)) return "absent";
        string[] entries = Directory.GetFiles(root, "*", SearchOption.AllDirectories).OrderBy(x => x, StringComparer.Ordinal)
            .Select(x => Path.GetRelativePath(root, x) + ":" + File.GetLastWriteTimeUtc(x).Ticks + ":" + HashFile(x)).ToArray();
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(string.Join("\n", entries))));
    }

    private static string HashFile(string path)
    {
        using var input = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(input)).ToLowerInvariant();
    }
}
