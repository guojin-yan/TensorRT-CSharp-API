using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using JYPPX.TensorRtSharp.Tools;

const string identity = "{\"fixture\":\"cross-process-cache-mechanics\",\"synthetic\":true}";
string key = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(identity))).ToLowerInvariant();
if (args.Length >= 2 && args[0] == "--worker")
{
    var cache = new EngineArtifactCache(args[1], TimeSpan.FromSeconds(30));
    var result = cache.GetOrBuild(key, directory => {
        File.AppendAllText(Path.Combine(args[1], "build-count.txt"), "build\n");
        File.WriteAllText(Path.Combine(directory, "model.engine"), "partial");
        if (args.Length == 3 && args[2] == "crash") Environment.Exit(19);
        Thread.Sleep(300);
        File.WriteAllText(Path.Combine(directory, "model.engine"), "synthetic-cache-fixture");
        File.WriteAllText(Path.Combine(directory, "identity.json"), identity, new UTF8Encoding(false));
        File.WriteAllText(Path.Combine(directory, "build-report.json"), "{\"synthetic\":true}");
    });
    Console.WriteLine(result.CacheHit ? "hit" : "built");
    return 0;
}
if (args.Length != 2) throw new ArgumentException("Usage: <owned-test-root> <evidence-json>");
string root = Path.GetFullPath(args[0]);
if (Directory.Exists(root)) throw new InvalidOperationException("Test cache root must be new.");
Directory.CreateDirectory(root);
string assembly = typeof(Program).Assembly.Location;
Process Start(string directory, bool crash = false)
{
    var start = new ProcessStartInfo("dotnet") { UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true, CreateNoWindow = true };
    start.ArgumentList.Add(assembly);
    start.ArgumentList.Add("--worker");
    start.ArgumentList.Add(directory);
    if (crash) start.ArgumentList.Add("crash");
    return Process.Start(start)!;
}
bool passed = true;
string concurrent = Path.Combine(root, "concurrent");
var workers = Enumerable.Range(0, 4).Select(_ => Start(concurrent)).ToArray();
var outcomes = new List<object>();
foreach (var worker in workers)
{
    using (worker)
    {
        string output = await worker.StandardOutput.ReadToEndAsync();
        string error = await worker.StandardError.ReadToEndAsync();
        await worker.WaitForExitAsync();
        passed &= worker.ExitCode == 0;
        outcomes.Add(new { worker.ExitCode, output = output.Trim(), error = error.Trim() });
    }
}
int count = File.ReadAllLines(Path.Combine(concurrent, "build-count.txt")).Length;
passed &= count == 1;
string interrupted = Path.Combine(root, "interrupted");
int crashExit;
using (var crash = Start(interrupted, true)) { await crash.WaitForExitAsync(); crashExit = crash.ExitCode; }
int recoveredExit;
using (var recovered = Start(interrupted)) { await recovered.WaitForExitAsync(); recoveredExit = recovered.ExitCode; }
bool recoveredComplete = File.Exists(Path.Combine(interrupted, key, "complete.sha256"));
bool residualStaging = Directory.EnumerateDirectories(interrupted, "." + key + ".build-*").Any();
passed &= crashExit == 19 && recoveredExit == 0 && recoveredComplete && !residualStaging;
File.WriteAllText(args[1], JsonSerializer.Serialize(new { status = passed ? "passed" : "failed", syntheticCachePayload = true,
    realTensorRtEngineEvidence = false, workerCount = 4, buildCount = count, workers = outcomes,
    interruptedBuild = new { crashExit, recoveredExit, recoveredComplete, residualStaging }, canPromoteReleaseGate = false }, new JsonSerializerOptions { WriteIndented = true }));
Console.WriteLine(passed ? "Cross-process cache mechanics passed." : "Cross-process cache mechanics failed.");
return passed ? 0 : 1;
