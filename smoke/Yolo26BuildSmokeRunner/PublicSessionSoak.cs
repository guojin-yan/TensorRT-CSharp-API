using System.Diagnostics;
using System.Text.Json;
using JYPPX.TensorRtSharp.Tools;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class PublicSessionSoak
{
    internal static int Run(string[] args)
    {
        if (args.Length != 6) throw new ArgumentException("Usage: --public-soak <onnx-root> <cache-root> <raw-fixtures> <task> <report> <iterations>");
        string task = args[3], fixtures = args[2], reportPath = Path.GetFullPath(args[4]);
        int iterations = int.Parse(args[5], System.Globalization.CultureInfo.InvariantCulture);
        if (iterations < 1000 || iterations > 100000) throw new ArgumentOutOfRangeException(nameof(iterations));
        string[] paths = Directory.GetFiles(fixtures, task + ".*.json").OrderBy(x => x, StringComparer.Ordinal).ToArray();
        if (paths.Length < 5) throw new ArgumentException("The frozen min/opt/max/return-min/zero fixture matrix is required.");
        var cases = paths.Select(path => {
            using var document = JsonDocument.Parse(File.ReadAllText(path));
            var data = document.RootElement.Clone(); var input = data.GetProperty("images");
            int height = input.GetProperty("shape")[1].GetInt32(), width = input.GetProperty("shape")[2].GetInt32();
            return (Name: Path.GetFileName(path), Data: data, Image: new Yolo26ImageInput(
                File.ReadAllBytes(Path.Combine(fixtures, input.GetProperty("file").GetString()!)), width, height, width * 3, Yolo26PixelFormat.Rgb24));
        }).ToArray();
        string copiedModel = Path.Combine(Path.GetFullPath(args[1]), ".public-soak-owned-" + Guid.NewGuid().ToString("N") + ".onnx");
        Yolo26EngineBuildResult built;
        try
        {
            File.Copy(Path.Combine(args[0], task + ".e2e.onnx"), copiedModel);
            built = new Yolo26EngineBuilder().Build(copiedModel,
                new Yolo26EngineBuildOptions { CacheDirectory = Path.Combine(args[1], task), CachePolicy = EngineArtifactCachePolicy.ReadOnly });
        }
        finally
        {
            if (File.Exists(copiedModel))
            {
                if (new FileInfo(copiedModel).LinkTarget != null) throw new InvalidOperationException("Owned soak model unexpectedly became a link.");
                File.Delete(copiedModel);
            }
        }
        string immutableSummary = JsonSerializer.Serialize(new { built.CacheKey, built.Contract.Sha256, built.Cache.EngineSha256 });
        bool fp16 = built.CanonicalIdentityJson.Contains("mixed-fp16", StringComparison.Ordinal);
        var session = new Yolo26Session(built);
        var latency = new BoundedLatencyHistogram();
        double[] samples = new double[iterations];
        string[] hashes = new string[cases.Length];
        var referenceChecks = new List<object>();
        long allocated = 0, peakLiveBytes = 0;
        ulong allocationEvents = 0;
        int completed = 0;
        bool passed = false;
        string? failure = null;
        object? released = null;
        long initialWorkingSet = Process.GetCurrentProcess().WorkingSet64;
        try
        {
            for (int i = 0; i < cases.Length; i++)
            {
                var result = session.Run(cases[i].Image);
                referenceChecks.Add(new { fixture=cases[i].Name, validation=RuntimeChecks.Validate(result, cases[i].Data, fixtures, fp16) });
                hashes[i] = RuntimeChecks.Snapshot(result);
            }
            for (int i = 0; i < 32; i++) session.Run(cases[i % cases.Length].Image);
            var warm = session.GetOutputAllocationSnapshots();
            ulong warmAllocations = warm.Values.Aggregate(0UL, (sum, item) => checked(sum + item.AllocationCount));
            Yolo26Result? previous = null;
            string previousHash = "";
            for (int i = 0; i < iterations; i++)
            {
                int index = i % cases.Length;
                long bytes = GC.GetAllocatedBytesForCurrentThread(), start = Stopwatch.GetTimestamp();
                var result = session.Run(cases[index].Image);
                double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                allocated += GC.GetAllocatedBytesForCurrentThread() - bytes;
                samples[i] = elapsed; latency.Add(elapsed);
                Require(RuntimeChecks.Snapshot(result) == hashes[index], "Steady output changed from the independently checked reference call.");
                if (previous != null) Require(RuntimeChecks.Snapshot(previous) == previousHash, "A later Run changed a retained result.");
                previous = result; previousHash = hashes[index];
                var snapshots = session.GetOutputAllocationSnapshots();
                long live = snapshots.Values.Sum(x => checked((long)x.LiveAllocationBytes));
                peakLiveBytes = Math.Max(peakLiveBytes, live);
                Require(live <= 536870912, "Live output bytes exceeded the configured budget.");
                allocationEvents = snapshots.Values.Aggregate(0UL, (sum, item) => checked(sum + item.AllocationCount));
                Require(allocationEvents == warmAllocations, "Steady min/opt/max switching allocated another native output buffer.");
                completed++;
                if (completed % 100 == 0) Console.WriteLine(task + " public Run " + completed + "/" + iterations + " " + immutableSummary);
            }
            session.Dispose();
            Require(previous != null && RuntimeChecks.Snapshot(previous) == previousHash, "Dispose invalidated the retained final result.");
            released = session.GetOutputAllocationSnapshots();
            Require(session.GetOutputAllocationSnapshots().Values.All(x => x.LiveAllocationBytes == 0 && x.LiveAllocationCount == 0), "Dispose leaked owned output allocations.");
            passed = true;
        }
        catch (Exception error) { failure = error.ToString(); }
        finally { session.Dispose(); }
        Array.Sort(samples, 0, completed);
        var quantiles = completed == 0 ? Array.Empty<object>() : new[] { .50, .90, .95, .99 }.Select(probability => {
            double exact = samples[Math.Max(0, (int)Math.Ceiling(completed * probability) - 1)];
            var interval = latency.Quantile(probability);
            Require(exact >= interval.LowerMilliseconds && exact <= interval.UpperMilliseconds, "Offline nearest-rank quantile lies outside its online bucket.");
            return (object)new { probability, exactMilliseconds=exact, interval };
        }).ToArray();
        Directory.CreateDirectory(Path.GetDirectoryName(reportPath)!);
        File.WriteAllText(reportPath, JsonSerializer.Serialize(new {
            schemaVersion=1, recordedAtUtc=DateTimeOffset.UtcNow, status=passed ? "passed" : "failed", task, iterations, completed,
            warmup=32, shapeSequence=cases.Select(x => new { fixture=x.Name, shape=new[] { x.Image.Height,x.Image.Width } }),
            publicSynchronousRun=true, referenceChecks, built.CacheKey, built.Cache.EngineSha256,
            canonicalIdentity=built.CanonicalIdentityJson, hostRunMeanMilliseconds=latency.MeanMilliseconds,
            hostRunMaximumMilliseconds=latency.MaximumMilliseconds, quantiles, histogramBuckets=latency.BucketCount,
            managedBytesInRun=allocated, peakLiveOutputBytes=peakLiveBytes, nativeOutputAllocationEvents=allocationEvents,
            loadedModelFileRemovedBeforeSession=!File.Exists(copiedModel), repeatedSummaryExports=completed / 100,
            releasedOutputSnapshots=released, allocatorCallbacks=session.GetOutputCallbackCounts(),
            retainedResultsIndependent=passed, initialWorkingSetBytes=initialWorkingSet,
            finalWorkingSetBytes=Process.GetCurrentProcess().WorkingSet64,
            counterScope="Native output allocators only; vendor Context/Engine allocations are not included. Host timing covers public Run including readback/materialization; per-stage CUDA events are in the separate explicit-buffer soak.",
            failure, releaseGatesPromoted=false }, new JsonSerializerOptions { WriteIndented=true }));
        return passed ? 0 : 1;
    }

    private static void Require(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
}
