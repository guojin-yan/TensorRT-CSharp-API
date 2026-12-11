using System.Text.Json;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class ControlInputChecks
{
    internal static int Run(string[] args)
    {
        if (args.Length != 2) throw new ArgumentException("--controls <new-owned-work-root> <evidence-json>");
        string root = Path.GetFullPath(args[0]);
        if (Directory.Exists(root)) throw new IOException("Control work root must be new.");
        Directory.CreateDirectory(root); File.WriteAllText(Path.Combine(root, "owner.txt"), "Yolo26BuildSmokeRunner.ControlInputChecks");
        var records = new List<object>(); int gpuRuns = 0, rejected = 0;
        void Save(string status, Exception? failure = null) => File.WriteAllText(args[1], JsonSerializer.Serialize(new {
            schemaVersion = 1, recordedAtUtc = DateTimeOffset.UtcNow, status, scope = "Synthetic seven-task graph-declared control I/O, not official YOLO accuracy",
            gpuRuns, preflightRejections = rejected, records, failure = failure?.ToString(), officialModelAccuracyClaimed = false, canPromoteReleaseGate = false
        }, new JsonSerializerOptions { WriteIndented = true }));
        try
        {
            foreach (string task in new[] { "detect", "segment", "semantic", "depth", "classify", "pose", "obb" })
            {
                Console.WriteLine("Control graph " + task);
                bool sparse = task is "detect" or "segment" or "pose" or "obb";
                string onnx = Path.Combine(root, task + ".onnx"); File.WriteAllBytes(onnx, ControlInputFixture.Create(task));
                var buildOptions = new Yolo26EngineBuildOptions { CacheDirectory = Path.Combine(root, "cache-" + task), BuilderOptimizationLevel = 0 };
                var first = new Yolo26EngineBuilder().Build(onnx, buildOptions);
                var cached = new Yolo26EngineBuilder().Build(onnx, buildOptions);
                Require(!first.Cache.CacheHit && cached.Cache.CacheHit && first.CacheKey == cached.CacheKey, "Control cache miss/hit mismatch.");
                using var identity = JsonDocument.Parse(first.CanonicalIdentityJson);
                var controls = identity.RootElement.GetProperty("controls");
                Require(controls.GetArrayLength() == first.Contract.Inputs.Count - 1 && controls.EnumerateArray().Any(x => x.GetProperty("name").GetString() == "target_size"), "Control identity is incomplete.");
                var cases = new List<Yolo26RunOptions> { new(), new() { TargetHeight = 4, TargetWidth = 6 }, new() { TargetHeight = 12, TargetWidth = 16 } };
                if (sparse) { cases.Add(new() { ScoreThreshold = .75f, RequestedMaxDetections = 3 }); cases.Add(new() { ScoreThreshold = .99f, RequestedMaxDetections = 1 }); cases.Add(new() { RequestedMaxDetections = 1 }); }
                if (task == "segment") cases.Add(new() { MaskThreshold = .7f });
                if (task == "classify") { cases.Add(new() { TopK = 1 }); cases.Add(new() { TopK = 2 }); }
                using var session = new Yolo26Session(cached);
                using var memory = new CudaMemory(16 * 16 * 3); using var stream = new CudaStream();
                var invalid = new List<Yolo26RunOptions> { new() { TargetHeight = 3, TargetWidth = 6 }, new() { TargetHeight = 12, TargetWidth = 17 }, new() { TargetWidth = 8 } };
                if (sparse) invalid.AddRange(new[] { new Yolo26RunOptions { ScoreThreshold = float.NaN }, new() { ScoreThreshold = float.PositiveInfinity }, new() { ScoreThreshold = -1 }, new() { ScoreThreshold = 1.01f }, new() { RequestedMaxDetections = 0 }, new() { RequestedMaxDetections = 4 }, new() { TopK = 1 } });
                else invalid.Add(new() { ScoreThreshold = .25f });
                if (task == "segment") invalid.AddRange(new[] { new Yolo26RunOptions { MaskThreshold = float.NaN }, new() { MaskThreshold = -1 }, new() { MaskThreshold = 2 } });
                else invalid.Add(new() { MaskThreshold = .5f });
                if (task == "classify") invalid.AddRange(new[] { new Yolo26RunOptions { TopK = 0 }, new() { TopK = 4 } });
                foreach (var options in invalid)
                {
                    Reject(() => session.Run(Host(new byte[48], 4, 4), options));
                    Reject(() => session.Run(Device(memory, 4, 4), stream, options)); rejected += 2;
                }
                Require(session.GetOutputCallbackCounts().Count == 0, "Invalid control reached enqueue.");
                var casesEvidence = new List<object>();
                for (int i = 0; i < cases.Count; i++)
                {
                    int height = i % 3 == 0 ? 4 : i % 3 == 1 ? 8 : 16, width = i % 3 == 0 ? 4 : i % 3 == 1 ? 12 : 16;
                    const byte pixel = 32; byte[] pixels = Enumerable.Repeat(pixel, height * width * 3).ToArray();
                    memory.CopyFrom<byte>(pixels, pixels.Length);
                    var host = session.Run(Host(pixels, width, height), cases[i]); gpuRuns++;
                    Verify(host, task, cases[i], width, height, pixel);
                    var device = session.Run(Device(memory, width, height), stream, cases[i]); gpuRuns++;
                    Verify(device, task, cases[i], width, height, pixel);
                    // A previous result must remain independent after the next GPU run.
                    Verify(host, task, cases[i], width, height, pixel);
                    casesEvidence.Add(new { width, height, options = cases[i], hostAndDevice = "passed" });
                }
                session.Dispose(); Released(session);
                stream.Synchronize(); memory.CopyFrom<byte>(new byte[48], 48);
                records.Add(new { task, status = "passed", first.CacheKey, controlIdentity = controls.Clone(), cacheMissAndHit = true,
                    invalidBeforeEnqueue = invalid.Count * 2, cases = casesEvidence, outputsReleased = true, callerResourcesAlive = true });
                if (task == "detect")
                {
                    string variant = Path.Combine(root, "detect-profile-variant.onnx"); File.WriteAllBytes(variant, ControlInputFixture.Create(task, 14));
                    var different = new Yolo26EngineBuilder().Build(variant, buildOptions);
                    Require(different.CacheKey != first.CacheKey && !different.Cache.CacheHit, "target_size value Profile was omitted from cache identity.");
                    records.Add(new { check = "changed-target-value-profile-cache-identity", status = "passed", first = first.CacheKey, changed = different.CacheKey });
                }
                if (task == "segment")
                {
                    const long combined = 16 * 16 * 3 + 8 + 4 + 4 + 4;
                    byte[] pixels = Enumerable.Repeat((byte)32, 16 * 16 * 3).ToArray(); memory.CopyFrom<byte>(pixels, pixels.Length);
                    using (var exact = new Yolo26Session(cached, new() { MaxInputBytes = combined }))
                    {
                        Verify(exact.Run(Host(pixels, 16, 16)), task, new(), 16, 16, 32); gpuRuns++;
                        Verify(exact.Run(Device(memory, 16, 16), stream), task, new(), 16, 16, 32); gpuRuns++;
                    }
                    using (var small = new Yolo26Session(cached, new() { MaxInputBytes = combined - 1 }))
                    {
                        foreach (Action run in new Action[] { () => small.Run(Host(pixels, 16, 16)), () => small.Run(Device(memory, 16, 16), stream) })
                        {
                            var error = Reject(run); Require(error.Code == "ResourceLimitExceeded" && error.Message.Contains("requiredBytes=788") && error.Message.Contains("MaxInputBytes=787"), "Combined input budget diagnostics are incomplete."); rejected++;
                        }
                        Require(small.GetOutputCallbackCounts().Count == 0, "Combined budget rejection enqueued.");
                        Verify(small.Run(Host(Enumerable.Repeat((byte)32, 48).ToArray(), 4, 4)), task, new(), 4, 4, 32); gpuRuns++;
                    }
                    records.Add(new { check = "combined-image-and-four-control-input-budget", status = "passed", exactBytes = combined, refusedBytes = combined - 1, recovery = true });
                }
                Save("running");
            }
            foreach (string fault in new[] { "score", "count", "topk" })
            {
                string task = fault == "topk" ? "classify" : "detect";
                string onnx = Path.Combine(root, "violating-" + fault + ".onnx"); File.WriteAllBytes(onnx, ControlInputFixture.Create(task, violation: fault));
                var built = new Yolo26EngineBuilder().Build(onnx, new() { CacheDirectory = Path.Combine(root, "fault-cache-" + fault), BuilderOptimizationLevel = 0 });
                using var session = new Yolo26Session(built);
                var request = fault == "score" ? new Yolo26RunOptions { ScoreThreshold = .8f } : fault == "count" ? new() { RequestedMaxDetections = 1 } : new() { TopK = 1 };
                var input = Host(Enumerable.Repeat((byte)32, 48).ToArray(), 4, 4);
                var error = Reject(() => session.Run(input, request)); gpuRuns++;
                Require(error.Code == "OutputContractMismatch" && session.GetOutputCallbackCounts().Count != 0, "Graph violation was not rejected after GPU execution.");
                session.Run(input); gpuRuns++;
                records.Add(new { check = "effective-" + fault + "-result-violation-and-recovery", status = "passed", error.Code, error.Message, gpuExecuted = true, cpuFiltering = false, recovered = true });
            }
            Save("passed"); return 0;
        }
        catch (Exception error) { Console.WriteLine(error); Save("failed", error); return 1; }
    }

    private static void Verify(Yolo26Result result, string task, Yolo26RunOptions options, int width, int height, byte pixel)
    {
        Require(result.Width == width && result.Height == height, "Source result shape mismatch.");
        int area = (options.TargetHeight ?? 8) * (options.TargetWidth ?? 8);
        float delta = area / 65536f + pixel / 1000000f;
        if (result is Yolo26SemanticSegmentationResult semantic) { Require(semantic.ClassMap.ToArray().All(x => x == (area + pixel > 60 ? 1 : 0)), "target_size did not change semantic graph output."); return; }
        if (result is Yolo26DepthResult depth) { foreach (float x in depth.DepthMap.ToArray()) Near(x, area / 64f + pixel / 255f + 1); return; }
        if (result is Yolo26ClassificationResult classification)
        {
            Require(classification.Classes.Count == (options.TopK ?? 3), "top_k did not change active graph output count.");
            float[] baseline = { .5f, .3f, .1f };
            for (int i = 0; i < classification.Classes.Count; i++) { Require(classification.Classes[i].ClassId == i, "Classification ID mismatch."); Near(classification.Classes[i].Score, baseline[i] + delta); }
            return;
        }
        float[] scores = { .9f + delta, .7f + delta, .4f + delta };
        int count = scores.Take(options.RequestedMaxDetections ?? 3).Count(x => x > (options.ScoreThreshold ?? .25f));
        Yolo26Detection[] detections = result switch {
            Yolo26DetectionResult detection => detection.Detections.ToArray(), Yolo26InstanceSegmentationResult segment => segment.Instances.Select(x => x.Detection).ToArray(),
            Yolo26PoseResult pose => pose.Poses.Select(x => x.Detection).ToArray(), Yolo26ObbResult obb => obb.Boxes.Select(x => new Yolo26Detection(default, x.Score, x.ClassId)).ToArray(),
            _ => throw new InvalidOperationException("Unexpected synthetic task result.") };
        Require(detections.Length == count, "Score/requested count inputs did not control graph output.");
        for (int i = 0; i < count; i++) { Require(detections[i].ClassId == i, "Sparse class ID mismatch."); Near(detections[i].Score, scores[i]); }
        if (result is Yolo26InstanceSegmentationResult instances)
        {
            float[] probabilities = { .6f, .8f, .4f };
            for (int i = 0; i < count; i++) Require(instances.Instances[i].Mask.ToArray().All(x => x == (probabilities[i] > (options.MaskThreshold ?? .5f) ? 1 : 0)), "mask_threshold did not change binary graph output.");
        }
    }
    private static Yolo26Exception Reject(Action action) { try { action(); } catch (Yolo26Exception error) { return error; } throw new InvalidOperationException("Expected request rejection."); }
    private static void Near(float actual, float expected) => Require(Math.Abs(actual - expected) < .000002f, "Graph numeric output mismatch: " + actual + " expected " + expected);
    private static void Require(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
    private static Yolo26ImageInput Host(byte[] pixels, int width, int height) => new(pixels, width, height, width * 3, Yolo26PixelFormat.Rgb24);
    private static Yolo26DeviceImageInput Device(CudaMemory pixels, int width, int height) => new(pixels, width, height, Yolo26PixelFormat.Rgb24);
    private static void Released(Yolo26Session session)
    { foreach (var snapshot in session.GetOutputAllocationSnapshots().Values) Require(snapshot.LiveAllocationBytes == 0 && snapshot.LiveAllocationCount == 0 && snapshot.AllocationCount == snapshot.ReleaseCount && snapshot.InFlightCallbackCount == 0, "Owned output storage was not released."); }
}
