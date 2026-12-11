using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class BudgetDiagnosticChecks
{
    internal static int Run(string[] args)
    {
        if (args.Length != 3 || args[2] is not ("observe" or "strict"))
            throw new ArgumentException("--budget-diagnostics <new-owned-work-root> <report> <observe|strict>");
        string root = Path.GetFullPath(args[0]);
        if (Directory.Exists(root)) throw new IOException("Work root must be new.");
        Directory.CreateDirectory(root);
        File.WriteAllText(Path.Combine(root, "owner.txt"), "Yolo26BuildSmokeRunner.BudgetDiagnosticChecks");
        bool strict = args[2] == "strict";
        var records = new List<object>();
        var observations = new List<Observation>();
        void Save(string status, Exception? error = null) => File.WriteAllText(args[1], JsonSerializer.Serialize(new {
            schemaVersion = 1, recordedAtUtc = DateTimeOffset.UtcNow, status, strict,
            scope = "real synthetic UInt8 semantic graph; Tools preflight, Core Host/Device inputs, D2H payload and native alignment/growth allocation budgets",
            platform = System.Runtime.InteropServices.RuntimeInformation.OSDescription,
            processId = Environment.ProcessId, records, observations,
            missingByteDiagnostics = observations.Count(x => !x.ByteDiagnosticsComplete), failure = error?.ToString(),
            officialModelAccuracyClaimed = false, canPromoteReleaseGate = false
        }, new JsonSerializerOptions { WriteIndented = true }));
        var original = CultureInfo.CurrentCulture;
        try
        {
            // Diagnostic numbers must not depend on the deployment machine's locale.
            CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("ar-SA");
            string onnx = Path.Combine(root, "synthetic-semantic-budget.onnx");
            byte[] model = CacheInitializationFixture.Create(semantic: true);
            File.WriteAllBytes(onnx, model);
            var built = new Yolo26EngineBuilder().Build(onnx, new Yolo26EngineBuildOptions {
                CacheDirectory = Path.Combine(root, "engine-cache"), Fp16 = false, Tf32 = false });
            records.Add(new { check = "real-parser-builder", status = "passed", onnxSha256 = Hash(model), built.CacheKey, built.Cache.EngineSha256 });
            string detectPath = Path.Combine(root, "synthetic-detect-budget.onnx");
            File.WriteAllBytes(detectPath, CacheInitializationFixture.Create());
            var detect = new Yolo26EngineBuilder().Build(detectPath, new Yolo26EngineBuildOptions { CacheDirectory = Path.Combine(root, "detect-cache") });
            Observe("tools-constructor-reservation", () => {
                using var invalid = new Yolo26Session(detect, new Yolo26SessionOptions { MaxDeviceOutputBytes = 26184 });
            }, null, "reservedBytes=26184", "MaxDeviceOutputBytes=26184", "'boxes'");
            byte[] small = new byte[32 * 32 * 3], large = Enumerable.Repeat((byte)1, 128 * 128 * 3).ToArray();
            using var memory = new CudaMemory(large.Length);
            using var stream = new CudaStream();
            memory.CopyFrom<byte>(large, large.Length);
            using (var valid = new Yolo26Session(built, new Yolo26SessionOptions {
                MaxInputBytes = 49152, MaxHostResultBytes = 65536, MaxDeviceOutputBytes = 66560 }))
            {
                Map(valid.Run(Host(large, 128)), 128, 1);
                Map(valid.Run(Device(memory, 128), stream), 128, 1);
                valid.Dispose();
                Released(valid.GetOutputAllocationSnapshots());
                records.Add(new { check = "exact-input-host-and-estimated-device-boundaries", status = "passed",
                    inputBytes = 49152, hostBytes = 65536, deviceEstimateBytes = 66560 });
            }
            foreach ((string name, Yolo26SessionOptions options, string[] parts) in new[] {
                ("tools-input", new Yolo26SessionOptions { MaxInputBytes = 49151 }, new[] { "requiredBytes=49152", "MaxInputBytes=49151" }),
                ("tools-host-output", new Yolo26SessionOptions { MaxHostResultBytes = 65535 }, new[] { "outputPayloadBytes=65536", "MaxHostResultBytes=65535" }),
                ("tools-device-output", new Yolo26SessionOptions { MaxDeviceOutputBytes = 66559 }, new[] { "minimumDeviceBytes=66560", "MaxDeviceOutputBytes=66559" }) })
            {
                using var session = new Yolo26Session(built, options);
                Observe(name + "-host", () => session.Run(Host(large, 128)), "ResourceLimitExceeded", parts);
                Observe(name + "-device", () => session.Run(Device(memory, 128), stream), "ResourceLimitExceeded", parts);
                Require(session.GetOutputAllocationSnapshots().Count == 0 && session.GetOutputCallbackCounts().Count == 0,
                    "Tools preflight rejection reached GPU output allocation.");
                Map(session.Run(Host(small, 32)), 32, 0);
                session.Dispose(); Released(session.GetOutputAllocationSnapshots());
                BorrowedAlive(memory, stream, large);
                records.Add(new { check = name, status = "passed", rejectedBeforeEnqueue = true, smallerRunRecovered = true, ownedOutputsReleased = true });
            }
            using var logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
            using var runtime = new TensorRtRuntime(logger);
            using var engine = runtime.Deserialize(built.Cache.GetEngineBytes());
            var tensor = TensorRtHostTensor.FromArray("images", large, new TensorRtDims(new[] { 1, 128, 128, 3 }));
            using (var inputBound = new TensorRtDynamicOutputSession(engine, new TensorRtDynamicOutputSessionOptions(maxInputBytes: 49151)))
            {
                Observe("core-host-input", () => inputBound.Run(new[] { tensor }), null, "requiredBytes=49152", "MaxInputBytes=49151");
                Observe("core-device-input", () => inputBound.RunDevice(new[] { TensorRtDeviceTensor.FromMemory<byte>("images", memory, tensor.Shape) }, stream),
                    null, "requiredBytes=49152", "MaxInputBytes=49151");
                Require(inputBound.GetOutputCallbackCounts().Count == 0, "Core input budget rejection reached enqueue.");
                inputBound.Run(new[] { TensorRtHostTensor.FromArray("images", small, new TensorRtDims(new[] { 1, 32, 32, 3 })) });
                inputBound.Dispose(); Released(inputBound.GetOutputAllocationSnapshots());
            }
            using (var hostBound = new TensorRtDynamicOutputSession(engine, new TensorRtDynamicOutputSessionOptions(maxHostOutputBytes: 65535)))
            {
                Observe("core-host-output", () => hostBound.Run(new[] { tensor }), null, "requiredAtLeastBytes=65536", "MaxHostOutputBytes=65535");
                Require(hostBound.GetOutputCallbackCounts()["class_map"].Asynchronous > 0, "Core Host limit was not tested after real GPU completion.");
                hostBound.Dispose(); Released(hostBound.GetOutputAllocationSnapshots());
                records.Add(new { check = "core-d2h-budget-before-managed-result", status = "passed", realGpuCompleted = true, outputsReleased = true });
            }
            // Raw output bytes fit, but alignment padding makes the allocation fail.
            using (var deviceBound = new TensorRtDynamicOutputSession(engine, new TensorRtDynamicOutputSessionOptions(maxDeviceOutputBytes: 65536)))
            {
                Observe("core-native-alignment", () => deviceBound.Run(new[] { tensor }), null,
                    "requestedBytes=65536", "limitBytes=65536", "alignmentBytes=", "allocationBytes=", "liveBytes=0", "peakBytes=");
                Require(deviceBound.GetOutputAllocationSnapshots()["class_map"].AllocationCount == 0,
                    "Native alignment budget rejection allocated output memory.");
                deviceBound.Dispose(); Released(deviceBound.GetOutputAllocationSnapshots());
            }
            // Both final sizes fit alone; growth must also budget the old allocation.
            using (var growth = new Yolo26Session(built, new Yolo26SessionOptions { MaxDeviceOutputBytes = 66560 }))
            {
                Map(growth.Run(Host(small, 32)), 32, 0);
                var before = growth.GetOutputAllocationSnapshots()["class_map"];
                Observe("tools-native-growth", () => growth.Run(Device(memory, 128), stream), "ResourceLimitExceeded",
                    "requestedBytes=65536", "limitBytes=66560", "liveBytes=" + before.LiveAllocationBytes.ToString(CultureInfo.InvariantCulture), "peakBytes=");
                var after = growth.GetOutputAllocationSnapshots()["class_map"];
                Require(after.AllocationCount == before.AllocationCount && after.LiveAllocationBytes == before.LiveAllocationBytes,
                    "Rejected growth allocated or lost the previous output buffer.");
                growth.Dispose(); Released(growth.GetOutputAllocationSnapshots());
                BorrowedAlive(memory, stream, large);
                records.Add(new { check = "native-growth-includes-old-output", status = "passed", liveBefore = before.LiveAllocationBytes,
                    liveAfterRejectedGrowth = after.LiveAllocationBytes, outputsReleased = true });
            }
            if (strict)
            {
                Require(observations.All(x => x.ByteDiagnosticsComplete), "Expected/limit byte diagnostics are incomplete.");
                foreach (var observation in observations.Where(x => x.Name is "core-native-alignment" or "tools-native-growth"))
                {
                    var numbers = Regex.Matches(observation.Message, @"(requestedBytes|alignmentBytes|allocationBytes|liveBytes|peakBytes|limitBytes)=(\d+)")
                        .ToDictionary(x => x.Groups[1].Value, x => ulong.Parse(x.Groups[2].Value, CultureInfo.InvariantCulture));
                    Require(numbers["requestedBytes"] + numbers["alignmentBytes"] - 1 == numbers["allocationBytes"] &&
                        numbers["liveBytes"] + numbers["allocationBytes"] == numbers["peakBytes"] && numbers["peakBytes"] > numbers["limitBytes"],
                        "Native error byte arithmetic does not describe the rejected allocation peak.");
                }
            }
            Save("passed");
            return 0;
        }
        catch (Exception error) { Save("failed", error); Console.WriteLine(error); return 1; }
        finally { CultureInfo.CurrentCulture = original; }

        void Observe(string name, Action action, string? code, params string[] expected)
        {
            try { action(); }
            catch (Exception error)
            {
                if (code != null) Require(error is Yolo26Exception yolo && yolo.Code == code, "Unexpected error category: " + error);
                observations.Add(new Observation(name, error.GetType().FullName!, error is Yolo26Exception e ? e.Code : null,
                    error.Message, expected, expected.All(part => error.Message.Contains(part, StringComparison.Ordinal))));
                Save("running");
                return;
            }
            throw new InvalidOperationException("Expected a budget rejection: " + name);
        }
    }

    private sealed record Observation(string Name, string ExceptionType, string? Code, string Message, string[] RequiredMessageParts, bool ByteDiagnosticsComplete);
    private static Yolo26ImageInput Host(byte[] pixels, int size) => new(pixels, size, size, size * 3, Yolo26PixelFormat.Rgb24);
    private static Yolo26DeviceImageInput Device(CudaMemory pixels, int size) => new(pixels, size, size, Yolo26PixelFormat.Rgb24);
    private static void Map(Yolo26Result value, int size, int expected) => Require(value is Yolo26SemanticSegmentationResult result &&
        result.Width == size && result.Height == size && result.ClassMap.ToArray().All(x => x == expected), "GPU class map differs from the independent per-pixel expectation.");
    private static void BorrowedAlive(CudaMemory memory, CudaStream stream, byte[] expected)
    {
        var actual = new byte[expected.Length];
        memory.CopyTo<byte>(actual, actual.Length); stream.Synchronize();
        Require(actual.AsSpan().SequenceEqual(expected), "Budget rejection released or changed caller memory/Stream.");
    }
    private static void Released(IReadOnlyDictionary<string, TensorRtOutputAllocatorRuntimeSnapshot> snapshots) => Require(
        snapshots.Count == 1 && snapshots.Values.All(x => x.LiveAllocationCount == 0 && x.LiveAllocationBytes == 0 && x.AllocationCount == x.ReleaseCount && x.InFlightCallbackCount == 0),
        "Dispose did not release budget-test output allocations.");
    private static string Hash(byte[] value) => Convert.ToHexString(SHA256.HashData(value)).ToLowerInvariant();
    private static void Require(bool value, string message) { if (!value) throw new InvalidOperationException(message); }
}
