using System.Diagnostics;
using System.Linq.Expressions;
using System.Reflection;
using System.Text.Json;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp.Tools;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class PerformanceMatrix
{
    private delegate Yolo26Result Materializer(Yolo26ModelContract contract,
        IReadOnlyDictionary<string, TensorRtHostTensor> outputs, int width, int height, Stopwatch elapsed);

    internal static int Run(string[] args)
    {
        if (args.Length != 5)
            throw new ArgumentException("--performance-matrix <onnx-root> <fp32-cache> <fp16-cache> <profile-fixtures> <report>");
        var records = new List<object>();
        try
        {
            foreach (bool half in new[] { false, true })
                foreach (string task in new[] { "detect", "classify", "semantic", "depth", "pose", "obb", "segment" })
                {
                    string precision = half ? "mixed-fp16" : "fp32-no-tf32";
                    Console.WriteLine("Performance matrix " + task + " " + precision);
                    var built = new Yolo26EngineBuilder().Build(Path.Combine(args[0], task + ".e2e.onnx"),
                        new Yolo26EngineBuildOptions { CacheDirectory = Path.Combine(half ? args[2] : args[1], task),
                            CachePolicy = EngineArtifactCachePolicy.ReadOnly, Fp16 = half });
                    if (!built.Cache.CacheHit) throw new InvalidOperationException("The performance matrix requires previously verified engines.");
                    using var fixture = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(args[3], task + ".01.opt.json")));
                    JsonElement image = fixture.RootElement.GetProperty("images");
                    int height = image.GetProperty("shape")[1].GetInt32(), width = image.GetProperty("shape")[2].GetInt32();
                    byte[] pixels = File.ReadAllBytes(Path.Combine(args[3], image.GetProperty("file").GetString()!));
                    object reference;
                    using (var session = new Yolo26Session(built))
                        reference = RuntimeChecks.Validate(session.Run(new Yolo26ImageInput(pixels, width, height, width * 3,
                            Yolo26PixelFormat.Rgb24)), fixture.RootElement, args[3], half);
                    using var logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
                    using var runtime = new TensorRtRuntime(logger);
                    using var engine = runtime.Deserialize(built.Cache.GetEngineBytes());
                    using var identity = JsonDocument.Parse(built.CanonicalIdentityJson);
                    object materialization = MeasureMaterialization(engine, built.Contract, pixels, width, height,
                        fixture.RootElement, args[3], half);
                    object timing = RuntimeSoak.Measure(engine, 256, false, fixture.RootElement, args[3], built.Cache.EngineSha256,
                        task, 134217728);
                    records.Add(new { task, precision, built.CacheKey, built.Cache.EngineSha256,
                        identity = identity.RootElement.Clone(), inputShape = new[] { 1, height, width, 3 }, reference, materialization, timing });
                    Save("running");
                }
            Save("passed");
            return 0;
        }
        catch (Exception error) { Save("failed", error); Console.WriteLine(error); return 1; }
        void Save(string status, Exception? failure = null) => File.WriteAllText(args[4], JsonSerializer.Serialize(new {
            schemaVersion = 1, status, recordedAtUtc = DateTimeOffset.UtcNow, warmup = 32, iterations = 256,
            scope = "Seven tasks, FP32 and explicit mixed FP16, fixed opt image, reusable explicit buffers and CUDA Events",
            environment = new { os = System.Runtime.InteropServices.RuntimeInformation.OSDescription,
                gpu = CudaDevice.GetInfo(CudaDevice.Current).Name, cudaRuntime = CudaDevice.RuntimeVersion, cudaDriver = CudaDevice.DriverVersion },
            records, failure = failure?.ToString(),
            resultPackagingTimingBoundary = "A test-only delegate measures the actual internal Materialize method on independently owned typed outputs from a completed GPU run; explicit-buffer host timing includes pinned readback/byte validation, and public Run timing is separately recorded.",
            performanceComparisonClaim = "Measurements only; no cross-configuration speedup or real-time guarantee.",
            releaseGatesPromoted = false }, new JsonSerializerOptions { WriteIndented = true }));
    }

    private static object MeasureMaterialization(TensorRtEngine engine, Yolo26ModelContract contract, byte[] pixels,
        int width, int height, JsonElement fixture, string fixtures, bool fp16)
    {
        IReadOnlyDictionary<string, TensorRtHostTensor> outputs;
        using (var session = new TensorRtDynamicOutputSession(engine))
            outputs = session.Run(new[] { TensorRtHostTensor.FromArray("images", pixels,
                new TensorRtDims(new[] { 1, height, width, 3 })) });
        var method = typeof(Yolo26Session).GetMethod("Materialize", BindingFlags.NonPublic | BindingFlags.Static)!;
        var targetParameters = method.GetParameters();
        if (targetParameters.Length != 6 || !targetParameters[5].HasDefaultValue || targetParameters[5].DefaultValue != null)
            throw new InvalidOperationException("Expected the current Materialize method with optional effective controls.");
        var parameters = typeof(Materializer).GetMethod("Invoke")!.GetParameters()
            .Select(parameter => Expression.Parameter(parameter.ParameterType, parameter.Name)).ToArray();
        // Compile the adapter before measurement; null selects contract defaults for these official graphs.
        var materialize = Expression.Lambda<Materializer>(Expression.Call(method,
            parameters.Cast<Expression>().Append(Expression.Constant(null, targetParameters[5].ParameterType))), parameters).Compile();
        var retained = materialize(contract, outputs, width, height, Stopwatch.StartNew());
        object reference = RuntimeChecks.Validate(retained, fixture, fixtures, fp16);
        string retainedHash = RuntimeChecks.Snapshot(retained);
        for (int i = 0; i < 32; i++) materialize(contract, outputs, width, height, Stopwatch.StartNew());
        var histogram = new BoundedLatencyHistogram();
        double[] samples = new double[256];
        long allocated = GC.GetAllocatedBytesForCurrentThread();
        Yolo26Result? last = null;
        for (int i = 0; i < samples.Length; i++)
        {
            var watch = Stopwatch.StartNew();
            long begin = Stopwatch.GetTimestamp();
            last = materialize(contract, outputs, width, height, watch);
            samples[i] = Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
            histogram.Add(samples[i]);
        }
        allocated = GC.GetAllocatedBytesForCurrentThread() - allocated;
        if (last == null || RuntimeChecks.Snapshot(last) != retainedHash || RuntimeChecks.Snapshot(retained) != retainedHash)
            throw new InvalidOperationException("CPU result materialization changed validated outputs or a retained result.");
        Array.Sort(samples);
        var quantiles = new[] { .5, .9, .95, .99 }.Select(probability => {
            double exact = samples[(int)Math.Ceiling(probability * samples.Length) - 1];
            var bucket = histogram.Quantile(probability);
            if (exact < bucket.LowerMilliseconds || exact > bucket.UpperMilliseconds)
                throw new InvalidOperationException("Materialization histogram missed an exact quantile.");
            return new { probability, exactMilliseconds = exact, bucket };
        }).ToArray();
        return new { name = "resultMaterializationHostMilliseconds", status = "passed", warmup = 32,
            iterations = samples.Length, meanMilliseconds = histogram.MeanMilliseconds,
            maximumMilliseconds = histogram.MaximumMilliseconds, quantiles, managedAllocatedBytes = allocated,
            reference, source = "test-only delegate to internal Yolo26Session.Materialize",
            realGpuOutputsCapturedBeforeMeasurement = true, coreSessionDisposedBeforeCpuMeasurement = true,
            publicApiAddedForBenchmark = false, retainedResultIndependent = true };
    }
}
