using System;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Defines ONNX build, reload, profile and diagnostic options.</summary>
public sealed class OnnxEngineBuildOptions
{
    /// <summary>Creates onnx engine build options from the supplied values.</summary>
    public OnnxEngineBuildOptions(
        TensorRtApiLine tensorRtLine,
        string onnxPath,
        string saveEnginePath,
        string loadEnginePath,
        bool fp16,
        bool int8,
        bool bf16,
        bool tf32,
        ulong workspaceBytes,
        string timingCacheFile,
        bool buildOnly,
        bool skipInference,
        bool dryRun,
        int batch,
        EngineBuildProfile shapeProfile,
        string exportReportPath,
        string evidenceSidecarPath,
        string profilingVerbosity,
        bool dumpLayerInfo,
        string exportLayerInfoPath,
        TrtexecLikeDeploymentOptions deploymentOptions,
        TrtexecLikeRuntimeOptions runtimeOptions,
        string normalizedCommandLine,
        string[] diagnostics,
        int iterations = 10,
        int warmUpMilliseconds = 200,
        int durationSeconds = 3,
        int streams = 1,
        bool useCudaGraph = false)
    {
        TensorRtLine = tensorRtLine;
        OnnxPath = onnxPath ?? string.Empty;
        SaveEnginePath = saveEnginePath ?? string.Empty;
        LoadEnginePath = loadEnginePath ?? string.Empty;
        Fp16 = fp16;
        Int8 = int8;
        Bf16 = bf16;
        Tf32 = tf32;
        WorkspaceBytes = workspaceBytes;
        TimingCacheFile = timingCacheFile ?? string.Empty;
        BuildOnly = buildOnly;
        SkipInference = skipInference;
        DryRun = dryRun;
        Batch = batch;
        ShapeProfile = shapeProfile ?? new EngineBuildProfile(Array.Empty<EngineBuildShape>(), Array.Empty<EngineBuildShape>(), Array.Empty<EngineBuildShape>());
        ExportReportPath = exportReportPath ?? string.Empty;
        EvidenceSidecarPath = evidenceSidecarPath ?? string.Empty;
        ProfilingVerbosity = profilingVerbosity ?? string.Empty;
        DumpLayerInfo = dumpLayerInfo;
        ExportLayerInfoPath = exportLayerInfoPath ?? string.Empty;
        DeploymentOptions = deploymentOptions ?? TrtexecLikeDeploymentOptions.Default;
        RuntimeOptions = runtimeOptions ?? TrtexecLikeRuntimeOptions.Default;
        NormalizedCommandLine = normalizedCommandLine ?? string.Empty;
        Diagnostics = diagnostics ?? Array.Empty<string>();
        if (iterations <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(iterations), "Benchmark iterations must be positive.");
        }
        if (warmUpMilliseconds < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(warmUpMilliseconds), "Benchmark warmup must be non-negative.");
        }
        if (durationSeconds < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(durationSeconds), "Benchmark duration must be non-negative.");
        }
        if (streams <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(streams), "Benchmark stream count must be positive.");
        }
        Iterations = iterations;
        WarmUpMilliseconds = warmUpMilliseconds;
        DurationSeconds = durationSeconds;
        Streams = streams;
        UseCudaGraph = useCudaGraph;
    }

    /// <summary>Gets tensor rt line.</summary>
    public TensorRtApiLine TensorRtLine { get; }

    /// <summary>Gets onnx path.</summary>
    public string OnnxPath { get; }

    /// <summary>Gets save engine path.</summary>
    public string SaveEnginePath { get; }

    /// <summary>Gets load engine path.</summary>
    public string LoadEnginePath { get; }

    /// <summary>Gets whether the general builder may select FP16 tactics; actual layer precision requires Inspector evidence.</summary>
    public bool Fp16 { get; }

    /// <summary>Gets whether INT8 tactics were requested; calibration requirements still apply.</summary>
    public bool Int8 { get; }

    /// <summary>Gets whether BF16 tactics were requested.</summary>
    public bool Bf16 { get; }

    /// <summary>Gets whether TF32 tactics are explicitly allowed.</summary>
    public bool Tf32 { get; }

    /// <summary>Gets the builder workspace limit in bytes.</summary>
    public ulong WorkspaceBytes { get; }

    /// <summary>Gets the optional timing-cache input path; this is separate from an engine cache.</summary>
    public string TimingCacheFile { get; }

    /// <summary>Gets build only.</summary>
    public bool BuildOnly { get; }

    /// <summary>Gets skip inference.</summary>
    public bool SkipInference { get; }

    /// <summary>Gets dry run.</summary>
    public bool DryRun { get; }

    /// <summary>Gets batch.</summary>
    public int Batch { get; }

    /// <summary>Gets shape profile.</summary>
    public EngineBuildProfile ShapeProfile { get; }

    /// <summary>Gets export report path.</summary>
    public string ExportReportPath { get; }

    /// <summary>Gets evidence sidecar path.</summary>
    public string EvidenceSidecarPath { get; }

    /// <summary>Gets profiling verbosity.</summary>
    public string ProfilingVerbosity { get; }

    /// <summary>Gets dump layer info.</summary>
    public bool DumpLayerInfo { get; }

    /// <summary>Gets export layer info path.</summary>
    public string ExportLayerInfoPath { get; }

    /// <summary>Gets deployment options.</summary>
    public TrtexecLikeDeploymentOptions DeploymentOptions { get; }

    /// <summary>Gets runtime options.</summary>
    public TrtexecLikeRuntimeOptions RuntimeOptions { get; }

    /// <summary>Gets normalized command line.</summary>
    public string NormalizedCommandLine { get; }

    /// <summary>Gets diagnostics.</summary>
    public string[] Diagnostics { get; }

    /// <summary>Gets iterations.</summary>
    public int Iterations { get; }

    /// <summary>Gets the requested warmup duration in milliseconds.</summary>
    public int WarmUpMilliseconds { get; }

    /// <summary>Gets the requested benchmark duration in seconds.</summary>
    public int DurationSeconds { get; }

    /// <summary>Gets streams.</summary>
    public int Streams { get; }

    /// <summary>Gets whether benchmark execution requests CUDA Graph capture.</summary>
    public bool UseCudaGraph { get; }

    /// <summary>Gets whether the build uses a caller-provided ONNX model.</summary>
    public bool UsesExternalOnnx => !string.IsNullOrWhiteSpace(OnnxPath);

    /// <summary>Gets whether the request reloads a serialized engine instead of building one.</summary>
    public bool LoadsExistingEngine => !string.IsNullOrWhiteSpace(LoadEnginePath);

    /// <summary>Converts parsed command options into a build request.</summary>
    public static OnnxEngineBuildOptions FromTrtexecLikeOptions(TrtexecLikeOptions options)
    {
        if (options == null)
        {
            throw new ArgumentNullException(nameof(options));
        }

        string[] diagnostics = CreateDiagnostics(options);

        return new OnnxEngineBuildOptions(
            options.TensorRtLine,
            options.OnnxPath,
            options.SaveEnginePath,
            options.LoadEnginePath,
            options.Fp16,
            options.Int8,
            options.Bf16,
            options.Tf32,
            options.WorkspaceBytes,
            options.TimingCacheFile,
            options.BuildOnly,
            options.SkipInference,
            options.DryRun,
            options.Batch,
            options.ShapeProfile,
            options.ExportReportPath,
            options.EvidenceSidecarPath,
            options.ProfilingVerbosity,
            options.DumpLayerInfo,
            options.ExportLayerInfoPath,
            options.DeploymentOptions,
            options.RuntimeOptions,
            options.ToArgumentLine(),
            diagnostics,
            options.Iterations,
            options.WarmUpMilliseconds,
            options.DurationSeconds,
            options.Streams,
            options.UseCudaGraph);
    }

    private static string[] CreateDiagnostics(TrtexecLikeOptions options)
    {
        System.Collections.Generic.List<string> diagnostics = new System.Collections.Generic.List<string>(options.Diagnostics);
        diagnostics.AddRange(options.DeploymentOptions.ToDiagnostics());
        diagnostics.AddRange(options.RuntimeOptions.ToDiagnostics());
        if (options.Plugins.Count > 0)
        {
            diagnostics.Add("Plugin library arguments are recorded for deployment diagnostics; this safe stage does not load plugin libraries.");
            diagnostics.Add("Plugins=" + string.Join(";", options.Plugins));
        }

        if (!string.IsNullOrWhiteSpace(options.TimingCacheFile))
        {
            diagnostics.Add("Timing cache input is imported into the typed TensorRT builder-config timing-cache owner during a real build.");
            diagnostics.Add("TimingCacheFile=" + options.TimingCacheFile);
        }

        if (!string.IsNullOrWhiteSpace(options.ProfilingVerbosity))
        {
            diagnostics.Add("ProfilingVerbosity=" + options.ProfilingVerbosity);
        }

        if (options.DumpLayerInfo || !string.IsNullOrWhiteSpace(options.ExportLayerInfoPath))
        {
            diagnostics.Add("Layer-info export arguments request copied TensorRT engine-inspector readback during a real build/load-engine path; dry-run and unavailable dependencies remain report-only.");
            if (!string.IsNullOrWhiteSpace(options.ExportLayerInfoPath))
            {
                diagnostics.Add("ExportLayerInfo=" + options.ExportLayerInfoPath);
            }
        }

        if (options.DumpProfile || options.SeparateProfileRun)
        {
            diagnostics.Add("Profiling run arguments are parsed; benchmark/profile execution remains separate from build-only conversion proof.");
        }

        bool parseOnlyAdvancedOptions =
            (options.DeploymentOptions.MinTiming.HasValue && options.TensorRtLine != TensorRtApiLine.TensorRt8) ||
            options.DeploymentOptions.Fp8 ||
            options.DeploymentOptions.Best ||
            options.DeploymentOptions.DumpRefit ||
            options.DeploymentOptions.AllowWeightStreaming ||
            !string.IsNullOrWhiteSpace(options.DeploymentOptions.MarkDebug) ||
            options.DeploymentOptions.DumpDebugTensors ||
            options.DeploymentOptions.VersionCompatible ||
            options.DeploymentOptions.ExcludeLeanRuntime ||
            options.DeploymentOptions.StripWeights ||
            options.DeploymentOptions.Refit ||
            options.DeploymentOptions.WeightStreamingBudget.IsSpecified ||
            options.DeploymentOptions.Safe ||
            options.DeploymentOptions.Consistency ||
            options.DeploymentOptions.BuilderCache ||
            options.DeploymentOptions.NoBuilderCache ||
            options.RuntimeOptions.InfStreams.HasValue;

        if (options.DeploymentOptions.MinTiming.HasValue ||
            options.DeploymentOptions.AvgTiming.HasValue ||
            parseOnlyAdvancedOptions)
        {
            if (options.DeploymentOptions.AvgTiming.HasValue)
            {
                diagnostics.Add("Average timing iterations are applied through TensorRtBuilderConfig and read back during a real build; the result remains builder-config evidence, not runtime proof.");
            }

            if (options.DeploymentOptions.MinTiming.HasValue)
            {
                diagnostics.Add(options.TensorRtLine == TensorRtApiLine.TensorRt8
                    ? "Minimum timing iterations use the TensorRT 8 legacy compatibility setter and are read back during a real build; TensorRT 10/11 keep this option parse-only."
                    : "Minimum timing iterations remain parse-only on TensorRT 10/11 because the legacy minimum setter is not available on those API lines.");
            }

            if (parseOnlyAdvancedOptions)
            {
                diagnostics.Add("TrtexecAlignmentStatus=parse-only for remaining advanced precision, debug tensor, safety/consistency, and builder-cache controls; engine packaging, refit, weight streaming, and runtime controls are classified individually from versioned set/readback evidence.");
            }
        }

        if (!string.IsNullOrWhiteSpace(options.EvidenceSidecarPath))
        {
            diagnostics.Add("Evidence sidecar argument is recorded for model asset diagnostics; build reports cannot claim package-consumer-runtime.");
            diagnostics.Add("EvidenceSidecar=" + options.EvidenceSidecarPath);
        }

        return diagnostics.ToArray();
    }
}
