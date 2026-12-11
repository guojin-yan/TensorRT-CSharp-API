using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Contains parsed command options for TensorRT build and explicit inference.</summary>
public sealed class TrtexecLikeOptions
{
    /// <summary>Creates trtexec like options from the supplied values.</summary>
    public TrtexecLikeOptions(
        TensorRtApiLine tensorRtLine,
        string onnxPath,
        string saveEnginePath,
        string loadEnginePath,
        bool explicitBatch,
        bool fp16,
        bool int8,
        bool bf16,
        bool tf32,
        ulong workspaceBytes,
        string timingCacheFile,
        IReadOnlyList<string> plugins,
        string profilingVerbosity,
        bool dumpLayerInfo,
        string exportLayerInfoPath,
        bool dumpProfile,
        bool separateProfileRun,
        bool buildOnly,
        bool skipInference,
        bool dryRun,
        int iterations,
        int warmUpMilliseconds,
        int durationSeconds,
        int streams,
        bool useCudaGraph,
        int batch,
        EngineBuildProfile shapeProfile,
        string exportReportPath,
        string evidenceSidecarPath,
        TrtexecLikeDeploymentOptions deploymentOptions,
        TrtexecLikeRuntimeOptions runtimeOptions,
        IReadOnlyList<string> diagnostics)
    {
        TensorRtLine = tensorRtLine;
        OnnxPath = onnxPath ?? string.Empty;
        SaveEnginePath = saveEnginePath ?? string.Empty;
        LoadEnginePath = loadEnginePath ?? string.Empty;
        ExplicitBatch = explicitBatch;
        Fp16 = fp16;
        Int8 = int8;
        Bf16 = bf16;
        Tf32 = tf32;
        WorkspaceBytes = workspaceBytes;
        TimingCacheFile = timingCacheFile ?? string.Empty;
        Plugins = plugins ?? Array.Empty<string>();
        ProfilingVerbosity = profilingVerbosity ?? string.Empty;
        DumpLayerInfo = dumpLayerInfo;
        ExportLayerInfoPath = exportLayerInfoPath ?? string.Empty;
        DumpProfile = dumpProfile;
        SeparateProfileRun = separateProfileRun;
        BuildOnly = buildOnly;
        SkipInference = skipInference;
        DryRun = dryRun;
        Iterations = iterations;
        WarmUpMilliseconds = warmUpMilliseconds;
        DurationSeconds = durationSeconds;
        Streams = streams;
        UseCudaGraph = useCudaGraph;
        Batch = batch;
        ShapeProfile = shapeProfile ?? new EngineBuildProfile(Array.Empty<EngineBuildShape>(), Array.Empty<EngineBuildShape>(), Array.Empty<EngineBuildShape>());
        ExportReportPath = exportReportPath ?? string.Empty;
        EvidenceSidecarPath = evidenceSidecarPath ?? string.Empty;
        DeploymentOptions = deploymentOptions ?? TrtexecLikeDeploymentOptions.Default;
        RuntimeOptions = runtimeOptions ?? TrtexecLikeRuntimeOptions.Default;
        Diagnostics = diagnostics ?? Array.Empty<string>();
    }

    /// <summary>Gets tensor rt line.</summary>
    public TensorRtApiLine TensorRtLine { get; }

    /// <summary>Gets onnx path.</summary>
    public string OnnxPath { get; }

    /// <summary>Gets save engine path.</summary>
    public string SaveEnginePath { get; }

    /// <summary>Gets load engine path.</summary>
    public string LoadEnginePath { get; }

    /// <summary>Gets explicit batch.</summary>
    public bool ExplicitBatch { get; }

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

    /// <summary>Gets plugins.</summary>
    public IReadOnlyList<string> Plugins { get; }

    /// <summary>Gets profiling verbosity.</summary>
    public string ProfilingVerbosity { get; }

    /// <summary>Gets dump layer info.</summary>
    public bool DumpLayerInfo { get; }

    /// <summary>Gets export layer info path.</summary>
    public string ExportLayerInfoPath { get; }

    /// <summary>Gets dump profile.</summary>
    public bool DumpProfile { get; }

    /// <summary>Gets separate profile run.</summary>
    public bool SeparateProfileRun { get; }

    /// <summary>Gets build only.</summary>
    public bool BuildOnly { get; }

    /// <summary>Gets skip inference.</summary>
    public bool SkipInference { get; }

    /// <summary>Gets dry run.</summary>
    public bool DryRun { get; }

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

    /// <summary>Gets batch.</summary>
    public int Batch { get; }

    /// <summary>Gets shape profile.</summary>
    public EngineBuildProfile ShapeProfile { get; }

    /// <summary>Gets export report path.</summary>
    public string ExportReportPath { get; }

    /// <summary>Gets evidence sidecar path.</summary>
    public string EvidenceSidecarPath { get; }

    /// <summary>Gets deployment options.</summary>
    public TrtexecLikeDeploymentOptions DeploymentOptions { get; }

    /// <summary>Gets runtime options.</summary>
    public TrtexecLikeRuntimeOptions RuntimeOptions { get; }

    /// <summary>Gets diagnostics.</summary>
    public IReadOnlyList<string> Diagnostics { get; }

    /// <summary>Gets whether the build uses a caller-provided ONNX model.</summary>
    public bool UsesExternalOnnx => !string.IsNullOrWhiteSpace(OnnxPath);

    /// <summary>Gets whether the request reloads a serialized engine instead of building one.</summary>
    public bool LoadsExistingEngine => !string.IsNullOrWhiteSpace(LoadEnginePath);

    /// <summary>Formats the configured deployment controls as one argument line.</summary>
    public string ToArgumentLine()
    {
        List<string> args = new List<string>();
        Add(args, "--tensor-rt-line", ((int)TensorRtLine).ToString(CultureInfo.InvariantCulture));
        Add(args, "--onnx", OnnxPath);
        Add(args, "--saveEngine", SaveEnginePath);
        Add(args, "--loadEngine", LoadEnginePath);
        Add(args, "--workspace", (WorkspaceBytes / (1024UL * 1024UL)).ToString(CultureInfo.InvariantCulture));
        Add(args, "--minShapes", ShapeListToString(ShapeProfile.MinShapes));
        Add(args, "--optShapes", ShapeListToString(ShapeProfile.OptShapes));
        Add(args, "--maxShapes", ShapeListToString(ShapeProfile.MaxShapes));
        Add(args, "--timingCacheFile", TimingCacheFile);
        Add(args, "--profilingVerbosity", ProfilingVerbosity);
        Add(args, "--exportLayerInfo", ExportLayerInfoPath);
        Add(args, "--exportReport", ExportReportPath);
        Add(args, "--evidenceSidecar", EvidenceSidecarPath);
        if (Plugins.Count > 0)
        {
            Add(args, "--plugins", string.Join(";", Plugins));
        }

        Add(args, "--batch", Batch.ToString(CultureInfo.InvariantCulture));
        Add(args, "--iterations", Iterations.ToString(CultureInfo.InvariantCulture));
        Add(args, "--warmUp", WarmUpMilliseconds.ToString(CultureInfo.InvariantCulture));
        Add(args, "--duration", DurationSeconds.ToString(CultureInfo.InvariantCulture));
        Add(args, "--streams", Streams.ToString(CultureInfo.InvariantCulture));
        args.AddRange(DeploymentOptions.ToArgumentSegments());
        args.AddRange(RuntimeOptions.ToArgumentSegments());
        AddSwitch(args, "--implicitBatch", !ExplicitBatch);
        AddSwitch(args, "--fp16", Fp16);
        AddSwitch(args, "--int8", Int8);
        AddSwitch(args, "--bf16", Bf16);
        AddSwitch(args, "--noTF32", !Tf32);
        AddSwitch(args, "--dumpLayerInfo", DumpLayerInfo);
        AddSwitch(args, "--dumpProfile", DumpProfile);
        AddSwitch(args, "--separateProfileRun", SeparateProfileRun);
        AddSwitch(args, "--buildOnly", BuildOnly);
        AddSwitch(args, "--skipInference", SkipInference);
        AddSwitch(args, "--dryRun", DryRun);
        AddSwitch(args, "--useCudaGraph", UseCudaGraph);
        return string.Join(" ", args);
    }

    private static void Add(List<string> args, string name, string value)
    {
        if (!string.IsNullOrWhiteSpace(value))
        {
            args.Add(name);
            args.Add(QuoteIfNeeded(value));
        }
    }

    private static void AddSwitch(List<string> args, string name, bool enabled)
    {
        if (enabled)
        {
            args.Add(name);
        }
    }

    private static string ShapeListToString(IReadOnlyList<EngineBuildShape> shapes)
    {
        return shapes == null || shapes.Count == 0 ? string.Empty : string.Join(",", shapes.Select(static shape => shape.ToString()));
    }

    private static string QuoteIfNeeded(string value)
    {
        return value.IndexOf(' ') >= 0 ? "\"" + value + "\"" : value;
    }
}
