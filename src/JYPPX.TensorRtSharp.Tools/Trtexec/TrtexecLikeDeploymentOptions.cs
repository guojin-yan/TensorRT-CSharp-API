using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using JYPPX.TensorRtSharp;

namespace JYPPX.TensorRtSharp.Tools;

public sealed partial class TrtexecLikeDeploymentOptions
{
    /// <summary>Creates trtexec like deployment options from the supplied values.</summary>
    public TrtexecLikeDeploymentOptions(
        int? deviceOrdinal,
        int builderOptimizationLevel,
        int? maxAuxStreams,
        int? dlaCore,
        bool allowGpuFallback,
        string tacticSources,
        IReadOnlyList<TrtexecLikeMemoryPoolSize> memoryPoolSizes,
        string inputIOFormats,
        string outputIOFormats,
        string calibrationCacheFile,
        bool directIO,
        string sparsity,
        bool stronglyTyped,
        int? minTiming,
        int? avgTiming,
        string precisionConstraints,
        string layerPrecisions,
        string layerOutputTypes,
        bool fp8,
        bool best,
        bool dumpRefit,
        bool allowWeightStreaming,
        string markDebug,
        bool dumpDebugTensors,
        bool versionCompatible,
        bool excludeLeanRuntime,
        bool stripWeights,
        bool refit,
        ulong? weightStreamingBudgetBytes,
        string exportTimingCachePath,
        bool safe,
        bool consistency,
        bool builderCache,
        bool noBuilderCache,
        int? maxNbTactics = null,
        TensorRtTilingOptimizationLevel? tilingOptimizationLevel = null,
        long? l2LimitForTilingBytes = null,
        TensorRtQuantizationFlags? quantizationFlags = null,
        TrtexecLikeWeightStreamingBudget? weightStreamingBudget = null,
        string refitFromOnnxPath = "",
        string saveRefittedEnginePath = "")
    {
        DeviceOrdinal = deviceOrdinal;
        BuilderOptimizationLevel = builderOptimizationLevel;
        MaxAuxStreams = maxAuxStreams;
        DlaCore = dlaCore;
        AllowGpuFallback = allowGpuFallback;
        TacticSources = tacticSources ?? string.Empty;
        MemoryPoolSizes = memoryPoolSizes ?? Array.Empty<TrtexecLikeMemoryPoolSize>();
        InputIOFormats = inputIOFormats ?? string.Empty;
        OutputIOFormats = outputIOFormats ?? string.Empty;
        CalibrationCacheFile = calibrationCacheFile ?? string.Empty;
        DirectIO = directIO;
        Sparsity = sparsity ?? string.Empty;
        StronglyTyped = stronglyTyped;
        MinTiming = minTiming;
        AvgTiming = avgTiming;
        PrecisionConstraints = precisionConstraints ?? string.Empty;
        LayerPrecisions = layerPrecisions ?? string.Empty;
        LayerOutputTypes = layerOutputTypes ?? string.Empty;
        Fp8 = fp8;
        Best = best;
        DumpRefit = dumpRefit;
        AllowWeightStreaming = allowWeightStreaming;
        MarkDebug = markDebug ?? string.Empty;
        DumpDebugTensors = dumpDebugTensors;
        VersionCompatible = versionCompatible;
        ExcludeLeanRuntime = excludeLeanRuntime;
        StripWeights = stripWeights;
        Refit = refit;
        WeightStreamingBudget = weightStreamingBudget ?? (weightStreamingBudgetBytes.HasValue
            ? TrtexecLikeWeightStreamingBudget.FromBytes(weightStreamingBudgetBytes.Value)
            : TrtexecLikeWeightStreamingBudget.Unspecified);
        WeightStreamingBudgetBytes = WeightStreamingBudget.Bytes;
        ExportTimingCachePath = exportTimingCachePath ?? string.Empty;
        Safe = safe;
        Consistency = consistency;
        BuilderCache = builderCache;
        NoBuilderCache = noBuilderCache;
        MaxNbTactics = maxNbTactics;
        TilingOptimizationLevel = tilingOptimizationLevel;
        L2LimitForTilingBytes = l2LimitForTilingBytes;
        QuantizationFlags = quantizationFlags;
        RefitFromOnnxPath = refitFromOnnxPath ?? string.Empty;
        SaveRefittedEnginePath = saveRefittedEnginePath ?? string.Empty;
    }

    /// <summary>Gets the default option values.</summary>
    public static TrtexecLikeDeploymentOptions Default { get; } = new TrtexecLikeDeploymentOptions(
        null,
        3,
        null,
        null,
        false,
        string.Empty,
        Array.Empty<TrtexecLikeMemoryPoolSize>(),
        string.Empty,
        string.Empty,
        string.Empty,
        false,
        string.Empty,
        false,
        null,
        null,
        string.Empty,
        string.Empty,
        string.Empty,
        false,
        false,
        false,
        false,
        string.Empty,
        false,
        false,
        false,
        false,
        false,
        null,
        string.Empty,
        false,
        false,
        false,
        false);

    /// <summary>Gets the optional CUDA device ordinal for execution.</summary>
    public int? DeviceOrdinal { get; }

    /// <summary>Gets the TensorRT builder optimization level.</summary>
    public int BuilderOptimizationLevel { get; }

    /// <summary>Gets the optional limit for TensorRT auxiliary streams.</summary>
    public int? MaxAuxStreams { get; }

    /// <summary>Gets the requested DLA core, when supported.</summary>
    public int? DlaCore { get; }

    /// <summary>Gets allow gpu fallback.</summary>
    public bool AllowGpuFallback { get; }

    /// <summary>Gets the selected tactic-source names, or an empty value for TensorRT defaults.</summary>
    public string TacticSources { get; }

    /// <summary>Gets memory pool sizes.</summary>
    public IReadOnlyList<TrtexecLikeMemoryPoolSize> MemoryPoolSizes { get; }

    /// <summary>Gets requested input tensor type and storage-format rules.</summary>
    public string InputIOFormats { get; }

    /// <summary>Gets requested output tensor type and storage-format rules.</summary>
    public string OutputIOFormats { get; }

    /// <summary>Gets calibration cache file.</summary>
    public string CalibrationCacheFile { get; }

    /// <summary>Gets direct io.</summary>
    public bool DirectIO { get; }

    /// <summary>Gets sparsity.</summary>
    public string Sparsity { get; }

    /// <summary>Gets whether graph tensor types determine precision without weak layer constraints.</summary>
    public bool StronglyTyped { get; }

    /// <summary>Gets min timing.</summary>
    public int? MinTiming { get; }

    /// <summary>Gets avg timing.</summary>
    public int? AvgTiming { get; }

    /// <summary>Gets the requested precision-constraint policy: none, prefer or obey.</summary>
    public string PrecisionConstraints { get; }

    /// <summary>Gets exact or pattern-based per-layer compute-precision rules.</summary>
    public string LayerPrecisions { get; }

    /// <summary>Gets requested per-layer output type rules.</summary>
    public string LayerOutputTypes { get; }

    /// <summary>Gets whether FP8 tactics were requested on a supported API line.</summary>
    public bool Fp8 { get; }

    /// <summary>Gets best.</summary>
    public bool Best { get; }

    /// <summary>Gets dump refit.</summary>
    public bool DumpRefit { get; }

    /// <summary>Gets allow weight streaming.</summary>
    public bool AllowWeightStreaming { get; }

    /// <summary>Gets mark debug.</summary>
    public string MarkDebug { get; }

    /// <summary>Gets dump debug tensors.</summary>
    public bool DumpDebugTensors { get; }

    /// <summary>Gets version compatible.</summary>
    public bool VersionCompatible { get; }

    /// <summary>Gets exclude lean runtime.</summary>
    public bool ExcludeLeanRuntime { get; }

    /// <summary>Gets strip weights.</summary>
    public bool StripWeights { get; }

    /// <summary>Gets refit.</summary>
    public bool Refit { get; }

    /// <summary>Gets weight streaming budget bytes.</summary>
    public ulong? WeightStreamingBudgetBytes { get; }

    /// <summary>
    /// Gets the normalized trtexec weight-streaming budget specification.
    /// 获取规范化后的 trtexec 权重流式加载预算规范。
    /// </summary>
    public TrtexecLikeWeightStreamingBudget WeightStreamingBudget { get; }

    /// <summary>Gets the optional path for serialized timing-cache output.</summary>
    public string ExportTimingCachePath { get; }

    /// <summary>Gets safe.</summary>
    public bool Safe { get; }

    /// <summary>Gets consistency.</summary>
    public bool Consistency { get; }

    /// <summary>Gets builder cache.</summary>
    public bool BuilderCache { get; }

    /// <summary>Gets no builder cache.</summary>
    public bool NoBuilderCache { get; }

    /// <summary>Gets max nb tactics.</summary>
    public int? MaxNbTactics { get; }

    /// <summary>Gets tiling optimization level.</summary>
    public TensorRtTilingOptimizationLevel? TilingOptimizationLevel { get; }

    /// <summary>Gets l2 limit for tiling bytes.</summary>
    public long? L2LimitForTilingBytes { get; }

    /// <summary>Gets quantization flags.</summary>
    public TensorRtQuantizationFlags? QuantizationFlags { get; }

    /// <summary>
    /// Gets the explicit ONNX weight source used to refit a stripped plan before inference.
    /// 获取在推理前重整 stripped plan 使用的显式 ONNX 权重源。
    /// </summary>
    public string RefitFromOnnxPath { get; }

    /// <summary>
    /// Gets the explicit output path used to persist and independently reload a refitted engine.
    /// 获取用于持久化并独立重新加载 refitted engine 的显式输出路径。
    /// </summary>
    public string SaveRefittedEnginePath { get; }
}
