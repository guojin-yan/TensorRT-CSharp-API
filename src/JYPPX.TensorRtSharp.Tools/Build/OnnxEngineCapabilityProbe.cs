using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Records queried TensorRT capabilities separately from actual model execution.</summary>
public sealed class OnnxEngineCapabilityProbe
{
    /// <summary>Creates onnx engine capability probe from the supplied values.</summary>
    public OnnxEngineCapabilityProbe(
        bool attempted,
        string probeState,
        TensorRtApiLine tensorRtLine,
        string tensorRtVersion,
        string cudaToolkitVersion,
        bool runtimeAvailable,
        bool builderAvailable,
        bool builderConfigAvailable,
        bool engineInspectorApiAvailable,
        bool fp8FlagRequested,
        bool fp8FlagKnown,
        bool debugTensorOptionsRequested,
        bool debugTensorApiKnown,
        bool weightStreamingRequested,
        bool weightStreamingApiKnown,
        IReadOnlyList<string> probeItems,
        string evidenceBoundary)
    {
        Attempted = attempted;
        ProbeState = probeState ?? string.Empty;
        TensorRtLine = tensorRtLine;
        TensorRtVersion = tensorRtVersion ?? string.Empty;
        CudaToolkitVersion = cudaToolkitVersion ?? string.Empty;
        RuntimeAvailable = runtimeAvailable;
        BuilderAvailable = builderAvailable;
        BuilderConfigAvailable = builderConfigAvailable;
        EngineInspectorApiAvailable = engineInspectorApiAvailable;
        Fp8FlagRequested = fp8FlagRequested;
        Fp8FlagKnown = fp8FlagKnown;
        DebugTensorOptionsRequested = debugTensorOptionsRequested;
        DebugTensorApiKnown = debugTensorApiKnown;
        WeightStreamingRequested = weightStreamingRequested;
        WeightStreamingApiKnown = weightStreamingApiKnown;
        ProbeItems = probeItems ?? Array.Empty<string>();
        EvidenceBoundary = evidenceBoundary ?? string.Empty;
    }

    /// <summary>Gets an empty record with no observed execution evidence.</summary>
    public static OnnxEngineCapabilityProbe Empty { get; } = new OnnxEngineCapabilityProbe(
        attempted: false,
        probeState: string.Empty,
        tensorRtLine: TensorRtApiLine.TensorRt10,
        tensorRtVersion: string.Empty,
        cudaToolkitVersion: string.Empty,
        runtimeAvailable: false,
        builderAvailable: false,
        builderConfigAvailable: false,
        engineInspectorApiAvailable: false,
        fp8FlagRequested: false,
        fp8FlagKnown: false,
        debugTensorOptionsRequested: false,
        debugTensorApiKnown: false,
        weightStreamingRequested: false,
        weightStreamingApiKnown: false,
        probeItems: Array.Empty<string>(),
        evidenceBoundary: string.Empty);

    /// <summary>Gets attempted.</summary>
    public bool Attempted { get; }

    /// <summary>Gets probe state.</summary>
    public string ProbeState { get; }

    /// <summary>Gets tensor rt line.</summary>
    public TensorRtApiLine TensorRtLine { get; }

    /// <summary>Gets tensor rt version.</summary>
    public string TensorRtVersion { get; }

    /// <summary>Gets cuda toolkit version.</summary>
    public string CudaToolkitVersion { get; }

    /// <summary>Gets whether the runtime probe found the required TensorRT runtime capability.</summary>
    public bool RuntimeAvailable { get; }

    /// <summary>Gets whether the runtime probe found builder creation support.</summary>
    public bool BuilderAvailable { get; }

    /// <summary>Gets builder config available.</summary>
    public bool BuilderConfigAvailable { get; }

    /// <summary>Gets engine inspector api available.</summary>
    public bool EngineInspectorApiAvailable { get; }

    /// <summary>Gets fp8 flag requested.</summary>
    public bool Fp8FlagRequested { get; }

    /// <summary>Gets fp8 flag known.</summary>
    public bool Fp8FlagKnown { get; }

    /// <summary>Gets debug tensor options requested.</summary>
    public bool DebugTensorOptionsRequested { get; }

    /// <summary>Gets debug tensor api known.</summary>
    public bool DebugTensorApiKnown { get; }

    /// <summary>Gets weight streaming requested.</summary>
    public bool WeightStreamingRequested { get; }

    /// <summary>Gets weight streaming api known.</summary>
    public bool WeightStreamingApiKnown { get; }

    /// <summary>Gets probe items.</summary>
    public IReadOnlyList<string> ProbeItems { get; }

    /// <summary>Gets the limits on claims supported by these observations.</summary>
    public string EvidenceBoundary { get; }
}
