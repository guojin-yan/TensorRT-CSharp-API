using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Contains independent engine reload, capability and binding diagnostics.</summary>
public sealed class OnnxLoadedEngineDiagnostics
{
    /// <summary>Creates onnx loaded engine diagnostics from the supplied values.</summary>
    public OnnxLoadedEngineDiagnostics(
        bool attempted,
        bool succeeded,
        string diagnosticsState,
        string failureReason,
        string engineName,
        int ioTensorCount,
        int layerCount,
        int optimizationProfileCount,
        ulong deviceMemorySizeInBytes,
        int auxiliaryStreamCount,
        string capability,
        string profilingVerbosity,
        int inspectorInformationLength,
        IReadOnlyList<string> ioTensorSummaries,
        string readbackFingerprint,
        string readbackSha256,
        string evidenceBoundary,
        OnnxEngineBindingMetadata? bindingMetadata = null,
        OnnxEngineLayerInfoArtifact? layerInfoArtifact = null)
    {
        Attempted = attempted;
        Succeeded = succeeded;
        DiagnosticsState = diagnosticsState ?? string.Empty;
        FailureReason = failureReason ?? string.Empty;
        EngineName = engineName ?? string.Empty;
        IOTensorCount = ioTensorCount;
        LayerCount = layerCount;
        OptimizationProfileCount = optimizationProfileCount;
        DeviceMemorySizeInBytes = deviceMemorySizeInBytes;
        AuxiliaryStreamCount = auxiliaryStreamCount;
        Capability = capability ?? string.Empty;
        ProfilingVerbosity = profilingVerbosity ?? string.Empty;
        InspectorInformationLength = inspectorInformationLength;
        IOTensorSummaries = ioTensorSummaries ?? Array.Empty<string>();
        ReadbackFingerprint = readbackFingerprint ?? string.Empty;
        ReadbackSha256 = readbackSha256 ?? string.Empty;
        EvidenceBoundary = evidenceBoundary ?? string.Empty;
        BindingMetadata = bindingMetadata ?? OnnxEngineBindingMetadata.Empty;
        LayerInfoArtifact = layerInfoArtifact ?? OnnxEngineLayerInfoArtifact.Empty;
    }

    /// <summary>Gets an empty record with no observed execution evidence.</summary>
    public static OnnxLoadedEngineDiagnostics Empty { get; } = new OnnxLoadedEngineDiagnostics(
        attempted: false,
        succeeded: false,
        diagnosticsState: string.Empty,
        failureReason: string.Empty,
        engineName: string.Empty,
        ioTensorCount: 0,
        layerCount: 0,
        optimizationProfileCount: 0,
        deviceMemorySizeInBytes: 0,
        auxiliaryStreamCount: 0,
        capability: string.Empty,
        profilingVerbosity: string.Empty,
        inspectorInformationLength: 0,
        ioTensorSummaries: Array.Empty<string>(),
        readbackFingerprint: string.Empty,
        readbackSha256: string.Empty,
        evidenceBoundary: string.Empty);

    /// <summary>Gets attempted.</summary>
    public bool Attempted { get; }

    /// <summary>Gets succeeded.</summary>
    public bool Succeeded { get; }

    /// <summary>Gets diagnostics state.</summary>
    public string DiagnosticsState { get; }

    /// <summary>Gets failure reason.</summary>
    public string FailureReason { get; }

    /// <summary>Gets engine name.</summary>
    public string EngineName { get; }

    /// <summary>Gets io tensor count.</summary>
    public int IOTensorCount { get; }

    /// <summary>Gets layer count.</summary>
    public int LayerCount { get; }

    /// <summary>Gets optimization profile count.</summary>
    public int OptimizationProfileCount { get; }

    /// <summary>Gets device memory size in bytes.</summary>
    public ulong DeviceMemorySizeInBytes { get; }

    /// <summary>Gets auxiliary stream count.</summary>
    public int AuxiliaryStreamCount { get; }

    /// <summary>Gets capability.</summary>
    public string Capability { get; }

    /// <summary>Gets profiling verbosity.</summary>
    public string ProfilingVerbosity { get; }

    /// <summary>Gets inspector information length.</summary>
    public int InspectorInformationLength { get; }

    /// <summary>Gets io tensor summaries.</summary>
    public IReadOnlyList<string> IOTensorSummaries { get; }

    /// <summary>Gets the fingerprint calculated from actual readback data.</summary>
    public string ReadbackFingerprint { get; }

    /// <summary>Gets the SHA256 calculated from actual readback data.</summary>
    public string ReadbackSha256 { get; }

    /// <summary>Gets the limits on claims supported by these observations.</summary>
    public string EvidenceBoundary { get; }

    /// <summary>Gets binding metadata.</summary>
    public OnnxEngineBindingMetadata BindingMetadata { get; }

    /// <summary>Gets layer info artifact.</summary>
    public OnnxEngineLayerInfoArtifact LayerInfoArtifact { get; }
}
