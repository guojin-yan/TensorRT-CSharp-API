using System;
using System.Collections.Generic;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>
/// Pointer-free metadata for an optional copied TensorRT engine-inspector layer export.
/// </summary>
public sealed class OnnxEngineLayerInfoArtifact
{
    /// <summary>Creates onnx engine layer info artifact from the supplied values.</summary>
    public OnnxEngineLayerInfoArtifact(
        bool requested,
        bool collected,
        string source,
        string state,
        string informationFormat,
        string contentKind,
        string requestedProfilingVerbosity,
        int layerCount,
        bool dumpRequested,
        bool exportRequested,
        bool exportWritten,
        string exportPath,
        long lengthBytes,
        string sha256,
        IReadOnlyList<string> diagnostics,
        string evidenceBoundary)
    {
        Requested = requested;
        Collected = collected;
        Source = source ?? string.Empty;
        State = state ?? string.Empty;
        InformationFormat = informationFormat ?? string.Empty;
        ContentKind = contentKind ?? string.Empty;
        RequestedProfilingVerbosity = requestedProfilingVerbosity ?? string.Empty;
        LayerCount = layerCount < 0 ? 0 : layerCount;
        DumpRequested = dumpRequested;
        ExportRequested = exportRequested;
        ExportWritten = exportWritten;
        ExportPath = exportPath ?? string.Empty;
        LengthBytes = lengthBytes < 0 ? 0 : lengthBytes;
        Sha256 = sha256 ?? string.Empty;
        Diagnostics = diagnostics ?? Array.Empty<string>();
        EvidenceBoundary = evidenceBoundary ?? string.Empty;
    }

    /// <summary>Gets an empty record with no observed execution evidence.</summary>
    public static OnnxEngineLayerInfoArtifact Empty { get; } = new OnnxEngineLayerInfoArtifact(
        requested: false,
        collected: false,
        source: string.Empty,
        state: "not-requested",
        informationFormat: string.Empty,
        contentKind: string.Empty,
        requestedProfilingVerbosity: string.Empty,
        layerCount: 0,
        dumpRequested: false,
        exportRequested: false,
        exportWritten: false,
        exportPath: string.Empty,
        lengthBytes: 0,
        sha256: string.Empty,
        diagnostics: Array.Empty<string>(),
        evidenceBoundary: "Layer inspector output is optional copied engine metadata. It cannot promote runtime, model, package-consumer, or release proof.");

    /// <summary>Gets requested.</summary>
    public bool Requested { get; }

    /// <summary>Gets collected.</summary>
    public bool Collected { get; }

    /// <summary>Gets source.</summary>
    public string Source { get; }

    /// <summary>Gets state.</summary>
    public string State { get; }

    /// <summary>Gets information format.</summary>
    public string InformationFormat { get; }

    /// <summary>Gets content kind.</summary>
    public string ContentKind { get; }

    /// <summary>Gets requested profiling verbosity.</summary>
    public string RequestedProfilingVerbosity { get; }

    /// <summary>Gets layer count.</summary>
    public int LayerCount { get; }

    /// <summary>Gets dump requested.</summary>
    public bool DumpRequested { get; }

    /// <summary>Gets export requested.</summary>
    public bool ExportRequested { get; }

    /// <summary>Gets export written.</summary>
    public bool ExportWritten { get; }

    /// <summary>Gets export path.</summary>
    public string ExportPath { get; }

    /// <summary>Gets length bytes.</summary>
    public long LengthBytes { get; }

    /// <summary>Gets sha256.</summary>
    public string Sha256 { get; }

    /// <summary>Gets diagnostics.</summary>
    public IReadOnlyList<string> Diagnostics { get; }

    /// <summary>Gets the limits on claims supported by these observations.</summary>
    public string EvidenceBoundary { get; }

    /// <summary>Gets whether the record contains copied metadata without native pointers.</summary>
    public bool PointerFreeCopiedSnapshot => true;

    /// <summary>Gets can promote runtime proof.</summary>
    public bool CanPromoteRuntimeProof => false;

    /// <summary>Gets can promote release proof.</summary>
    public bool CanPromoteReleaseProof => false;
}
