using System;
using System.Collections.Generic;
using System.Linq;
using JYPPX.TensorRtSharp;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>
/// Contains pointer-free engine binding metadata copied for TensorRtExec reports.
/// </summary>
public sealed class OnnxEngineBindingMetadata
{
    private const string Boundary =
        "Copied pointer-free engine binding metadata is deployment diagnostics only. It does not validate tensor semantics, output correctness, real-model-runtime, package-consumer-runtime, or release readiness.";

    private OnnxEngineBindingMetadata(
        bool attempted,
        bool succeeded,
        string state,
        string engineName,
        int profileIndex,
        bool contextReadinessAttached,
        bool isReadyForEnqueue,
        IReadOnlyList<OnnxEngineBindingTensorMetadata> tensors,
        IReadOnlyList<string> diagnostics)
    {
        Attempted = attempted;
        Succeeded = succeeded;
        State = state ?? string.Empty;
        EngineName = engineName ?? string.Empty;
        ProfileIndex = profileIndex;
        ContextReadinessAttached = contextReadinessAttached;
        IsReadyForEnqueue = isReadyForEnqueue;
        Tensors = tensors ?? Array.Empty<OnnxEngineBindingTensorMetadata>();
        InputCount = Tensors.Count(static tensor => string.Equals(tensor.IOMode, "Input", StringComparison.Ordinal));
        OutputCount = Tensors.Count(static tensor => string.Equals(tensor.IOMode, "Output", StringComparison.Ordinal));
        Diagnostics = diagnostics ?? Array.Empty<string>();
    }

    /// <summary>Gets an empty record with no observed execution evidence.</summary>
    public static OnnxEngineBindingMetadata Empty { get; } = new OnnxEngineBindingMetadata(
        attempted: false,
        succeeded: false,
        state: "not-attempted",
        engineName: string.Empty,
        profileIndex: -1,
        contextReadinessAttached: false,
        isReadyForEnqueue: false,
        tensors: Array.Empty<OnnxEngineBindingTensorMetadata>(),
        diagnostics: Array.Empty<string>());

    /// <summary>Gets attempted.</summary>
    public bool Attempted { get; }

    /// <summary>Gets succeeded.</summary>
    public bool Succeeded { get; }

    /// <summary>Gets state.</summary>
    public string State { get; }

    /// <summary>Gets engine name.</summary>
    public string EngineName { get; }

    /// <summary>Gets profile index.</summary>
    public int ProfileIndex { get; }

    /// <summary>Gets context readiness attached.</summary>
    public bool ContextReadinessAttached { get; }

    /// <summary>Gets is ready for enqueue.</summary>
    public bool IsReadyForEnqueue { get; }

    /// <summary>Gets tensor count.</summary>
    public int TensorCount => Tensors.Count;

    /// <summary>Gets input count.</summary>
    public int InputCount { get; }

    /// <summary>Gets output count.</summary>
    public int OutputCount { get; }

    /// <summary>Gets tensors.</summary>
    public IReadOnlyList<OnnxEngineBindingTensorMetadata> Tensors { get; }

    /// <summary>Gets diagnostics.</summary>
    public IReadOnlyList<string> Diagnostics { get; }

    /// <summary>Gets evidence kind.</summary>
    public string EvidenceKind => "copied-pointer-free-TensorRtEngineBindingReport";

    /// <summary>Gets the limits on claims supported by these observations.</summary>
    public string EvidenceBoundary => Boundary;

    /// <summary>Gets whether the record contains copied metadata without native pointers.</summary>
    public bool PointerFreeCopiedSnapshot => true;

    /// <summary>Gets can promote runtime proof.</summary>
    public bool CanPromoteRuntimeProof => false;

    /// <summary>Gets can promote release proof.</summary>
    public bool CanPromoteReleaseProof => false;

    /// <summary>Copies binding metadata from an engine report.</summary>
    public static OnnxEngineBindingMetadata FromBindingReport(
        TensorRtEngineBindingReport report,
        string state)
    {
        if (report == null)
        {
            throw new ArgumentNullException(nameof(report));
        }

        OnnxEngineBindingTensorMetadata[] tensors = report.Tensors
            .Select(static tensor => OnnxEngineBindingTensorMetadata.FromBinding(tensor))
            .ToArray();
        string[] diagnostics = tensors
            .SelectMany(static tensor => tensor.Diagnostics.Select(diagnostic => tensor.Name + ": " + diagnostic))
            .ToArray();

        return new OnnxEngineBindingMetadata(
            attempted: true,
            succeeded: true,
            state,
            report.EngineName,
            report.ProfileIndex,
            contextReadinessAttached: report.Readiness != null,
            report.IsReadyForEnqueue,
            tensors,
            diagnostics);
    }
}
