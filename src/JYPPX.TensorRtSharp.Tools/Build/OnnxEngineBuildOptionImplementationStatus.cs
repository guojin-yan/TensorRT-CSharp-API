using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Records whether a requested command option was implemented and observed.</summary>
public sealed class OnnxEngineBuildOptionImplementationStatus
{
    /// <summary>Creates onnx engine build option implementation status from the supplied values.</summary>
    public OnnxEngineBuildOptionImplementationStatus(
        string[] parsedOptions,
        string[] appliedOptions,
        string[] parseOnlyOptions,
        string evidenceBoundary)
    {
        ParsedOptions = parsedOptions ?? Array.Empty<string>();
        AppliedOptions = appliedOptions ?? Array.Empty<string>();
        ParseOnlyOptions = parseOnlyOptions ?? Array.Empty<string>();
        EvidenceBoundary = evidenceBoundary ?? string.Empty;
    }

    /// <summary>Gets parsed options.</summary>
    public string[] ParsedOptions { get; }

    /// <summary>Gets applied options.</summary>
    public string[] AppliedOptions { get; }

    /// <summary>Gets parse only options.</summary>
    public string[] ParseOnlyOptions { get; }

    /// <summary>Gets the limits on claims supported by these observations.</summary>
    public string EvidenceBoundary { get; }
}
