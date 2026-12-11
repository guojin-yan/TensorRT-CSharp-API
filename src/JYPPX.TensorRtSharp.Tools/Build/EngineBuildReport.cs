using System;
using System.Collections.Generic;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Contains the recorded command, output and completion state of an engine build.</summary>
public sealed class EngineBuildReport
{
    /// <summary>Creates engine build report from the supplied values.</summary>
    public EngineBuildReport(string mode, string modelSource, string enginePath, bool parsed, bool engineFileRoundTrip, IReadOnlyList<string> diagnostics)
    {
        Mode = mode ?? string.Empty;
        ModelSource = modelSource ?? string.Empty;
        EnginePath = enginePath ?? string.Empty;
        Parsed = parsed;
        EngineFileRoundTrip = engineFileRoundTrip;
        Diagnostics = diagnostics ?? Array.Empty<string>();
    }

    /// <summary>Gets mode.</summary>
    public string Mode { get; }

    /// <summary>Gets model source.</summary>
    public string ModelSource { get; }

    /// <summary>Gets engine path.</summary>
    public string EnginePath { get; }

    /// <summary>Gets whether the native ONNX parser accepted the model.</summary>
    public bool Parsed { get; }

    /// <summary>Gets whether an engine file was serialized and independently reloaded.</summary>
    public bool EngineFileRoundTrip { get; }

    /// <summary>Gets diagnostics.</summary>
    public IReadOnlyList<string> Diagnostics { get; }
}
