using System;
using System.Collections.Generic;
using System.Linq;
using JYPPX.TensorRtSharp;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>
/// Contains copied metadata for one TensorRT engine I/O tensor.
/// </summary>
public sealed class OnnxEngineBindingTensorMetadata
{
    private OnnxEngineBindingTensorMetadata(
        int index,
        string name,
        string ioMode,
        string dataType,
        IReadOnlyList<int> engineShape,
        string location,
        bool isShapeInferenceIO,
        int bytesPerComponent,
        int componentsPerElement,
        int effectiveBytesPerComponent,
        int effectiveComponentsPerElement,
        bool usesDataTypeSizeFallback,
        string format,
        string formatDescription,
        int vectorizedDimension,
        int profileIndex,
        IReadOnlyList<int>? profileMinShape,
        IReadOnlyList<int>? profileOptShape,
        IReadOnlyList<int>? profileMaxShape,
        IReadOnlyList<string> diagnostics)
    {
        Index = index;
        Name = name ?? string.Empty;
        IOMode = ioMode ?? string.Empty;
        DataType = dataType ?? string.Empty;
        EngineShape = engineShape ?? Array.Empty<int>();
        Location = location ?? string.Empty;
        IsShapeInferenceIO = isShapeInferenceIO;
        BytesPerComponent = bytesPerComponent;
        ComponentsPerElement = componentsPerElement;
        EffectiveBytesPerComponent = effectiveBytesPerComponent;
        EffectiveComponentsPerElement = effectiveComponentsPerElement;
        UsesDataTypeSizeFallback = usesDataTypeSizeFallback;
        Format = format ?? string.Empty;
        FormatDescription = formatDescription ?? string.Empty;
        VectorizedDimension = vectorizedDimension;
        ProfileIndex = profileIndex;
        ProfileMinShape = profileMinShape;
        ProfileOptShape = profileOptShape;
        ProfileMaxShape = profileMaxShape;
        Diagnostics = diagnostics ?? Array.Empty<string>();
    }

    /// <summary>Gets index.</summary>
    public int Index { get; }

    /// <summary>Gets name.</summary>
    public string Name { get; }

    /// <summary>Gets io mode.</summary>
    public string IOMode { get; }

    /// <summary>Gets data type.</summary>
    public string DataType { get; }

    /// <summary>Gets the engine-declared tensor dimensions, including dynamic extents.</summary>
    public IReadOnlyList<int> EngineShape { get; }

    /// <summary>Gets location.</summary>
    public string Location { get; }

    /// <summary>Gets is shape inference io.</summary>
    public bool IsShapeInferenceIO { get; }

    /// <summary>Gets bytes per component.</summary>
    public int BytesPerComponent { get; }

    /// <summary>Gets components per element.</summary>
    public int ComponentsPerElement { get; }

    /// <summary>Gets effective bytes per component.</summary>
    public int EffectiveBytesPerComponent { get; }

    /// <summary>Gets the scalar/vector component count after supported metadata fallbacks.</summary>
    public int EffectiveComponentsPerElement { get; }

    /// <summary>Gets whether component size was resolved using a supported data-type fallback.</summary>
    public bool UsesDataTypeSizeFallback { get; }

    /// <summary>Gets format.</summary>
    public string Format { get; }

    /// <summary>Gets format description.</summary>
    public string FormatDescription { get; }

    /// <summary>Gets the vectorized tensor dimension, or -1 for scalar components.</summary>
    public int VectorizedDimension { get; }

    /// <summary>Gets profile index.</summary>
    public int ProfileIndex { get; }

    /// <summary>Gets the optimization profile minimum shape.</summary>
    public IReadOnlyList<int>? ProfileMinShape { get; }

    /// <summary>Gets the optimization profile optimum shape.</summary>
    public IReadOnlyList<int>? ProfileOptShape { get; }

    /// <summary>Gets the optimization profile maximum shape.</summary>
    public IReadOnlyList<int>? ProfileMaxShape { get; }

    /// <summary>Gets diagnostics.</summary>
    public IReadOnlyList<string> Diagnostics { get; }

    internal static OnnxEngineBindingTensorMetadata FromBinding(TensorRtEngineTensorBinding binding)
    {
        return new OnnxEngineBindingTensorMetadata(
            binding.Index,
            binding.Name,
            binding.IOMode.ToString(),
            binding.DataType.ToString(),
            binding.EngineShape.Values.ToArray(),
            binding.Location.ToString(),
            binding.IsShapeInferenceIO,
            binding.BytesPerComponent,
            binding.ComponentsPerElement,
            binding.EffectiveBytesPerComponent,
            binding.EffectiveComponentsPerElement,
            binding.UsesDataTypeSizeFallback,
            binding.Format.ToString(),
            binding.FormatDescription,
            binding.VectorizedDimension,
            binding.ProfileIndex,
            binding.ProfileMinShape?.Values.ToArray(),
            binding.ProfileOptShape?.Values.ToArray(),
            binding.ProfileMaxShape?.Values.ToArray(),
            binding.Diagnostics?.ToArray() ?? Array.Empty<string>());
    }
}
