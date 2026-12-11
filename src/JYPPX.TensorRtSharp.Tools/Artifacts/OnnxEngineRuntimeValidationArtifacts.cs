using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json.Serialization;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Compares scalar outputs with explicit tolerance, NaN and infinity policies.</summary>
public static class OnnxEngineReferenceValueComparer
{
    /// <summary>Compares one scalar using explicit finite-error, NaN and infinity rules.</summary>
    public static bool Matches(
        float actual,
        float expected,
        float absoluteTolerance,
        float relativeTolerance,
        TrtexecLikeReferenceNaNPolicy nanPolicy,
        TrtexecLikeReferenceInfinityPolicy infinityPolicy,
        out float absoluteError,
        out float relativeError)
    {
        if (!float.IsFinite(absoluteTolerance) || absoluteTolerance < 0.0f)
        {
            throw new ArgumentOutOfRangeException(nameof(absoluteTolerance), "Absolute tolerance must be finite and non-negative.");
        }
        if (!float.IsFinite(relativeTolerance) || relativeTolerance < 0.0f)
        {
            throw new ArgumentOutOfRangeException(nameof(relativeTolerance), "Relative tolerance must be finite and non-negative.");
        }

        if (float.IsNaN(actual) || float.IsNaN(expected))
        {
            bool bothNaN = float.IsNaN(actual) && float.IsNaN(expected);
            absoluteError = bothNaN ? 0.0f : float.MaxValue;
            relativeError = absoluteError;
            return nanPolicy == TrtexecLikeReferenceNaNPolicy.Equal && bothNaN;
        }

        if (float.IsInfinity(actual) || float.IsInfinity(expected))
        {
            bool exact = actual.Equals(expected);
            absoluteError = exact ? 0.0f : float.MaxValue;
            relativeError = absoluteError;
            return infinityPolicy == TrtexecLikeReferenceInfinityPolicy.Exact && exact;
        }

        absoluteError = Math.Abs(actual - expected);
        float scale = Math.Max(Math.Abs(actual), Math.Abs(expected));
        relativeError = scale == 0.0f ? absoluteError : absoluteError / scale;
        return absoluteError <= absoluteTolerance || absoluteError <= relativeTolerance * scale;
    }
}

/// <summary>Checks runtime tensor metadata against a named reference tensor.</summary>
public static class OnnxEngineReferenceTensorComparer
{
    /// <summary>Checks tensor name, shape and element count against reference metadata.</summary>
    public static bool MetadataMatches(
        string actualTensorName,
        IReadOnlyList<int> actualShape,
        int actualElementCount,
        OnnxEngineReferenceTensorData reference,
        out string diagnostic)
    {
        if (reference == null)
        {
            throw new ArgumentNullException(nameof(reference));
        }
        if (!string.Equals(reference.TensorName, actualTensorName, StringComparison.Ordinal))
        {
            diagnostic = "reference tensorName does not match engine output name";
            return false;
        }
        if (!(actualShape ?? Array.Empty<int>()).SequenceEqual(reference.Shape))
        {
            diagnostic = "reference shape does not match runtime output shape";
            return false;
        }
        if (reference.Values.Count != actualElementCount)
        {
            diagnostic = "reference value count does not match runtime output element count";
            return false;
        }

        diagnostic = string.Empty;
        return true;
    }
}

/// <summary>Contains a named reference tensor and its shape, values and source classification.</summary>
public sealed class OnnxEngineReferenceTensorData
{
    /// <summary>Creates an immutable named reference tensor from its schema, shape, values and source classification.</summary>
    [JsonConstructor]
    public OnnxEngineReferenceTensorData(
        int schemaVersion,
        string tensorName,
        IReadOnlyList<int> shape,
        IReadOnlyList<float> values,
        string sourceClassification)
    {
        SchemaVersion = schemaVersion;
        TensorName = tensorName ?? string.Empty;
        Shape = shape?.ToArray() ?? Array.Empty<int>();
        Values = values?.ToArray() ?? Array.Empty<float>();
        SourceClassification = sourceClassification ?? string.Empty;
    }

    /// <summary>Gets schema version.</summary>
    public int SchemaVersion { get; }

    /// <summary>Gets the exact engine tensor name.</summary>
    public string TensorName { get; }

    /// <summary>Gets tensor dimension extents in tensor order.</summary>
    public IReadOnlyList<int> Shape { get; }

    /// <summary>Gets values.</summary>
    public IReadOnlyList<float> Values { get; }

    /// <summary>Gets source classification.</summary>
    public string SourceClassification { get; }

    [JsonIgnore]
    internal string FileSha256 { get; set; } = string.Empty;
}

/// <summary>Identifies one runtime input, its shape, values and source provenance.</summary>
public sealed class OnnxEngineRuntimeInputArtifact
{
    /// <summary>Creates onnx engine runtime input artifact from the supplied values.</summary>
    public OnnxEngineRuntimeInputArtifact(
        string tensorName,
        IReadOnlyList<int> shape,
        IReadOnlyList<float> values,
        string sourceClassification,
        string sourcePath)
        : this(
            tensorName,
            shape,
            values?.Count ?? 0,
            values == null ? Array.Empty<float>() : values.Take(8).ToArray(),
            ToBytes(values),
            sourceClassification,
            sourcePath)
    {
    }

    internal OnnxEngineRuntimeInputArtifact(
        string tensorName,
        IReadOnlyList<int> shape,
        int elementCount,
        IReadOnlyList<float> preview,
        byte[] bytes,
        string sourceClassification,
        string sourcePath)
    {
        TensorName = tensorName ?? string.Empty;
        Shape = shape?.ToArray() ?? Array.Empty<int>();
        ElementCount = Math.Max(0, elementCount);
        Preview = preview?.Take(8).ToArray() ?? Array.Empty<float>();
        ByteLength = bytes?.LongLength ?? 0;
        Sha256 = bytes == null || bytes.Length == 0
            ? string.Empty
            : Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
        SourceClassification = sourceClassification ?? string.Empty;
        SourcePath = sourcePath ?? string.Empty;
    }

    /// <summary>Gets the exact engine tensor name.</summary>
    public string TensorName { get; }

    /// <summary>Gets tensor dimension extents in tensor order.</summary>
    public IReadOnlyList<int> Shape { get; }

    /// <summary>Gets element count.</summary>
    public int ElementCount { get; }

    /// <summary>Gets byte length.</summary>
    public long ByteLength { get; }

    /// <summary>Gets preview.</summary>
    public IReadOnlyList<float> Preview { get; }

    /// <summary>Gets sha256.</summary>
    public string Sha256 { get; }

    /// <summary>Gets source classification.</summary>
    public string SourceClassification { get; }

    /// <summary>Gets source path.</summary>
    public string SourcePath { get; }

    private static byte[] ToBytes(IReadOnlyList<float>? values)
    {
        if (values == null || values.Count == 0)
        {
            return Array.Empty<byte>();
        }

        float[] copy = values.ToArray();
        byte[] bytes = new byte[checked(copy.Length * sizeof(float))];
        Buffer.BlockCopy(copy, 0, bytes, 0, bytes.Length);
        return bytes;
    }
}

/// <summary>Records a tensor comparison, mismatch counts and maximum numeric errors.</summary>
public sealed class OnnxEngineReferenceTensorComparisonArtifact
{
    /// <summary>Creates onnx engine reference tensor comparison artifact from the supplied values.</summary>
    public OnnxEngineReferenceTensorComparisonArtifact(
        string tensorName,
        string referencePath,
        string referenceSha256,
        string referenceSourceClassification,
        IReadOnlyList<int> actualShape,
        IReadOnlyList<int> referenceShape,
        int actualElementCount,
        int referenceElementCount,
        int comparedElementCount,
        int mismatchCount,
        int firstMismatchIndex,
        float maximumAbsoluteError,
        float maximumRelativeError,
        bool passed,
        string diagnostic)
    {
        TensorName = tensorName ?? string.Empty;
        ReferencePath = referencePath ?? string.Empty;
        ReferenceSha256 = referenceSha256 ?? string.Empty;
        ReferenceSourceClassification = referenceSourceClassification ?? string.Empty;
        ActualShape = actualShape?.ToArray() ?? Array.Empty<int>();
        ReferenceShape = referenceShape?.ToArray() ?? Array.Empty<int>();
        ActualElementCount = Math.Max(0, actualElementCount);
        ReferenceElementCount = Math.Max(0, referenceElementCount);
        ComparedElementCount = Math.Max(0, comparedElementCount);
        MismatchCount = Math.Max(0, mismatchCount);
        FirstMismatchIndex = firstMismatchIndex;
        MaximumAbsoluteError = maximumAbsoluteError;
        MaximumRelativeError = maximumRelativeError;
        Passed = passed;
        Diagnostic = diagnostic ?? string.Empty;
    }

    /// <summary>Gets the exact engine tensor name.</summary>
    public string TensorName { get; }

    /// <summary>Gets reference path.</summary>
    public string ReferencePath { get; }

    /// <summary>Gets reference sha256.</summary>
    public string ReferenceSha256 { get; }

    /// <summary>Gets reference source classification.</summary>
    public string ReferenceSourceClassification { get; }

    /// <summary>Gets actual shape.</summary>
    public IReadOnlyList<int> ActualShape { get; }

    /// <summary>Gets reference shape.</summary>
    public IReadOnlyList<int> ReferenceShape { get; }

    /// <summary>Gets actual element count.</summary>
    public int ActualElementCount { get; }

    /// <summary>Gets reference element count.</summary>
    public int ReferenceElementCount { get; }

    /// <summary>Gets compared element count.</summary>
    public int ComparedElementCount { get; }

    /// <summary>Gets mismatch count.</summary>
    public int MismatchCount { get; }

    /// <summary>Gets first mismatch index.</summary>
    public int FirstMismatchIndex { get; }

    /// <summary>Gets maximum absolute error.</summary>
    public float MaximumAbsoluteError { get; }

    /// <summary>Gets maximum relative error.</summary>
    public float MaximumRelativeError { get; }

    /// <summary>Gets passed.</summary>
    public bool Passed { get; }

    /// <summary>Gets diagnostic.</summary>
    public string Diagnostic { get; }
}

/// <summary>Aggregates per-tensor reference comparisons with their tolerance policies.</summary>
public sealed class OnnxEngineReferenceValidationArtifact
{
    /// <summary>Creates onnx engine reference validation artifact from the supplied values.</summary>
    public OnnxEngineReferenceValidationArtifact(
        bool requested,
        bool completed,
        bool passed,
        float absoluteTolerance,
        float relativeTolerance,
        string nanPolicy,
        string infinityPolicy,
        IReadOnlyList<string> diagnostics,
        IReadOnlyList<OnnxEngineReferenceTensorComparisonArtifact> tensorComparisons)
    {
        Requested = requested;
        Completed = completed;
        Passed = passed;
        AbsoluteTolerance = absoluteTolerance;
        RelativeTolerance = relativeTolerance;
        NaNPolicy = nanPolicy ?? string.Empty;
        InfinityPolicy = infinityPolicy ?? string.Empty;
        Diagnostics = diagnostics?.ToArray() ?? Array.Empty<string>();
        TensorComparisons = tensorComparisons?.ToArray() ?? Array.Empty<OnnxEngineReferenceTensorComparisonArtifact>();
    }

    /// <summary>Gets a reference-validation record indicating validation was not requested.</summary>
    public static OnnxEngineReferenceValidationArtifact NotRequested { get; } = new OnnxEngineReferenceValidationArtifact(
        requested: false,
        completed: false,
        passed: false,
        absoluteTolerance: 0.0f,
        relativeTolerance: 0.0f,
        nanPolicy: "reject",
        infinityPolicy: "exact",
        diagnostics: Array.Empty<string>(),
        tensorComparisons: Array.Empty<OnnxEngineReferenceTensorComparisonArtifact>());

    /// <summary>Gets requested.</summary>
    public bool Requested { get; }

    /// <summary>Gets completed.</summary>
    public bool Completed { get; }

    /// <summary>Gets passed.</summary>
    public bool Passed { get; }

    /// <summary>Gets the allowed absolute error for finite scalar comparisons.</summary>
    public float AbsoluteTolerance { get; }

    /// <summary>Gets the allowed relative error for finite scalar comparisons.</summary>
    public float RelativeTolerance { get; }

    /// <summary>Gets the explicit policy for comparing NaN values.</summary>
    public string NaNPolicy { get; }

    /// <summary>Gets the explicit policy for comparing infinity values.</summary>
    public string InfinityPolicy { get; }

    /// <summary>Gets diagnostics.</summary>
    public IReadOnlyList<string> Diagnostics { get; }

    /// <summary>Gets tensor comparisons.</summary>
    public IReadOnlyList<OnnxEngineReferenceTensorComparisonArtifact> TensorComparisons { get; }
}
