using System;
using System.Collections.Generic;
using System.Globalization;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Specifies benchmark, output-capture and numeric-reference options.</summary>
public sealed class TrtexecLikeRuntimeOptions
{
    /// <summary>Creates trtexec like runtime options from the supplied values.</summary>
    public TrtexecLikeRuntimeOptions(
        bool noDataTransfers,
        bool useSpinWait,
        int? threads,
        int? avgRuns,
        float? percentile,
        int? sleepTimeMilliseconds,
        int? idleTimeMilliseconds,
        int? infStreams,
        string loadInputs,
        bool dumpOutput,
        string dumpRawBindingsToFile,
        string exportOutputPath,
        string exportTimesPath,
        string exportProfilePath,
        string saveProfilePath,
        string referenceOutputs = "",
        float referenceAbsoluteTolerance = 0.0f,
        float referenceRelativeTolerance = 0.0f,
        TrtexecLikeReferenceNaNPolicy referenceNaNPolicy = TrtexecLikeReferenceNaNPolicy.Reject,
        TrtexecLikeReferenceInfinityPolicy referenceInfinityPolicy = TrtexecLikeReferenceInfinityPolicy.Exact)
    {
        if (threads.HasValue && threads.Value <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(threads), "Thread count must be positive.");
        }
        if (avgRuns.HasValue && avgRuns.Value <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(avgRuns), "Average-run window must be positive.");
        }
        if (percentile.HasValue && (percentile.Value < 0 || percentile.Value > 100))
        {
            throw new ArgumentOutOfRangeException(nameof(percentile), "Percentile must be between 0 and 100.");
        }
        if (sleepTimeMilliseconds.HasValue && sleepTimeMilliseconds.Value < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(sleepTimeMilliseconds), "Sleep time must be non-negative.");
        }
        if (idleTimeMilliseconds.HasValue && idleTimeMilliseconds.Value < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(idleTimeMilliseconds), "Idle time must be non-negative.");
        }
        if (infStreams.HasValue && infStreams.Value <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(infStreams), "Inference stream count must be positive.");
        }
        if (!float.IsFinite(referenceAbsoluteTolerance) || referenceAbsoluteTolerance < 0.0f)
        {
            throw new ArgumentOutOfRangeException(nameof(referenceAbsoluteTolerance), "Reference absolute tolerance must be finite and non-negative.");
        }
        if (!float.IsFinite(referenceRelativeTolerance) || referenceRelativeTolerance < 0.0f)
        {
            throw new ArgumentOutOfRangeException(nameof(referenceRelativeTolerance), "Reference relative tolerance must be finite and non-negative.");
        }
        NoDataTransfers = noDataTransfers;
        UseSpinWait = useSpinWait;
        Threads = threads;
        AvgRuns = avgRuns;
        Percentile = percentile;
        SleepTimeMilliseconds = sleepTimeMilliseconds;
        IdleTimeMilliseconds = idleTimeMilliseconds;
        InfStreams = infStreams;
        LoadInputs = loadInputs ?? string.Empty;
        DumpOutput = dumpOutput;
        DumpRawBindingsToFile = dumpRawBindingsToFile ?? string.Empty;
        ExportOutputPath = exportOutputPath ?? string.Empty;
        ExportTimesPath = exportTimesPath ?? string.Empty;
        ExportProfilePath = exportProfilePath ?? string.Empty;
        SaveProfilePath = saveProfilePath ?? string.Empty;
        ReferenceOutputs = referenceOutputs ?? string.Empty;
        ReferenceAbsoluteTolerance = referenceAbsoluteTolerance;
        ReferenceRelativeTolerance = referenceRelativeTolerance;
        ReferenceNaNPolicy = referenceNaNPolicy;
        ReferenceInfinityPolicy = referenceInfinityPolicy;
    }

    /// <summary>Gets the default option values.</summary>
    public static TrtexecLikeRuntimeOptions Default { get; } = new TrtexecLikeRuntimeOptions(
        false,
        false,
        null,
        null,
        null,
        null,
        null,
        null,
        string.Empty,
        false,
        string.Empty,
        string.Empty,
        string.Empty,
        string.Empty,
        string.Empty);

    /// <summary>Gets no data transfers.</summary>
    public bool NoDataTransfers { get; }

    /// <summary>Gets use spin wait.</summary>
    public bool UseSpinWait { get; }

    /// <summary>Gets threads.</summary>
    public int? Threads { get; }

    /// <summary>Gets whether official boolean thread mode was requested. 获取是否请求了官方布尔线程模式。</summary>
    public bool UseThreads => Threads.HasValue;

    /// <summary>Gets avg runs.</summary>
    public int? AvgRuns { get; }

    /// <summary>Gets percentile.</summary>
    public float? Percentile { get; }

    /// <summary>Gets sleep time milliseconds.</summary>
    public int? SleepTimeMilliseconds { get; }

    /// <summary>Gets idle time milliseconds.</summary>
    public int? IdleTimeMilliseconds { get; }

    /// <summary>Gets inf streams.</summary>
    public int? InfStreams { get; }

    /// <summary>Gets load inputs.</summary>
    public string LoadInputs { get; }

    /// <summary>Gets dump output.</summary>
    public bool DumpOutput { get; }

    /// <summary>Gets dump raw bindings to file.</summary>
    public string DumpRawBindingsToFile { get; }

    /// <summary>Gets export output path.</summary>
    public string ExportOutputPath { get; }

    /// <summary>Gets export times path.</summary>
    public string ExportTimesPath { get; }

    /// <summary>Gets export profile path.</summary>
    public string ExportProfilePath { get; }

    /// <summary>Gets save profile path.</summary>
    public string SaveProfilePath { get; }

    /// <summary>Gets reference outputs.</summary>
    public string ReferenceOutputs { get; }

    /// <summary>Gets the configured absolute numeric-reference tolerance.</summary>
    public float ReferenceAbsoluteTolerance { get; }

    /// <summary>Gets the configured relative numeric-reference tolerance.</summary>
    public float ReferenceRelativeTolerance { get; }

    /// <summary>Gets the NaN handling policy for runtime references.</summary>
    public TrtexecLikeReferenceNaNPolicy ReferenceNaNPolicy { get; }

    /// <summary>Gets the infinity handling policy for runtime references.</summary>
    public TrtexecLikeReferenceInfinityPolicy ReferenceInfinityPolicy { get; }

    /// <summary>Gets whether configured runtime options request numeric-reference validation.</summary>
    public bool RequestsReferenceValidation => !string.IsNullOrWhiteSpace(ReferenceOutputs);

    /// <summary>Gets whether configured runtime options request output capture.</summary>
    public bool RequestsOutputCapture =>
        DumpOutput ||
        !string.IsNullOrWhiteSpace(DumpRawBindingsToFile) ||
        !string.IsNullOrWhiteSpace(ExportOutputPath) ||
        RequestsReferenceValidation;

    /// <summary>Gets whether copied runtime diagnostics are available.</summary>
    public bool HasRuntimeDiagnostics =>
        NoDataTransfers ||
        UseSpinWait ||
        Threads.HasValue ||
        AvgRuns.HasValue ||
        Percentile.HasValue ||
        SleepTimeMilliseconds.HasValue ||
        IdleTimeMilliseconds.HasValue ||
        InfStreams.HasValue ||
        !string.IsNullOrWhiteSpace(LoadInputs) ||
        DumpOutput ||
        !string.IsNullOrWhiteSpace(DumpRawBindingsToFile) ||
        !string.IsNullOrWhiteSpace(ExportOutputPath) ||
        !string.IsNullOrWhiteSpace(ExportTimesPath) ||
        !string.IsNullOrWhiteSpace(ExportProfilePath) ||
        !string.IsNullOrWhiteSpace(SaveProfilePath) ||
        RequestsReferenceValidation;

    /// <summary>Formats the configured deployment controls as command arguments.</summary>
    public IReadOnlyList<string> ToArgumentSegments()
    {
        List<string> args = new List<string>();
        AddSwitch(args, "--noDataTransfers", NoDataTransfers);
        AddSwitch(args, "--useSpinWait", UseSpinWait);
        AddSwitch(args, "--threads", UseThreads);
        Add(args, "--avgRuns", FormatNullable(AvgRuns));
        Add(args, "--percentile", Percentile.HasValue ? Percentile.Value.ToString(CultureInfo.InvariantCulture) : string.Empty);
        Add(args, "--sleepTime", FormatNullable(SleepTimeMilliseconds));
        Add(args, "--idleTime", FormatNullable(IdleTimeMilliseconds));
        Add(args, "--infStreams", FormatNullable(InfStreams));
        Add(args, "--loadInputs", LoadInputs);
        AddSwitch(args, "--dumpOutput", DumpOutput);
        Add(args, "--dumpRawBindingsToFile", DumpRawBindingsToFile);
        Add(args, "--exportOutput", ExportOutputPath);
        Add(args, "--exportTimes", ExportTimesPath);
        Add(args, "--exportProfile", ExportProfilePath);
        Add(args, "--saveProfile", SaveProfilePath);
        Add(args, "--referenceOutputs", ReferenceOutputs);
        if (RequestsReferenceValidation)
        {
            Add(args, "--referenceAbsTolerance", ReferenceAbsoluteTolerance.ToString("R", CultureInfo.InvariantCulture));
            Add(args, "--referenceRelTolerance", ReferenceRelativeTolerance.ToString("R", CultureInfo.InvariantCulture));
            Add(args, "--referenceNaNPolicy", ReferenceNaNPolicy.ToString().ToLowerInvariant());
            Add(args, "--referenceInfinityPolicy", ReferenceInfinityPolicy.ToString().ToLowerInvariant());
        }
        return args;
    }

    /// <summary>Returns diagnostic text for the configured deployment controls.</summary>
    public IReadOnlyList<string> ToDiagnostics()
    {
        List<string> diagnostics = new List<string>();
        if (!HasRuntimeDiagnostics)
        {
            return diagnostics;
        }

        diagnostics.Add("Runtime benchmark/output options are recorded and supported controls are conditionally applied by the bounded runtime; tensor correctness still requires output readback plus model-specific validation.");
        AddDiagnostic(diagnostics, "NoDataTransfers", NoDataTransfers);
        AddDiagnostic(diagnostics, "UseSpinWait", UseSpinWait);
        AddDiagnostic(diagnostics, "Threads", Threads);
        AddDiagnostic(diagnostics, "AvgRuns", AvgRuns);
        AddDiagnostic(diagnostics, "Percentile", Percentile);
        AddDiagnostic(diagnostics, "SleepTimeMs", SleepTimeMilliseconds);
        AddDiagnostic(diagnostics, "IdleTimeMs", IdleTimeMilliseconds);
        AddDiagnostic(diagnostics, "InfStreams", InfStreams);
        AddDiagnostic(diagnostics, "LoadInputs", LoadInputs);
        AddDiagnostic(diagnostics, "DumpOutput", DumpOutput);
        AddDiagnostic(diagnostics, "DumpRawBindingsToFile", DumpRawBindingsToFile);
        AddDiagnostic(diagnostics, "ExportOutput", ExportOutputPath);
        AddDiagnostic(diagnostics, "ExportTimes", ExportTimesPath);
        AddDiagnostic(diagnostics, "ExportProfile", ExportProfilePath);
        AddDiagnostic(diagnostics, "SaveProfile", SaveProfilePath);
        AddDiagnostic(diagnostics, "ReferenceOutputs", ReferenceOutputs);
        if (RequestsReferenceValidation)
        {
            diagnostics.Add("ReferenceAbsTolerance=" + ReferenceAbsoluteTolerance.ToString("R", CultureInfo.InvariantCulture));
            diagnostics.Add("ReferenceRelTolerance=" + ReferenceRelativeTolerance.ToString("R", CultureInfo.InvariantCulture));
            diagnostics.Add("ReferenceNaNPolicy=" + ReferenceNaNPolicy.ToString().ToLowerInvariant());
            diagnostics.Add("ReferenceInfinityPolicy=" + ReferenceInfinityPolicy.ToString().ToLowerInvariant());
        }
        return diagnostics;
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

    private static void AddDiagnostic(List<string> diagnostics, string name, string value)
    {
        if (!string.IsNullOrWhiteSpace(value))
        {
            diagnostics.Add(name + "=" + value);
        }
    }

    private static void AddDiagnostic(List<string> diagnostics, string name, bool enabled)
    {
        if (enabled)
        {
            diagnostics.Add(name + "=True");
        }
    }

    private static void AddDiagnostic(List<string> diagnostics, string name, int? value)
    {
        if (value.HasValue)
        {
            diagnostics.Add(name + "=" + value.Value.ToString(CultureInfo.InvariantCulture));
        }
    }

    private static void AddDiagnostic(List<string> diagnostics, string name, float? value)
    {
        if (value.HasValue)
        {
            diagnostics.Add(name + "=" + value.Value.ToString(CultureInfo.InvariantCulture));
        }
    }

    private static string FormatNullable(int? value)
    {
        return value.HasValue ? value.Value.ToString(CultureInfo.InvariantCulture) : string.Empty;
    }

    private static string QuoteIfNeeded(string value)
    {
        return value.IndexOf(' ') >= 0 ? "\"" + value + "\"" : value;
    }
}

/// <summary>Specifies how reference comparisons handle NaN values.</summary>
public enum TrtexecLikeReferenceNaNPolicy
{
    /// <summary>Rejects comparisons containing NaN.</summary>
    Reject = 0,
    /// <summary>Treats paired NaN values as equal; finite values use numeric tolerances.</summary>
    Equal = 1
}

/// <summary>Specifies how reference comparisons handle infinity values.</summary>
public enum TrtexecLikeReferenceInfinityPolicy
{
    /// <summary>Requires the same signed infinity on both sides.</summary>
    Exact = 0,
    /// <summary>Rejects comparisons containing infinity.</summary>
    Reject = 1
}
