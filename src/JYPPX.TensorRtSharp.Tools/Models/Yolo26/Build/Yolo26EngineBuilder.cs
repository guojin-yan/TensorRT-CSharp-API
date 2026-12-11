using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Tools.Models.Yolo26;

/// <summary>Configures a bounded YOLO26 build and its independent Engine/Timing Cache assets.</summary>
public sealed class Yolo26EngineBuildOptions
{
    /// <summary>Gets or sets the caller-owned engine cache directory.</summary>
    public string CacheDirectory { get; set; } = "";
    /// <summary>Gets or sets explicit cache use policy.</summary>
    public EngineArtifactCachePolicy CachePolicy { get; set; } = EngineArtifactCachePolicy.ReadWrite;
    /// <summary>Gets or sets the cross-process key lock timeout.</summary>
    public TimeSpan CacheLockTimeout { get; set; } = TimeSpan.FromMinutes(10);
    /// <summary>Gets or sets the TensorRT workspace limit.</summary>
    public ulong WorkspaceBytes { get; set; } = 536870912;
    /// <summary>Gets or sets explicit mixed FP16 convolution execution in a strongly typed graph. Actual precision and accuracy require Inspector/reference evidence.</summary>
    public bool Fp16 { get; set; }
    /// <summary>Gets or sets exact convolution names to run in FP16; empty uses the task policy (first model convolution, a qualified final box convolution for pinned n Segment/OBB, the final feature convolution for pinned n Classify, or a final keypoint convolution for pinned n Pose). Every selected output returns to FP32. Accuracy remains model-specific.</summary>
    public IReadOnlyList<string> Fp16ConvolutionLayers { get; set; } = Array.Empty<string>();
    /// <summary>Gets or sets permission for TensorRT to select reduced-mantissa TF32 tactics for Float32 tensors. False is the correctness baseline. True requires independent model accuracy validation and uses a separate cache identity.</summary>
    public bool Tf32 { get; set; }
    /// <summary>Gets or sets the builder optimization level [0,5].</summary>
    public int BuilderOptimizationLevel { get; set; } = 3;
    /// <summary>Gets or sets inspection and input/output budgets.</summary>
    public Yolo26OnnxInspectionOptions InspectionOptions { get; set; } = new Yolo26OnnxInspectionOptions();
    /// <summary>Gets or sets optional min H/W; both must remain inside the embedded image Profile.</summary>
    public int? MinimumHeight { get; set; }
    /// <summary>Gets or sets optional minimum width.</summary>
    public int? MinimumWidth { get; set; }
    /// <summary>Gets or sets optional optimum height.</summary>
    public int? OptimumHeight { get; set; }
    /// <summary>Gets or sets optional optimum width.</summary>
    public int? OptimumWidth { get; set; }
    /// <summary>Gets or sets optional maximum height.</summary>
    public int? MaximumHeight { get; set; }
    /// <summary>Gets or sets optional maximum width.</summary>
    public int? MaximumWidth { get; set; }
    /// <summary>Gets or sets a separately verified timing cache. Its .manifest.json sidecar is mandatory.</summary>
    public string TimingCacheInputPath { get; set; } = "";
    /// <summary>Gets or sets the expected timing cache SHA256. Mismatch is always rejected.</summary>
    public string TimingCacheInputSha256 { get; set; } = "";
}

/// <summary>Reports verified engine bytes and static build qualification, independently of model accuracy tests.</summary>
public sealed class Yolo26EngineBuildResult
{
    internal Yolo26EngineBuildResult(Yolo26ModelContract contract, EngineArtifactCacheResult cache, string key, string identity)
    { Contract = contract; Cache = cache; CacheKey = key; CanonicalIdentityJson = identity; }
    /// <summary>Gets the validated immutable graph contract.</summary>
    public Yolo26ModelContract Contract { get; }
    /// <summary>Gets cache integrity and independent engine bytes.</summary>
    public EngineArtifactCacheResult Cache { get; }
    /// <summary>Gets the canonical model/config/environment cache key.</summary>
    public string CacheKey { get; }
    /// <summary>Gets exact fingerprint bytes used for cache identity.</summary>
    public string CanonicalIdentityJson { get; }
    /// <summary>Gets whether parser/build/reload I/O checks passed; accuracy and release validation remain separate.</summary>
    public bool RuntimeEligible => true;
}

/// <summary>Inspects self-contained ONNX, reuses the general build service, and publishes only verified complete engines.</summary>
public sealed class Yolo26EngineBuilder
{
    /// <summary>Builds or loads an engine for the current CUDA device using the verified TensorRT 10.11 line.</summary>
    public Yolo26EngineBuildResult Build(string onnxPath, Yolo26EngineBuildOptions options)
    {
        if (options == null) throw new ArgumentNullException(nameof(options));
        var inspection = Yolo26OnnxInspector.Inspect(onnxPath, options.InspectionOptions);
        if (!inspection.IsCompatible) throw new EngineArtifactCacheException(inspection.Diagnostics[0].Code, inspection.Diagnostics[0].Message);
        Yolo26ModelContract contract = inspection.Contract!;
        string embeddedUpstream = contract.Data.TryGetProperty("modelScale", out var scale) ? scale.GetString() ?? "" : "";
        if (string.IsNullOrWhiteSpace(options.CacheDirectory)) throw new ArgumentException("CacheDirectory is required.", nameof(options));
        if (options.WorkspaceBytes == 0 || options.BuilderOptimizationLevel < 0 || options.BuilderOptimizationLevel > 5)
            throw new ArgumentOutOfRangeException(nameof(options), "Workspace and optimization level are invalid.");
        int[] min = Shape(contract.MinimumImageShape, options.MinimumHeight, options.MinimumWidth);
        int[] opt = Shape(contract.OptimumImageShape, options.OptimumHeight, options.OptimumWidth);
        int[] max = Shape(contract.MaximumImageShape, options.MaximumHeight, options.MaximumWidth);
        for (int i = 0; i < 4; i++)
            if (min[i] < contract.MinimumImageShape[i] || max[i] > contract.MaximumImageShape[i] || min[i] > opt[i] || opt[i] > max[i])
                throw new EngineArtifactCacheException("InputShapeOutsideProfile", "Requested Profile exceeds contract or min/opt/max order.");
        string cacheRoot = options.CacheDirectory;
        bool fp16 = options.Fp16, tf32 = options.Tf32;
        string? tf32Override = Environment.GetEnvironmentVariable("NVIDIA_TF32_OVERRIDE");
        string[] halfLayers = (options.Fp16ConvolutionLayers ?? throw new ArgumentException("FP16 convolution names cannot be null.")).ToArray();
        if (halfLayers.Length > 256 || halfLayers.Any(x => string.IsNullOrWhiteSpace(x) || x.Length > 4096) ||
            halfLayers.Distinct(StringComparer.Ordinal).Count() != halfLayers.Length || !fp16 && halfLayers.Length != 0)
            throw new ArgumentException("FP16 convolution names must be unique, bounded and require Fp16=true.");
        // The pinned n OBB head is sensitive to early-feature rounding. This explicit
        // final box convolution keeps its first observed reference results within gates.
        // Other upstream scales/names must provide exact layers and their own accuracy evidence.
        if (fp16 && halfLayers.Length == 0 && (contract.Task == "obb" || contract.Task == "segment"))
        {
            if (embeddedUpstream != "n") throw new NotSupportedException("Segment/OBB FP16 default policy is qualified only for pinned n graph names; specify tested exact layers for other scales.");
            halfLayers = new[] { "/model.23/one2one_cv2.0/one2one_cv2.0.2/Conv" };
        }
        // The first Classify convolution exceeded the fixed score-error gate on a
        // non-square input on Windows. Both platforms qualify the final feature
        // convolution without changing the public threshold or the output graph.
        if (fp16 && halfLayers.Length == 0 && contract.Task == "classify")
        {
            if (embeddedUpstream != "n") throw new NotSupportedException("Classify FP16 default policy is qualified only for pinned n graph names; specify tested exact layers for other scales.");
            halfLayers = new[] { "/model.10/conv/conv/Conv" };
        }
        // Keep Pose detection scores in Float32: early Half feature rounding can
        // move a detection across the fixed score threshold. Only the qualified
        // final keypoint branch is rounded, with independent keypoint validation.
        if (fp16 && halfLayers.Length == 0 && contract.Task == "pose")
        {
            if (embeddedUpstream != "n") throw new NotSupportedException("Pose FP16 default policy is qualified only for pinned n graph names; specify tested exact layers for other scales.");
            halfLayers = new[] { "/model.23/one2one_cv4_kpts.0/Conv" };
        }
        ulong workspace = options.WorkspaceBytes;
        int optimization = options.BuilderOptimizationLevel;
        string timingInput = options.TimingCacheInputPath;
        string expectedTimingSha = options.TimingCacheInputSha256;
        var version = TensorRtEnvironmentProbe.GetGlobalRuntimeVersion(TensorRtApiLine.TensorRt10);
        if (version.Major != 10 || version.Minor != 11) throw new NotSupportedException("YOLO26 4.0.1 builds require TensorRT 10.11.");
        var environment = TensorRtEnvironmentProbe.GetCurrent();
        var device = CudaDevice.GetInfo(CudaDevice.Current);
        string bridgePath = LoadedBridgePath();
        var fingerprint = new {
            tensorRt = RuntimeCompatibilityFingerprint(version), cudaRuntime = CudaDevice.RuntimeVersion, cudaDriver = CudaDevice.DriverVersion,
            gpu = new { device.Name, device.Major, device.Minor, device.TotalGlobalMemory },
            os = RuntimeInformation.OSDescription, architecture = RuntimeInformation.ProcessArchitecture.ToString(),
            coreVersion = Version(typeof(TensorRtEngine).Assembly), cudaVersion = Version(typeof(CudaDevice).Assembly),
            toolsVersion = Version(typeof(Yolo26EngineBuilder).Assembly),
            coreAssemblySha256 = FileHash(typeof(TensorRtEngine).Assembly.Location),
            toolsAssemblySha256 = FileHash(typeof(Yolo26EngineBuilder).Assembly.Location),
            nativeBridgeSha256 = FileHash(bridgePath), bridgeAbiVersion = environment.RuntimeInfo.AbiVersion,
            precision = fp16 ? "mixed-fp16-explicit-convolution-casts-v1" : "fp32", tf32, workspaceBytes = workspace, builderOptimizationLevel = optimization,
            precisionPolicy = PrecisionCompatibilityFingerprint(tf32, tf32Override),
            fp16LayerSelection = fp16 ? (halfLayers.Length == 0 ? "first-model-convolution" : "exact-layer-names") : "none",
            fp16ConvolutionLayers = halfLayers,
            tacticSources = "TensorRT-default", plugins = Array.Empty<string>() };
        string environmentJson = Canonical(fingerprint);
        string fingerprintSha = Hash(environmentJson);
        string timingSha = "";
        if (!string.IsNullOrWhiteSpace(timingInput))
        {
            if (new FileInfo(timingInput).Length > 536870912) throw new EngineArtifactCacheException("ResourceLimitExceeded", "Timing cache exceeds 512 MiB.");
            timingSha = FileHash(timingInput);
            if (timingSha != expectedTimingSha) throw new EngineArtifactCacheException("EngineCacheCorrupted", "Timing cache input SHA256 mismatch.");
            string sidecar = timingInput + ".manifest.json";
            if (!File.Exists(sidecar) && Path.GetFileName(timingInput) == "timing.cache")
                sidecar = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(timingInput))!, "timing-cache.manifest.json");
            if (!File.Exists(sidecar) || new FileInfo(sidecar).Length > 1048576) throw new EngineArtifactCacheException("EngineCacheIncompatible", "Verified timing cache manifest is missing or oversized.");
            using var manifest = JsonDocument.Parse(File.ReadAllBytes(sidecar));
            if (manifest.RootElement.GetProperty("environmentFingerprint").GetString() != fingerprintSha || manifest.RootElement.GetProperty("outputSha256").GetString() != timingSha)
                throw new EngineArtifactCacheException("EngineCacheIncompatible", "Timing cache environment/hash mismatch; ignoreMismatch is false.");
        }
        object[] controls = Yolo26Controls.Identity(contract);
        string identity = Canonical(new { schemaVersion = 3, onnxSha256 = inspection.OnnxSha256, contractSha256 = contract.Sha256,
            environment = fingerprint, profile = new { min, opt, max }, controls, timingCacheInputSha256 = timingSha });
        string key = Hash(identity);
        var cache = new EngineArtifactCache(cacheRoot, options.CacheLockTimeout, options.CachePolicy);
        var cached = cache.GetOrBuild(key, directory => {
            string stableOnnx = Path.Combine(directory, "building.onnx");
            File.Copy(onnxPath, stableOnnx);
            if (FileHash(stableOnnx) != inspection.OnnxSha256) throw new EngineArtifactCacheException("OnnxMalformed", "ONNX changed after inspection.");
            string stableTiming = "";
            if (timingSha.Length != 0)
            {
                stableTiming = Path.Combine(directory, "timing.input");
                File.Copy(timingInput, stableTiming);
                if (FileHash(stableTiming) != timingSha) throw new EngineArtifactCacheException("EngineCacheCorrupted", "Timing input changed before build.");
            }
            string timingOutput = Path.Combine(directory, "timing.cache");
            var deployment = new TrtexecLikeDeploymentOptions(null, optimization, null, null, false, "", Array.Empty<TrtexecLikeMemoryPoolSize>(),
                "", "", "", false, "", fp16, null, null, "", "", "", false, false, false, false, "", false, false, false,
                false, false, null, timingOutput, false, false, false, false);
            var profile = new EngineBuildProfile(new[] { new EngineBuildShape("images", min) }, new[] { new EngineBuildShape("images", opt) }, new[] { new EngineBuildShape("images", max) });
            var buildOptions = new OnnxEngineBuildOptions(TensorRtApiLine.TensorRt10, stableOnnx, Path.Combine(directory, "model.engine"), "",
                false, false, false, tf32, workspace, stableTiming, true, true, false, 1, profile, "", "", "detailed", false,
                Path.Combine(directory, "layer-info.json"), deployment, TrtexecLikeRuntimeOptions.Default, "Yolo26EngineBuilder", Array.Empty<string>());
            Yolo26PrecisionEditScope? precisionEdits = null;
            var shapeControls = new List<string>();
            OnnxEngineBuildResult built;
            try
            {
                built = new OnnxEngineBuildService().ExecuteValidated(buildOptions, network => {
                    ValidateNetwork(network, contract);
                    for (int i = 0; i < network.InputCount; i++)
                    {
                        using var input = network.GetInput(i);
                        if (!input.IsShapeTensor) continue;
                        if (input.DataType != TensorRtDataType.Int32 || input.Name == "images")
                            throw new InvalidDataException("Only declared Int32 controls may be shape inputs: " + input.Name);
                        shapeControls.Add(input.Name);
                    }
                    if (fp16) precisionEdits = Yolo26PrecisionEditScope.Apply(network, halfLayers);
                }, shapeProfile => {
                    foreach (string name in shapeControls)
                    {
                        var values = Yolo26Controls.IntegerProfile(contract, name);
                        shapeProfile.SetShapeValues(name, values.Min, values.Opt, values.Max);
                    }
                });
            }
            finally { precisionEdits?.Dispose(); }
            if (!built.Success || built.Skipped || !built.Parsed || !built.EngineSaved)
                throw new EngineArtifactCacheException("TensorRtParserRejected", "Build did not complete: " + built.State + "; " + built.SkipReason);
            ValidateMetadata(built.BindingMetadata, contract);
            File.WriteAllText(Path.Combine(directory, "identity.json"), identity, new UTF8Encoding(false));
            File.WriteAllText(Path.Combine(directory, "contract.snapshot.json"), contract.CanonicalJson, new UTF8Encoding(false));
            object precisionEvidence = PrecisionEvidence(Path.Combine(directory, "layer-info.json"), fp16, tf32, tf32Override);
            File.WriteAllText(Path.Combine(directory, "build-report.json"), JsonSerializer.Serialize(new { built.State, built.ParserPreflightSnapshot,
                built.BindingMetadata, built.LayerInfoArtifact, built.TimingCacheArtifact, fingerprint, precisionEvidence, controls, shapeControls,
                runtimeDiagnostics = new { tensorRt = version.ToString(), version.HasGlobalLogger },
                selectedFp16Convolutions = precisionEdits?.Selected ?? Array.Empty<string>(), runtimeAccuracyValidated = false }), new UTF8Encoding(false));
            File.WriteAllText(Path.Combine(directory, "timing-cache.manifest.json"), Canonical(new { schemaVersion = 2, environmentFingerprint = fingerprintSha,
                inputSha256 = timingSha, outputSha256 = FileHash(timingOutput), ignoreMismatch = false }), new UTF8Encoding(false));
            File.Delete(stableOnnx);
            if (stableTiming.Length != 0) File.Delete(stableTiming);
        });
        using var logger = new TensorRtLogger(TensorRtApiLine.TensorRt10);
        using var runtime = new TensorRtRuntime(logger);
        using var engine = runtime.Deserialize(cached.GetEngineBytes());
        var metadata = OnnxEngineBindingMetadata.FromBindingReport(engine.GetBindingReport(0), "cache-independent-reload");
        ValidateMetadata(metadata, contract);
        foreach (var input in metadata.Tensors.Where(x => x.IOMode == "Input" && x.IsShapeInferenceIO))
        {
            var values = Yolo26Controls.IntegerProfile(contract, input.Name);
            foreach (var pair in new[] { (TensorRtOptimizationProfileSelector.Min, values.Min), (TensorRtOptimizationProfileSelector.Opt, values.Opt), (TensorRtOptimizationProfileSelector.Max, values.Max) })
            {
                long[] actual = engine.GetProfileTensorValuesV2(input.Name, 0, pair.Item1, pair.Item2.Length);
                if (actual.Length == 0) actual = engine.GetProfileTensorValues(input.Name, 0, pair.Item1, pair.Item2.Length).Select(x => (long)x).ToArray();
                if (!actual.SequenceEqual(pair.Item2.Select(x => (long)x))) throw new InvalidDataException("Engine control value Profile differs from contract: " + input.Name);
            }
        }
        return new Yolo26EngineBuildResult(contract, cached, key, identity);
    }

    // Global logger presence is process state, not engine or timing-cache compatibility.
    // Keep it in build diagnostics while retaining every stable vendor version field.
    internal static object RuntimeCompatibilityFingerprint(TensorRtGlobalRuntimeVersion version) => new {
        apiLine = version.Line.ToString(),
        inferLibVersion = version.InferLibVersion,
        major = version.Major,
        minor = version.Minor,
        patch = version.Patch,
        build = version.Build,
        onnxParserVersion = version.OnnxParserVersion
    };

    // This is the process setting supplied to NVIDIA, not a claim about every
    // tactic. Change the override only before starting a fresh build process.
    internal static object PrecisionCompatibilityFingerprint(bool tf32Allowed, string? nvidiaTf32Override) => new {
        schemaVersion = 1, tf32Allowed, nvidiaTf32Override
    };

    private static int[] Shape(IReadOnlyList<int> shape, int? height, int? width) => new[] { 1, height ?? shape[1], width ?? shape[2], 3 };
    internal static object PrecisionEvidence(string path, bool halfRequested, bool tf32Allowed, string? nvidiaTf32Override)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(path));
        var half = new List<object>(); var full = new List<object>(); var tf32 = new List<object>(); var other = new List<object>();
        foreach (var record in document.RootElement.GetProperty("Layers").EnumerateArray())
        {
            JsonElement layer = record.TryGetProperty("Information", out var information) ? information : record;
            string name = layer.TryGetProperty("Name", out var layerName) ? layerName.GetString() ?? "" : "",
                type = layer.TryGetProperty("LayerType", out var layerType) ? layerType.GetString() ?? "" : "unreported";
            string formats = layer.TryGetProperty("Outputs", out var outputs) ? string.Join(" ", outputs.EnumerateArray().Select(x =>
                x.TryGetProperty("Format/Datatype", out var format) ? format.GetString() : "")) : "";
            string tactic = layer.TryGetProperty("TacticName", out var tacticName) ? tacticName.GetString() ?? "" : "";
            if (tactic.Contains("tf32", StringComparison.OrdinalIgnoreCase))
                tf32.Add(new { name, type, formats, tactic });
            // Match datatype tokens: BFloat16 contains "Float" but is not Float32.
            if (Regex.IsMatch(formats, @"\b(?:Half|Float16)\b", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)
                && type.Contains("Convolution", StringComparison.OrdinalIgnoreCase))
                half.Add(new { name, type, formats });
            else if (Regex.IsMatch(formats, @"\bFloat(?:32)?\b", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant))
                full.Add(new { name, type, formats, reason = tf32Allowed
                    ? "Float32 tensor output; TF32 arithmetic is allowed and requires independent reference validation"
                    : halfRequested ? "explicit Float32 graph boundary; reference accuracy requires separate validation"
                    : "FP32 baseline with TF32 disabled" });
            else other.Add(new { name, type, formats });
        }
        if (halfRequested && half.Count == 0) throw new EngineArtifactCacheException("OutputContractMismatch", "Inspector did not report any actual Half convolution output.");
        return new { fp16ConvolutionOutputLayers = half.Count, fp32OutputLayers = full.Count, integerOrOtherOutputLayers = other.Count,
            fp16Convolutions = half, fp32Layers = full, layerInfoSha256 = FileHash(path), accumulatorPrecisionExposed = false,
            otherOutputLayers = other,
            tf32Allowed, nvidiaTf32Override, tf32NamedTacticLayerCount = tf32.Count, tf32NamedTactics = tf32,
            tacticPrecisionDerivedFromNames = true, zeroNamedTf32TacticsProvesNoTf32Execution = false,
            runtimeAccuracyValidated = false };
    }
    private static string Version(Assembly assembly) => assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? assembly.GetName().Version!.ToString();
    private static string Canonical(object value) => Yolo26CanonicalJson.Normalize(JsonSerializer.Serialize(value), 1048576);
    private static string Hash(string value) => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(value))).ToLowerInvariant();
    private static string FileHash(string path) { using var file = File.OpenRead(path); return Convert.ToHexString(SHA256.HashData(file)).ToLowerInvariant(); }
    private static string LoadedBridgePath()
    {
        using Process process = Process.GetCurrentProcess();
        var paths = process.Modules.Cast<ProcessModule>().Where(x => Path.GetFileNameWithoutExtension(x.FileName) is "jyppxtrtbridge" or "libjyppxtrtbridge").Select(x => x.FileName).ToArray();
        if (paths.Length != 1) throw new EngineArtifactCacheException("EngineCacheIncompatible", "Cannot uniquely fingerprint the actually loaded native Bridge.");
        return paths[0];
    }
    private static void ValidateNetwork(TensorRtNetworkDefinition network, Yolo26ModelContract contract)
    {
        if (network.InputCount != contract.Inputs.Count || network.OutputCount != contract.Outputs.Count) throw new InvalidDataException("Parser I/O count differs from contract.");
        for (int i = 0; i < network.InputCount + network.OutputCount; i++)
        {
            bool input = i < network.InputCount;
            int index = input ? i : i - network.InputCount;
            using TensorRtTensor tensor = input ? network.GetInput(index) : network.GetOutput(index);
            Check(tensor.Name, tensor.DataType.ToString(), tensor.Shape.Values, input ? contract.Inputs[index] : contract.Outputs[index]);
            if (input && tensor.Name == "target_size" && !tensor.IsShapeTensor)
                throw new InvalidDataException("target_size must participate in graph shape inference.");
        }
    }
    private static void ValidateMetadata(OnnxEngineBindingMetadata metadata, Yolo26ModelContract contract)
    {
        if (!metadata.Succeeded || metadata.Tensors.Count != contract.Inputs.Count + contract.Outputs.Count) throw new InvalidDataException("Engine I/O metadata unavailable or incomplete.");
        foreach (var tensor in metadata.Tensors)
        {
            var expected = (tensor.IOMode == "Input" ? contract.Inputs : contract.Outputs).SingleOrDefault(x => x.Name == tensor.Name);
            bool hostShape = tensor.IOMode == "Input" && tensor.IsShapeInferenceIO && expected?.DataType == "INT32" && tensor.Name != "images" && tensor.Location == "Host";
            if (expected == null || tensor.Location != "Device" && !hostShape || tensor.VectorizedDimension != -1 || tensor.EffectiveComponentsPerElement != 1 ||
                tensor.Name == "target_size" && !tensor.IsShapeInferenceIO)
                throw new InvalidDataException("Engine I/O layout or name mismatch: " + tensor.Name + "; mode=" + tensor.IOMode +
                    "; location=" + tensor.Location + "; vector=" + tensor.VectorizedDimension + "; components=" + tensor.EffectiveComponentsPerElement);
            Check(tensor.Name, tensor.DataType, tensor.EngineShape.ToArray(), expected);
        }
    }
    private static void Check(string name, string type, int[] shape, Yolo26TensorContract expected)
    {
        string dtype = expected.DataType == "FLOAT" ? "Float" : expected.DataType == "UINT8" ? "UInt8" : "Int32";
        if (name != expected.Name || type != dtype || shape.Length != expected.Dimensions.Count) throw new InvalidDataException("Parser/Engine I/O type/rank mismatch: " + name);
        for (int i = 0; i < shape.Length; i++)
            if (int.TryParse(expected.Dimensions[i], NumberStyles.None, CultureInfo.InvariantCulture, out int dimension) ? shape[i] != dimension : shape[i] != -1)
                throw new InvalidDataException("Parser/Engine I/O shape mismatch: " + name);
    }
}
