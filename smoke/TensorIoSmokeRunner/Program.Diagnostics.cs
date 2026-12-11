using System;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared;
using JYPPX.TensorRtSharp.Shared.Interop;

internal static partial class Program
{
    private static object CheckDeploymentDiagnostics()
    {
        NativeBridgeLibraryLoader.EnsureInitialized(typeof(Program).Assembly);
        int? abi = null;
        string? loaderFailure = null;
        try { abi = DiagnosticBridgeAbi(); }
        catch (Exception error) when (error is DllNotFoundException || error is EntryPointNotFoundException || error is BadImageFormatException)
        { loaderFailure = error.Message; }
        var probe = abi == 1 ? TensorRtEnvironmentProbe.ProbeRuntime(TensorRtApiLine.TensorRt10) : null;
        var dependencies = TensorRtEnvironmentProbe.ProbeNativeDependencies(TensorRtApiLine.TensorRt10);
        bool ready = abi == 1 && probe!.FirstFailure == null;
        string message = loaderFailure ?? (abi.HasValue && abi != 1 ? "Expected Bridge ABI 1, actual " + abi : probe?.FirstFailure?.Message ?? "");
        string code = ready ? "Ready" : abi.HasValue && abi != 1 ? "BridgeAbiMismatch"
            : message.Contains("libnvinfer", StringComparison.OrdinalIgnoreCase) || message.Contains("libnvonnxparser", StringComparison.OrdinalIgnoreCase)
                || message.Contains("libcudart", StringComparison.OrdinalIgnoreCase) || message.Contains("nvinfer_10", StringComparison.OrdinalIgnoreCase)
                ? "VendorRuntimeUnavailable"
            : message.Contains("entry point", StringComparison.OrdinalIgnoreCase) || message.Contains("entrypoint", StringComparison.OrdinalIgnoreCase)
                ? "BridgeAbiEntryPointMissing" : "NativeBridgeUnavailable";
        string action = code == "Ready" ? "Run the named tensor/reference regression for this deployment."
            : code == "VendorRuntimeUnavailable" ? "Install the matching TensorRT/CUDA vendor runtimes and verify loader paths; Bridge packages do not contain them."
            : code == "BridgeAbiEntryPointMissing" || code == "BridgeAbiMismatch" ? "Install the Bridge built for the exact Core API and TensorRT line."
            : "Install the platform-matching Bridge package and inspect native loader dependencies and search paths.";
        return new {
            schemaVersion = 1, status = ready ? "ready" : "rejected",
            recordedAtUtc = DateTimeOffset.UtcNow, os = RuntimeInformation.OSDescription,
            runtime = RuntimeInformation.FrameworkDescription, stage = !abi.HasValue ? "BridgeLoad" : abi != 1 ? "BridgeAbiCompatibility" : probe!.FirstFailure?.Name ?? "Completed",
            code, message, nextAction = action,
            expected = new { tensorRt = "10.11", bridgeAbi = 1, vendorRuntimeBundled = false },
            actual = new { bridgeAbi=abi, tensorRt = probe?.GlobalVersion?.ToString(),
                coreVersion = typeof(TensorRtEnvironmentProbe).Assembly.GetName().Version?.ToString(),
                coreSha256 = Hash(typeof(TensorRtEnvironmentProbe).Assembly.Location) },
            stages = probe?.Stages,
            bridgeCandidates = dependencies.NativeBridgeCandidates,
            loadedModules = dependencies.LoadedModules,
            dependencyDiagnostics = dependencies.Diagnostics,
            containsInputPayload = false, releaseGatesPromoted = false };
    }

    private static string Hash(string path)
    {
        using var source = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(source)).ToLowerInvariant();
    }

    [DllImport(BridgeConstants.NativeBridgeLibraryName, EntryPoint="jyppx_common_get_abi_version", CallingConvention=CallingConvention.Cdecl)]
    private static extern int DiagnosticBridgeAbi();
}
