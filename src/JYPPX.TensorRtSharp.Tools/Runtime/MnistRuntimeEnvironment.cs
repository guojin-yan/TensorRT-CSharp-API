using System;
using System.Runtime.InteropServices;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>
/// Captured runtime environment for one MNIST proof attempt.
/// 一次 MNIST proof 尝试所采集的运行环境。
/// </summary>
public sealed class MnistRuntimeEnvironment
{
    /// <summary>Creates mnist runtime environment from the supplied values.</summary>
    public MnistRuntimeEnvironment(
        string hostOs,
        string processArchitecture,
        string machineName,
        string gpuName,
        string computeCapability,
        ulong gpuMemoryBytes,
        int cudaDriverVersion,
        int cudaRuntimeVersion,
        string cudaToolkitVersion,
        string tensorRtVersion,
        string bridgeVersion)
    {
        HostOs = hostOs;
        ProcessArchitecture = processArchitecture;
        MachineName = machineName;
        GpuName = gpuName;
        ComputeCapability = computeCapability;
        GpuMemoryBytes = gpuMemoryBytes;
        CudaDriverVersion = cudaDriverVersion;
        CudaRuntimeVersion = cudaRuntimeVersion;
        CudaToolkitVersion = cudaToolkitVersion;
        TensorRtVersion = tensorRtVersion;
        BridgeVersion = bridgeVersion;
    }

    /// <summary>Gets host os.</summary>
    public string HostOs { get; }

    /// <summary>Gets process architecture.</summary>
    public string ProcessArchitecture { get; }

    /// <summary>Gets machine name.</summary>
    public string MachineName { get; }

    /// <summary>Gets gpu name.</summary>
    public string GpuName { get; }

    /// <summary>Gets the CUDA GPU compute-capability identifier.</summary>
    public string ComputeCapability { get; }

    /// <summary>Gets the reported GPU global memory in bytes.</summary>
    public ulong GpuMemoryBytes { get; }

    /// <summary>Gets cuda driver version.</summary>
    public int CudaDriverVersion { get; }

    /// <summary>Gets cuda runtime version.</summary>
    public int CudaRuntimeVersion { get; }

    /// <summary>Gets cuda toolkit version.</summary>
    public string CudaToolkitVersion { get; }

    /// <summary>Gets tensor rt version.</summary>
    public string TensorRtVersion { get; }

    /// <summary>Gets bridge version.</summary>
    public string BridgeVersion { get; }

    /// <summary>Captures deployment versions and capabilities from the supplied environment snapshot.</summary>
    public static MnistRuntimeEnvironment Capture(TensorRtEnvironmentSnapshot snapshot)
    {
        CudaDeviceProperties device = CudaDevice.CurrentProperties;
        BridgeBuildInfo build = snapshot.BuildInfo;
        return new MnistRuntimeEnvironment(
            RuntimeInformation.OSDescription,
            RuntimeInformation.ProcessArchitecture.ToString(),
            Environment.MachineName,
            device.Info.Name,
            device.ComputeCapabilityLabel,
            device.Info.TotalGlobalMemory,
            CudaDevice.DriverVersion,
            CudaDevice.RuntimeVersion,
            build.CudaToolkitVersion,
            build.TensorRtVersion,
            $"{build.BridgeVersionMajor}.{build.BridgeVersionMinor}.{build.BridgeVersionPatch}");
    }
}
