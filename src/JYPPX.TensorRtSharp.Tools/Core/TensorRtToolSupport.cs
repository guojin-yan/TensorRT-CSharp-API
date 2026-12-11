using System;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Resolves TensorRT API lines and selects available runtime adapters.</summary>
public static class TensorRtToolSupport
{
    /// <summary>Resolves a supported TensorRT API-line identifier.</summary>
    public static TensorRtApiLine ResolveLine(string value)
    {
        if (string.Equals(value, "8", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(value, "trt8", StringComparison.OrdinalIgnoreCase))
        {
            return TensorRtApiLine.TensorRt8;
        }

        if (string.Equals(value, "10", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(value, "trt10", StringComparison.OrdinalIgnoreCase))
        {
            return TensorRtApiLine.TensorRt10;
        }

        if (string.Equals(value, "11", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(value, "trt11", StringComparison.OrdinalIgnoreCase))
        {
            return TensorRtApiLine.TensorRt11;
        }

        throw new ArgumentException("TensorRT line must be 8, 10, or 11.", nameof(value));
    }

    /// <summary>Selects the requested available TensorRT adapter from an environment snapshot.</summary>
    public static TensorRtAdapterInfo SelectAdapter(TensorRtEnvironmentSnapshot snapshot, TensorRtApiLine line)
    {
        return line switch
        {
            TensorRtApiLine.TensorRt8 => snapshot.TensorRt8,
            TensorRtApiLine.TensorRt10 => snapshot.TensorRt10,
            TensorRtApiLine.TensorRt11 => snapshot.TensorRt11,
            _ => snapshot.TensorRt10
        };
    }

    /// <summary>Identifies exceptions that represent unavailable or incompatible deployment dependencies.</summary>
    public static bool IsDeploymentException(Exception exception)
    {
        return exception is TensorRtException ||
               exception is CudaException ||
               exception is DllNotFoundException ||
               exception is BadImageFormatException;
    }
}
