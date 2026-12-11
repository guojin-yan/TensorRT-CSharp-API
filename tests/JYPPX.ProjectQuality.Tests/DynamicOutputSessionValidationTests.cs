using System.Reflection;
using System.Text.Json;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;
using Xunit;

namespace JYPPX.ProjectQuality.Tests;

public sealed class DynamicOutputSessionValidationTests
{
    [Fact]
    public void InputDescriptorsValidateTypePrefixAndShapeWithoutCopyingPayload()
    {
        float[] values = { 1, 2, 3, 4, 99 };
        var shape = new TensorRtDims(new[] { 1, 4 });
        TensorRtHostTensor tensor = TensorRtHostTensor.FromArray("left", values, shape, 4);
        shape.Values[0] = 999;
        tensor.Shape.Values[0] = 888;
        Assert.Equal(new[] { 1, 4 }, tensor.Shape.Values);
        Assert.Same(values, tensor.GetValues<float>());
        Assert.Equal(4, tensor.ElementCount);
        Assert.Equal(16, tensor.SizeInBytes);
        Assert.Throws<NotSupportedException>(() => tensor.GetValues<int>());
        Assert.Throws<NotSupportedException>(() => TensorRtHostTensor.FromArray("left", new double[1], new TensorRtDims(new[] { 1 })));
        Assert.Throws<ArgumentOutOfRangeException>(() => TensorRtHostTensor.FromArray("left", values, new TensorRtDims(new[] { 4 })));
        Assert.Throws<ArgumentOutOfRangeException>(() => TensorRtHostTensor.FromArray("left", values, new TensorRtDims(new[] { -1 }), 4));
        Assert.Throws<ArgumentOutOfRangeException>(() => TensorRtHostTensor.FromArray("left", values, new TensorRtDims(new[] { 0 }), 0));
        Assert.Throws<ArgumentException>(() => TensorRtHostTensor.FromArray(" ", values, shape, 4));
    }

    [Fact]
    public void ScalarsAndEmptyOutputsHaveDifferentValidElementCounts()
    {
        Assert.Equal(1, TensorRtHostTensor.CountElements(new TensorRtDims(Array.Empty<int>()), allowZero: true));
        Assert.Equal(0, TensorRtHostTensor.CountElements(new TensorRtDims(new[] { 1, 0 }), allowZero: true));
        Assert.Throws<ArgumentOutOfRangeException>(() => TensorRtHostTensor.CountElements(new TensorRtDims(new[] { int.MaxValue, 2 }), true));
        Assert.Throws<OverflowException>(() => TensorRtHostTensor.CountElements(new TensorRtDims(new[] { int.MaxValue, int.MaxValue, int.MaxValue }), true));
        Assert.Throws<ArgumentOutOfRangeException>(() => TensorRtHostTensor.CountElements(new TensorRtDims(new[] { -1 }), true));
        Assert.Equal(1, TensorRtHostTensor.FromArray("scalar", new[] { 7f }, new TensorRtDims(Array.Empty<int>())).ElementCount);
    }

    [Fact]
    public void NativeBudgetsAreImmutableAndTheirSumCannotExceedTheSessionLimit()
    {
        var named = new Dictionary<string, long> { ["large"] = 8192 };
        var options = new TensorRtDynamicOutputSessionOptions(maxDeviceOutputBytes: 16384, deviceOutputBudgets: named);
        named["large"] = 65536;
        Dictionary<string, long> budgets = options.ResolveBudgets(new[] { "small-a", "large", "small-b" });
        Assert.Equal(8192, budgets["large"]);
        Assert.Equal(4096, budgets["small-a"]);
        Assert.Equal(16384, budgets.Values.Sum());
        Assert.Throws<ArgumentException>(() => options.ResolveBudgets(new[] { "unknown" }));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TensorRtDynamicOutputSessionOptions(1, deviceOutputBudgets: new Dictionary<string, long> { ["out"] = 2 }));
        Assert.Throws<OverflowException>(() => new TensorRtDynamicOutputSessionOptions(long.MaxValue, deviceOutputBudgets: new Dictionary<string, long> { ["a"] = long.MaxValue, ["b"] = 1 }));
        Assert.Throws<ArgumentException>(() => new TensorRtDynamicOutputSessionOptions(1).ResolveBudgets(new[] { "a", "b" }));
        Assert.Throws<NotSupportedException>(() => options.ResolveBudgets(Array.Empty<string>()));
        Assert.Throws<NotSupportedException>(() => options.ResolveBudgets(Enumerable.Range(0, 65).Select(i => "out" + i).ToArray()));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TensorRtDynamicOutputSessionOptions(maxHostOutputBytes: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => new TensorRtDynamicOutputSessionOptions(maxInputBytes: 0));
    }

    [Fact]
    public void ReadbackAbiIsGeneratedWhileTheExistingFourOwnerEntrypointsRemainUnchanged()
    {
        string path = Path.Combine(RepositoryPaths.Root, "native/manifests/tensorrt/v10/trt10-output-allocator-readback.manifest.json");
        using JsonDocument manifest = JsonDocument.Parse(File.ReadAllText(path));
        Assert.Equal(10, manifest.RootElement.GetProperty("apis").GetArrayLength());
        string generated = File.ReadAllText(Path.Combine(RepositoryPaths.Root, "src/JYPPX.TensorRtSharp/Internal/Interop/Generated/NativeMethodsTensorRt.Generated.g.cs"));
        foreach (JsonElement api in manifest.RootElement.GetProperty("apis").EnumerateArray())
            Assert.Contains(api.GetProperty("entryPoint").GetString()!, generated, StringComparison.Ordinal);
        foreach (Type type in new[] { typeof(TensorRtDynamicOutputSession), typeof(TensorRtDynamicOutputSessionOptions), typeof(TensorRtHostTensor), typeof(TensorRtDeviceTensor) })
            foreach (MemberInfo member in type.GetMembers(BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly))
            {
                IEnumerable<Type> exposed = member is MethodInfo method ? method.GetParameters().Select(p => p.ParameterType).Append(method.ReturnType) :
                    member is ConstructorInfo ctor ? ctor.GetParameters().Select(p => p.ParameterType) :
                    member is PropertyInfo property ? new[] { property.PropertyType } : Array.Empty<Type>();
                Assert.DoesNotContain(exposed, t => t.IsPointer || t == typeof(IntPtr) || t == typeof(UIntPtr) || typeof(System.Runtime.InteropServices.SafeHandle).IsAssignableFrom(t));
            }
    }
}
