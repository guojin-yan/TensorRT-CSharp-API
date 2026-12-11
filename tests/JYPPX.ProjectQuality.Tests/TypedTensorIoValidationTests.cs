using JYPPX.TensorRtSharp;
using Xunit;

namespace JYPPX.ProjectQuality.Tests;

public sealed class TypedTensorIoValidationTests
{
    [Fact]
    public void UInt8Int32AndFloat32MatchTheirOwnDtypesOnly()
    {
        TensorRtInferenceBindings.ValidateTypedTensor<byte>(Tensor(TensorRtDataType.UInt8), TensorRtIOMode.Input);
        TensorRtInferenceBindings.ValidateTypedTensor<int>(Tensor(TensorRtDataType.Int32), TensorRtIOMode.Input);
        TensorRtInferenceBindings.ValidateTypedTensor<float>(Tensor(), TensorRtIOMode.Input);
        Assert.Throws<NotSupportedException>(() => TensorRtInferenceBindings.ValidateTypedTensor<byte>(Tensor(), TensorRtIOMode.Input));
        Assert.Throws<NotSupportedException>(() => TensorRtInferenceBindings.ValidateTypedTensor<int>(Tensor(), TensorRtIOMode.Input));
        Assert.Throws<NotSupportedException>(() => TensorRtInferenceBindings.ValidateTypedTensor<double>(Tensor(), TensorRtIOMode.Input));
        Assert.Throws<NotSupportedException>(() => TensorRtInferenceBindings.ValidateTypedTensor<float>(Tensor(TensorRtDataType.Half), TensorRtIOMode.Input));
        Assert.Throws<NotSupportedException>(() => TensorRtInferenceBindings.ValidateTypedTensor<float>(Tensor(TensorRtDataType.BFloat16), TensorRtIOMode.Input));
    }

    [Fact]
    public void TypedTransfersRejectPackedVectorizedHostOrMismatchedMetadata()
    {
        Assert.Throws<NotSupportedException>(() => TensorRtInferenceBindings.ValidateTypedTensor<float>(Tensor(format: TensorRtTensorFormat.Chw4), TensorRtIOMode.Input));
        Assert.Throws<NotSupportedException>(() => TensorRtInferenceBindings.ValidateTypedTensor<float>(Tensor(components: 4), TensorRtIOMode.Input));
        Assert.Throws<NotSupportedException>(() => TensorRtInferenceBindings.ValidateTypedTensor<float>(Tensor(vectorized: 0), TensorRtIOMode.Input));
        Assert.Throws<NotSupportedException>(() => TensorRtInferenceBindings.ValidateTypedTensor<float>(Tensor(location: TensorRtTensorLocation.Host), TensorRtIOMode.Input));
        Assert.Throws<NotSupportedException>(() => TensorRtInferenceBindings.ValidateTypedTensor<float>(Tensor(bytes: 2), TensorRtIOMode.Input));
        Assert.Throws<ArgumentException>(() => TensorRtInferenceBindings.ValidateTypedTensor<float>(Tensor(), TensorRtIOMode.Output));
    }

    [Theory]
    [InlineData(1, 16)]
    [InlineData(2, 32)]
    [InlineData(8, 128)]
    public void ConcreteShapesUseTheirActiveByteCounts(int length, int bytes)
    {
        Assert.Equal(bytes, TensorRtInferenceBindings.ValidateTypedShape(Tensor(), new TensorRtDims(new[] { length, 4 })));
    }

    [Fact]
    public void ShapeValidationRejectsUnresolvedOutOfProfileRankAndStaticDimensionMismatch()
    {
        foreach (int[] shape in new[] { new[] { -1, 4 }, new[] { 0, 4 }, new[] { 9, 4 }, new[] { 2, 5 } })
            Assert.Throws<ArgumentOutOfRangeException>(() => TensorRtInferenceBindings.ValidateTypedShape(Tensor(), new TensorRtDims(shape)));
        Assert.Throws<ArgumentException>(() => TensorRtInferenceBindings.ValidateTypedShape(Tensor(), new TensorRtDims(new[] { 4 })));
    }

    [Fact]
    public void ByteCountsRejectOverflowBeforeAllocatingAndSupportRankZeroScalar()
    {
        TensorRtEngineTensorBinding scalar = Tensor(shape: Array.Empty<int>());
        Assert.Equal(4, TensorRtInferenceBindings.ValidateTypedShape(scalar, new TensorRtDims(Array.Empty<int>())));
        TensorRtEngineTensorBinding huge = Tensor(shape: new[] { -1, -1, -1 }, profile: false);
        Assert.Throws<OverflowException>(() => TensorRtInferenceBindings.ValidateTypedShape(huge, new TensorRtDims(new[] { int.MaxValue, int.MaxValue, 3 })));
        Assert.Throws<InvalidOperationException>(() => TensorRtInferenceBindings.ValidateTypedShape(huge, new TensorRtDims(new[] { 65536, 65536, 1 })));
    }

    private static TensorRtEngineTensorBinding Tensor(TensorRtDataType dtype = TensorRtDataType.Float,
        TensorRtTensorFormat format = TensorRtTensorFormat.Linear, int components = 1, int vectorized = -1,
        TensorRtTensorLocation location = TensorRtTensorLocation.Device, int? bytes = null, int[]? shape = null, bool profile = true)
    {
        int size = bytes ?? (dtype == TensorRtDataType.UInt8 ? 1 : dtype == TensorRtDataType.Half || dtype == TensorRtDataType.BFloat16 ? 2 : 4);
        return new TensorRtEngineTensorBinding(0, "numeric-input", dtype, TensorRtIOMode.Input,
            new TensorRtDims(shape ?? new[] { -1, 4 }), location, false, size, components, format, "test", vectorized, 0,
            profile && shape == null ? new TensorRtDims(new[] { 1, 4 }) : null,
            profile && shape == null ? new TensorRtDims(new[] { 2, 4 }) : null,
            profile && shape == null ? new TensorRtDims(new[] { 8, 4 }) : null, Array.Empty<string>());
    }
}
