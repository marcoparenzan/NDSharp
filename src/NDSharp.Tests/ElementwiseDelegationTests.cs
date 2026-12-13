using System.Numerics;

namespace NDSharp.Tests;

/// <summary>Cases of the elementwise operations that depend on how they are dispatched. Expected values are NumPy's.</summary>
public class ElementwiseDelegationTests
{
    [Theory]
    [InlineData(DType.DateTime64S)]
    [InlineData(DType.TimeDelta64Ms)]
    public void Where_selects_temporal_values(DType dtype)
    {
        var x = NDArray.FromArray(new long[] { 1, 2, 3 }, 3).AsType(dtype);
        var y = NDArray.FromArray(new long[] { 10, 20, 30 }, 3).AsType(dtype);
        var result = np.Where(NDArray.FromArray(new[] { true, false, true }, 3), x, y);
        Assert.Equal(dtype, result.DType);
        Assert.Equal(new long[] { 1, 20, 3 }, result.AsType(DType.Int64).ToArray<long>());
    }

    [Fact]
    public void Complex_product_and_quotient_have_numpys_last_digits()
    {
        var a = NDArray.FromArray(new[] { new Complex(0.1, 0.7) }, 1);
        var b = NDArray.FromArray(new[] { new Complex(0.3, -0.9) }, 1);
        Assert.Equal(new Complex(0.66, 0.11999999999999998), np.Multiply(a, b).ToArray<Complex>()[0]);
        Assert.Equal(new Complex(-0.6666666666666666, 0.3333333333333333), np.Divide(a, b).ToArray<Complex>()[0]);
    }
}
