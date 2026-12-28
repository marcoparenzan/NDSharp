using System.Numerics;
using static NDSharp.Science.Lab;

namespace NDSharp.Science.Tests;

public class QuantumTests
{
    static readonly Complex I = Complex.ImaginaryOne;

    [Fact]
    public void KronMakesBlocks()
    {
        var k = Kron(Matrix([1, 2], [3, 4]), Matrix([0, 1], [1, 0]));
        Assert.Equal([0, 1, 0, 2], Row(k, 0));
        Assert.Equal([3, 0, 4, 0], Row(k, 3));
        Assert.Equal([3, 4, 6, 8], Kron(new double[] { 1, 2 }, new double[] { 3, 4 }));
    }

    [Fact]
    public void PartialTraceRecoversTheFactorsOfAProduct()
    {
        var a = ComplexMatrix([0.75, 0.25 * I], [-0.25 * I, 0.25]);
        var b = ComplexMatrix([0.5, 0, 0], [0, 0.3, 0], [0, 0, 0.2]);
        var rho = Kron(a, b);
        Assert.True(Subtract(PartialTrace(rho, 2, 3), a).Cast<Complex>().All(z => z.Magnitude < 1e-12));
        Assert.True(Subtract(PartialTrace(rho, 2, 3, keepFirst: false), b).Cast<Complex>().All(z => z.Magnitude < 1e-12));
        Assert.Throws<ArgumentException>(() => PartialTrace(rho, 2, 2));
    }

    [Fact]
    public void BlochPointsOfBasisStates()
    {
        Assert.Equal([0, 0, 1], Bloch(new Complex[] { 1, 0 }));
        Assert.Equal([0, 0, -1], Bloch(new Complex[] { 0, 1 }));
        var plus = Bloch(new Complex[] { 1, 1 });
        Assert.Equal(1, plus[0], 12);
        Assert.Equal(0, plus[2], 12);
    }

    [Fact]
    public void BlochOfAStateAndOfItsDensityMatrixAgree()
    {
        Complex[] psi = [0.6, 0.8 * I];
        var p = Bloch(psi);
        var q = Bloch(Outer(psi, psi));
        Assert.Equal(0, p[0], 12);
        Assert.Equal(0.96, p[1], 12);
        Assert.Equal(-0.28, p[2], 12);
        for (int k = 0; k < 3; k++) Assert.Equal(p[k], q[k], 12);
    }
}
