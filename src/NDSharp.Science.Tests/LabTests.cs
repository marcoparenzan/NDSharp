using System.Numerics;
using static NDSharp.Science.Lab;

namespace NDSharp.Science.Tests;

public class LabTests
{
    static void Close(double expected, double actual, double tolerance = 1e-9)
        => Assert.True(Math.Abs(expected - actual) <= tolerance, $"expected {expected}, got {actual}");

    [Fact]
    public void GridsAndReductions()
    {
        Assert.Equal([0, 0.5, 1], Linspace(0, 1, 3));
        Assert.Equal([1, 2, 3], Arange(1, 4));
        Close(0.5, Trapz(Linspace(0, 1, 11), Linspace(0, 1, 11)));
        Close(2.5, Median([4, 1, 3, 2]));
        Close(Math.Sqrt(1.25), Std([1, 2, 3, 4]));
        Assert.Equal([1, 3], Find([0.0, 1, 0, 1], v => v > 0));
    }

    [Fact]
    public void RootsAndPolynomials()
    {
        var roots = Roots(1, 0, 4);
        Assert.All(roots, z => Close(2, z.Magnitude));
        Assert.Equal([1, 0, 4], Poly(new Complex(0, 2), new Complex(0, -2)));
        Close(Math.Sqrt(2), FindRoot(x => x * x - 2, 0, 2), 1e-12);
        var line = PolyFit([0, 1, 2], [1, 3, 5], 1);
        Close(2, line[0]);
        Close(1, line[1]);
    }

    [Fact]
    public void SpectrumRoundTripsAnyLength()
    {
        double[] x = [1, 2, 3, 4, 5];
        var back = Real(InverseSpectrum(Spectrum(x)));
        for (int i = 0; i < x.Length; i++) Close(x[i], back[i]);
        Close(15, Spectrum(x)[0].Real);
    }

    [Fact]
    public void FilterNormalisesByTheFirstDenominatorCoefficient()
        => Assert.Equal([1, 1.5, 1.75], Filter([2], [2, -1], [1, 1, 1]));

    [Fact]
    public void OdeFollowsAnExponential()
    {
        var solution = Ode((_, y) => [-y[0]], 0, 1, [1], rtol: 1e-9, atol: 1e-12);
        Close(Math.Exp(-1), solution.Y[0][^1], 1e-7);
    }

    [Fact]
    public void LinearAlgebra()
    {
        var a = Matrix([2, 1], [1, 3]);
        var x = Solve(a, [3, 5]);
        Close(0.8, x[0]);
        Close(1.4, x[1]);
        Assert.Equal(2, MatrixRank(a));
        Close(Math.E, Expm(Matrix([1.0]))[0, 0]);
    }

    [Fact]
    public void TheSameSeedGivesTheSameNoise()
    {
        Seed(3);
        var first = Randn(5);
        Seed(3);
        Assert.Equal(first, Randn(5));
    }

    [Fact]
    public void CheckNamesWhatFailed()
        => Assert.Contains("gain", Assert.Throws<InvalidOperationException>(() => Check(false, "gain")).Message);
}
