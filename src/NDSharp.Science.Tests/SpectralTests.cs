using System.Numerics;
using static NDSharp.Science.Lab;

namespace NDSharp.Science.Tests;

public class SpectralTests
{
    static void Close(double[,] expected, double[,] actual, double tolerance = 1e-8)
    {
        Assert.Equal(expected.GetLength(0), actual.GetLength(0));
        Assert.Equal(expected.GetLength(1), actual.GetLength(1));
        for (int i = 0; i < expected.GetLength(0); i++)
            for (int j = 0; j < expected.GetLength(1); j++)
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tolerance, $"[{i},{j}]: expected {expected[i, j]}, got {actual[i, j]}");
    }

    static double Distance(Complex[,] a, Complex[,] b) => Subtract(a, b).Cast<Complex>().Max(z => z.Magnitude);

    [Theory]
    [InlineData(3, 0, "3")]
    [InlineData(0, 1, "i")]
    [InlineData(0, -1, "-i")]
    [InlineData(1, -2.5, "1-2.5i")]
    [InlineData(-1, 1, "-1+i")]
    [InlineData(-1e-12, 2, "2i")]
    public void ComplexNumbersAreWrittenByHand(double re, double im, string text) => Assert.Equal(text, Cx(new Complex(re, im)));

    [Fact]
    public void EigSortsAndNormalisesRealAndComplexSpectra()
    {
        var (w, v) = Eig(Matrix([2, 1], [1, 2]));
        Assert.Equal(3, w[0].Real, 9);
        Assert.Equal(1, w[1].Real, 9);
        Assert.Equal(Math.Sqrt(0.5), v[0, 0].Real, 9);
        Assert.Equal(Math.Sqrt(0.5), v[1, 0].Real, 9);

        var (r, _) = Eig(Matrix([0, -1], [1, 0]));
        Assert.True(r[0].Imaginary > 0.9 && r[1].Imaginary < -0.9);
    }

    [Fact]
    public void EigSymmetricGivesOrthonormalVectorsEvenWithARepeatedValue()
    {
        double[,] a = Matrix([2, 1, 1], [1, 2, 1], [1, 1, 2]);
        var (w, q) = EigSymmetric(a);
        Assert.Equal([4, 1, 1], w.Select(x => Math.Round(x, 9)));
        Close(Identity(3), Multiply(Transpose(q), q));
        Close(a, MatrixFunction(a, x => x));
        Assert.Throws<ArgumentException>(() => EigSymmetric(Matrix([1, 2], [0, 1])));
    }

    [Fact]
    public void EigHermitianHandlesComplexEntries()
    {
        var a = ComplexMatrix([2, new Complex(0, -1)], [new Complex(0, 1), 2]);
        var (w, q) = EigHermitian(a);
        Assert.Equal(3, w[0], 9);
        Assert.Equal(1, w[1], 9);
        Assert.True(Distance(Multiply(Adjoint(q), q), ToComplex(Identity(2))) < 1e-9);
        Assert.True(Distance(MatrixFunction(a, x => x), a) < 1e-9);
    }

    [Fact]
    public void SvdRebuildsTallAndWideMatrices()
    {
        foreach (var a in new[] { Matrix([3, 0], [4, 5]), Matrix([1, 2], [3, 4], [5, 6]), Matrix([1, 2, 3], [4, 5, 6]) })
        {
            var (u, s, vt) = Svd(a);
            var d = new double[s.Length, s.Length];
            for (int i = 0; i < s.Length; i++) d[i, i] = s[i];
            Close(a, Multiply(Multiply(u, d), vt));
            Assert.True(s.Zip(s.Skip(1)).All(p => p.First >= p.Second && p.Second >= 0));
        }
    }

    [Fact]
    public void CholeskyFactorsAndRefusesIndefinite()
    {
        double[,] a = Matrix([4, 2], [2, 3]);
        var l = Cholesky(a);
        Close(a, Multiply(l, Transpose(l)));
        Assert.Throws<ArgumentException>(() => Cholesky(Matrix([1, 2], [2, 1])));
    }

    [Fact]
    public void ExponentialPowerCharPolyAndDft()
    {
        var turn = Expm(ComplexMatrix([0, -Math.PI], [Math.PI, 0]));
        Assert.True(Distance(turn, ComplexMatrix([-1, 0], [0, -1])) < 1e-9);
        Close(Matrix([1, 5], [0, 1]), Power(Matrix([1, 1], [0, 1]), 5));
        Close(Identity(2), Power(Matrix([2, 1], [1, 1]), 0));
        Assert.Equal([1, -5, -2], CharPoly(Matrix([1, 2], [3, 4])).Select(x => Math.Round(x, 9)));
        var f = DftMatrix(8);
        Assert.True(Distance(Multiply(Adjoint(f), f), Scale((Complex)8, ToComplex(Identity(8)))) < 1e-9);
    }

    [Fact]
    public void InnerConjugatesTheFirstVector()
    {
        Complex[] a = [Complex.ImaginaryOne, 1];
        Assert.Equal(new Complex(2, 0), Inner(a, a));
        Assert.Equal(Math.Sqrt(2), Norm(a), 12);
        Assert.Equal(-Complex.ImaginaryOne, Outer(new Complex[] { 1 }, new[] { Complex.ImaginaryOne })[0, 0]);
    }
}
