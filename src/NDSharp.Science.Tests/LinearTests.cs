using static NDSharp.Science.Lab;

namespace NDSharp.Science.Tests;

public class LinearTests
{
    static void Close(double[,] expected, double[,] actual, double tolerance = 1e-9)
    {
        Assert.Equal(expected.GetLength(0), actual.GetLength(0));
        Assert.Equal(expected.GetLength(1), actual.GetLength(1));
        for (int i = 0; i < expected.GetLength(0); i++)
            for (int j = 0; j < expected.GetLength(1); j++)
                Assert.True(Math.Abs(expected[i, j] - actual[i, j]) <= tolerance, $"[{i},{j}]: expected {expected[i, j]}, got {actual[i, j]}");
    }

    static readonly double[,] A = Matrix([1, 2, 2, 2], [2, 4, 6, 8], [3, 6, 8, 10]);

    [Fact]
    public void RrefFindsPivotsOfARankDeficientMatrix()
    {
        var e = Rref(A);
        Assert.Equal([0, 2], e.Pivots);
        Assert.Equal(2, e.Rank);
        Close(Matrix([1, 2, 0, -2], [0, 0, 1, 2], [0, 0, 0, 0]), e.R);
    }

    [Fact]
    public void RrefDoesNotChangeItsArgumentAndKeepsZeroMatrices()
    {
        var a = Matrix([0, 0], [0, 0]);
        Assert.Empty(Rref(a).Pivots);
        var b = Matrix([2, 0], [0, 4]);
        Close(Identity(2), Rref(b).R);
        Close(Matrix([2, 0], [0, 4]), b);
    }

    [Fact]
    public void NullSpaceHasOneSpecialSolutionPerFreeVariable()
    {
        var n = NullSpace(A);
        Close(Matrix([-2, 2], [1, 0], [0, -2], [0, 1]), n);
        Close(new double[3, 2], Multiply(A, n));
        Assert.Equal(0, NullSpace(Identity(3)).GetLength(1));
        Assert.Equal(3, NullSpace(Identity(3)).GetLength(0));
    }

    [Fact]
    public void OrthGivesOrthonormalColumnsOfTheSameSpace()
    {
        var q = Orth(A);
        Close(Identity(2), Multiply(Transpose(q), q));
        Close(A, Multiply(q, Multiply(Transpose(q), A)));
    }

    [Fact]
    public void ColumnsAndPrinting()
    {
        var m = FromColumns([1, 2], [3, 4]);
        Close(Matrix([1, 3], [2, 4]), m);
        Assert.Equal([3, 4], Column(m, 1));
        Assert.Equal([2, 4], Row(m, 1));
        Assert.Equal(11, Dot([1, 2], [3, 4]));
        Assert.Equal("[ 1  -3.5 ]\n[ 0    10 ]", Show(Matrix([1, -3.5], [-0.0, 10])));
    }

    [Fact]
    public void VectorsPrintNoNegativeZero()
    {
        Assert.Equal("[0 0 -0.5]", Show(new[] { -0.0, -1e-12, -0.5 }, "0.####"));
        Assert.Equal("[0.0000 -0.0001]", Show(new[] { -1e-9, -1e-4 }));
    }

    [Fact]
    public void PlaneCellsStayOnThePlaneAndInTheBox()
    {
        var cells = PlaneCells([1, 1, 2, 2], 3);
        Assert.NotEmpty(cells);
        foreach (var p in cells.SelectMany(c => c))
        {
            Assert.True(Math.Abs(p[0] + p[1] + 2 * p[2] - 2) < 1e-9);
            Assert.True(Math.Abs(p[0]) <= 4 + 1e-9 && Math.Abs(p[1]) <= 4 + 1e-9 && Math.Abs(p[2]) <= 3 + 1e-9);
        }
        Assert.Empty(PlaneCells([0, 0, 1, 10], 3));
    }
}
