using System.Numerics;
using MathemaSharp.Arrays;
using MathemaSharp.LinearAlgebra;
using NDSharp;

namespace NDSharp.Mathema;

/// <summary>Conveniences over the dense algorithms of MathemaSharp.LinearAlgebra, which take the typed arrays as they are.</summary>
public static class TypedLinearAlgebraBridge
{
    /// <summary>Copies a rank-two view into a rectangular CLR array.</summary>
    public static T[,] ToMatrix<T>(this NDArray<T> array) where T : INumber<T>
    {
        ArgumentNullException.ThrowIfNull(array);
        if (array.Rank != 2) throw new ArgumentException("Expected rank two.", nameof(array));
        int rows = array.Shape[0], columns = array.Shape[1];
        var values = array.ToArray();
        var matrix = new T[rows, columns];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < columns; j++) matrix[i, j] = values[i * columns + j];
        return matrix;
    }

    /// <summary>Copies a rectangular CLR matrix to typed storage.</summary>
    public static NDArray<T> ToTypedNDArray<T>(this T[,] matrix) where T : INumber<T>
    {
        ArgumentNullException.ThrowIfNull(matrix);
        return NDArray<T>.From(matrix);
    }

    /// <summary>Creates the reusable LU factorization of a matrix (which is copied by the factorization).</summary>
    public static LuFactorization<T> FactorizeLu<T>(this NDArray<T> matrix) where T : IFloatingPointIeee754<T>
        => LuFactorization<T>.Create(matrix);

    /// <summary>Solves using an existing LU; RHS must be rank one. Returns independent typed storage.</summary>
    public static NDArray<T> Solve<T>(this LuFactorization<T> factor, NDArray<T> rhs) where T : IFloatingPointIeee754<T>
    {
        ArgumentNullException.ThrowIfNull(factor);
        return factor.Solve(rhs.ToVector()).ToTypedNDArray();
    }

    /// <summary>Delegates to the existing QR least-squares kernel; inherits its rank and representability checks.</summary>
    public static NDArray<T> LeastSquares<T>(this NDArray<T> matrix, NDArray<T> rhs) where T : IFloatingPointIeee754<T>
        => MatrixAlgebra.LeastSquares<T>(matrix, rhs.ToVector()).ToTypedNDArray();

    /// <summary>Opt-in dense LU diagnostics. The report retains T; it is not an accuracy certificate.</summary>
    public static LinearSolveReport<T> SolveWithDiagnostics<T>(this NDArray<T> matrix, NDArray<T> rhs)
        where T : IFloatingPointIeee754<T>
        => LinearSystemDiagnostics.Solve<T>(matrix, rhs.ToVector());
}
