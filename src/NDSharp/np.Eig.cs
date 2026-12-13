using System.Numerics;
using MathemaSharp.Arrays;
using MathemaSharp.LinearAlgebra;

namespace NDSharp;

public static partial class np
{
    /// <summary>
    /// numpy <c>linalg.eig</c>: eigenvalues <c>w</c> and right eigenvectors <c>v</c> (column <c>v[..., :, i]</c> belongs to <c>w[..., i]</c>) of a
    /// general square matrix or stack of matrices. Each vector has unit norm. The result is always complex (complex128, or complex64 for single-precision input) —
    /// numpy ≥ 2.5 no longer narrows it to real when every eigenvalue is real; callers that want a real result check the imaginary
    /// parts themselves. The order of the eigenvalues is not specified.
    /// </summary>
    public static (NDArray w, NDArray v) Eig(NDArray a)
    {
        var (w, v) = EigCore(a, vectors: true);
        return (w, v!);
    }

    /// <summary>numpy <c>linalg.eigvals</c>: the eigenvalues of <see cref="Eig"/> without the eigenvectors.</summary>
    public static NDArray Eigvals(NDArray a) => EigCore(a, vectors: false).w;

    private static (NDArray w, NDArray? v) EigCore(NDArray a, bool vectors)
    {
        string name = vectors ? "eig" : "eigvals";
        RequireSquareStack(a, name);
        int n = a.Shape[^1];
        var batch = a.Shape[..^2];
        int count = NDArray.SizeOf(batch);
        bool complexIn = a.DType.IsComplex();
        bool single = a.DType is DType.Float32 or DType.Complex64;

        var flat = complexIn ? a.AsType(DType.Complex128).ToArray<Complex>() : a.AsType(DType.Float64).ToArray<double>().Select(x => new Complex(x, 0)).ToArray();
        foreach (var z in flat)
            if (!double.IsFinite(z.Real) || !double.IsFinite(z.Imaginary))
                throw new NDLinAlgException("Array must not contain infs or NaNs");

        var ws = new Complex[count * n];
        var vs = vectors ? new Complex[count * n * n] : null;
        for (int t = 0; t < count; t++)
        {
            var mat = new Complex[n * n];
            Array.Copy(flat, t * n * n, mat, 0, n * n);
            Complex[] w; Complex[]? v;
            try { (w, v) = single ? SolveSingle(mat, n, vectors, !complexIn) : GeneralEigen.Solve(mat, n, vectors, realInput: !complexIn); }
            catch (InvalidOperationException e) { throw new NDLinAlgException(e.Message); }
            Array.Copy(w, 0, ws, t * n, n);
            if (vs != null) Array.Copy(v!, 0, vs, t * n * n, n * n);
        }

        var wShape = batch.Concat(new[] { n }).ToArray();
        var vShape = batch.Concat(new[] { n, n }).ToArray();
        NDArray W = new NDArray(DType.Complex128, ws, wShape);
        NDArray? V = vs == null ? null : new NDArray(DType.Complex128, vs, vShape);
        if (single)
        {
            W = W.AsType(DType.Complex64);
            V = V?.AsType(DType.Complex64);
        }
        return (W, V);
    }

    // Single-precision input is computed in single precision, as NumPy does; complex64 is then stored in the complex type of .NET.
    private static (Complex[] w, Complex[]? v) SolveSingle(Complex[] matrix, int n, bool vectors, bool realInput)
    {
        var narrow = Array.ConvertAll(matrix, z => new Complex<float>((float)z.Real, (float)z.Imaginary));
        var (w, v) = GeneralEigen.Solve(narrow, n, vectors, realInput);
        static Complex Widen(Complex<float> z) => new(z.Real, z.Imaginary);
        return (Array.ConvertAll(w, Widen), v is null ? null : Array.ConvertAll(v, Widen));
    }
}


