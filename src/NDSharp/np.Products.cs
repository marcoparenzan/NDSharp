// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using System.Numerics;
using MathemaSharp.Arrays;

namespace NDSharp;

public static partial class np
{
    // ================================================================ products

    /// <summary>numpy <c>matmul</c> / <c>@</c>: 1-D operands are promoted to a row/column and the
    /// extra axis dropped again; leading (batch) dimensions broadcast.</summary>
    public static NDArray MatMul(NDArray a, NDArray b)
    {
        if (a.Ndim == 0 || b.Ndim == 0)
            throw new NDValueException("matmul: Input operand does not have enough dimensions (has 0, gufunc core with signature (n?,k),(k,m?)->(n?,m?) requires 1)");
        var rt = DTypes.Promote(a.DType, b.DType);
        if (rt == DType.Bool) return MatMul(a.CastTo(DType.UInt8), b.CastTo(DType.UInt8)).CastTo(DType.Bool);
        bool a1 = a.Ndim == 1, b1 = b.Ndim == 1;
        var a2 = a1 ? ExpandDims(a, 0) : a;
        var b2 = b1 ? ExpandDims(b, 1) : b;
        int m = a2.Shape[^2], k = a2.Shape[^1], k2 = b2.Shape[^2], n = b2.Shape[^1];
        if (k != k2)
            throw new NDValueException(
                $"matmul: Input operand 1 has a mismatch in its core dimension 0, with gufunc signature (n?,k),(k,m?)->(n?,m?) (size {k2} is different from {k})");
        Broadcasting.Shape(a2.Shape[..^2], b2.Shape[..^2]);   // NumPy's message when the batches do not fit
        KernelPath.CountCall();
        return Dispatch.Scalar<Product, NDArray>(rt, new(a.CastTo(rt), b.CastTo(rt), rt));
    }

    private readonly struct Product(NDArray a, NDArray b, DType dtype) : IScalarVisitor<NDArray>
    {
        public NDArray Visit<T>() where T : unmanaged, INumberBase<T>
        {
            var result = a.Operand<T>().MatMul(b.Operand<T>());
            if (dtype == DType.Complex64) Cx.RoundC64((System.Numerics.Complex[])(Array)result.Buffer);
            return NDArray.Result(result, dtype);
        }
    }

    /// <summary>numpy <c>dot</c>: scalars multiply, 1-D/2-D operands use matmul. (N-D × N-D "sum over
    /// last/second-to-last" is not implemented.)</summary>
    public static NDArray Dot(NDArray a, NDArray b)
    {
        if (a.Ndim == 0 || b.Ndim == 0) return Multiply(a, b);
        if (a.Ndim <= 2 && b.Ndim <= 2) return MatMul(a, b);
        if (b.Ndim == 1) return MatMul(a, b);
        throw new NDNotSupportedException("dot of N-D arrays (N > 2) with N-D arrays is not implemented");
    }

    public static NDArray Outer(NDArray a, NDArray b) => Multiply(Reshape(a, a.Size, 1), Reshape(b, 1, b.Size));

    /// <summary>numpy <c>trace</c>: the sum along the diagonal given by <paramref name="offset"/>, <paramref name="axis1"/> and <paramref name="axis2"/>.</summary>
    public static NDArray Trace(NDArray a, int offset = 0, int axis1 = 0, int axis2 = 1, DType? dtype = null)
        => Sum(Diagonal(a, offset, axis1, axis2), new[] { -1 }, false, dtype);

    public static NDArray Inner(NDArray a, NDArray b)
    {
        if (a.Ndim == 0 || b.Ndim == 0) return Multiply(a, b);
        if (a.Ndim <= 2 && b.Ndim <= 2) return MatMul(a, Transpose(b));
        throw new NDNotSupportedException("inner of N-D arrays is not implemented");
    }

    // ================================================================ norm

    /// <summary>numpy <c>linalg.norm</c> with <c>ord=None</c> (2-norm of the flattened array / Frobenius),
    /// optionally along axes.</summary>
    public static NDArray Norm(NDArray x, int[]? axis = null, bool keepdims = false)
    {
        var f = x.DType.IsFloat() || x.DType.IsComplex() ? x : x.CastTo(DType.Float64);   // casting complex to float64 would drop the imaginary part
        var mod = f.DType.IsComplex() ? Abs(f) : f;                                  // sqrt(sum(|z|^2)), not sqrt(sum(z^2))
        var sq = Multiply(mod, mod);
        return Sqrt(Sum(sq, axis, keepdims));
    }

    public static NDArray Norm(NDArray x, double ord, int[]? axis = null, bool keepdims = false)
    {
        var f = x.DType.IsFloat() || x.DType.IsComplex() ? x : x.CastTo(DType.Float64);   // casting complex to float64 would drop the imaginary part
        var ab = Abs(f);
        if (ord == 1) return Sum(ab, axis, keepdims);
        if (double.IsPositiveInfinity(ord)) return Max(ab, axis, keepdims);
        if (double.IsNegativeInfinity(ord)) return Min(ab, axis, keepdims);
        if (ord == 0) return Sum(NotEqual(f, NDArray.WeakScalar(0L)).AsType(f.DType), axis, keepdims);
        if (ord == 2) return Norm(x, axis, keepdims);
        var p = NDArray.WeakScalar(ord);
        return Power(Sum(Power(ab, p), axis, keepdims), NDArray.WeakScalar(1.0 / ord));
    }
}



