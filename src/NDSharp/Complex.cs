// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using System.Numerics;
using MathemaSharp.Arrays;

namespace NDSharp;

/// <summary>Complex-number engines. Complex arrays are stored as <see cref="Complex"/> (double parts);
/// <c>complex64</c> rounds both parts to single precision after every operation so its values (and
/// printed digits) are those of a true single-precision complex.</summary>
internal static class Cx
{
    public static Complex RoundC64(Complex c) => new((float)c.Real, (float)c.Imaginary);

    public static void RoundC64(Complex[] buf)
    {
        for (int i = 0; i < buf.Length; i++) buf[i] = RoundC64(buf[i]);
    }

    private readonly struct Addition : IBinaryOperator<Complex, Complex, Complex>
    { public static Complex Invoke(Complex x, Complex y) => x + y; }

    private readonly struct Subtraction : IBinaryOperator<Complex, Complex, Complex>
    { public static Complex Invoke(Complex x, Complex y) => x - y; }

    // Product and quotient as NumPy computes them, in the precision of the dtype: .NET's operators differ in the last bits.
    private static Complex<double> Wide(Complex c) => new(c.Real, c.Imaginary);
    private static Complex<float> Narrow(Complex c) => new((float)c.Real, (float)c.Imaginary);
    private static Complex Back(Complex<double> c) => new(c.Real, c.Imaginary);
    private static Complex Back(Complex<float> c) => new(c.Real, c.Imaginary);

    private readonly struct Product128 : IBinaryOperator<Complex, Complex, Complex>, IUnaryOperator<Complex, Complex>
    {
        public static Complex Invoke(Complex x, Complex y) => Back(FusedComplex.Multiply(Wide(x), Wide(y)));
        public static Complex Invoke(Complex value) => Invoke(value, value);
    }

    private readonly struct Product64 : IBinaryOperator<Complex, Complex, Complex>, IUnaryOperator<Complex, Complex>
    {
        public static Complex Invoke(Complex x, Complex y) => Back(FusedComplex.Multiply(Narrow(x), Narrow(y)));
        public static Complex Invoke(Complex value) => Invoke(value, value);
    }

    private readonly struct Quotient128 : IBinaryOperator<Complex, Complex, Complex>
    { public static Complex Invoke(Complex x, Complex y) => Back(FusedComplex.Divide(Wide(x), Wide(y))); }

    private readonly struct Quotient64 : IBinaryOperator<Complex, Complex, Complex>
    { public static Complex Invoke(Complex x, Complex y) => Back(FusedComplex.Divide(Narrow(x), Narrow(y))); }

    private readonly struct Reciprocal128 : IUnaryOperator<Complex, Complex>
    { public static Complex Invoke(Complex value) => Back(FusedComplex.Reciprocal(Wide(value))); }

    private readonly struct Reciprocal64 : IUnaryOperator<Complex, Complex>
    { public static Complex Invoke(Complex value) => Back(FusedComplex.Reciprocal(Narrow(value))); }

    private readonly struct SmallIntegerPower : IBinaryOperator<Complex, Complex, Complex>
    {
        public static Complex Invoke(Complex x, Complex y)
            => y.Imaginary == 0 && y.Real == Math.Floor(y.Real) && Math.Abs(y.Real) <= 8 ? Repeated(x, (int)y.Real) : Complex.Pow(x, y);

        private static Complex Repeated(Complex x, int n)
        {
            if (n < 0) return Complex.One / Repeated(x, -n);
            var r = Complex.One;
            for (int i = 0; i < n; i++) r *= x;
            return r;
        }
    }

    private readonly struct Equality : IBinaryOperator<Complex, Complex, bool>
    { public static bool Invoke(Complex x, Complex y) => x == y; }

    private readonly struct Inequality : IBinaryOperator<Complex, Complex, bool>
    { public static bool Invoke(Complex x, Complex y) => x != y; }

    /// <summary>Applies an operator to both operands, broadcast, in the complex dtype <paramref name="rt"/>.</summary>
    private static NDArray Binary<TOperator>(NDArray a, NDArray b, DType rt) where TOperator : IBinaryOperator<Complex, Complex, Complex>
    {
        if (!a.Shape.AsSpan().SequenceEqual(b.Shape)) Broadcasting.Shape(a.Shape, b.Shape);
        var result = Elementwise.Apply<Complex, Complex, Complex, TOperator>(a.CastTo(rt).AsTyped<Complex>(), b.CastTo(rt).AsTyped<Complex>());
        if (rt == DType.Complex64) RoundC64(result.Buffer);
        return NDArray.FromTyped(result, rt);
    }

    public static NDArray Add(NDArray a, NDArray b, DType rt) => Binary<Addition>(a, b, rt);
    public static NDArray Subtract(NDArray a, NDArray b, DType rt) => Binary<Subtraction>(a, b, rt);
    public static NDArray Multiply(NDArray a, NDArray b, DType rt) => rt == DType.Complex64 ? Binary<Product64>(a, b, rt) : Binary<Product128>(a, b, rt);
    public static NDArray Divide(NDArray a, NDArray b, DType rt) => rt == DType.Complex64 ? Binary<Quotient64>(a, b, rt) : Binary<Quotient128>(a, b, rt);
    public static NDArray Power(NDArray a, NDArray b, DType rt) => Binary<SmallIntegerPower>(a, b, rt);

    public static NDArray Equal(NDArray a, NDArray b, DType ct, bool negate)
    {
        if (!a.Shape.AsSpan().SequenceEqual(b.Shape)) Broadcasting.Shape(a.Shape, b.Shape);
        var x = a.CastTo(ct).AsTyped<Complex>();
        var y = b.CastTo(ct).AsTyped<Complex>();
        return NDArray.FromTyped(negate ? Elementwise.Apply<Complex, Complex, bool, Inequality>(x, y) : Elementwise.Apply<Complex, Complex, bool, Equality>(x, y), DType.Bool);
    }

    public static NDArray Square(NDArray a)
        => NDArray.FromTyped(a.DType == DType.Complex64
            ? Elementwise.Apply<Complex, Complex, Product64>(a.AsTyped<Complex>())
            : Elementwise.Apply<Complex, Complex, Product128>(a.AsTyped<Complex>()), a.DType);

    public static NDArray Reciprocal(NDArray a)
        => NDArray.FromTyped(a.DType == DType.Complex64
            ? Elementwise.Apply<Complex, Complex, Reciprocal64>(a.AsTyped<Complex>())
            : Elementwise.Apply<Complex, Complex, Reciprocal128>(a.AsTyped<Complex>()), a.DType);

    /// <summary>complex → complex, same dtype.</summary>
    public static NDArray Unary(NDArray a, Func<Complex, Complex> f)
    {
        var result = a.AsTyped<Complex>().Map(f);
        if (a.DType == DType.Complex64) RoundC64(result.Buffer);
        return NDArray.FromTyped(result, a.DType);
    }

    /// <summary>complex → real (abs, real part, imaginary part, angle), in the real dtype of the parts.</summary>
    public static NDArray ToReal(NDArray a, Func<Complex, double> f)
    {
        var rd = a.DType.RealPart();
        var r = NDArray.FromTyped(a.AsTyped<Complex>().Map(f), DType.Float64);
        return rd == DType.Float64 ? r : r.AsType(rd);
    }

    /// <summary>complex → bool.</summary>
    public static NDArray Test(NDArray a, Func<Complex, bool> test) => NDArray.FromTyped(a.AsTyped<Complex>().Map(test), DType.Bool);

    /// <summary>Builds a complex array from real and imaginary parts (broadcast together).</summary>
    public static NDArray FromParts(NDArray re, NDArray im, DType complexType)
    {
        var shape = Broadcasting.Shape(re.Shape, im.Shape);
        var r = Broadcasting.BroadcastTo(re.AsType(DType.Float64), shape).Copy().ToArray<double>();
        var i = Broadcasting.BroadcastTo(im.AsType(DType.Float64), shape).Copy().ToArray<double>();
        var o = new Complex[r.Length];
        for (int k = 0; k < o.Length; k++) o[k] = new Complex(r[k], i[k]);
        if (complexType == DType.Complex64) RoundC64(o);
        return new NDArray(complexType, o, shape);
    }
}

public static partial class np
{
    private static readonly Func<Complex, Complex, Complex> CxAdd = (x, y) => x + y;

    /// <summary>numpy <c>real</c>: the real part (a copy; the argument itself for real dtypes).</summary>
    public static NDArray Real(NDArray a) => a.DType.IsComplex() ? Cx.ToReal(a, c => c.Real) : a;

    /// <summary>numpy <c>imag</c>: the imaginary part (zeros for real dtypes).</summary>
    public static NDArray Imag(NDArray a) => a.DType.IsComplex() ? Cx.ToReal(a, c => c.Imaginary) : ZerosLike(a);

    public static NDArray Conj(NDArray a) => a.DType.IsComplex() ? Cx.Unary(a, Complex.Conjugate) : a.Copy();

    /// <summary>numpy <c>angle</c> (radians, or degrees with <paramref name="deg"/>).</summary>
    public static NDArray Angle(NDArray a, bool deg = false)
    {
        var r = a.DType.IsComplex()
            ? Cx.ToReal(a, c => Math.Atan2(c.Imaginary, c.Real))
            : Arctan2(ZerosLike(a, DTypes.FloatResult(a.DType)), a.CastTo(DTypes.FloatResult(a.DType)));
        return deg ? Degrees(r) : r;
    }

    /// <summary>numpy <c>complex(re, im)</c>-style construction from real and imaginary arrays.</summary>
    public static NDArray MakeComplex(NDArray re, NDArray im)
        => Cx.FromParts(re, im, DTypes.Promote(re.DType.IsFloat() ? re.DType : DType.Float64, im.DType.IsFloat() ? im.DType : DType.Float64) == DType.Float32 ? DType.Complex64 : DType.Complex128);
}
