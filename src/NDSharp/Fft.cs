// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using System.Numerics;
using MathemaSharp.Arrays;
using MathemaSharp.Kernels;

namespace NDSharp;

/// <summary><c>numpy.fft</c> as a face over <see cref="ArrayFourier"/> of <c>MathemaSharp.Arrays</c>: this class chooses the number type from the
/// dtype and converts. As in NumPy 2, float16, float32 and complex64 are transformed in single precision; every other dtype in double.</summary>
public static class Fft
{
    private static bool IsSingle(NDArray a) => a.DType is DType.Float32 or DType.Float16 or DType.Complex64;

    private static FourierNorm Norm(string? norm) => norm switch
    {
        null or "backward" => FourierNorm.Backward,
        "ortho" => FourierNorm.Ortho,
        "forward" => FourierNorm.Forward,
        _ => throw new NDValueException($"Invalid norm value {norm}; should be \"backward\", \"ortho\" or \"forward\"."),
    };

    private static void CheckLength(int length)
    {
        if (length < 1) throw new NDValueException($"Invalid number of FFT data points ({length}) specified.");
    }

    // The values as complex numbers of the type that computes: NDSharp holds complex64 and complex128 alike as System.Numerics.Complex.
    private static NDArray<Complex<T>> Typed<T>(NDArray a) where T : IFloatingPointIeee754<T>, IMinMaxValue<T>
    {
        var values = (Complex[])a.CastTo(DType.Complex128).Copy().Buffer;
        var typed = new Complex<T>[values.Length];
        for (int i = 0; i < typed.Length; i++) typed[i] = new(T.CreateTruncating(values[i].Real), T.CreateTruncating(values[i].Imaginary));
        return NDArray<Complex<T>>.Wrap(typed, a.Shape);
    }

    private static NDArray<T> Real<T>(NDArray<Complex<T>> a) where T : IFloatingPointIeee754<T>, IMinMaxValue<T> => a.Map(z => z.Real);

    private static NDArray Dynamic<T>(NDArray<Complex<T>> a) where T : IFloatingPointIeee754<T>, IMinMaxValue<T>
    {
        var values = a.ToArray();
        var wide = new Complex[values.Length];
        for (int i = 0; i < wide.Length; i++) wide[i] = new(double.CreateTruncating(values[i].Real), double.CreateTruncating(values[i].Imaginary));
        return new NDArray(typeof(T) == typeof(float) ? DType.Complex64 : DType.Complex128, wide, a.Shape.ToArray());
    }

    private static NDArray Along(NDArray input, int? n, int axis, string? norm, bool inverse)
    {
        if (input.Ndim == 0) throw new NDValueException("Invalid number of FFT data points (0) specified.");
        int ax = np.NormalizeAxis(axis, input.Ndim);
        int length = n ?? input.Shape[ax];
        CheckLength(length);
        return IsSingle(input) ? Run<float>(input, length, ax, Norm(norm), inverse) : Run<double>(input, length, ax, Norm(norm), inverse);
    }

    private static NDArray Run<T>(NDArray input, int n, int axis, FourierNorm norm, bool inverse) where T : IFloatingPointIeee754<T>, IMinMaxValue<T>
    {
        var a = Typed<T>(input);
        if (inverse) return Dynamic(a.Ifft(n, axis, norm));
        return Dynamic(input.DType.IsComplex() ? a.Fft(n, axis, norm) : Real(a).Fft(n, axis, norm));
    }

    public static NDArray FFT(NDArray a, int? n = null, int axis = -1, string? norm = null) => Along(a, n, axis, norm, false);
    public static NDArray IFFT(NDArray a, int? n = null, int axis = -1, string? norm = null) => Along(a, n, axis, norm, true);

    private static NDArray Multi(NDArray a, int[]? s, int[]? axes, string? norm, bool inverse, int defaultAxes)
    {
        int[] ax = axes ?? (defaultAxes > 0
            ? Enumerable.Range(a.Ndim - defaultAxes, defaultAxes).ToArray()
            : Enumerable.Range(0, a.Ndim).ToArray());
        if (s is not null && s.Length != ax.Length)
            throw new NDValueException("Shape and axes have different lengths.");
        var r = a;
        for (int i = ax.Length - 1; i >= 0; i--)
            r = Along(r, s?[i], ax[i], norm, inverse);
        return r;
    }

    public static NDArray FFT2(NDArray a, int[]? s = null, int[]? axes = null, string? norm = null) => Multi(a, s, axes ?? new[] { -2, -1 }, norm, false, 0);
    public static NDArray IFFT2(NDArray a, int[]? s = null, int[]? axes = null, string? norm = null) => Multi(a, s, axes ?? new[] { -2, -1 }, norm, true, 0);
    public static NDArray FFTN(NDArray a, int[]? s = null, int[]? axes = null, string? norm = null) => Multi(a, s, axes, norm, false, 0);
    public static NDArray IFFTN(NDArray a, int[]? s = null, int[]? axes = null, string? norm = null) => Multi(a, s, axes, norm, true, 0);

    /// <summary>numpy <c>rfft</c>: the first n/2+1 coefficients of the transform of real input.</summary>
    public static NDArray RFFT(NDArray a, int? n = null, int axis = -1, string? norm = null)
    {
        if (a.DType.IsComplex()) throw new NDTypeException("rfft requires real input");
        if (a.Ndim == 0) throw new NDValueException("Invalid number of FFT data points (0) specified.");
        int ax = np.NormalizeAxis(axis, a.Ndim);
        int length = n ?? a.Shape[ax];
        CheckLength(length);
        return IsSingle(a)
            ? Dynamic(Real(Typed<float>(a)).Rfft(length, ax, Norm(norm)))
            : Dynamic(Real(Typed<double>(a)).Rfft(length, ax, Norm(norm)));
    }

    /// <summary>numpy <c>irfft</c>: real signal from a Hermitian half-spectrum.</summary>
    public static NDArray IRFFT(NDArray a, int? n = null, int axis = -1, string? norm = null)
    {
        int ax = np.NormalizeAxis(axis, a.Ndim);
        int length = n ?? 2 * (a.Shape[ax] - 1);
        CheckLength(length);
        if (!IsSingle(a))
        {
            var wide = Typed<double>(a).Irfft(length, ax, Norm(norm));
            return new NDArray(DType.Float64, wide.ToArray(), wide.Shape.ToArray());
        }
        var narrow = Typed<float>(a).Irfft(length, ax, Norm(norm));
        var result = new NDArray(DType.Float32, narrow.ToArray(), narrow.Shape.ToArray());
        return a.DType == DType.Float16 ? result.AsType(DType.Float16) : result;
    }

    public static NDArray FFTShift(NDArray a, int[]? axes = null)
    {
        var ax = axes ?? Enumerable.Range(0, a.Ndim).ToArray();
        var r = a;
        foreach (var x in ax) r = np.Roll(r, a.Shape[np.NormalizeAxis(x, a.Ndim)] / 2, x);
        return r;
    }

    public static NDArray IFFTShift(NDArray a, int[]? axes = null)
    {
        var ax = axes ?? Enumerable.Range(0, a.Ndim).ToArray();
        var r = a;
        foreach (var x in ax) r = np.Roll(r, -(a.Shape[np.NormalizeAxis(x, a.Ndim)] / 2), x);
        return r;
    }

    /// <summary>numpy <c>fftfreq(n, d)</c>.</summary>
    public static NDArray FFTFreq(int n, double d = 1.0)
    {
        if (n <= 0) throw new NDValueException("n should be an integer greater than 0");
        var r = new double[n];
        Fourier.Frequencies(r, d);
        return NDArray.FromArray(r, n);
    }

    public static NDArray RFFTFreq(int n, double d = 1.0)
    {
        if (n <= 0) throw new NDValueException("n should be an integer greater than 0");
        var r = new double[n / 2 + 1];
        Fourier.RealFrequencies(r, n, d);
        return NDArray.FromArray(r, r.Length);
    }
}
