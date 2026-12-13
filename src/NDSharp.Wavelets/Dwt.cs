// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using System.Numerics;
using MathemaSharp.Arrays;
using MathemaSharp.Kernels;

namespace NDSharp.Wavelets;

/// <summary>A discrete wavelet's filter bank (pywt.Wavelet). The tables live in MathemaSharp.Kernels (<see cref="WaveletFilterBank"/>).</summary>
public sealed class Wavelet
{
    internal WaveletFilterBank Bank { get; }
    public string Name => Bank.Name;
    public double[] DecLo => Bank.DecLo;
    public double[] DecHi => Bank.DecHi;
    public double[] RecLo => Bank.RecLo;
    public double[] RecHi => Bank.RecHi;
    public bool Orthogonal => Bank.Orthogonal;
    public int FilterLength => Bank.FilterLength;

    private Wavelet(WaveletFilterBank bank) => Bank = bank;

    public static IReadOnlyList<string> Names => WaveletFilterBank.Names;

    public static Wavelet Get(string name)
        => WaveletFilterBank.TryGet(name, out var bank)
            ? new Wavelet(bank)
            : throw new NDValueException($"Unknown wavelet name '{name}', check wavelist() for the list of available builtin wavelets.");
}

/// <summary>pywt.dwt / idwt / dwt2 / idwt2 on NDSharp arrays. The transform of one line is <see cref="WaveletTransform"/> in MathemaSharp.Kernels
/// (a port of PyWavelets' convolution-based transforms, same extension modes, same output lengths, computed in the element type);
/// <see cref="ArrayWavelets"/> applies it along an axis, this class and converts the argument errors to <see cref="NDValueException"/>.</summary>
public static class Dwt
{
    public static int CoeffLength(int inputLen, int filterLen, string mode) => WaveletTransform.CoeffLength(inputLen, filterLen, mode);

    /// <summary>One level of the 1-D transform of a signal: (approximation, detail).</summary>
    public static (double[] cA, double[] cD) Dwt1D(double[] x, Wavelet w, string mode = "symmetric")
    {
        try { return WaveletTransform.Dwt(x, w.Bank, mode); }
        catch (ArgumentException e) { throw new NDValueException(e.Message); }
    }

    /// <summary>Inverse of <see cref="Dwt1D"/>; either coefficient array may be null (treated as zero).</summary>
    public static double[] Idwt1D(double[]? cA, double[]? cD, Wavelet w, string mode = "symmetric")
    {
        try { return WaveletTransform.Idwt(cA, cD, w.Bank, mode); }
        catch (ArgumentException e) { throw new NDValueException(e.Message); }
    }

    // ------------------------------------------------------------------ N-d helpers

    private static NDArray? As(NDArray? a, DType dt) => a is null || a.DType == dt ? a : a.AsType(dt);

    // float32 is computed in float, everything else in double.
    private static DType ComputationType(NDArray a) => a.DType == DType.Float32 ? DType.Float32 : DType.Float64;

    /// <summary>pywt.dwt along <paramref name="axis"/> of an array.</summary>
    public static (NDArray cA, NDArray cD) DwtAxis(NDArray data, Wavelet w, string mode, int axis)
    {
        int ax = np.NormalizeAxis(axis, data.Ndim);
        var dt = ComputationType(data);
        var src = As(data, dt)!;
        try { return dt == DType.Float32 ? Forward<float>(src, w, mode, ax) : Forward<double>(src, w, mode, ax); }
        catch (ArgumentException e) { throw new NDValueException(e.Message); }
    }

    private static (NDArray, NDArray) Forward<T>(NDArray a, Wavelet w, string mode, int axis) where T : unmanaged, IFloatingPointIeee754<T>
    {
        var (low, high) = a.AsTyped<T>().Dwt(w.Bank, mode, axis);
        return (NDArray.FromTyped(low, a.DType), NDArray.FromTyped(high, a.DType));
    }

    public static NDArray IdwtAxis(NDArray? cA, NDArray? cD, Wavelet w, string mode, int axis)
    {
        var any = (cA ?? cD)!;
        int ax = np.NormalizeAxis(axis, any.Ndim);
        var dt = ComputationType(any);
        try { return dt == DType.Float32 ? Inverse<float>(As(cA, dt), As(cD, dt), w, mode, ax) : Inverse<double>(As(cA, dt), As(cD, dt), w, mode, ax); }
        catch (ArgumentException e) { throw new NDValueException(e.Message); }
    }

    private static NDArray Inverse<T>(NDArray? low, NDArray? high, Wavelet w, string mode, int axis) where T : unmanaged, IFloatingPointIeee754<T>
        => NDArray.FromTyped(ArrayWavelets.Idwt(low?.AsTyped<T>(), high?.AsTyped<T>(), w.Bank, mode, axis), (low ?? high)!.DType);

    /// <summary>pywt.dwt2: (cA, (cH, cV, cD)) with cH = detail along axis 0, cV = detail along axis 1.</summary>
    public static (NDArray cA, (NDArray cH, NDArray cV, NDArray cD)) Dwt2(NDArray data, Wavelet w, string mode = "symmetric")
    {
        var (a0, d0) = DwtAxis(data, w, mode, -2);   // first letter = axis 0
        var (aa, ad) = DwtAxis(a0, w, mode, -1);
        var (da, dd) = DwtAxis(d0, w, mode, -1);
        return (aa, (da, ad, dd));
    }

    public static NDArray Idwt2(NDArray cA, (NDArray cH, NDArray cV, NDArray cD) details, Wavelet w, string mode = "symmetric")
    {
        var a0 = IdwtAxis(cA, details.cV, w, mode, -1);
        var d0 = IdwtAxis(details.cH, details.cD, w, mode, -1);
        return IdwtAxis(a0, d0, w, mode, -2);
    }
}
