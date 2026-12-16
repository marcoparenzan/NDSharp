// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using Xunit;

namespace NDSharp.Tests;

/// <summary>The dtype of every transform for every input dtype, as NumPy 2.5.5 gives it.</summary>
public sealed class FftDTypeTests
{
    [Theory]
    [InlineData(DType.Float16, DType.Complex64, DType.Float16)]
    [InlineData(DType.Float32, DType.Complex64, DType.Float32)]
    [InlineData(DType.Complex64, DType.Complex64, DType.Float32)]
    [InlineData(DType.Float64, DType.Complex128, DType.Float64)]
    [InlineData(DType.Complex128, DType.Complex128, DType.Float64)]
    [InlineData(DType.Int8, DType.Complex128, DType.Float64)]
    [InlineData(DType.UInt16, DType.Complex128, DType.Float64)]
    [InlineData(DType.Int32, DType.Complex128, DType.Float64)]
    [InlineData(DType.Int64, DType.Complex128, DType.Float64)]
    [InlineData(DType.Bool, DType.Complex128, DType.Float64)]
    public void TheDTypeIsNumPys(DType input, DType spectrum, DType signal)
    {
        var x = np.Ones([4], input);
        Assert.Equal(spectrum, Fft.FFT(x).DType);
        Assert.Equal(spectrum, Fft.IFFT(x).DType);
        Assert.Equal(spectrum, Fft.FFT2(np.Ones([2, 2], input)).DType);
        Assert.Equal(signal, Fft.IRFFT(x).DType);
        if (!input.IsComplex()) Assert.Equal(spectrum, Fft.RFFT(x).DType);
    }
}
