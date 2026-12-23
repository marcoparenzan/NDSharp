// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using System.Numerics;
using NDSharp.Random;

namespace NDSharp.Tests;

/// <summary>Weibull, lognormal and binomial draws agree, value by value, with numpy 2.5.3's <c>default_rng</c> stream
/// (expected values printed by real numpy). Binomial covers inversion, BTPE and the p &gt; 0.5 mirror of both.</summary>
public class WeibullLognormalBinomialTests
{
    private static Generator Rng(int seed) => Generator.DefaultRng(new[] { new BigInteger(seed) });

    private static double[] R(NDArray a) => a.ToArray<double>().Select(v => Math.Round(v, 10)).ToArray();

    [Fact]
    public void Weibull_matches_numpy()
        => Assert.Equal(new[] { 1.6753334623, 1.6472877492, 1.6673485210, 0.4727277386, 0.2368810983 }, R(Rng(42).Weibull(1.7, new[] { 5 })));

    [Fact]
    public void Lognormal_matches_numpy()
        => Assert.Equal(new[] { 5.0626336491, 2.9565006541, 6.0507393932, 6.5288178066, 2.0535826964 }, R(Rng(42).Lognormal(1.5, 0.4, new[] { 5 })));

    [Fact]
    public void Binomial_by_inversion_matches_numpy()
    {
        Assert.Equal(new long[] { 7, 5, 7, 6, 2, 10, 6, 7 }, Rng(42).Binomial(50, 0.1, new[] { 8 }).ToArray<long>());
        Assert.Equal(new long[] { 35, 36, 34, 35, 38, 32, 35, 35 }, Rng(42).Binomial(40, 0.9, new[] { 8 }).ToArray<long>());
    }

    [Fact]
    public void Binomial_by_btpe_matches_numpy()
    {
        Assert.Equal(new long[] { 295, 276, 293, 289, 304, 312, 322, 306 }, Rng(42).Binomial(1000, 0.3, new[] { 8 }).ToArray<long>());
        Assert.Equal(new long[] { 1610, 1630, 1609, 1614, 1596, 1585, 1574, 1615 }, Rng(42).Binomial(2000, 0.8, new[] { 8 }).ToArray<long>());
        Assert.Equal(new long[] { 44977, 44837, 44721, 45042, 44963, 45040 }, Rng(7).Binomial(100000, 0.45, new[] { 6 }).ToArray<long>());
    }

    [Fact]
    public void Binomial_with_changing_parameters_matches_numpy()
    {
        var g = Rng(3);
        var got = Enumerable.Range(0, 12).Select(i => g.Binomial(60 + i * 13, 0.05 + 0.07 * i).ToArray<long>()[0]).ToArray();
        Assert.Equal(new long[] { 1, 7, 19, 27, 36, 42, 68, 79, 97, 121, 140, 175 }, got);
    }

    [Fact]
    public void Binomial_edges_are_zero_and_n()
    {
        var g = Rng(1);
        Assert.Equal(new long[] { 0, 0 }, g.Binomial(0, 0.5, new[] { 2 }).ToArray<long>());
        Assert.Equal(new long[] { 0, 0 }, g.Binomial(10, 0.0, new[] { 2 }).ToArray<long>());
        Assert.Equal(new long[] { 10, 10 }, g.Binomial(10, 1.0, new[] { 2 }).ToArray<long>());
        Assert.Throws<ArgumentOutOfRangeException>(() => g.Binomial(10, 1.5));
    }
}
