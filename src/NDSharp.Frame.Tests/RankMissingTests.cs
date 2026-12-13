// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using NDSharp.Frame;
using Xunit;

namespace NDSharp.Frame.Tests;

/// <summary>Missing values placed first or last are one more group of ties (expected values from pandas 3.0.6).</summary>
public class RankMissingTests
{
    static double[] Rank(string method, string missing, bool percent = false)
    {
        var values = Column.FromDoubles([3, double.NaN, 1, double.NaN, 3, 7, double.NaN]);
        var ranks = Window.Rank(values, method, true, percent, missing);
        return Enumerable.Range(0, ranks.Length).Select(ranks.DoubleAt).ToArray();
    }

    [Fact]
    public void MaximumOfTheMissingGroup()
    {
        Assert.Equal([6.0, 3, 4, 3, 6, 7, 3], Rank("max", "top"));
        Assert.Equal([3.0, 7, 1, 7, 3, 4, 7], Rank("max", "bottom"));
    }

    [Fact]
    public void DenseCountsTheMissingGroupOnce()
    {
        Assert.Equal([3.0, 1, 2, 1, 3, 4, 1], Rank("dense", "top"));
        Assert.Equal([2.0, 4, 1, 4, 2, 3, 4], Rank("dense", "bottom"));
        Assert.Equal([0.75, 0.25, 0.5, 0.25, 0.75, 1, 0.25], Rank("dense", "top", percent: true));
    }
}
