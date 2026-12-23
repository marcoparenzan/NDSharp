// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using NDSharp.Random;

namespace NDSharp.Tests;

/// <summary>The legacy MT19937 <c>RandomState</c> core draws what numpy 2.5.3's <c>RandomState(seed)</c> draws.</summary>
public class LegacyRandomStateTests
{
    [Fact]
    public void Raw_words_match_numpy()
    {
        var r = new LegacyRandomState(5);
        Assert.Equal(new uint[] { 953453411, 236996814, 3739766767 }, new[] { r.NextUInt32(), r.NextUInt32(), r.NextUInt32() });
    }

    [Fact]
    public void Permutation_matches_numpy()
    {
        Assert.Equal(new[] { 5, 4, 1, 2, 9, 6, 7, 0, 3, 8 }, new LegacyRandomState(3).Permutation(10));
        Assert.Equal(new[] { 6, 2, 1, 3, 0, 5, 4 }, new LegacyRandomState(0).Permutation(7));
        Assert.Equal(new[] { 144, 833, 270, 468, 962, 186 }, new LegacyRandomState(12345).Permutation(1000).Take(6).ToArray());
        Assert.Equal(new[] { 4, 1, 0, 2, 3 }, new LegacyRandomState(uint.MaxValue).Permutation(5));
    }

    [Fact]
    public void Permutation_of_zero_and_one_is_trivial()
    {
        Assert.Empty(new LegacyRandomState(1).Permutation(0));
        Assert.Equal(new[] { 0 }, new LegacyRandomState(1).Permutation(1));
    }
}
