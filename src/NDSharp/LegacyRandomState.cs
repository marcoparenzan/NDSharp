// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

namespace NDSharp.Random;

/// <summary>numpy's legacy <c>RandomState</c> core: the MT19937 generator seeded from a 32-bit integer
/// (<c>numpy.random.RandomState(seed)</c>) with the legacy bounded-integer and permutation algorithms.
/// It draws exactly the stream real numpy draws, which is what pandas uses for <c>sample(random_state=int)</c>.
/// Only what that needs is here: raw 32-bit words, masked <see cref="RandomInterval"/> and <see cref="Permutation"/>.</summary>
public sealed class LegacyRandomState
{
    private const int N = 624, M = 397;
    private readonly uint[] _key = new uint[N];
    private int _pos;

    public LegacyRandomState(uint seed)
    {
        // numpy's mt19937_seed (init_genrand)
        uint s = seed;
        for (int i = 0; i < N; i++)
        {
            _key[i] = s;
            s = unchecked(1812433253u * (s ^ (s >> 30)) + (uint)i + 1u);
        }
        _pos = N;
    }

    private void Generate()
    {
        const uint upper = 0x80000000u, lower = 0x7fffffffu, matrix = 0x9908b0dfu;
        int k;
        uint y;
        for (k = 0; k < N - M; k++)
        {
            y = (_key[k] & upper) | (_key[k + 1] & lower);
            _key[k] = _key[k + M] ^ (y >> 1) ^ ((y & 1u) != 0 ? matrix : 0u);
        }
        for (; k < N - 1; k++)
        {
            y = (_key[k] & upper) | (_key[k + 1] & lower);
            _key[k] = _key[k + (M - N)] ^ (y >> 1) ^ ((y & 1u) != 0 ? matrix : 0u);
        }
        y = (_key[N - 1] & upper) | (_key[0] & lower);
        _key[N - 1] = _key[M - 1] ^ (y >> 1) ^ ((y & 1u) != 0 ? matrix : 0u);
        _pos = 0;
    }

    /// <summary>The next raw 32-bit output (tempered).</summary>
    public uint NextUInt32()
    {
        if (_pos == N) Generate();
        uint y = _key[_pos++];
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= y >> 18;
        return y;
    }

    private bool _hasGauss;
    private double _gauss;

    /// <summary>numpy's 64-bit word: the first 32-bit output is the high half.</summary>
    public ulong NextUInt64()
    {
        ulong hi = NextUInt32();
        return (hi << 32) | NextUInt32();
    }

    /// <summary><c>random_sample</c>: 53 random bits in [0, 1).</summary>
    public double NextDouble()
    {
        uint a = NextUInt32() >> 5, b = NextUInt32() >> 6;
        return (a * 67108864.0 + b) / 9007199254740992.0;
    }

    /// <summary>The legacy Gaussian (polar Box-Muller with the second value cached), used by <c>randn</c>/<c>normal</c>/<c>standard_normal</c>.</summary>
    public double NextGaussian()
    {
        if (_hasGauss)
        {
            _hasGauss = false;
            double t = _gauss;
            _gauss = 0.0;
            return t;
        }
        double x1, x2, r2;
        do
        {
            x1 = 2.0 * NextDouble() - 1.0;
            x2 = 2.0 * NextDouble() - 1.0;
            r2 = x1 * x1 + x2 * x2;
        } while (r2 >= 1.0 || r2 == 0.0);
        double f = Math.Sqrt(-2.0 * Math.Log(r2) / r2);
        _gauss = f * x1;
        _hasGauss = true;
        return f * x2;
    }

    /// <summary>Uniform integer in [0, rng] as <c>randint</c> draws it (legacy masked rejection): 32-bit words when rng fits in 32 bits, 64-bit words above.</summary>
    public ulong RandomBounded(ulong rng)
    {
        if (rng == 0) return 0;
        if (rng <= 0xFFFFFFFFUL)
        {
            if (rng == 0xFFFFFFFFUL) return NextUInt32();
            return RandomInterval((uint)rng);
        }
        ulong mask = rng;
        mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4; mask |= mask >> 8; mask |= mask >> 16; mask |= mask >> 32;
        ulong value;
        while ((value = NextUInt64() & mask) > rng) { }
        return value;
    }

    /// <summary>Uniform integer in [0, max], by masked rejection on 32-bit words (numpy's <c>random_interval</c>, max below 2^32).</summary>
    public uint RandomInterval(uint max)
    {
        if (max == 0) return 0;
        uint mask = max;
        mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4; mask |= mask >> 8; mask |= mask >> 16;
        uint value;
        while ((value = NextUInt32() & mask) > max) { }
        return value;
    }

    /// <summary><c>RandomState.permutation(n)</c>: arange(n) shuffled by the legacy Fisher-Yates.</summary>
    public int[] Permutation(int n)
    {
        var a = new int[n];
        for (int i = 0; i < n; i++) a[i] = i;
        for (int i = n - 1; i >= 1; i--)
        {
            int j = (int)RandomInterval((uint)i);
            (a[i], a[j]) = (a[j], a[i]);
        }
        return a;
    }
}
