// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using System.Numerics;

namespace NDSharp.Science;

/// <summary>Several systems (tensor products, partial trace) and the Bloch sphere of a qubit.</summary>
public static partial class Lab
{
    /// <summary>The Kronecker (tensor) product: the block matrix with blocks a[i,j] * b.</summary>
    public static T[,] Kron<T>(T[,] a, T[,] b) where T : INumberBase<T>
    {
        int br = b.GetLength(0), bc = b.GetLength(1);
        var r = new T[a.GetLength(0) * br, a.GetLength(1) * bc];
        for (int i = 0; i < r.GetLength(0); i++)
            for (int j = 0; j < r.GetLength(1); j++) r[i, j] = a[i / br, j / bc] * b[i % br, j % bc];
        return r;
    }

    public static T[] Kron<T>(T[] a, T[] b) where T : INumberBase<T>
    {
        var r = new T[a.Length * b.Length];
        for (int i = 0; i < r.Length; i++) r[i] = a[i / b.Length] * b[i % b.Length];
        return r;
    }

    /// <summary>The state of one part of a composite system: rho acts on a space of size dimA * dimB (first factor A);
    /// <paramref name="keepFirst"/> traces out B and returns a dimA matrix, otherwise traces out A.</summary>
    public static Complex[,] PartialTrace(Complex[,] rho, int dimA, int dimB, bool keepFirst = true)
    {
        if (rho.GetLength(0) != dimA * dimB || rho.GetLength(1) != dimA * dimB) throw new ArgumentException($"rho must be {dimA * dimB} by {dimA * dimB}");
        int kept = keepFirst ? dimA : dimB, traced = keepFirst ? dimB : dimA;
        var r = new Complex[kept, kept];
        for (int i = 0; i < kept; i++)
            for (int j = 0; j < kept; j++)
                for (int k = 0; k < traced; k++)
                    r[i, j] += keepFirst ? rho[i * dimB + k, j * dimB + k] : rho[k * dimB + i, k * dimB + j];
        return r;
    }

    /// <summary>The point of the Bloch sphere of a qubit state: the expectations of the three Pauli matrices.</summary>
    public static double[] Bloch(Complex[] psi)
    {
        if (psi.Length != 2) throw new ArgumentException("a qubit has two amplitudes");
        double n = Norm(psi);
        if (n == 0) throw new ArgumentException("the zero vector is not a state");
        var cross = Complex.Conjugate(psi[0]) * psi[1] / (n * n);
        return [2 * cross.Real, 2 * cross.Imaginary, (psi[0].Magnitude * psi[0].Magnitude - psi[1].Magnitude * psi[1].Magnitude) / (n * n)];
    }

    /// <summary>The same for a density matrix (a mixed state is inside the sphere).</summary>
    public static double[] Bloch(Complex[,] rho)
    {
        if (rho.GetLength(0) != 2 || rho.GetLength(1) != 2) throw new ArgumentException("a qubit density matrix is 2 by 2");
        return [2 * rho[1, 0].Real, 2 * rho[1, 0].Imaginary, (rho[0, 0] - rho[1, 1]).Real];
    }

    /// <summary>Starts a 3-D picture with the unit sphere: equator, two meridians, the three axes, |0⟩ up and |1⟩ down.</summary>
    public static void BlochSphere(double elevation = 20, double azimuth = -55)
    {
        Space(1.1, elevation, azimuth);
        var t = Linspace(0, 2 * Math.PI, 121);
        var zero = t.Map(_ => 0.0);
        var c = t.Map(Math.Cos);
        var s = t.Map(Math.Sin);
        Plot3(c, s, zero, Gray, 1);
        Plot3(c, zero, s, Gray, 0.6);
        Plot3(zero, c, s, Gray, 0.6);
        Plot3([-1, 1], [0, 0], [0, 0], Gray, 0.6);
        Plot3([0, 0], [-1, 1], [0, 0], Gray, 0.6);
        Plot3([0, 0], [0, 0], [-1, 1], Gray, 0.6);
        Text3([0, 0, 1.15], "|0⟩");
        Text3([0, 0, -1.25], "|1⟩");
        Text3([1.25, 0, 0], "x");
        Text3([0, 1.25, 0], "y");
    }
}
