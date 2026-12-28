// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using System.Globalization;

namespace NDSharp.Science;

/// <summary>The reduced row echelon form of a matrix and the columns that hold a pivot, counted from 0.</summary>
public sealed record RowEchelon(double[,] R, int[] Pivots)
{
    public int Rank => Pivots.Length;
}

/// <summary>Columns, subspaces and printing of small matrices.</summary>
public static partial class Lab
{
    public static double Dot(double[] a, double[] b) => a.Map(b, (x, y) => x * y).Sum();

    public static double[] Column(double[,] a, int j) => Enumerable.Range(0, a.GetLength(0)).Select(i => a[i, j]).ToArray();

    public static double[] Row(double[,] a, int i) => Enumerable.Range(0, a.GetLength(1)).Select(j => a[i, j]).ToArray();

    /// <summary>The matrix whose columns are the given vectors, all of <paramref name="rows"/> elements.</summary>
    private static double[,] Columns(int rows, IReadOnlyList<double[]> columns)
    {
        var m = new double[rows, columns.Count];
        for (int j = 0; j < columns.Count; j++)
        {
            if (columns[j].Length != rows) throw new ArgumentException($"column {j} has {columns[j].Length} elements, not {rows}");
            for (int i = 0; i < rows; i++) m[i, j] = columns[j][i];
        }
        return m;
    }

    /// <summary>The matrix whose columns are the given vectors.</summary>
    public static double[,] FromColumns(params double[][] columns) => Columns(columns[0].Length, columns);

    public static double[,] Transpose(double[,] a)
    {
        var t = new double[a.GetLength(1), a.GetLength(0)];
        for (int i = 0; i < a.GetLength(0); i++)
            for (int j = 0; j < a.GetLength(1); j++) t[j, i] = a[i, j];
        return t;
    }

    /// <summary>Gauss-Jordan elimination to the reduced row echelon form, with partial pivoting. An entry counts as zero
    /// below <paramref name="tolerance"/>; by default max(rows, columns) * eps * the largest row sum, as MATLAB's rref.</summary>
    public static RowEchelon Rref(double[,] a, double? tolerance = null)
    {
        var r = (double[,])a.Clone();
        int rows = r.GetLength(0), cols = r.GetLength(1);
        double norm = 0;
        for (int i = 0; i < rows; i++) norm = Math.Max(norm, Row(r, i).Sum(Math.Abs));
        double zero = tolerance ?? Math.Max(rows, cols) * 2.220446049250313e-16 * norm;
        var pivots = new List<int>();
        for (int col = 0, top = 0; col < cols && top < rows; col++)
        {
            int best = top;
            for (int i = top + 1; i < rows; i++) if (Math.Abs(r[i, col]) > Math.Abs(r[best, col])) best = i;
            if (Math.Abs(r[best, col]) <= zero)
            {
                for (int i = top; i < rows; i++) r[i, col] = 0;
                continue;
            }
            for (int j = 0; j < cols; j++) (r[best, j], r[top, j]) = (r[top, j], r[best, j]);
            double pivot = r[top, col];
            for (int j = 0; j < cols; j++) r[top, j] /= pivot;
            for (int i = 0; i < rows; i++)
            {
                if (i == top) continue;
                double factor = r[i, col];
                if (factor == 0) continue;
                for (int j = 0; j < cols; j++) r[i, j] -= factor * r[top, j];
                r[i, col] = 0;
            }
            pivots.Add(col);
            top++;
        }
        return new RowEchelon(r, pivots.ToArray());
    }

    /// <summary>A basis of the null space, one column for each free variable (the "special solutions", as MATLAB's
    /// null(A, 'r')): that variable is 1, the other free ones 0. No columns when only the zero vector solves A x = 0.</summary>
    public static double[,] NullSpace(double[,] a)
    {
        var e = Rref(a);
        int n = a.GetLength(1);
        var basis = new List<double[]>();
        foreach (var free in Enumerable.Range(0, n).Except(e.Pivots))
        {
            var x = new double[n];
            x[free] = 1;
            for (int k = 0; k < e.Rank; k++) x[e.Pivots[k]] = 0 - e.R[k, free];
            basis.Add(x);
        }
        return Columns(n, basis);
    }

    /// <summary>An orthonormal basis of the column space: Gram-Schmidt, applied twice, on the pivot columns.
    /// It is not the basis MATLAB's orth takes from the singular value decomposition: it spans the same space.</summary>
    public static double[,] Orth(double[,] a)
    {
        var basis = new List<double[]>();
        foreach (var j in Rref(a).Pivots)
        {
            var v = Column(a, j);
            for (int pass = 0; pass < 2; pass++)
                foreach (var q in basis)
                {
                    double along = Dot(q, v);
                    v = v.Map(q, (x, y) => x - along * y);
                }
            double length = Norm(v);
            basis.Add(v.Map(x => x / length));
        }
        return Columns(a.GetLength(0), basis);
    }

    /// <summary>A matrix on several lines, with the columns aligned, for printing.</summary>
    public static string Show(double[,] a, string format = "0.####")
    {
        int rows = a.GetLength(0), cols = a.GetLength(1);
        if (cols == 0) return "[no columns]";
        var text = new string[rows, cols];
        var width = new int[cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
            {
                var s = a[i, j].ToString(format, CultureInfo.InvariantCulture);
                text[i, j] = s == "-0" ? "0" : s;
                width[j] = Math.Max(width[j], text[i, j].Length);
            }
        return string.Join("\n", Enumerable.Range(0, rows).Select(i =>
            "[ " + string.Join("  ", Enumerable.Range(0, cols).Select(j => text[i, j].PadLeft(width[j]))) + " ]"));
    }
}
