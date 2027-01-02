// Copyright (c) 2026 Marco Parenzan
// Licensed under the MIT License. See the LICENSE file in the project root.
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using Xunit;

namespace NDSharp.Tests;

/// <summary>Algorithms are generic over the Generic Math interfaces (ARRAYS-PLAN.md in MathemaSharp): <c>double</c>, <c>float</c> and the
/// non-generic <c>Complex</c> appear only in the files listed here, each with the boundary that makes it necessary. A file that
/// converts or prints is added with its reason; code that only computes must be generic instead.</summary>
public partial class BoundaryTests
{
    static readonly Dictionary<string, string> Boundaries = new()
    {
        ["NDSharp/NpyFormat.cs"] = "file bytes decoded to the stored element types",
        ["NDSharp.Frame/Binning.cs"] = "pandas cuts in float64, like NumPy histogram edges",
        ["NDSharp.Frame/Column.cs"] = "the dynamic column: pandas float64 storage",
        ["NDSharp.Frame/Csv.cs"] = "text to values",
        ["NDSharp.Frame/Formatter.cs"] = "printing",
        ["NDSharp.Frame/FrameOps.cs"] = "missing values and dtype choice around generic calls",
        ["NDSharp.Frame/Info.cs"] = "columns converted to float64 for generic kernels",
        ["NDSharp.Frame/Interval.cs"] = "interval endpoints, float64 in pandas",
        ["NDSharp.Frame/Json.cs"] = "text to values",
        ["NDSharp.Frame/Ops.cs"] = "dtype choice and missing values around np operations",
        ["NDSharp.Frame/Reduce.cs"] = "columns converted to float64 for np and generic kernels",
        ["NDSharp.Frame/TimeSeries.cs"] = "NaN for NaT",
        ["NDSharp.Frame/Window.cs"] = "columns converted to float64 for generic kernels",
        ["NDSharp.Mathema/NDArrayBridge.cs"] = "conversion to and from dtypes",
        ["NDSharp.Wavelets/Dwt.cs"] = "the dynamic face: chooses float or double",
        ["NDSharp/ArrayFormat.cs"] = "printing",
        ["NDSharp/Cast.cs"] = "casting between dtypes",
        ["NDSharp/Complex.cs"] = "complex128 is System.Numerics.Complex",
        ["NDSharp/DType.cs"] = "the dtypes",
        ["NDSharp/Dispatch.cs"] = "the choice of the element type",
        ["NDSharp/Fft.cs"] = "the dynamic face: complex arrays are stored as System.Numerics.Complex, frequencies are float64",
        ["NDSharp/Generator.cs"] = "random draws",
        ["NDSharp/GeneratorDistributions.cs"] = "random draws",
        ["NDSharp/LegacyRandomState.cs"] = "the doubles and Gaussians of numpy's legacy RandomState",
        ["NDSharp/KernelPath.cs"] = "quantile probabilities and histogram edges, float64 in NumPy",
        ["NDSharp/NDArray.cs"] = "the dynamic array: scalars in and out",
        ["NDSharp/Random.cs"] = "random draws",
        ["NDSharp/Reduce.cs"] = "a count cast to the result dtype",
        ["NDSharp/Temporal.cs"] = "NaN for NaT",
        ["NDSharp/np.Creation.cs"] = "NumPy constants, arange and linspace in float64",
        ["NDSharp/np.Eig.cs"] = "eigenvalues are complex128",
        ["NDSharp/np.Elementwise.cs"] = "complex128 functions of System.Numerics",
        ["NDSharp/np.Integrate.cs"] = "histogram edges, float64 in NumPy",
        ["NDSharp/np.LinearAlgebra.cs"] = "tolerances of rank and least squares",
        ["NDSharp/np.Products.cs"] = "the order of a norm, complex64 rounding",
        ["NDSharp/np.Stats.cs"] = "weights, percentiles and spacing, float64 in NumPy",
    };

    // whole projects whose sources are checked
    static readonly string[] Projects = ["NDSharp", "NDSharp.Frame", "NDSharp.Mathema", "NDSharp.Wavelets"];

    [GeneratedRegex(@"\b(double|float)\b|(?<!\.)\b(Double|Single)\b|\bSystem\.(Double|Single)\b|\bComplex\b(?!\s*<|\s*\.\s*Complex)")]
    private static partial Regex NonGeneric();

    [GeneratedRegex(@"/\*.*?\*/", RegexOptions.Singleline)]
    private static partial Regex BlockComment();

    [GeneratedRegex(@"""(?:\\.|[^""\\\r\n])*""")]
    private static partial Regex Literal();

    static HashSet<string> FilesThatMention([CallerFilePath] string thisFile = "")
    {
        var root = Path.GetFullPath(Path.Combine(Path.GetDirectoryName(thisFile)!, @".."));
        var found = new HashSet<string>();
        foreach (var project in Projects)
            foreach (var path in Directory.EnumerateFiles(Path.Combine(root, project), "*.cs", SearchOption.AllDirectories))
            {
                var relative = Path.GetRelativePath(root, path).Replace('\\', '/');
                if (relative.Contains("/obj/") || relative.Contains("/bin/")) continue;
                var code = BlockComment().Replace(File.ReadAllText(path), "");
                if (code.Split('\n').Any(line => NonGeneric().IsMatch(Literal().Replace(line, "\"\"").Split("//")[0])))
                    found.Add(relative);
            }
        return found;
    }

    [Fact]
    public void OnlyTheBoundaryFilesUseANonGenericNumber() =>
        Assert.Empty(FilesThatMention().Where(file => !Boundaries.ContainsKey(file)).Order());

    [Fact]
    public void TheListHasNoFileThatNoLongerNeedsIt()
    {
        var found = FilesThatMention();
        Assert.Empty(Boundaries.Keys.Where(file => !found.Contains(file)).Order());
    }
}
