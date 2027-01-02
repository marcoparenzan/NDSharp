// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using NDSharp.JupyterSharp.Kernel;

namespace NDSharp.JupyterSharp.Kernel.Tests;

/// <summary>The kernel after MatSharp in one notebook: a library already loaded from another folder is reused (J-19).</summary>
public class SharedLibraryTests
{
    [Fact]
    public void ASecondCopyOfALoadedLibraryIsNotLoaded()
    {
        var loaded = typeof(NDArray).Assembly;
        var folder = Directory.CreateTempSubdirectory("ndsharp-kernel-");
        var copy = Path.Combine(folder.FullName, Path.GetFileName(loaded.Location));
        File.Copy(loaded.Location, copy);

        Assert.Same(loaded, NDSharpKernel.Load(copy));
    }
}
