# Architecture

> Since 2027-01-02 the plotting library is `PlotSharp.Figures`, in the PlotSharp repository (formerly `NDSharp.Plot`, same API, namespace `PlotSharp.Figures`). Passages below that name `NDSharp.Plot` are history.

## Band selection and midpoint normalization shared

DrawFilled creates ContourBands(Levels) once, then delegates Find(z) and NormalizedMidpoint. Original inclusive-loop behavior preserved: boundary equality can advance to next/last duplicate band; final level belongs to final matching band. NaN/Infinity sample values match no finite band. Snapshot levels finite/nondecreasing, singleton gives no bands.
Midpoint sum/division and normalization order retained, including floating overflow propagation to colormap policy. Colors array indexing, palette/alpha, per-pixel buffer and Skia are untouched. Unit boundary/duplicate/overflow cases and native rendering tests pass; kernel metadata/real notebook rechecked without review images.


## Filled sampler delegation, native band renderer retained

RectilinearFieldSampler snapshots X/Y/Z once per DrawFilled. Original Array.BinarySearch cell selection and four-term interpolation retained; no regrouping into the Navier RGB formula. Ascending finite axes validated, values may be non-finite and propagate to band-selection policy. Public finite queries outside axes retain cell-clamp/weight extrapolation; data mutation during render is not supported.
DrawFilled pixel/view coordinate generation, band selection, color/alpha and native Skia remain NDSharp. 81 frozen Sample queries compare exactly; ND tests include filled nonuniform bands. Source kernel metadata now requires sampler DLL type before notebook execution. Not full contourf family migration.

## Kernel integration proof after geometry adoption

PySharp.Matplotlib uses NDSharp.Plot preview by default; a conditional ScienceUseSourcePlots ProjectReference supports active source without overwriting package mode. The source plugin builds into kernel-source-plots separately. Copy-local dependency output contains NDSharp.Plot referencing PlotSharp, and PlotSharp exposes RectilinearContours; the runner checks PE metadata before execution.
A real JupyterNet kernel notebook checks imports, nonuniform line contour and native filled bands. PNG outputs are embedded and signature/dimensions checked, no review images or native JupyterSharp claim. MathemaSharp Core tests saved output/policy (100/100) and full31-step gate passed. Source integration is not release/package version migration.

## Shared line contour geometry — current adoption

ContourArtist.DrawLines retains finite Z range/endpoint-level filtering and native SKPath/Axes/paint, but delegates geometry to PlotSharp.RectilinearContours. The common kernel serves both sample-index Navier and physical rectilinear ND conventions explicitly, not via affine global rescaling. ND top/left edge direction, operation order, degenerate segments and summed-corner skip (including finite-sum overflow) preserved.
New direct geometry API requires nonempty axes, matching row-major length, finite coordinates/level; line axes may be descending/nonuniform. No node-field ±1e12/100k cap imposed on ND geometry. Changes on malformed/unsupported inputs are not promised compatible; mutable artists must not be modified during draw. Results buffered per level before native path assembly.
Contourf binary-search/bands, Ticks/AutoLevels, colorbar, Figure/Axes/Skia fonts remain ND. New PlotSharp DLL is a source dependency and must accompany deployment; no preview release was produced. Tests18/18 ND and204/204 shared passed, no full solution/notebook/gate rerun.

## Contour migration prerequisites — inspected, not migrated

NDSharp.Plot uses Figure/Axes/Artists with SkiaSharp PNG output and bundled DejaVu fonts. ContourArtist.DrawLines interpolates actual Xs/Ys edges (nonuniform physical coordinates), suppresses levels at/outside Z range endpoints and skips cells whose summed corners are non-finite. Edge orientation and exact-vertex behavior must be preserved before delegating geometry. AutoLevels uses Ticks.Locate fineSteps and remains local.
DrawFilled has its own binary-search/per-pixel band sampling with midpoint colors; it is not a line marching-squares replacement. PlotSharp sample-index coordinates cannot simply be scaled globally. Four in-memory baseline tests now cover physical-grid placement, invalid-cell skip, range-endpoint suppression and filled bands. No production renderer or dependency changes; package/font notice requirements still apply.

## Repository layout

```text
src/
  NDSharp.slnx             solution
  NDSharp/                numerical array core
  NDSharp.Frame/          tabular and time-series model
  NDSharp.Image/          OpenCvSharp integration
  NDSharp.Wavelets/       wavelet filter banks and transforms
  NDSharp.Tests/          core xUnit tests and fixtures
  NDSharp.Frame.Tests/    tabular and temporal xUnit tests
  NDSharp.Image.Tests/    native conversion xUnit tests
tools/oracle/             optional Python code/data generators
artifacts/                local NuGet package output
```

Documentation lives at the repository root. There is no standalone executable or deployment pipeline in the current tree. Each companion library references `NDSharp`; the core does not reference the companions.

## The two faces of an array

`NDArray` (here) decides its element type at run time; `NDArray<T>` (`MathemaSharp.Arrays`) has it in the type. They share one memory model: a CLR
`T[]`, shape, signed element strides and offset, so `AsTyped<T>` and `FromTyped` copy nothing and writes are seen by both. `T` must be the CLR
storage type; the dtype is given explicitly on the way back, because dates and the two complex dtypes share CLR types. `Base`/`Tag` identity is not
carried across.

The dynamic array computes nothing on its own that the typed one can do: an operation checks dtypes and shapes as NumPy does (with NumPy's
messages), finds the element type once (`Dispatch`, one visitor per Generic Math constraint) and calls `MathemaSharp.Arrays`. Operands are
passed as temporary typed views that share the shape and stride arrays (`Operand<T>`, `Result`; `Arrays` declares
`InternalsVisibleTo("NDSharp")`, so the two packages are released together). What stays here: promotion and NEP 50 weak scalars, casting
rules, `bool` arithmetic, dates, `complex64` storage, printing, exceptions and the `np.*` surface. The plan is `ARRAYS-PLAN.md` in
MathemaSharp.

## Array model

`NDArray` holds a typed CLR array buffer together with a dtype, shape, element strides, and offset. Strides are expressed in **elements**, not bytes. This allows slices and other views to reuse backing storage without allocating a full copy. Arrays expose rank, size, and contiguity information.

`DType` and related helpers describe numeric types and promotion/casting rules. The `np` partial class forms the NumPy-shaped public facade, split into creation, shape operations, elementwise operations, products, statistics, and linear algebra files. Implementation helpers handle broadcasting, indexing, assignment and casting.

The core also contains complex and temporal operations, FFT, eigendecomposition, and PCG64-based random generation. It references the BCL-only projects `MathemaSharp.Arrays` (loops and views), `MathemaSharp.Kernels` (the line transform behind `MathemaSharp.Arrays.ArrayFourier`, which `Fft` delegates to, and the kernels under `Arrays`) and `MathemaSharp.LinearAlgebra`; `KernelPath` takes reductions, order statistics, scans and sorting to `Arrays`. It has no external package references and no Python runtime dependency. Some implementation paths use unsafe code; the project explicitly enables it.

Views are an ownership consideration: consumers should not assume a new array-shaped result always owns independent storage. `Copy()` provides an explicit isolation boundary.

## Companion libraries

`NDSharp.Science` sits above `PlotSharp.Figures`, `MathemaSharp.Circuits` and the display support of the JupyterSharp C# kernel. It holds
one static class, `Lab`, split by area (`Lab.Vectors`, `Lab.Numerics`, `Lab.Linear`, `Lab.Spectral`, `Lab.Quantum`, `Lab.Plot`, `Lab.Geometry`, `Lab.Media`), with its own state: the current
figure and the random generator. It is made for notebook cells, not for concurrent use.

### Frame

The arithmetic is not Frame's: windows use `MathemaSharp.Kernels.Windows`, correlation and covariance `Statistics.Comoments`, the other reductions and column operations `np.*`. Frame decides what is missing, aligns by label and formats.

`Column` models typed column data and missing-value behavior. `Series` couples values with an index; `DataFrame` holds columns and row/column labels. Dedicated modules implement alignment and arithmetic, grouping, merges, reshaping, reductions, rolling/window operations, categorical/binning behavior, and CSV/JSON/HTML I/O.

Date parsing, offsets, periods, time zones, and time-series operations are separated into focused source files. Formatting is implemented within Frame rather than delegated to Python. Label alignment and missing-value promotion are important semantic differences from position-only array arithmetic.

### Plot

`Figure` contains `Axes`, which contain artists such as lines, images, and quiver arrows. Plotting modules also handle ticks, text, colormaps, contours, and 3D projection. `RenderPng()` produces encoded PNG bytes using SkiaSharp.

DejaVu Sans fonts are embedded resources for rendering. Their license is included in the package. SkiaSharp native asset references cover Linux and macOS in addition to assets supplied through SkiaSharp itself; native behavior still needs validation on each deployment platform.

### Image

`Cv` is split across basics, filters, features, and DNN operations. `Mats` bridges managed arrays and OpenCvSharp `Mat` data. OpenCV performs the image processing; it is a native dependency, unlike the array core.

The project explicitly references the Windows OpenCvSharp runtime. Platform support should not be inferred from the portable `net10.0` target alone. Callers must dispose native objects they own.

### Wavelets

`Wavelet` looks up generated discrete filter banks. `Dwt` implements convolution-based forward/inverse one- and two-dimensional transforms and boundary extension rules in double precision. Filter data is generated from PyWavelets, but transforms execute in .NET.

## Tests and compatibility evidence

The solution contains four xUnit test projects:

- **Core:** generated numerical oracle cases, dtype promotion/casting fixtures, formatting, sorting/diagonals, eigenvalues/eigenvectors, norms, RNG, and distributions.
- **Frame:** column/index behavior, missing values, arithmetic alignment, categoricals, date/time operations, periods/time zones, windows, and HTML.
- **Plot:** high-level rendering checks, pixel-based assertions, colorbars, quiver bounds, tick placement, and colormap concurrency.
- **Image:** native library loading, grayscale conversion, dtype/shape/data round trips, and non-contiguous views.

There is currently no dedicated Wavelets test project in this solution. Oracle-backed coverage is evidence for specific behaviors, not a guarantee of complete NumPy/pandas/matplotlib/OpenCV/PyWavelets compatibility.

## Generated sources and fixtures

Generated outputs are committed, so a normal .NET build does not invoke Python. Optional development scripts include:

| Script under `tools/oracle/` | Main output |
| --- | --- |
| `gen_ndsharp_tests.py` | `src/NDSharp.Tests/OracleCases.g.cs` |
| `gen_eig_tests.py` | `src/NDSharp.Tests/EigCases.g.cs` |
| `gen_sortdiag_tests.py` | `src/NDSharp.Tests/SortDiagCases.g.cs` |
| `gen_colormaps.py` | `PlotSharp/src/PlotSharp.Figures/PlotSharp.Figures/Colormaps.g.cs` |
| `gen_wavelets.py` | `src/NDSharp.Wavelets/WaveletFilters.g.cs` |

For example, from the repository root:

```powershell
python -m venv tools/oracle/.venv
# Windows:
tools/oracle/.venv/Scripts/python -m pip install numpy matplotlib PyWavelets
tools/oracle/.venv/Scripts/python tools/oracle/gen_wavelets.py
# Linux/macOS use tools/oracle/.venv/bin/python instead.
```

Review each generator before running it; generators overwrite their outputs. Regenerate intentionally, review diffs, and rerun the solution tests. Record the Python package versions used when updating numerical reference data, since upstream changes can change generated results. Do not hand-edit generated files to fix a generator issue.

## Packaging and maintenance

All projects target `net10.0`, enable nullable references and implicit usings, and use the latest available C# language version. Versions and package metadata are maintained per library. `dotnet pack` produces NuGet packages; it does not publish them to a remote feed.

Keep changes close to the relevant library and extend its tests for non-trivial behavior. Native dependency updates deserve runtime tests as well as managed compilation. Existing nullable warnings in Frame and Image are separate maintenance work and should not be mistaken for documentation changes.

## Geometry phase 5 — camera and painter ordering
NDSharp.Plot delegates perspective projection, world/view/projection matrices, aspect normalization, projected-box fit, stable back-to-front sorting and average depth to Camera<T>/DepthOrdering in MathemaSharp.Geometry. Public Plot3D.Project stays unchanged. Artists, Skia paths/paints, frame panes, grid/ticks/text and viewport acquisition remain in NDSharp. Inspected Plot3D.cs and Artists.cs: no existing orthographic projection or 3-D clipping to migrate; the latter contains separate 2-D annotation clipping.
Fingerprint on 2304 projected points plus scatter/polygon order and ties, including inverted limits, viewport sizes and near-pole/pole views: 5B92443FDF5A7BBD506E3693B9C8F67E05CAE66D822B3A65ADDEBF48324ABF7C. Two baseline runs, post-route run and post-removal engine-order run identical. Original and engine-order harnesses in BuildArtifacts/tmp. Legacy arithmetic retained (including IEEE results for singular views/ranges); no new validation or clipping semantics. Generic constants round from the predecessor's double literals.
Geometry 39/39 across four formats; MathemaSharp solution 896 passed, zero warnings/errors in build. NDSharp solution 862 passed (core 700, Plot 46), no skipped/failed; build 15 nullable warnings in unchanged Image/Frame files. All runs logged through Log-TestRun.ps1; details in BuildArtifacts/logs/geometry-contours.log. Full pre-change NDSharp suite was not run; migration baseline is the repeated fingerprint. Geometry preview.8, NDSharp.Plot preview.3; no packages/push/install. Source phases 1–5 are implemented in inspected scope; phase 6 excluded. Full ecosystem gate, prebuilt consumers, independent matplotlib accuracy, performance and broad conditioning remain unverified.
