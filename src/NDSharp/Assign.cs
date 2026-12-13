// Copyright (c) 2026 Marco Parenzan
//
// Licensed under the MIT License. See the LICENSE file in the project
// root for full license information.

using MathemaSharp.Arrays;

namespace NDSharp;

/// <summary>Writes one array's values into another's (possibly a view), broadcasting and
/// converting as numpy does for in-place operations and assignment.</summary>
public static class Assign
{
    /// <summary>numpy <c>copyto(dst, src, casting)</c>: <paramref name="src"/> is broadcast to
    /// <paramref name="dst"/>'s shape and converted to its dtype; <paramref name="casting"/>
    /// decides which conversions are allowed. Overlapping memory is handled by copying first.</summary>
    public static void Copy(NDArray dst, NDArray src, Casting casting = Casting.SameKind)
    {
        if (src.DType != dst.DType && casting != Casting.Unsafe && !CastingRules.CanCast(src.DType, dst.DType, casting)
            && !WeakFits(src, dst.DType))
            throw new NDTypeException(
                $"Cannot cast array data from dtype('{src.DType.Name()}') to dtype('{dst.DType.Name()}') according to the rule '{casting.Name()}'");

        Broadcasting.StridesFor(src, dst.Shape);   // the shapes are checked, with numpy's message, before anything is converted
        Dispatch.Element<CopyVisitor, bool>(dst.DType, new CopyVisitor(dst, src.CastTo(dst.DType)));
    }

    private readonly struct CopyVisitor(NDArray dst, NDArray src) : IElementVisitor<bool>
    {
        public bool Visit<T>() where T : unmanaged
        {
            dst.AsTyped<T>().CopyFrom(src.AsTyped<T>());
            return true;
        }
    }

    // A Python int/float literal may be stored into any array of the same or a wider kind.
    private static bool WeakFits(NDArray src, DType to)
        => src.IsWeakScalar && src.DType.Kind() switch
        {
            'b' => true,
            'i' or 'u' => to.Kind() != 'b',
            _ => to.IsFloat(),
        };
}
