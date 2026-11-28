"""Expose uniquely named parser armrest surfaces to the seated wrist pass."""

from .geometry import OriginalMesh


__all__ = ["rebind_armrests"]

_ARMRESTS = ("left_armrest", "right_armrest")


def rebind_armrests(cad: OriginalMesh, semantic_regions) -> OriginalMesh:
    """Add literal aliases for unique, existing side-specific semantic targets.

    Keep source face IDs and topology. Existing literal regions take precedence.
    Missing, ambiguous, or overlapping side assignments do not add an alias.
    """
    regions = cad.regions
    aliases = {}
    for alias in _ARMRESTS:
        if alias in regions:
            continue
        names = semantic_regions.get(alias, ())
        names = (names,) if isinstance(names, str) else tuple(names)
        unique = set(names)
        if len(unique) == 1:
            source, = unique
            if source in regions:
                aliases[alias] = regions[source]

    proposed = {**regions, **aliases}
    left, right = (proposed.get(name, ()) for name in _ARMRESTS)
    if set(left).intersection(right):
        aliases.clear()
    if not aliases:
        return cad
    return OriginalMesh(cad.vertices, cad.faces, {**regions, **aliases})
