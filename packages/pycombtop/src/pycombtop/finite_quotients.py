"""Finite-quotient obstructions for finitely presented groups.

The routines here count homomorphisms from a finite cellular presentation
into a supplied finite permutation group. The search is exhaustive and exact
when it completes; an assignment budget prevents unbounded enumeration.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from sympy.combinatorics import PermutationGroup

from .fundamental_group import CellularPresentation


@dataclass(frozen=True, slots=True)
class HomomorphismCountResult:
    """Outcome of an exact, bounded homomorphism enumeration."""

    count: int | None
    assignments_examined: int
    total_assignments: int
    limited: bool = False


def count_presentation_homomorphisms(
    presentation: CellularPresentation,
    target: PermutationGroup,
    *,
    max_assignments: int = 1_000_000,
) -> HomomorphismCountResult:
    """Count homomorphisms from a finite presentation to a finite group.

    The presentation uses signed generator identifiers as returned by
    cellular_presentation. The target is a SymPy permutation group.
    Every assignment of presentation generators to target elements is tested
    against every relator. The count is exact if the configured assignment
    budget covers the full search; otherwise count is None.

    This is deliberately a transparent exhaustive algorithm, not a general
    finitely-presented-group isomorphism or quotient-finding procedure.
    """
    if not isinstance(presentation, CellularPresentation):
        raise TypeError("presentation must be a CellularPresentation")
    if not isinstance(target, PermutationGroup):
        raise TypeError("target must be a SymPy PermutationGroup")
    if type(max_assignments) is not int or max_assignments < 1:
        raise ValueError("max_assignments must be a positive integer")

    group_order = int(target.order())
    total = group_order ** len(presentation.generators)
    if total > max_assignments:
        return HomomorphismCountResult(None, 0, total, True)
    if not presentation.generators:
        return HomomorphismCountResult(1, 1, 1, False)

    elements = tuple(target.generate_dimino())
    if len(elements) != group_order:
        raise RuntimeError("Permutation group enumeration disagrees with its order")
    identity = target.identity
    count = 0
    for images in product(elements, repeat=len(presentation.generators)):
        assignment = dict(zip(presentation.generators, images, strict=True))
        valid = True
        for relator in presentation.relators:
            value = identity
            for letter in relator:
                image = assignment[abs(letter)]
                value = value * (image if letter > 0 else image**-1)
            if value != identity:
                valid = False
                break
        if valid:
            count += 1
    return HomomorphismCountResult(count, total, total, False)
