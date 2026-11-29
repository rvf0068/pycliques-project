"""Exact integral homology actions of finite permutation groups.

Unlike rational representations, the resulting homology groups may contain
torsion. Each group element is therefore represented by an
IntegralHomologyMapResult, whose torsion coordinates are interpreted modulo
the corresponding invariant factors.
"""

from __future__ import annotations

from collections.abc import Hashable

import sympy
from pycombtop import (
    IntegralHomologyMapResult,
    PermutationAction,
    SimplicialComplex,
    SimplicialMap,
    induced_integral_homology_map,
)
from sympy.combinatorics import Permutation


class IntegralEquivariantHomology:
    """Compute the action of a finite permutation group on integral homology.

    Parameters
    ----------
    complex_:
        The finite simplicial complex acted on by the group.
    action:
        A :class:`pycombtop.PermutationAction` on exactly the vertices of
        ``complex_``.
    reduced:
        If true, use reduced integral homology. Defaults to false, matching
        :class:`EquivariantHomology`.
    relative_to:
        Optional invariant subcomplex. When supplied, compute the action on
        the integral homology of the pair (``complex_``, ``relative_to``).
    max_faces, max_boundary_entries:
        Resource limits forwarded to the exact integral homology-map
        computation.

    Notes
    -----
    The group is never enumerated. Only the requested permutation is
    evaluated, and generator actions can be obtained with
    :meth:`generator_maps`. The returned matrices are not ordinary matrices
    over Z when torsion is present: rows belonging to a cyclic summand are
    interpreted modulo its invariant factor. The result object records both
    the source and target group structures and validates that torsion
    relations are respected.

    Since the action is induced functorially from simplicial automorphisms,
    the group relations hold on homology. This class does not attempt to
    decompose finitely generated abelian groups into irreducible modules.
    """

    def __init__(
        self,
        complex_: SimplicialComplex,
        action: PermutationAction,
        *,
        reduced: bool = False,
        relative_to: SimplicialComplex | None = None,
        max_faces: int | None = None,
        max_boundary_entries: int = 250_000,
    ) -> None:
        if not isinstance(complex_, SimplicialComplex):
            raise TypeError("complex_ must be a SimplicialComplex")
        if not isinstance(action, PermutationAction):
            raise TypeError("action must be a PermutationAction")
        if type(reduced) is not bool:
            raise TypeError("reduced must be a bool")
        if relative_to is not None and not isinstance(relative_to, SimplicialComplex):
            raise TypeError("relative_to must be a SimplicialComplex or None")
        if max_faces is not None and (type(max_faces) is not int or max_faces < 1):
            raise ValueError("max_faces must be a positive integer")
        if type(max_boundary_entries) is not int or max_boundary_entries < 1:
            raise ValueError("max_boundary_entries must be a positive integer")

        if relative_to is None:
            action.validate_complex(complex_)
        else:
            action.validate_invariant_subcomplex(complex_, relative_to)

        self.complex = complex_
        self.action = action
        self.reduced = reduced
        self.relative_to = relative_to
        self.max_faces = max_faces
        self.max_boundary_entries = max_boundary_entries
        self._cache: dict[tuple[tuple[int, ...], int], IntegralHomologyMapResult] = {}

    def _normalize(self, permutation: Permutation) -> Permutation:
        if not isinstance(permutation, Permutation):
            raise TypeError("permutation must be a SymPy Permutation")
        if permutation.size > len(self.action):
            raise ValueError("permutation degree exceeds the action-set size")
        normalized = Permutation(permutation.array_form, size=len(self.action))
        if not self.action.group.contains(normalized):
            raise ValueError("permutation is not in the acting group")
        return normalized

    def induced_map(
        self, permutation: Permutation, degree: int
    ) -> IntegralHomologyMapResult:
        """Return the exact map induced by a group element on integral homology.

        The result describes an endomorphism of the finitely generated
        abelian group H_degree (or reduced/relative homology, according to
        the constructor options). Its matrix is in Smith-normal-form
        generators, with torsion coordinates reduced modulo their orders.
        """
        if type(degree) is not int or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        element = self._normalize(permutation)
        key = (tuple(element.array_form), degree)
        if key not in self._cache:
            vertex_map: dict[Hashable, Hashable] = {
                vertex: self.action.elements[element(position)]
                for position, vertex in enumerate(self.action.elements)
            }
            simplicial_map = SimplicialMap(self.complex, self.complex, vertex_map)
            if self.max_faces is None:
                result = induced_integral_homology_map(
                    simplicial_map,
                    degree,
                    reduced=self.reduced,
                    source_relative_to=self.relative_to,
                    target_relative_to=self.relative_to,
                    source_vertex_order=self.action.elements,
                    target_vertex_order=self.action.elements,
                    max_boundary_entries=self.max_boundary_entries,
                )
            else:
                result = induced_integral_homology_map(
                    simplicial_map,
                    degree,
                    reduced=self.reduced,
                    source_relative_to=self.relative_to,
                    target_relative_to=self.relative_to,
                    source_vertex_order=self.action.elements,
                    target_vertex_order=self.action.elements,
                    max_boundary_entries=self.max_boundary_entries,
                    max_faces=self.max_faces,
                )
            if (
                result.source_betti_number != result.target_betti_number
                or result.source_torsion_invariants != result.target_torsion_invariants
            ):
                raise ArithmeticError(
                    "a simplicial automorphism changed the integral homology group"
                )
            self._cache[key] = result
        return self._cache[key]

    def generator_maps(self, degree: int) -> tuple[IntegralHomologyMapResult, ...]:
        """Return the integral homology maps of the supplied action generators.

        Results are in the same order as :attr:`action.generators`. No group
        elements beyond those generators are enumerated.
        """
        if type(degree) is not int or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        return tuple(
            self.induced_map(generator, degree) for generator in self.action.generators
        )

    def rational_invariant_betti_number(self, degree: int) -> int:
        """Return the dimension of the trivial isotypic part of rational homology.

        This is the dimension of the fixed subspace of
        :math:`H_{degree}(X; \\mathbb{Q})`. It is computed from the
        free-to-free blocks of the exact integral generator maps; torsion
        summands disappear upon tensoring with :math:`\\mathbb{Q}`.

        For a finite group action this agrees with
        :meth:`OrbitChainComplex.betti_number`: over characteristic zero,
        taking coinvariants is exact, so rational signed orbit-chain homology
        computes the trivial isotypic part. This method does not compute
        integral invariants or integral coinvariants.
        """
        if type(degree) is not int or degree < 0:
            raise ValueError("degree must be a nonnegative integer")

        maps = self.generator_maps(degree)
        if not maps:
            return self._free_rank(degree)

        free_rank = maps[0].source_betti_number
        torsion_invariants = maps[0].source_torsion_invariants
        torsion_count = len(torsion_invariants)
        identity = sympy.eye(free_rank)
        constraints = []
        for result in maps:
            if (
                result.source_betti_number != free_rank
                or result.target_betti_number != free_rank
                or result.source_torsion_invariants != torsion_invariants
                or result.target_torsion_invariants != torsion_invariants
            ):
                raise ArithmeticError(
                    "generator maps do not describe one integral homology group"
                )
            free_action = result.matrix[torsion_count:, torsion_count:]
            constraints.append(free_action - identity)

        if free_rank == 0:
            return 0
        fixed_space_constraints = sympy.Matrix.vstack(*constraints)
        return free_rank - fixed_space_constraints.rank()

    def _free_rank(self, degree: int) -> int:
        """Return the free rank using the identity map on the requested degree."""
        identity = Permutation(size=len(self.action))
        return self.induced_map(identity, degree).source_betti_number
