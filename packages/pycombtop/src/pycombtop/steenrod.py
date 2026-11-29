"""Exact mod-2 Steenrod squares on simplicial cohomology."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from itertools import combinations
from math import comb

import sympy

from .cohomology import CohomologyResult, simplicial_cohomology
from .cohomology_maps import (
    _cohomology_pivots,
    _cohomology_vertex_order,
    _coordinates_mod_coboundaries,
    _validate_relative_subcomplex,
)
from .homology import _chain_bases
from .homology_backend import DEFAULT_MAX_FACES, HomologyResourceLimit
from .simplex import SimplicialComplex


@dataclass(frozen=True, slots=True)
class SteenrodSquaresResult:
    """Matrices of all mod-2 Steenrod squares in explicit cohomology bases.

    square_matrices[n][k] is the matrix of Sq^k: H^n -> H^(n+k; GF(2)).
    Rows use the selected basis of the target cohomology group and columns
    use the selected basis of the source. Only 0 <= k <= n are stored; the
    instability relation makes Sq^k zero for k > n.

    The entries are integers 0 or 1 and all matrix operations are over GF(2),
    not over the rationals.
    """

    cohomology: CohomologyResult
    square_matrices: tuple[tuple[sympy.Matrix, ...], ...]

    @property
    def field(self) -> int:
        """Return the coefficient field, GF(2)."""
        return 2

    @property
    def betti_numbers(self) -> tuple[int, ...]:
        """Return the dimensions of the mod-2 cohomology groups."""
        return self.cohomology.betti_numbers

    @property
    def reduced(self) -> bool:
        """Return whether reduced cohomology was requested."""
        return self.cohomology.reduced

    @property
    def relative(self) -> bool:
        """Return whether the result is relative cohomology."""
        return self.cohomology.relative

    def square_matrix(self, degree: int, square: int) -> sympy.Matrix:
        """Return the matrix of Sq^square on H^degree.

        For square > degree the instability relation returns a zero
        matrix of shape betti_number(degree + square) by
        betti_number(degree). Degrees beyond the dimension of the complex
        are handled in the same way.
        """
        if type(degree) is not int or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        if type(square) is not int or square < 0:
            raise ValueError("square must be a nonnegative integer")

        source_dimension = self.cohomology.betti_number(degree)
        target_dimension = self.cohomology.betti_number(degree + square)
        if square > degree or degree >= len(self.square_matrices):
            return sympy.zeros(target_dimension, source_dimension)
        return self.square_matrices[degree][square]


def _cup_i_patterns(
    simplex_size: int,
    square: int,
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Return admissible deletion pairs for the simplicial cup-i coproduct.

    Here the cup-i index is degree - square and the simplex dimension is
    degree + square. The selected set has 2 * square positions.
    """
    patterns = []
    for selected in combinations(range(simplex_size), 2 * square):
        positive = []
        negative = []
        for position_index, position in enumerate(selected, start=1):
            if position % 2 == position_index % 2:
                positive.append(position)
            else:
                negative.append(position)
        if len(positive) == len(negative) == square:
            patterns.append((tuple(positive), tuple(negative)))
    return tuple(patterns)


def simplicial_steenrod_squares(
    complex_: SimplicialComplex,
    *,
    reduced: bool = True,
    relative_to: SimplicialComplex | None = None,
    vertex_order: Iterable[Hashable] | None = None,
    max_faces: int = DEFAULT_MAX_FACES,
    max_matrix_entries: int = 250_000,
    max_operation_terms: int = 2_000_000,
) -> SteenrodSquaresResult:
    """Compute all Steenrod squares on mod-2 simplicial cohomology.

    For a class x in degree n, the operation is
    Sq^k(x) = [x cup_(n-k) x] for 0 <= k <= n. The cup-i product is
    evaluated using the simplicial cup-i coproduct of Medina-Mardones.

    On a simplex sigma = [v_0, ..., v_(n+k)], choose a subset
    U = {u_1 < ... < u_(2k)} of its vertex positions and partition it as

    Split the selected positions into two parts: the first contains those
    u_j congruent to j modulo 2, and the second contains the remaining
    positions.

    Only subsets with exactly square positions in each part contribute.
    The cochain value is the sum of the products of x on the faces obtained
    by deleting the first and second parts, respectively. The result is reduced
    modulo coboundaries and expressed in the existing explicit cohomology
    bases. All arithmetic is exact over GF(2).

    Both reduced and ordinary cohomology are supported. When relative_to
    is supplied, the same construction computes the relative operations on
    H^*(X, A; GF(2)).

    Parameters
    ----------
    complex_:
        The finite abstract simplicial complex.
    reduced:
        Whether to compute reduced cohomology. Defaults to True, matching
        simplicial_cohomology.
    relative_to:
        Optional subcomplex A; compute operations on the relative cohomology
        of the pair (X, A).
    vertex_order:
        Optional ordering of the actual vertices. It fixes the oriented
        simplex tuples used by the cocycle representatives.
    max_faces:
        Maximum number of distinct nonempty simplices in X.
    max_matrix_entries:
        Maximum total number of entries allocated across all square matrices.
    max_operation_terms:
        Maximum number of candidate cup-i terms evaluated across all
        positive squares. This upper bound counts each subset considered for
        every source basis cocycle and target simplex, including subsets
        discarded by the parity-size condition. Sq^0 is handled directly as
        the identity and is not counted.

    Raises
    ------
    HomologyResourceLimit
        If face enumeration, the output matrices, or the cup-i term budget
        exceeds its limit. No partial result is returned.

    Notes
    -----
    The instability relations Sq^0 = id and Sq^k(x) = 0 for k greater than
    the degree of x are enforced. The top square satisfies
    Sq^n(x) = x cup x for x in degree n.

    This explicit-face implementation complements, rather than replaces,
    the symbolic Morse Sq^2 computation used by the integral clique complex
    certificates for instances too large to enumerate.
    """
    if not isinstance(complex_, SimplicialComplex):
        raise TypeError("complex_ must be a SimplicialComplex")
    if relative_to is not None and not isinstance(relative_to, SimplicialComplex):
        raise TypeError("relative_to must be a SimplicialComplex or None")
    if type(reduced) is not bool:
        raise TypeError("reduced must be a bool")
    if type(max_faces) is not int or max_faces < 1:
        raise ValueError("max_faces must be a positive integer")
    if type(max_matrix_entries) is not int or max_matrix_entries < 1:
        raise ValueError("max_matrix_entries must be a positive integer")
    if type(max_operation_terms) is not int or max_operation_terms < 1:
        raise ValueError("max_operation_terms must be a positive integer")

    _validate_relative_subcomplex(complex_, relative_to, "relative_to")
    explicit_order = None if vertex_order is None else tuple(vertex_order)
    ordered_vertices = _cohomology_vertex_order(complex_, explicit_order)

    cohomology = simplicial_cohomology(
        complex_,
        field=2,
        reduced=reduced,
        relative_to=relative_to,
        vertex_order=ordered_vertices,
        max_faces=max_faces,
    )
    if not cohomology.betti_numbers:
        return SteenrodSquaresResult(cohomology, ())

    required_matrix_entries = sum(
        cohomology.betti_number(degree)
        * cohomology.betti_number(degree + square)
        for degree in range(len(cohomology.betti_numbers))
        for square in range(degree + 1)
    )
    if required_matrix_entries > max_matrix_entries:
        raise HomologyResourceLimit(
            "Steenrod square matrices exceed the matrix-entry budget"
        )

    chain_bases = _chain_bases(
        complex_,
        relative_to=relative_to,
        vertex_order=ordered_vertices,
        max_faces=max_faces,
    )

    patterns_by_operation: dict[
        tuple[int, int], tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    ] = {}
    required_operation_terms = 0
    for degree, source_dimension in enumerate(cohomology.betti_numbers):
        if not source_dimension:
            continue
        for square in range(1, degree + 1):
            target_degree = degree + square
            if not cohomology.betti_number(target_degree):
                continue
            target_size = len(chain_bases.get(target_degree, ()))
            candidate_subsets = comb(target_degree + 1, 2 * square)
            required_operation_terms += (
                source_dimension * target_size * candidate_subsets
            )
            if required_operation_terms > max_operation_terms:
                raise HomologyResourceLimit(
                    "Steenrod square computation exceeds the cup-i term budget"
                )
            patterns_by_operation[(degree, square)] = _cup_i_patterns(
                target_degree + 1, square
            )

    degree_pivots = tuple(
        _cohomology_pivots(
            relative_to=relative_to,
            chain_bases=chain_bases,
            degree=degree,
            representatives=cohomology.cocycle_basis(degree),
            field=2,
            reduced=reduced,
        )
        for degree in range(len(cohomology.betti_numbers))
    )

    matrices_by_degree: list[tuple[sympy.Matrix, ...]] = []
    for degree, representatives in enumerate(cohomology.cocycle_representatives):
        source_dimension = len(representatives)
        row: list[sympy.Matrix] = []
        for square in range(degree + 1):
            target_degree = degree + square
            target_dimension = cohomology.betti_number(target_degree)
            matrix = sympy.zeros(target_dimension, source_dimension)
            if square == 0:
                for index in range(min(target_dimension, source_dimension)):
                    matrix[index, index] = 1
            elif source_dimension and target_dimension:
                target_basis = chain_bases.get(target_degree, ())
                target_pivots, target_class_pivots = degree_pivots[target_degree]
                patterns = patterns_by_operation[(degree, square)]

                for source_index, representative in enumerate(representatives):
                    values = representative.as_dict()
                    product: dict[int, int] = {}
                    for target_index, simplex in enumerate(target_basis):
                        value = 0
                        for positive, negative in patterns:
                            positive_face = tuple(
                                vertex
                                for position, vertex in enumerate(simplex)
                                if position not in positive
                            )
                            if not values.get(positive_face):
                                continue
                            negative_face = tuple(
                                vertex
                                for position, vertex in enumerate(simplex)
                                if position not in negative
                            )
                            if values.get(negative_face):
                                value ^= 1
                        if value:
                            product[target_index] = 1

                    coordinates = _coordinates_mod_coboundaries(
                        product,
                        target_pivots,
                        target_class_pivots,
                        target_dimension,
                        2,
                    )
                    for target_index, coefficient in enumerate(coordinates):
                        matrix[target_index, source_index] = coefficient
            row.append(matrix)
        matrices_by_degree.append(tuple(row))

    return SteenrodSquaresResult(
        cohomology,
        tuple(matrices_by_degree),
    )
