"""Primary Bockstein operations on exact simplicial cohomology."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import sympy

from .cohomology import CohomologyResult, CohomologyScalar, simplicial_cohomology
from .cohomology_maps import (
    _cohomology_pivots,
    _cohomology_vertex_order,
    _coordinates_mod_coboundaries,
    _validate_relative_subcomplex,
)
from .homology import _chain_bases, _normalize_field
from .homology_backend import DEFAULT_MAX_FACES, HomologyResourceLimit
from .integral_homology_maps import _boundary_matrix
from .simplex import SimplicialComplex


@dataclass(frozen=True, slots=True)
class BocksteinResult:
    """Matrices of the primary Bockstein on mod-prime simplicial cohomology.

    bockstein_matrices[n] represents
    beta_p: H^n(X; GF(p)) -> H^(n+1)(X; GF(p)).
    Rows index the selected basis in degree n+1 and columns the selected
    basis in degree n. Entries are canonical residues in {0, ..., p-1}.
    """

    cohomology: CohomologyResult
    bockstein_matrices: tuple[sympy.Matrix, ...]

    @property
    def field(self) -> int:
        """Return the prime characteristic."""
        assert type(self.cohomology.field) is int
        return self.cohomology.field

    @property
    def betti_numbers(self) -> tuple[int, ...]:
        """Return the dimensions of the mod-prime cohomology groups."""
        return self.cohomology.betti_numbers

    @property
    def reduced(self) -> bool:
        """Return whether reduced cohomology was requested."""
        return self.cohomology.reduced

    @property
    def relative(self) -> bool:
        """Return whether the result is relative cohomology."""
        return self.cohomology.relative

    def bockstein_matrix(self, degree: int) -> sympy.Matrix:
        """Return the matrix of beta_p from degree n to degree n+1."""
        if type(degree) is not int or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        source_dimension = self.cohomology.betti_number(degree)
        target_dimension = self.cohomology.betti_number(degree + 1)
        if degree >= len(self.bockstein_matrices):
            return sympy.zeros(target_dimension, source_dimension)
        return self.bockstein_matrices[degree]


def simplicial_bockstein(
    complex_: SimplicialComplex,
    *,
    prime: int = 2,
    reduced: bool = True,
    relative_to: SimplicialComplex | None = None,
    vertex_order: Iterable[Hashable] | None = None,
    max_faces: int = DEFAULT_MAX_FACES,
    max_matrix_entries: int = 250_000,
    max_boundary_entries: int = 250_000,
    max_operation_terms: int = 2_000_000,
) -> BocksteinResult:
    """Compute the primary Bockstein beta_p on simplicial cohomology.

    The operation is the connecting homomorphism associated to the short
    exact coefficient sequence
    0 -> GF(p) -> Z/(p^2) -> GF(p) -> 0. For a mod-p cocycle, lift its
    coefficients to integers in {0, ..., p-1}, apply the integral
    coboundary, divide the resulting coefficients by p, and reduce modulo p.
    The resulting cocycle represents beta_p of the original class.

    Both reduced and ordinary cohomology, as well as relative pairs, are
    supported. All calculations are exact. For p=2 this operation agrees
    with Sq^1. The operation is natural, has square zero, and is a graded
    derivation of the Alexander--Whitney cup product.

    max_faces bounds simplex enumeration. max_matrix_entries bounds the
    total number of entries in the returned operation matrices.
    max_boundary_entries bounds the integral coboundary matrices.
    max_operation_terms bounds the number of source-cocycle/target-simplex
    evaluations. Exceeding a budget raises HomologyResourceLimit.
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
    if type(max_boundary_entries) is not int or max_boundary_entries < 1:
        raise ValueError("max_boundary_entries must be a positive integer")
    if type(max_operation_terms) is not int or max_operation_terms < 1:
        raise ValueError("max_operation_terms must be a positive integer")

    normalized_field = _normalize_field(prime)
    if normalized_field == "Q":
        raise ValueError("prime must be a prime integer")
    assert type(normalized_field) is int
    p = normalized_field

    _validate_relative_subcomplex(complex_, relative_to, "relative_to")
    explicit_order = None if vertex_order is None else tuple(vertex_order)
    ordered_vertices = _cohomology_vertex_order(complex_, explicit_order)

    cohomology = simplicial_cohomology(
        complex_,
        field=p,
        reduced=reduced,
        relative_to=relative_to,
        vertex_order=ordered_vertices,
        max_faces=max_faces,
    )
    if not cohomology.betti_numbers:
        return BocksteinResult(cohomology, ())

    chains = _chain_bases(
        complex_,
        relative_to=relative_to,
        vertex_order=ordered_vertices,
        max_faces=max_faces,
    )
    matrix_entries = sum(
        cohomology.betti_number(degree) * cohomology.betti_number(degree + 1)
        for degree in range(len(cohomology.betti_numbers))
    )
    if matrix_entries > max_matrix_entries:
        raise HomologyResourceLimit("Bockstein matrices exceed the matrix-entry budget")

    boundary_entries = sum(
        len(chains.get(degree, ())) * len(chains.get(degree + 1, ()))
        for degree in range(len(cohomology.betti_numbers))
    )
    if boundary_entries > max_boundary_entries:
        raise HomologyResourceLimit(
            "Bockstein coboundary matrices exceed the matrix-entry budget"
        )

    operation_terms = sum(
        cohomology.betti_number(degree) * len(chains.get(degree + 1, ()))
        for degree in range(len(cohomology.betti_numbers))
    )
    if operation_terms > max_operation_terms:
        raise HomologyResourceLimit(
            "Bockstein computation exceeds the operation-term budget"
        )

    pivots_by_degree = tuple(
        _cohomology_pivots(
            relative_to=relative_to,
            chain_bases=chains,
            degree=degree,
            representatives=cohomology.cocycle_basis(degree),
            field=p,
            reduced=reduced,
        )
        for degree in range(len(cohomology.betti_numbers))
    )

    matrices: list[sympy.Matrix] = []
    for degree in range(len(cohomology.betti_numbers)):
        source_basis = chains.get(degree, ())
        source_representatives = cohomology.cocycle_basis(degree)
        target_dimension = cohomology.betti_number(degree + 1)
        matrix = sympy.zeros(target_dimension, len(source_representatives))

        if source_representatives and target_dimension:
            boundary = _boundary_matrix(
                chains,
                degree + 1,
                reduced=False,
                relative_to=relative_to,
            )
            coboundary = sympy.SparseMatrix(boundary.T)
            source_positions = {
                simplex: index for index, simplex in enumerate(source_basis)
            }
            target_pivots, target_class_pivots = pivots_by_degree[degree + 1]

            for source_index, representative in enumerate(source_representatives):
                lifted_entries = {
                    source_positions[simplex]: int(coefficient) % p
                    for simplex, coefficient in representative.coefficients
                    if int(coefficient) % p
                }
                lifted = sympy.SparseMatrix(
                    len(source_basis),
                    1,
                    {(index, 0): value for index, value in lifted_entries.items()},
                )
                integral_coboundary = coboundary * lifted
                divided: dict[int, CohomologyScalar] = {}
                for (
                    target_index,
                    _,
                ), coefficient in integral_coboundary.todok().items():
                    integer_coefficient = int(coefficient)
                    if integer_coefficient % p:
                        raise ArithmeticError(
                            "a mod-prime cocycle has a nondivisible integral coboundary"
                        )
                    value = (integer_coefficient // p) % p
                    if value:
                        divided[target_index] = value

                coordinates = _coordinates_mod_coboundaries(
                    divided,
                    target_pivots,
                    target_class_pivots,
                    target_dimension,
                    p,
                )
                for target_index, coefficient in enumerate(coordinates):
                    matrix[target_index, source_index] = coefficient

        matrices.append(matrix)

    # The connecting homomorphism of a short exact coefficient sequence
    # squares to zero. Check this identity in the computed bases.
    for degree, matrix in enumerate(matrices[:-1]):
        composite = matrices[degree + 1] * matrix
        if any(int(value) % p for value in composite):
            raise ArithmeticError("the primary Bockstein does not square to zero")

    return BocksteinResult(cohomology, tuple(matrices))
