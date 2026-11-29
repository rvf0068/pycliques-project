"""Exact simplicial cohomology over fields, with explicit cocycle representatives."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from .homology import (
    CoefficientField,
    _boundary_columns,
    _chain_bases,
    _normalize_field,
)
from .homology_backend import DEFAULT_MAX_FACES, HomologyResourceLimit
from .simplex import SimplicialComplex
from .simplicial_maps import _ordered_vertices

CohomologyScalar = int | Fraction
CocycleCoefficients = tuple[
    tuple[tuple[Hashable, ...], CohomologyScalar], ...
]


@dataclass(frozen=True, slots=True)
class CocycleRepresentative:
    """A sparse cocycle representing one basis class of simplicial cohomology.

    The coefficients store nonzero values on oriented simplices. Each simplex
    is the ordered tuple used by the chain basis selected through
    vertex_order. Finite-field coefficients are canonical integers modulo
    the characteristic; rational coefficients are Fraction instances.
    """

    degree: int
    coefficients: CocycleCoefficients

    def as_dict(self) -> dict[tuple[Hashable, ...], CohomologyScalar]:
        """Return the nonzero cochain coefficients as a dictionary."""
        return dict(self.coefficients)


@dataclass(frozen=True, slots=True)
class CohomologyResult:
    """Exact field-cohomology data and explicit representatives of a basis.

    cocycle_representatives[d] is a basis of cocycles whose classes form a
    basis of H^d. Coboundaries have been quotiented out, so representatives
    are linearly independent modulo coboundaries.
    """

    betti_numbers: tuple[int, ...]
    cocycle_representatives: tuple[tuple[CocycleRepresentative, ...], ...]
    field: CoefficientField
    reduced: bool
    relative: bool
    backend: Literal["python"] = "python"

    @property
    def max_dimension(self) -> int:
        """Return the highest degree represented, or -1 when there are no chains."""
        return len(self.betti_numbers) - 1

    def betti_number(self, degree: int) -> int:
        """Return the dimension of cohomology in a nonnegative degree."""
        if type(degree) is not int or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        if degree >= len(self.betti_numbers):
            return 0
        return self.betti_numbers[degree]

    def cocycle_basis(self, degree: int) -> tuple[CocycleRepresentative, ...]:
        """Return explicit representatives of a basis of H^degree."""
        if type(degree) is not int or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        if degree >= len(self.cocycle_representatives):
            return ()
        return self.cocycle_representatives[degree]


def _zero(field: CoefficientField) -> CohomologyScalar:
    return Fraction(0) if field == "Q" else 0


def _one(field: CoefficientField) -> CohomologyScalar:
    return Fraction(1) if field == "Q" else 1


def _normalize_sparse_vector(
    vector: dict[int, CohomologyScalar], field: CoefficientField
) -> dict[int, CohomologyScalar]:
    """Normalize sparse coordinates in the selected coefficient field."""
    if field == "Q":
        normalized = {index: Fraction(value) for index, value in vector.items()}
    else:
        assert type(field) is int
        normalized = {index: int(value) % field for index, value in vector.items()}
    return {index: value for index, value in normalized.items() if value}


def _scale_sparse_vector(
    vector: dict[int, CohomologyScalar],
    scalar: CohomologyScalar,
    field: CoefficientField,
) -> dict[int, CohomologyScalar]:
    return _normalize_sparse_vector(
        {index: value * scalar for index, value in vector.items()}, field
    )


def _subtract_scaled_sparse_vector(
    vector: dict[int, CohomologyScalar],
    other: dict[int, CohomologyScalar],
    scalar: CohomologyScalar,
    field: CoefficientField,
) -> dict[int, CohomologyScalar]:
    result = dict(vector)
    zero = _zero(field)
    for index, value in other.items():
        updated = result.get(index, zero) - scalar * value
        if field != "Q":
            assert type(field) is int
            updated = int(updated) % field
        if updated:
            result[index] = updated
        else:
            result.pop(index, None)
    return result


def _inverse(value: CohomologyScalar, field: CoefficientField) -> CohomologyScalar:
    if field == "Q":
        return Fraction(1, 1) / value
    assert type(field) is int
    return pow(int(value), -1, field)


def _insert_span_vector(
    vector: dict[int, CohomologyScalar],
    pivots: dict[int, dict[int, CohomologyScalar]],
    field: CoefficientField,
) -> dict[int, CohomologyScalar] | None:
    """Insert a vector into an echelon basis, returning its new normalized part."""
    residual = _normalize_sparse_vector(vector, field)
    while residual:
        pivot = max(residual)
        pivot_vector = pivots.get(pivot)
        if pivot_vector is None:
            normalized = _scale_sparse_vector(
                residual, _inverse(residual[pivot], field), field
            )
            pivots[pivot] = normalized
            return normalized
        residual = _subtract_scaled_sparse_vector(
            residual, pivot_vector, residual[pivot], field
        )
    return None


def _kernel_basis(
    columns: tuple[dict[int, CohomologyScalar], ...], field: CoefficientField
) -> tuple[dict[int, CohomologyScalar], ...]:
    """Return a sparse basis of the kernel of a matrix given by its columns."""
    pivot_vectors: dict[int, dict[int, CohomologyScalar]] = {}
    pivot_relations: dict[int, dict[int, CohomologyScalar]] = {}
    kernel: list[dict[int, CohomologyScalar]] = []

    for column_index, column in enumerate(columns):
        vector = _normalize_sparse_vector(column, field)
        relation: dict[int, CohomologyScalar] = {column_index: _one(field)}
        while vector:
            pivot = max(vector)
            pivot_vector = pivot_vectors.get(pivot)
            if pivot_vector is None:
                inverse = _inverse(vector[pivot], field)
                pivot_vectors[pivot] = _scale_sparse_vector(vector, inverse, field)
                pivot_relations[pivot] = _scale_sparse_vector(relation, inverse, field)
                break
            factor = vector[pivot]
            vector = _subtract_scaled_sparse_vector(
                vector, pivot_vector, factor, field
            )
            relation = _subtract_scaled_sparse_vector(
                relation, pivot_relations[pivot], factor, field
            )
        if not vector:
            kernel.append(_normalize_sparse_vector(relation, field))

    return tuple(kernel)


def _coboundary_columns(
    source_basis: tuple[tuple[Hashable, ...], ...],
    target_basis: tuple[tuple[Hashable, ...], ...],
) -> tuple[dict[int, CohomologyScalar], ...]:
    """Return columns of the coboundary matrix, dual to the boundary matrix."""
    source_positions = {
        frozenset(simplex): index for index, simplex in enumerate(source_basis)
    }
    columns: list[dict[int, CohomologyScalar]] = [{} for _ in source_basis]
    for target_index, boundary in enumerate(
        _boundary_columns(target_basis, source_positions)
    ):
        for source_index, coefficient in boundary.items():
            columns[source_index][target_index] = coefficient
    return tuple(columns)


def simplicial_cohomology(
    complex_: SimplicialComplex,
    *,
    field: CoefficientField = 2,
    reduced: bool = True,
    relative_to: SimplicialComplex | None = None,
    vertex_order: Iterable[Hashable] | None = None,
    max_faces: int = DEFAULT_MAX_FACES,
) -> CohomologyResult:
    """Compute exact simplicial cohomology and return explicit cocycle bases.

    Parameters
    ----------
    complex_:
        The finite abstract simplicial complex, represented by its facets.
        Ambient ghost labels do not contribute simplices or cochains.
    field:
        2 (the default) computes over GF(2); any prime integer p computes
        over GF(p); "Q" computes over the rationals.
    reduced:
        Compute reduced cohomology (default) rather than ordinary cohomology.
        For a relative pair with nonvoid relative_to, the quotient cochain
        convention agrees with ordinary relative cohomology, as in the
        existing relative homology interface.
    relative_to:
        Optional subcomplex A; compute H^*(X, A). The void complex (no
        facets) is a valid subcomplex. Every facet of A must be a face of X.
    vertex_order:
        Optional ordering of the actual vertices. This determines simplex
        orientations and the coordinates shown in cocycle representatives.
    max_faces:
        Maximum number of distinct nonempty simplices in X. Exceeding the
        budget raises HomologyResourceLimit; no partial result is returned.

    Returns
    -------
    CohomologyResult
        Exact Betti numbers and sparse cocycle representatives whose classes
        form a basis of each cohomology group. Finite-field coefficients are
        canonical integers modulo p; rational coefficients are Fractions.

    Notes
    -----
    The implementation uses the dual of the existing exact simplicial
    boundary maps and sparse Gaussian elimination over the selected field.
    It does not use floating-point arithmetic or infer cohomology from
    homology ranks. Integral cohomology and cup products are separate APIs.
    """
    if not isinstance(complex_, SimplicialComplex):
        raise TypeError("complex_ must be a SimplicialComplex")
    if relative_to is not None and not isinstance(relative_to, SimplicialComplex):
        raise TypeError("relative_to must be a SimplicialComplex or None")
    if type(reduced) is not bool:
        raise TypeError("reduced must be a bool")
    if type(max_faces) is not int or max_faces < 1:
        raise ValueError("max_faces must be a positive integer")

    field = _normalize_field(field)
    explicit_order = None if vertex_order is None else tuple(vertex_order)
    if explicit_order is None:
        try:
            ordered_vertices = _ordered_vertices(complex_.vertex_set, None)
        except ValueError:
            # Cohomology is independent of orientation; retain the homology
            # API's fallback for ambiguous stable keys.
            ordered_vertices = tuple(complex_.vertex_set)
    else:
        ordered_vertices = _ordered_vertices(complex_.vertex_set, explicit_order)

    basis = _chain_bases(
        complex_,
        relative_to=relative_to,
        vertex_order=ordered_vertices,
        max_faces=max_faces,
    )
    if not basis:
        return CohomologyResult((), (), field, reduced, relative_to is not None)

    top = max(basis)
    has_augmentation = reduced and (
        relative_to is None or not relative_to.facet_set
    )
    empty_simplex_basis: tuple[tuple[Hashable, ...], ...] = ((),)
    representatives_by_degree: list[tuple[CocycleRepresentative, ...]] = []
    betti_numbers: list[int] = []

    for degree in range(top + 1):
        degree_basis = basis.get(degree, ())
        if not degree_basis:
            representatives_by_degree.append(())
            betti_numbers.append(0)
            continue

        if degree == 0 and has_augmentation:
            incoming_source_basis = empty_simplex_basis
        else:
            incoming_source_basis = basis.get(degree - 1, ())
        incoming_columns = _coboundary_columns(incoming_source_basis, degree_basis)
        outgoing_columns = _coboundary_columns(
            degree_basis, basis.get(degree + 1, ())
        )

        span_pivots: dict[int, dict[int, CohomologyScalar]] = {}
        for coboundary in incoming_columns:
            _insert_span_vector(coboundary, span_pivots, field)

        representatives: list[CocycleRepresentative] = []
        for cocycle in _kernel_basis(outgoing_columns, field):
            representative = _insert_span_vector(cocycle, span_pivots, field)
            if representative is None:
                continue
            coefficients = tuple(
                (degree_basis[index], coefficient)
                for index, coefficient in sorted(representative.items())
            )
            representatives.append(CocycleRepresentative(degree, coefficients))

        representatives_by_degree.append(tuple(representatives))
        betti_numbers.append(len(representatives))

    return CohomologyResult(
        tuple(betti_numbers),
        tuple(representatives_by_degree),
        field,
        reduced,
        relative_to is not None,
    )
