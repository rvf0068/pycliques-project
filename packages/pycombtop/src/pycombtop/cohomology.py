"""Exact simplicial cohomology over fields, with explicit cocycle representatives."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import sympy

from .homology import (
    CoefficientField,
    _boundary_columns,
    _chain_bases,
    _normalize_field,
)
from .homology_backend import DEFAULT_MAX_FACES
from .integral_homology_maps import (
    _boundary_matrix,
    _check_matrix_budget,
    _kernel_smith_data,
    _quotient_smith_data,
)
from .simplex import SimplicialComplex
from .simplicial_maps import _ordered_vertices

CohomologyScalar = int | Fraction
CocycleCoefficients = tuple[tuple[tuple[Hashable, ...], CohomologyScalar], ...]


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


IntegralCocycleCoefficients = tuple[tuple[tuple[Hashable, ...], int], ...]


@dataclass(frozen=True, slots=True)
class IntegralCocycleRepresentative:
    """A sparse integral cocycle representing one cohomology generator.

    The represented class has finite order when order is an integer greater
    than one. An order of None denotes an infinite-order generator.
    Generators come from a Smith-normal-form decomposition, so they depend
    on the chain basis and are not canonical.
    """

    degree: int
    coefficients: IntegralCocycleCoefficients
    order: int | None

    def as_dict(self) -> dict[tuple[Hashable, ...], int]:
        """Return the nonzero integral cochain coefficients as a dictionary."""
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
    normalized: dict[int, CohomologyScalar]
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
            vector = _subtract_scaled_sparse_vector(vector, pivot_vector, factor, field)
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
    homology ranks. Integral cohomology is provided separately by
    integral_simplicial_cohomology; cup products remain a separate increment.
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
    has_augmentation = reduced and (relative_to is None or not relative_to.facet_set)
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
        outgoing_columns = _coboundary_columns(degree_basis, basis.get(degree + 1, ()))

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


@dataclass(frozen=True, slots=True)
class IntegralCohomologyResult:
    """Integral cohomology groups and explicit Smith-basis cocycle generators.

    The free rank of H^n is stored in betti_numbers. The torsion subgroup is
    represented by invariant factors in torsion_invariants[n]. The
    cocycle_representatives[n] provide matching integral cocycle generators:
    torsion generators first, followed by infinite-order generators.
    """

    betti_numbers: tuple[int, ...]
    torsion_invariants: tuple[tuple[int, ...], ...]
    reduced: bool
    relative: bool
    backend: Literal["sympy"] = "sympy"
    cocycle_representatives: tuple[tuple[IntegralCocycleRepresentative, ...], ...] = ()

    @property
    def max_dimension(self) -> int:
        """Return the highest degree represented, or -1 when there are no chains."""
        return len(self.betti_numbers) - 1

    def betti_number(self, degree: int) -> int:
        """Return the free rank of cohomology in a nonnegative degree."""
        if type(degree) is not int or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        if degree >= len(self.betti_numbers):
            return 0
        return self.betti_numbers[degree]

    def torsion_invariants_in_degree(self, degree: int) -> tuple[int, ...]:
        """Return the invariant factors of the torsion subgroup in degree."""
        if type(degree) is not int or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        if degree >= len(self.torsion_invariants):
            return ()
        return self.torsion_invariants[degree]

    def cocycle_basis(self, degree: int) -> tuple[IntegralCocycleRepresentative, ...]:
        """Return Smith-basis integral cocycle generators in a nonnegative degree."""
        if type(degree) is not int or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        if degree >= len(self.cocycle_representatives):
            return ()
        return self.cocycle_representatives[degree]

    def betti_numbers_over(self, field: CoefficientField) -> tuple[int, ...]:
        """Return dimensions after changing coefficients to Q or GF(p).

        This is the cohomology universal coefficient theorem. Over GF(p), a
        torsion factor divisible by p contributes one dimension in its degree
        through tensor product, and one dimension in the preceding degree
        through the Tor term.
        """
        normalized_field = _normalize_field(field)
        if normalized_field == "Q":
            return self.betti_numbers

        assert type(normalized_field) is int
        prime = normalized_field
        result = []
        for degree, free_rank in enumerate(self.betti_numbers):
            torsion_here = sum(
                invariant % prime == 0 for invariant in self.torsion_invariants[degree]
            )
            torsion_next = (
                sum(
                    invariant % prime == 0
                    for invariant in self.torsion_invariants[degree + 1]
                )
                if degree + 1 < len(self.torsion_invariants)
                else 0
            )
            result.append(free_rank + torsion_here + torsion_next)
        return tuple(result)


def integral_simplicial_cohomology(
    complex_: SimplicialComplex,
    *,
    reduced: bool = True,
    relative_to: SimplicialComplex | None = None,
    vertex_order: Iterable[Hashable] | None = None,
    max_faces: int = DEFAULT_MAX_FACES,
    max_boundary_entries: int = 250_000,
) -> IntegralCohomologyResult:
    """Compute integral cohomology groups and explicit cocycle generators.

    The Smith normal form of each coboundary map gives an integral basis of
    its kernel. Expressing the preceding coboundaries in that kernel basis
    and taking a second Smith form gives the quotient by coboundaries. The
    resulting generators represent a direct-sum decomposition of H^n:
    torsion generators first, followed by infinite-order generators.

    The calculation uses exact unimodular transformations and the shared
    Smith-form helpers used by integral homology maps. Both simplex
    enumeration and matrix/transformation sizes are bounded by the supplied
    resource limits. No floating-point arithmetic is used.
    """
    if not isinstance(complex_, SimplicialComplex):
        raise TypeError("complex_ must be a SimplicialComplex")
    if relative_to is not None and not isinstance(relative_to, SimplicialComplex):
        raise TypeError("relative_to must be a SimplicialComplex or None")
    if type(reduced) is not bool:
        raise TypeError("reduced must be a bool")
    if type(max_faces) is not int or max_faces < 1:
        raise ValueError("max_faces must be a positive integer")
    if type(max_boundary_entries) is not int or max_boundary_entries < 1:
        raise ValueError("max_boundary_entries must be a positive integer")

    explicit_order = None if vertex_order is None else tuple(vertex_order)
    if explicit_order is None:
        try:
            ordered_vertices = _ordered_vertices(complex_.vertex_set, None)
        except ValueError:
            ordered_vertices = tuple(complex_.vertex_set)
    else:
        ordered_vertices = _ordered_vertices(complex_.vertex_set, explicit_order)

    chains = _chain_bases(
        complex_,
        relative_to=relative_to,
        vertex_order=ordered_vertices,
        max_faces=max_faces,
    )
    if not chains:
        return IntegralCohomologyResult(
            (), (), reduced, relative_to is not None, cocycle_representatives=()
        )

    top = max(chains)
    betti_numbers: list[int] = []
    torsion_invariants: list[tuple[int, ...]] = []
    representatives_by_degree: list[tuple[IntegralCocycleRepresentative, ...]] = []

    for degree in range(top + 1):
        degree_basis = chains.get(degree, ())
        if not degree_basis:
            betti_numbers.append(0)
            torsion_invariants.append(())
            representatives_by_degree.append(())
            continue

        outgoing_boundary = _boundary_matrix(
            chains,
            degree + 1,
            reduced=reduced,
            relative_to=relative_to,
        )
        outgoing_coboundary = sympy.SparseMatrix(outgoing_boundary.T)
        kernel_transform, coboundary_rank = _kernel_smith_data(
            outgoing_coboundary, max_boundary_entries
        )
        kernel_basis = kernel_transform[:, coboundary_rank:]

        incoming_boundary = _boundary_matrix(
            chains,
            degree,
            reduced=reduced,
            relative_to=relative_to,
        )
        incoming_coboundary = sympy.SparseMatrix(incoming_boundary.T)
        _check_matrix_budget(incoming_coboundary, max_boundary_entries)
        kernel_coordinates = kernel_transform.inv() * sympy.Matrix(incoming_coboundary)

        # The chain-complex identity ensures that every incoming coboundary is
        # a cocycle. Keep this exact check close to the coordinate conversion.
        if any(
            kernel_coordinates[row, column] != 0
            for row in range(coboundary_rank)
            for column in range(kernel_coordinates.cols)
        ):
            raise ArithmeticError("incoming coboundaries are not cocycles")

        relations = kernel_coordinates.extract(
            range(coboundary_rank, kernel_coordinates.rows),
            range(kernel_coordinates.cols),
        )
        quotient_transform, active_indices, group = _quotient_smith_data(
            sympy.SparseMatrix(relations), max_boundary_entries
        )
        torsion, free_rank = group
        if len(active_indices) != len(torsion) + free_rank:
            raise ArithmeticError("invalid Smith decomposition of the cohomology group")

        generator_matrix = (kernel_basis * quotient_transform.inv()).extract(
            range(kernel_basis.rows), active_indices
        )
        representatives: list[IntegralCocycleRepresentative] = []
        for generator_index in range(generator_matrix.cols):
            coefficients = tuple(
                (simplex, int(generator_matrix[row, generator_index]))
                for row, simplex in enumerate(degree_basis)
                if generator_matrix[row, generator_index] != 0
            )
            order = torsion[generator_index] if generator_index < len(torsion) else None
            representatives.append(
                IntegralCocycleRepresentative(degree, coefficients, order)
            )

        betti_numbers.append(free_rank)
        torsion_invariants.append(torsion)
        representatives_by_degree.append(tuple(representatives))

    return IntegralCohomologyResult(
        tuple(betti_numbers),
        tuple(torsion_invariants),
        reduced,
        relative_to is not None,
        cocycle_representatives=tuple(representatives_by_degree),
    )
