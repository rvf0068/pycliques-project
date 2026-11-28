"""Exact induced maps on integral simplicial homology groups.

The homology groups are represented in Smith-normal-form generators as
finitely generated abelian groups. No floating-point arithmetic is used.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import sympy

from .homology import (
    DEFAULT_MAX_FACES,
    HomologyResourceLimit,
    _chain_bases,
    _integer_boundary_matrix,
)
from .simplex import Simplex, SimplicialComplex
from .simplicial_maps import (
    SimplicialMap,
    induced_chain_map,
    simplicial_chain_basis,
)


@dataclass(frozen=True, slots=True)
class IntegralHomologyMapResult:
    """A homomorphism between finitely generated integral homology groups.

    In each group, generators are ordered with nontrivial torsion generators
    first (in Smith invariant-factor order), followed by free generators.
    The matrix has target generators as rows and source generators as columns.
    Entries in torsion rows are canonical integer representatives modulo the
    corresponding target invariant factor.
    """

    degree: int
    source_betti_number: int
    source_torsion_invariants: tuple[int, ...]
    target_betti_number: int
    target_torsion_invariants: tuple[int, ...]
    matrix: sympy.Matrix


def _boundary_matrix(
    basis: dict[int, tuple[tuple[Hashable, ...], ...]],
    degree: int,
    *,
    reduced: bool,
    relative_to: SimplicialComplex | None,
) -> sympy.SparseMatrix:
    """Build the boundary in a chain basis, including reduced augmentation."""
    if degree == 0:
        has_augmentation = reduced and (
            relative_to is None or not relative_to.facet_set
        )
        zero_rows = 1 if has_augmentation else 0
        entries = (
            {(0, column): 1 for column in range(len(basis.get(0, ())))}
            if has_augmentation
            else {}
        )
        return sympy.SparseMatrix(zero_rows, len(basis.get(0, ())), entries)
    return _integer_boundary_matrix(basis.get(degree, ()), basis.get(degree - 1, ()))


def _check_matrix_budget(matrix: sympy.SparseMatrix, max_boundary_entries: int) -> None:
    if matrix.rows * matrix.cols > max_boundary_entries:
        raise HomologyResourceLimit(
            "Integral homology boundary matrix exceeds the matrix-entry budget"
        )


def _check_smith_transform_budget(
    dimensions: tuple[int, ...], max_boundary_entries: int
) -> None:
    """Bound the square unimodular transformations returned by Smith form."""
    if any(dimension**2 > max_boundary_entries for dimension in dimensions):
        raise HomologyResourceLimit(
            "Integral homology Smith transformation exceeds the matrix-entry budget"
        )


def _kernel_smith_data(
    boundary: sympy.SparseMatrix, max_boundary_entries: int
) -> tuple[sympy.Matrix, int]:
    """Return a unimodular chain-basis transform and the boundary rank.

    If U * boundary * V is in Smith form, the columns of V after the
    nonzero diagonal entries form a basis of the integral kernel. Retaining
    the full V also gives exact coordinates for vectors in that kernel.
    """
    _check_matrix_budget(boundary, max_boundary_entries)
    rows, columns = boundary.shape
    if rows == 0 or columns == 0:
        _check_smith_transform_budget((columns,), max_boundary_entries)
        return sympy.Matrix.eye(columns), 0
    _check_smith_transform_budget((rows, columns), max_boundary_entries)
    normal, _, right = sympy.matrices.normalforms.smith_normal_decomp(
        sympy.Matrix(boundary), domain=sympy.ZZ
    )
    rank = sum(
        normal[index, index] != 0 for index in range(min(normal.rows, normal.cols))
    )
    return sympy.Matrix(right), rank


def _quotient_smith_data(
    relations: sympy.SparseMatrix, max_boundary_entries: int
) -> tuple[sympy.Matrix, tuple[int, ...], tuple[tuple[int, ...], int]]:
    """Return the SNF left transform and active torsion/free generator indices."""
    _check_matrix_budget(relations, max_boundary_entries)
    rows, columns = relations.shape
    if rows == 0 or columns == 0:
        _check_smith_transform_budget((rows,), max_boundary_entries)
        transform = sympy.Matrix.eye(rows)
        diagonal = (0,) * rows
    else:
        _check_smith_transform_budget((rows, columns), max_boundary_entries)
        normal, left, _ = sympy.matrices.normalforms.smith_normal_decomp(
            sympy.Matrix(relations), domain=sympy.ZZ
        )
        transform = sympy.Matrix(left)
        diagonal = tuple(
            abs(int(normal[index, index]))
            if index < min(normal.rows, normal.cols)
            else 0
            for index in range(rows)
        )
    active = tuple(index for index, value in enumerate(diagonal) if value != 1)
    torsion = tuple(value for value in diagonal if value > 1)
    free_rank = sum(value == 0 for value in diagonal)
    return transform, active, (torsion, free_rank)


def _ordered_vertex_tuple(
    complex_: SimplicialComplex, vertex_order: Iterable[Hashable] | None
) -> tuple[Hashable, ...]:
    """Return the vertex order encoded by the oriented zero-simplex basis."""
    return tuple(
        next(iter(simplex))
        for simplex in simplicial_chain_basis(complex_, 0, vertex_order=vertex_order)
    )


def _relative_chain_map(
    simplicial_map: SimplicialMap,
    degree: int,
    source_basis: tuple[tuple[Hashable, ...], ...],
    target_basis: tuple[tuple[Hashable, ...], ...],
    source_order: tuple[Hashable, ...],
    target_order: tuple[Hashable, ...],
) -> sympy.SparseMatrix:
    """Restrict the ambient chain map to the relative quotient bases."""
    ambient = induced_chain_map(
        simplicial_map,
        degree,
        source_order=source_order,
        target_order=target_order,
    )
    source_positions = {
        face: index
        for index, face in enumerate(
            simplicial_chain_basis(
                simplicial_map.source, degree, vertex_order=source_order
            )
        )
    }
    target_positions = {
        face: index
        for index, face in enumerate(
            simplicial_chain_basis(
                simplicial_map.target, degree, vertex_order=target_order
            )
        )
    }
    source_columns = [source_positions[Simplex(simplex)] for simplex in source_basis]
    target_rows = [target_positions[Simplex(simplex)] for simplex in target_basis]
    return ambient.extract(target_rows, source_columns)


def _validate_map_of_pairs(
    simplicial_map: SimplicialMap,
    source_relative_to: SimplicialComplex | None,
    target_relative_to: SimplicialComplex | None,
) -> None:
    """Check that the simplicial map sends the source subcomplex into target."""
    if source_relative_to is None or not source_relative_to.facet_set:
        return
    if target_relative_to is None:
        raise ValueError(
            "simplicial_map must send the source relative subcomplex into target"
        )
    for facet in source_relative_to.facet_set:
        image = frozenset(simplicial_map(vertex) for vertex in facet)
        if not any(
            image <= target_facet for target_facet in target_relative_to.facet_set
        ):
            raise ValueError(
                "simplicial_map must send the source relative subcomplex into target"
            )


def induced_integral_homology_map(
    simplicial_map: SimplicialMap,
    degree: int,
    *,
    reduced: bool = True,
    source_relative_to: SimplicialComplex | None = None,
    target_relative_to: SimplicialComplex | None = None,
    source_vertex_order: Iterable[Hashable] | None = None,
    target_vertex_order: Iterable[Hashable] | None = None,
    max_faces: int = DEFAULT_MAX_FACES,
    max_boundary_entries: int = 250_000,
) -> IntegralHomologyMapResult:
    """Compute the exact homomorphism induced on integral homology.

    The input is a simplicial map f: X -> Y. Optional relative subcomplexes
    specify a map of pairs (X, A) -> (Y, B). Homology groups are represented
    by Smith-normal-form generators: nontrivial cyclic torsion summands first,
    followed by free generators. The returned integer matrix is a lift of the
    induced homomorphism in these generators; torsion-row entries are read
    modulo the corresponding target invariant factor.

    Reduced homology uses the augmented chain complex when the relative
    subcomplex is absent or void. For a nonvoid relative subcomplex, the
    quotient chain complex is unaugmented, as in the homology interfaces.

    The algorithm computes integral kernel bases and Smith transformations
    exactly. Both face enumeration and each Smith input/transformation matrix
    are subject to explicit resource limits.
    """
    if not isinstance(simplicial_map, SimplicialMap):
        raise TypeError("simplicial_map must be a SimplicialMap instance")
    if type(degree) is not int or degree < 0:
        raise ValueError("degree must be a nonnegative integer")
    if type(reduced) is not bool:
        raise TypeError("reduced must be a bool")
    if source_relative_to is not None and not isinstance(
        source_relative_to, SimplicialComplex
    ):
        raise TypeError("source_relative_to must be a SimplicialComplex or None")
    if target_relative_to is not None and not isinstance(
        target_relative_to, SimplicialComplex
    ):
        raise TypeError("target_relative_to must be a SimplicialComplex or None")
    if type(max_faces) is not int or max_faces < 1:
        raise ValueError("max_faces must be a positive integer")
    if type(max_boundary_entries) is not int or max_boundary_entries < 1:
        raise ValueError("max_boundary_entries must be a positive integer")
    _validate_map_of_pairs(simplicial_map, source_relative_to, target_relative_to)
    source_order = _ordered_vertex_tuple(simplicial_map.source, source_vertex_order)
    target_order = _ordered_vertex_tuple(simplicial_map.target, target_vertex_order)

    source_chains = _chain_bases(
        simplicial_map.source,
        relative_to=source_relative_to,
        vertex_order=source_order,
        max_faces=max_faces,
    )
    target_chains = _chain_bases(
        simplicial_map.target,
        relative_to=target_relative_to,
        vertex_order=target_order,
        max_faces=max_faces,
    )
    source_basis = source_chains.get(degree, ())
    target_basis = target_chains.get(degree, ())

    source_boundary = _boundary_matrix(
        source_chains,
        degree,
        reduced=reduced,
        relative_to=source_relative_to,
    )
    target_boundary = _boundary_matrix(
        target_chains,
        degree,
        reduced=reduced,
        relative_to=target_relative_to,
    )
    source_transform, source_boundary_rank = _kernel_smith_data(
        source_boundary, max_boundary_entries
    )
    target_transform, target_boundary_rank = _kernel_smith_data(
        target_boundary, max_boundary_entries
    )
    source_kernel = source_transform[:, source_boundary_rank:]

    source_next_boundary = _integer_boundary_matrix(
        source_chains.get(degree + 1, ()), source_basis
    )
    target_next_boundary = _integer_boundary_matrix(
        target_chains.get(degree + 1, ()), target_basis
    )
    _check_matrix_budget(source_next_boundary, max_boundary_entries)
    _check_matrix_budget(target_next_boundary, max_boundary_entries)

    source_coordinates = source_transform.inv() * sympy.Matrix(source_next_boundary)
    target_coordinates = target_transform.inv() * sympy.Matrix(target_next_boundary)
    source_relations = source_coordinates[source_boundary_rank:, :]
    target_relations = target_coordinates[target_boundary_rank:, :]

    source_snf, source_active, source_group = _quotient_smith_data(
        sympy.SparseMatrix(source_relations), max_boundary_entries
    )
    target_snf, target_active, target_group = _quotient_smith_data(
        sympy.SparseMatrix(target_relations), max_boundary_entries
    )
    source_torsion, source_free_rank = source_group
    target_torsion, target_free_rank = target_group

    chain_map = _relative_chain_map(
        simplicial_map,
        degree,
        source_basis,
        target_basis,
        source_order,
        target_order,
    )
    source_cycle_representatives = (source_kernel * source_snf.inv()).extract(
        range(source_kernel.rows), source_active
    )
    target_chain_images = sympy.Matrix(chain_map) * source_cycle_representatives
    target_kernel_coordinates = (target_transform.inv() * target_chain_images)[
        target_boundary_rank:, :
    ]
    full_coordinates = target_snf * target_kernel_coordinates

    matrix = full_coordinates.extract(target_active, range(len(source_active)))
    target_torsion_count = len(target_torsion)
    for row, order in enumerate(target_torsion):
        for column in range(matrix.cols):
            matrix[row, column] = int(matrix[row, column]) % order

    # Check that the chosen lift respects every source torsion relation.
    for column, order in enumerate(source_torsion):
        for row in range(target_torsion_count):
            if (order * int(matrix[row, column])) % target_torsion[row] != 0:
                raise ArithmeticError("induced map does not respect torsion relations")
        if any(matrix[row, column] for row in range(target_torsion_count, matrix.rows)):
            raise ArithmeticError(
                "torsion generator maps nontrivially to a free summand"
            )

    return IntegralHomologyMapResult(
        degree,
        source_free_rank,
        source_torsion,
        target_free_rank,
        target_torsion,
        matrix,
    )
