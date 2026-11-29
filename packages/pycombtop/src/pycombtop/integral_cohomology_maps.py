"""Exact induced maps on integral simplicial cohomology.

For a simplicial map X -> Y, the induced pullback is represented on explicit
Smith-basis cocycle generators of H^n(Y; Z) and H^n(X; Z).
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import sympy

from .cohomology import (
    IntegralCocycleRepresentative,
    integral_simplicial_cohomology,
)
from .cohomology_maps import (
    _cohomology_vertex_order,
    _relative_chain_map,
    _validate_map_of_pairs,
    _validate_relative_subcomplex,
)
from .homology import DEFAULT_MAX_FACES, HomologyResourceLimit, _chain_bases
from .integral_homology_maps import _boundary_matrix
from .simplex import SimplicialComplex
from .simplicial_maps import SimplicialMap, simplicial_chain_basis


@dataclass(frozen=True, slots=True)
class IntegralCohomologyMapResult:
    """The exact pullback between finitely generated integral cohomology groups.

    For a simplicial map f: X -> Y, domain_basis is a basis of
    H^degree(Y; Z) and codomain_basis is a basis of H^degree(X; Z).
    The matrix has codomain generators as rows and domain generators as
    columns. Its torsion rows are reduced modulo the corresponding
    codomain invariant factors; free rows contain unrestricted integers.
    """

    degree: int
    domain_free_rank: int
    domain_torsion_invariants: tuple[int, ...]
    codomain_free_rank: int
    codomain_torsion_invariants: tuple[int, ...]
    domain_basis: tuple[IntegralCocycleRepresentative, ...]
    codomain_basis: tuple[IntegralCocycleRepresentative, ...]
    matrix: sympy.Matrix

    @property
    def domain_generator_count(self) -> int:
        """Return the number of cyclic/free generators in the pullback domain."""
        return len(self.domain_basis)

    @property
    def codomain_generator_count(self) -> int:
        """Return the number of cyclic/free generators in the pullback codomain."""
        return len(self.codomain_basis)


def _representative_vector(
    representative: IntegralCocycleRepresentative,
    basis: tuple[tuple[Hashable, ...], ...],
) -> sympy.SparseMatrix:
    """Convert a sparse simplex-indexed integral cocycle to basis coordinates."""
    positions = {simplex: index for index, simplex in enumerate(basis)}
    entries: dict[tuple[int, int], int] = {}
    for simplex, coefficient in representative.coefficients:
        position = positions.get(simplex)
        if position is None:
            raise ArithmeticError(
                "integral cocycle uses a simplex outside its chain basis"
            )
        if coefficient:
            entries[position, 0] = coefficient
    return sympy.SparseMatrix(len(basis), 1, entries)


def _smith_column_lattice_data(
    matrix: sympy.SparseMatrix,
    max_boundary_entries: int,
) -> tuple[sympy.Matrix, sympy.Matrix, sympy.Matrix, int]:
    """Return D, U, V, rank with D = U * matrix * V in Smith form."""
    rows, columns = matrix.shape
    if rows * columns > max_boundary_entries:
        raise HomologyResourceLimit(
            "Integral cohomology class lattice exceeds the matrix-entry budget"
        )
    if any(dimension**2 > max_boundary_entries for dimension in (rows, columns)):
        raise HomologyResourceLimit(
            "Integral cohomology Smith transformation exceeds the matrix-entry budget"
        )
    if rows == 0 or columns == 0:
        return (
            sympy.zeros(rows, columns),
            sympy.eye(rows),
            sympy.eye(columns),
            0,
        )

    diagonal, left, right = sympy.matrices.normalforms.smith_normal_decomp(
        sympy.Matrix(matrix), domain=sympy.ZZ
    )
    rank = sum(
        diagonal[index, index] != 0
        for index in range(min(diagonal.rows, diagonal.cols))
    )
    return sympy.Matrix(diagonal), sympy.Matrix(left), sympy.Matrix(right), rank


def _solve_smith_column_lattice(
    matrix: sympy.SparseMatrix,
    vector: sympy.Matrix,
    smith_data: tuple[sympy.Matrix, sympy.Matrix, sympy.Matrix, int],
) -> sympy.Matrix:
    """Find exact integer coordinates x with matrix * x = vector."""
    diagonal, left, right, rank = smith_data
    rows, columns = matrix.shape
    if vector.shape != (rows, 1):
        raise ValueError("vector dimension does not match the column lattice")
    transformed = left * vector
    smith_coordinates = sympy.zeros(columns, 1)

    for index in range(rank):
        invariant = int(diagonal[index, index])
        if invariant == 0:
            raise ArithmeticError("invalid zero diagonal entry in Smith form")
        value = int(transformed[index, 0])
        if value % invariant:
            raise ArithmeticError(
                "pulled-back cocycle is not in the integral class lattice"
            )
        smith_coordinates[index, 0] = value // invariant

    for index in range(rank, rows):
        if transformed[index, 0] != 0:
            raise ArithmeticError(
                "pulled-back cochain is not a cocycle modulo boundaries"
            )

    coordinates = right * smith_coordinates
    if matrix * coordinates != vector:
        raise ArithmeticError("Smith coordinates failed exact reconstruction")
    return coordinates


def induced_integral_cohomology_map(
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
) -> IntegralCohomologyMapResult:
    """Compute the exact integral cohomology pullback of a simplicial map.

    A simplicial map f: X -> Y induces the contravariant homomorphism
    f*: H^degree(Y; Z) -> H^degree(X; Z). The matrix is expressed in the
    explicit integral cocycle generators returned by
    integral_simplicial_cohomology. Rows are indexed by generators of the
    codomain H^degree(X; Z), and columns by generators of the domain
    H^degree(Y; Z). Torsion coordinates are canonical residues modulo the
    corresponding codomain invariant factors.

    Optional subcomplexes specify a map of pairs (X, A) -> (Y, B); the map
    must send A into B. Reduced degree zero uses the same augmentation
    convention as integral_simplicial_cohomology. Independent vertex orders
    determine simplex orientations and may be supplied for X and Y.

    The calculation pulls back each target cocycle by the transpose of the
    oriented simplicial chain map. It then expresses the result in the
    codomain cocycle generators modulo integral coboundaries by an exact
    Smith-form column-lattice solve. It checks torsion relations and uses no
    floating-point arithmetic. max_faces bounds simplex enumeration;
    max_boundary_entries bounds the chain, class-lattice, and Smith
    transformation matrices. Exceeding either budget raises
    HomologyResourceLimit rather than returning a partial matrix.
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

    _validate_relative_subcomplex(
        simplicial_map.source, source_relative_to, "source_relative_to"
    )
    _validate_relative_subcomplex(
        simplicial_map.target, target_relative_to, "target_relative_to"
    )
    _validate_map_of_pairs(simplicial_map, source_relative_to, target_relative_to)

    source_order = _cohomology_vertex_order(simplicial_map.source, source_vertex_order)
    target_order = _cohomology_vertex_order(simplicial_map.target, target_vertex_order)

    codomain_cohomology = integral_simplicial_cohomology(
        simplicial_map.source,
        reduced=reduced,
        relative_to=source_relative_to,
        vertex_order=source_order,
        max_faces=max_faces,
        max_boundary_entries=max_boundary_entries,
    )
    domain_cohomology = integral_simplicial_cohomology(
        simplicial_map.target,
        reduced=reduced,
        relative_to=target_relative_to,
        vertex_order=target_order,
        max_faces=max_faces,
        max_boundary_entries=max_boundary_entries,
    )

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

    source_ambient_basis = simplicial_chain_basis(
        simplicial_map.source, degree, vertex_order=source_order
    )
    target_ambient_basis = simplicial_chain_basis(
        simplicial_map.target, degree, vertex_order=target_order
    )
    if len(source_ambient_basis) * len(target_ambient_basis) > max_boundary_entries:
        raise HomologyResourceLimit(
            "Integral cohomology ambient chain map exceeds the matrix-entry budget"
        )

    chain_map = _relative_chain_map(
        simplicial_map,
        degree,
        source_basis,
        target_basis,
        source_order,
        target_order,
    )
    if chain_map.rows * chain_map.cols > max_boundary_entries:
        raise HomologyResourceLimit(
            "Integral cohomology chain map exceeds the matrix-entry budget"
        )

    domain_generators = domain_cohomology.cocycle_basis(degree)
    codomain_generators = codomain_cohomology.cocycle_basis(degree)
    if len(codomain_generators) * len(domain_generators) > max_boundary_entries:
        raise HomologyResourceLimit(
            "Integral cohomology pullback matrix exceeds the matrix-entry budget"
        )
    matrix = sympy.zeros(len(codomain_generators), len(domain_generators))

    if not domain_generators:
        return IntegralCohomologyMapResult(
            degree,
            domain_cohomology.betti_number(degree),
            domain_cohomology.torsion_invariants_in_degree(degree),
            codomain_cohomology.betti_number(degree),
            codomain_cohomology.torsion_invariants_in_degree(degree),
            domain_generators,
            codomain_generators,
            matrix,
        )

    source_positions = {simplex: index for index, simplex in enumerate(source_basis)}
    generator_entries: dict[tuple[int, int], int] = {}
    for column, representative in enumerate(codomain_generators):
        for simplex, coefficient in representative.coefficients:
            row = source_positions.get(simplex)
            if row is None:
                raise ArithmeticError(
                    "codomain cocycle uses a simplex outside the source chain basis"
                )
            if coefficient:
                generator_entries[row, column] = coefficient
    generator_matrix = sympy.SparseMatrix(
        len(source_basis), len(codomain_generators), generator_entries
    )

    incoming_boundary = _boundary_matrix(
        source_chains,
        degree,
        reduced=reduced,
        relative_to=source_relative_to,
    )
    coboundaries = sympy.SparseMatrix(incoming_boundary.T)
    class_lattice = coboundaries.row_join(generator_matrix)
    smith_data = _smith_column_lattice_data(class_lattice, max_boundary_entries)

    for column, representative in enumerate(domain_generators):
        target_vector = _representative_vector(representative, target_basis)
        pulled_back = sympy.Matrix(chain_map.T * target_vector)
        lattice_coordinates = _solve_smith_column_lattice(
            class_lattice, pulled_back, smith_data
        )
        offset = coboundaries.cols
        for row in range(len(codomain_generators)):
            coefficient = int(lattice_coordinates[offset + row, 0])
            if row < len(codomain_cohomology.torsion_invariants_in_degree(degree)):
                order = codomain_cohomology.torsion_invariants_in_degree(degree)[row]
                coefficient %= order
            matrix[row, column] = coefficient

    domain_torsion = domain_cohomology.torsion_invariants_in_degree(degree)
    codomain_torsion = codomain_cohomology.torsion_invariants_in_degree(degree)
    codomain_torsion_count = len(codomain_torsion)
    for column, order in enumerate(domain_torsion):
        for row, codomain_invariant_order in enumerate(codomain_torsion):
            if (
                order * int(matrix[row, column])
            ) % codomain_invariant_order != 0:
                raise ArithmeticError(
                    "induced cohomology map violates a torsion relation"
                )
        if any(
            matrix[row, column] for row in range(codomain_torsion_count, matrix.rows)
        ):
            raise ArithmeticError(
                "torsion generator maps nontrivially to a free summand"
            )

    return IntegralCohomologyMapResult(
        degree,
        domain_cohomology.betti_number(degree),
        domain_torsion,
        codomain_cohomology.betti_number(degree),
        codomain_torsion,
        domain_generators,
        codomain_generators,
        matrix,
    )
