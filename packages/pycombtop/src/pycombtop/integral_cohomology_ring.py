"""Exact integral Alexander--Whitney products on simplicial cohomology."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import sympy

from .cohomology import (
    IntegralCocycleRepresentative,
    IntegralCohomologyResult,
    integral_simplicial_cohomology,
)
from .homology import DEFAULT_MAX_FACES, HomologyResourceLimit, _chain_bases
from .integral_cohomology_maps import (
    _representative_vector,
    _smith_column_lattice_data,
    _solve_smith_column_lattice,
)
from .integral_homology_maps import _boundary_matrix
from .simplex import SimplicialComplex
from .simplicial_maps import _ordered_vertices


def _integral_ring_vertex_order(
    complex_: SimplicialComplex,
    vertex_order: Iterable[Hashable] | None,
) -> tuple[Hashable, ...]:
    """Use the same stable-order and ambiguous-label convention as cohomology."""
    if vertex_order is not None:
        return _ordered_vertices(complex_.vertex_set, tuple(vertex_order))
    try:
        return _ordered_vertices(complex_.vertex_set, None)
    except ValueError:
        return tuple(complex_.vertex_set)


def _validate_degree(degree: int, name: str) -> None:
    if type(degree) is not int or degree < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class IntegralCohomologyRingResult:
    """The ordinary integral cohomology ring of a finite complex or pair.

    cup_product_matrices[p][q] represents
    H^p x H^q -> H^(p+q). Rows index output Smith generators; columns
    index ordered pairs of input generators, with the left index varying
    first. Torsion-row entries are canonical residues modulo the output
    invariant factor. Free rows are unrestricted integers.

    unit_coordinates gives the unit in the H^0 Smith basis for an absolute
    complex or a pair with empty relative subcomplex. It is None for a
    genuinely relative pair.
    """

    cohomology: IntegralCohomologyResult
    cup_product_matrices: tuple[tuple[sympy.Matrix, ...], ...]
    unit_coordinates: tuple[int, ...] | None

    @property
    def betti_numbers(self) -> tuple[int, ...]:
        """Return the free ranks of the integral cohomology groups."""
        return self.cohomology.betti_numbers

    @property
    def torsion_invariants(self) -> tuple[tuple[int, ...], ...]:
        """Return the torsion invariant factors in each degree."""
        return self.cohomology.torsion_invariants

    @property
    def max_dimension(self) -> int:
        """Return the highest cohomological degree represented."""
        return self.cohomology.max_dimension

    def cup_product_matrix(self, left_degree: int, right_degree: int) -> sympy.Matrix:
        """Return the integer matrix for H^p x H^q -> H^(p+q)."""
        _validate_degree(left_degree, "left_degree")
        _validate_degree(right_degree, "right_degree")
        size = len(self.cup_product_matrices)
        if left_degree >= size or right_degree >= size:
            return sympy.zeros(0, 0)
        return self.cup_product_matrices[left_degree][right_degree]

    def cup_product(
        self,
        left_degree: int,
        left_index: int,
        right_degree: int,
        right_index: int,
    ) -> tuple[int, ...]:
        """Return coordinates of the product of two integral basis classes."""
        _validate_degree(left_degree, "left_degree")
        _validate_degree(right_degree, "right_degree")
        if type(left_index) is not int or type(right_index) is not int:
            raise ValueError("basis indices must be integers")
        left_basis = self.cohomology.cocycle_basis(left_degree)
        right_basis = self.cohomology.cocycle_basis(right_degree)
        if not 0 <= left_index < len(left_basis):
            raise IndexError("left_index is outside the cohomology basis")
        if not 0 <= right_index < len(right_basis):
            raise IndexError("right_index is outside the cohomology basis")
        matrix = self.cup_product_matrix(left_degree, right_degree)
        column = left_index * len(right_basis) + right_index
        return tuple(int(matrix[row, column]) for row in range(matrix.rows))


def _class_lattice(
    complex_: SimplicialComplex,
    chains: dict[int, tuple[tuple[Hashable, ...], ...]],
    degree: int,
    generators: tuple[IntegralCocycleRepresentative, ...],
    relative_to: SimplicialComplex | None,
    max_boundary_entries: int,
) -> tuple[
    sympy.SparseMatrix,
    tuple[sympy.Matrix, sympy.Matrix, sympy.Matrix, int],
]:
    """Build coboundaries plus class generators and its exact Smith data."""
    degree_basis = chains.get(degree, ())
    incoming = _boundary_matrix(
        chains, degree, reduced=False, relative_to=relative_to
    )
    coboundaries = sympy.SparseMatrix(incoming.T)
    positions = {simplex: index for index, simplex in enumerate(degree_basis)}
    entries: dict[tuple[int, int], int] = {}
    for column, representative in enumerate(generators):
        for simplex, coefficient in representative.coefficients:
            row = positions.get(simplex)
            if row is None:
                raise ArithmeticError(
                    "integral cocycle uses a simplex outside its chain basis"
                )
            if coefficient:
                entries[row, column] = coefficient
    generator_matrix = sympy.SparseMatrix(len(degree_basis), len(generators), entries)
    lattice = coboundaries.row_join(generator_matrix)
    smith_data = _smith_column_lattice_data(lattice, max_boundary_entries)
    return coboundaries, smith_data


def _check_torsion_product(
    coordinates: sympy.Matrix,
    order: int,
    target_torsion: tuple[int, ...],
    target_free_rank: int,
) -> None:
    """Check that an element annihilated by order has no free component."""
    for row, invariant in enumerate(target_torsion):
        if (order * int(coordinates[row, 0])) % invariant:
            raise ArithmeticError("integral cup product violates a torsion relation")
    if any(
        coordinates[row, 0]
        for row in range(len(target_torsion), len(target_torsion) + target_free_rank)
    ):
        raise ArithmeticError("torsion cup product is nonzero in a free summand")


def simplicial_integral_cohomology_ring(
    complex_: SimplicialComplex,
    *,
    relative_to: SimplicialComplex | None = None,
    vertex_order: Iterable[Hashable] | None = None,
    max_faces: int = DEFAULT_MAX_FACES,
    max_product_entries: int = 250_000,
    max_boundary_entries: int = 250_000,
) -> IntegralCohomologyRingResult:
    """Compute ordinary integral cohomology and its Alexander--Whitney product.

    For integral cocycles alpha and beta of degrees p and q, the product is
    evaluated on an oriented (p+q)-simplex by
    alpha([v_0,...,v_p]) beta([v_p,...,v_(p+q)]). Products are reduced
    modulo integral coboundaries and expressed in the explicit Smith-basis
    generators returned by integral_simplicial_cohomology.

    Torsion generators precede free generators in every degree. Output
    torsion coordinates are reduced modulo their invariant factors, and
    the implementation checks that products involving torsion classes
    respect their orders and have no free component.

    Relative products use quotient cochains and have type
    H^p(X,A;Z) x H^q(X,A;Z) -> H^(p+q)(X,A;Z). This routine computes
    ordinary, not reduced, cohomology. All calculations use exact integer
    arithmetic; no coefficient-field conversion is performed.

    max_faces bounds simplex enumeration. max_product_entries bounds the
    total entries in all multiplication matrices. max_boundary_entries
    bounds the integral cohomology and Smith class-lattice matrices.
    """
    if not isinstance(complex_, SimplicialComplex):
        raise TypeError("complex_ must be a SimplicialComplex")
    if relative_to is not None and not isinstance(relative_to, SimplicialComplex):
        raise TypeError("relative_to must be a SimplicialComplex or None")
    if type(max_faces) is not int or max_faces < 1:
        raise ValueError("max_faces must be a positive integer")
    if type(max_product_entries) is not int or max_product_entries < 1:
        raise ValueError("max_product_entries must be a positive integer")
    if type(max_boundary_entries) is not int or max_boundary_entries < 1:
        raise ValueError("max_boundary_entries must be a positive integer")

    ordered_vertices = _integral_ring_vertex_order(complex_, vertex_order)
    cohomology = integral_simplicial_cohomology(
        complex_,
        reduced=False,
        relative_to=relative_to,
        vertex_order=ordered_vertices,
        max_faces=max_faces,
        max_boundary_entries=max_boundary_entries,
    )
    if not cohomology.cocycle_representatives:
        return IntegralCohomologyRingResult(cohomology, (), None)

    required_entries = sum(
        len(left_basis) * len(right_basis) * len(cohomology.cocycle_basis(p + q))
        for p, left_basis in enumerate(cohomology.cocycle_representatives)
        for q, right_basis in enumerate(cohomology.cocycle_representatives)
    )
    if required_entries > max_product_entries:
        raise HomologyResourceLimit(
            "Integral cohomology multiplication matrices exceed the matrix-entry budget"
        )

    chains = _chain_bases(
        complex_,
        relative_to=relative_to,
        vertex_order=ordered_vertices,
        max_faces=max_faces,
    )
    class_data = tuple(
        _class_lattice(
            complex_,
            chains,
            degree,
            cohomology.cocycle_basis(degree),
            relative_to,
            max_boundary_entries,
        )
        for degree in range(len(cohomology.cocycle_representatives))
    )

    matrices: list[tuple[sympy.Matrix, ...]] = []
    for p, left_basis in enumerate(cohomology.cocycle_representatives):
        row_matrices: list[sympy.Matrix] = []
        for q, right_basis in enumerate(cohomology.cocycle_representatives):
            target_degree = p + q
            target_basis = chains.get(target_degree, ())
            target_generators = cohomology.cocycle_basis(target_degree)
            matrix = sympy.zeros(
                len(target_generators), len(left_basis) * len(right_basis)
            )
            if target_generators and left_basis and right_basis:
                coboundaries, smith_data = class_data[target_degree]
                zero_column = sympy.zeros(len(target_basis), 1)
                target_torsion = cohomology.torsion_invariants_in_degree(target_degree)
                target_free_rank = cohomology.betti_number(target_degree)
                for left_index, left_representative in enumerate(left_basis):
                    left_values = left_representative.as_dict()
                    for right_index, right_representative in enumerate(right_basis):
                        right_values = right_representative.as_dict()
                        product_entries: dict[tuple[int, int], int] = {}
                        for simplex_index, simplex in enumerate(target_basis):
                            coefficient = left_values.get(
                                simplex[: p + 1], 0
                            ) * right_values.get(simplex[p:], 0)
                            if coefficient:
                                product_entries[simplex_index, 0] = coefficient
                        product_vector = sympy.SparseMatrix(
                            len(target_basis), 1, product_entries
                        )
                        coordinates = _solve_smith_column_lattice(
                            coboundaries.row_join(
                                sympy.SparseMatrix(
                                    len(target_basis), len(target_generators),
                                    {
                                        (index, generator_index): coefficient
                                        for generator_index, generator in enumerate(target_generators)
                                        for simplex, coefficient in generator.coefficients
                                        for index in [next(
                                            (i for i, face in enumerate(target_basis) if face == simplex),
                                            -1,
                                        )]
                                        if index >= 0 and coefficient
                                    },
                                )
                            ),
                            sympy.Matrix(product_vector),
                            smith_data,
                        )
                        class_coordinates = coordinates[coboundaries.cols :, :]
                        for output_index, invariant in enumerate(target_torsion):
                            class_coordinates[output_index, 0] = (
                                int(class_coordinates[output_index, 0]) % invariant
                            )
                        if left_representative.order is not None:
                            _check_torsion_product(
                                class_coordinates,
                                left_representative.order,
                                target_torsion,
                                target_free_rank,
                            )
                        if right_representative.order is not None:
                            _check_torsion_product(
                                class_coordinates,
                                right_representative.order,
                                target_torsion,
                                target_free_rank,
                            )
                        column = left_index * len(right_basis) + right_index
                        for output_index in range(len(target_generators)):
                            matrix[output_index, column] = class_coordinates[output_index, 0]
            row_matrices.append(matrix)
        matrices.append(tuple(row_matrices))

    unit_coordinates: tuple[int, ...] | None = None
    degree_zero_basis = chains.get(0, ())
    if degree_zero_basis and (relative_to is None or not relative_to.vertex_set):
        coboundaries, smith_data = class_data[0]
        constant = sympy.SparseMatrix(
            len(degree_zero_basis), 1,
            {(index, 0): 1 for index in range(len(degree_zero_basis))},
        )
        generator_matrix = sympy.SparseMatrix(
            len(degree_zero_basis),
            len(cohomology.cocycle_basis(0)),
            {
                (index, generator_index): coefficient
                for generator_index, generator in enumerate(cohomology.cocycle_basis(0))
                for simplex, coefficient in generator.coefficients
                for index, face in enumerate(degree_zero_basis)
                if face == simplex and coefficient
            },
        )
        lattice = coboundaries.row_join(generator_matrix)
        coordinates = _solve_smith_column_lattice(
            lattice, sympy.Matrix(constant), smith_data
        )
        class_coordinates = coordinates[coboundaries.cols :, :]
        for index, invariant in enumerate(
            cohomology.torsion_invariants_in_degree(0)
        ):
            class_coordinates[index, 0] = int(class_coordinates[index, 0]) % invariant
        unit_coordinates = tuple(
            int(class_coordinates[index, 0])
            for index in range(class_coordinates.rows)
        )

    return IntegralCohomologyRingResult(
        cohomology, tuple(matrices), unit_coordinates
    )
