"""Alexander--Whitney cup products and simplicial cohomology rings."""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import sympy

from .cohomology import (
    CohomologyResult,
    CohomologyScalar,
    _normalize_sparse_vector,
    _one,
    _zero,
    simplicial_cohomology,
)
from .cohomology_maps import _cohomology_pivots, _coordinates_mod_coboundaries
from .homology import (
    DEFAULT_MAX_FACES,
    CoefficientField,
    HomologyResourceLimit,
    _chain_bases,
    _normalize_field,
)
from .simplex import SimplicialComplex
from .simplicial_maps import _ordered_vertices


def _cohomology_ring_vertex_order(
    complex_: SimplicialComplex,
    vertex_order: Iterable[Hashable] | None,
) -> tuple[Hashable, ...]:
    """Use the same stable-order and ambiguous-label convention as cohomology."""
    if vertex_order is not None:
        return _ordered_vertices(complex_.vertex_set, tuple(vertex_order))
    try:
        return _ordered_vertices(complex_.vertex_set, None)
    except ValueError:
        # Cohomology is independent of orientation; preserve its fallback.
        return tuple(complex_.vertex_set)


def _validate_degree(degree: int, name: str) -> None:
    if type(degree) is not int or degree < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class CohomologyRingResult:
    """The ordinary field-cohomology ring of a finite simplicial complex or pair.

    cup_product_matrices[p][q] represents the bilinear map
    H^p x H^q -> H^(p+q). Its rows are indexed by the chosen basis of
    H^(p+q); its columns are indexed by ordered pairs of basis elements
    (left_index, right_index), with left_index varying first. If p+q
    exceeds the dimension of the complex, the matrix has zero rows.

    unit_coordinates records the unit in the H^0 basis when the pair
    has an absolute (or empty-subcomplex) unit. It is None for a genuinely
    relative pair, whose cohomology ring need not be unital.
    """

    cohomology: CohomologyResult
    cup_product_matrices: tuple[tuple[sympy.Matrix, ...], ...]
    unit_coordinates: tuple[CohomologyScalar, ...] | None

    @property
    def field(self) -> CoefficientField:
        """Return the coefficient field."""
        return self.cohomology.field

    @property
    def betti_numbers(self) -> tuple[int, ...]:
        """Return the dimensions of the ordinary cohomology groups."""
        return self.cohomology.betti_numbers

    @property
    def max_dimension(self) -> int:
        """Return the highest cohomological degree represented."""
        return self.cohomology.max_dimension

    def cup_product_matrix(self, left_degree: int, right_degree: int) -> sympy.Matrix:
        """Return the matrix for H^p x H^q -> H^(p+q).

        Columns correspond to ordered pairs of basis elements in
        lexicographic order. The returned matrix is exact over field.
        """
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
    ) -> tuple[CohomologyScalar, ...]:
        """Return coordinates of the product of two cohomology basis classes."""
        _validate_degree(left_degree, "left_degree")
        _validate_degree(right_degree, "right_degree")
        if type(left_index) is not int or type(right_index) is not int:
            raise ValueError("basis indices must be nonnegative integers")
        left_dimension = self.cohomology.betti_number(left_degree)
        right_dimension = self.cohomology.betti_number(right_degree)
        if not 0 <= left_index < left_dimension:
            raise IndexError("left_index is outside the cohomology basis")
        if not 0 <= right_index < right_dimension:
            raise IndexError("right_index is outside the cohomology basis")

        matrix = self.cup_product_matrix(left_degree, right_degree)
        column = left_index * right_dimension + right_index
        return tuple(matrix[row, column] for row in range(matrix.rows))


def simplicial_cohomology_ring(
    complex_: SimplicialComplex,
    *,
    field: CoefficientField = 2,
    relative_to: SimplicialComplex | None = None,
    vertex_order: Iterable[Hashable] | None = None,
    max_faces: int = DEFAULT_MAX_FACES,
    max_product_entries: int = 250_000,
) -> CohomologyRingResult:
    """Compute ordinary simplicial cohomology and its Alexander--Whitney product.

    The result includes exact multiplication matrices for all pairs of
    cohomological degrees, together with the unit coordinates when the
    complex is absolute (or the relative subcomplex has no vertices).

    For cocycles alpha of degree p and beta of degree q, the
    Alexander--Whitney formula on an oriented simplex is

        (alpha cup beta)([v0, ..., v(p+q)])
            = alpha([v0, ..., vp]) * beta([vp, ..., v(p+q)]).

    The product is formed on the relative quotient cochains when
    relative_to is supplied, then reduced modulo coboundaries and
    expressed in the explicit cocycle bases returned by
    simplicial_cohomology. The same pair supports the relative cup
    product H^p(X,A) x H^q(X,A) -> H^(p+q)(X,A).

    Parameters
    ----------
    complex_:
        The finite abstract simplicial complex.
    field:
        2 (the default) computes over GF(2); any prime integer p computes
        over GF(p); "Q" computes over the rationals.
    relative_to:
        Optional subcomplex A; compute the relative cohomology ring of (X,A).
    vertex_order:
        Optional ordering of actual vertices. It fixes orientations and the
        simplex tuples used by the cocycle representatives.
    max_faces:
        Maximum number of distinct nonempty simplices in X. Exceeding the
        budget raises HomologyResourceLimit; no partial result is returned.
    max_product_entries:
        Maximum total number of entries allocated across all multiplication
        matrices. Exceeding the budget raises HomologyResourceLimit.

    Notes
    -----
    This routine computes ordinary, not reduced, cohomology. All arithmetic
    is exact. Alexander--Whitney products are associative on cochains and
    induce the graded-commutative cohomology ring; no floating-point
    arithmetic is used.
    """
    if not isinstance(complex_, SimplicialComplex):
        raise TypeError("complex_ must be a SimplicialComplex")
    if relative_to is not None and not isinstance(relative_to, SimplicialComplex):
        raise TypeError("relative_to must be a SimplicialComplex or None")
    if type(max_faces) is not int or max_faces < 1:
        raise ValueError("max_faces must be a positive integer")
    if type(max_product_entries) is not int or max_product_entries < 1:
        raise ValueError("max_product_entries must be a positive integer")

    normalized_field = _normalize_field(field)
    explicit_order = None if vertex_order is None else tuple(vertex_order)
    ordered_vertices = _cohomology_ring_vertex_order(complex_, explicit_order)

    cohomology = simplicial_cohomology(
        complex_,
        field=normalized_field,
        reduced=False,
        relative_to=relative_to,
        vertex_order=ordered_vertices,
        max_faces=max_faces,
    )
    if not cohomology.betti_numbers:
        return CohomologyRingResult(cohomology, (), None)

    required_product_entries = sum(
        cohomology.betti_number(left_degree)
        * cohomology.betti_number(right_degree)
        * cohomology.betti_number(left_degree + right_degree)
        for left_degree in range(len(cohomology.betti_numbers))
        for right_degree in range(len(cohomology.betti_numbers))
    )
    if required_product_entries > max_product_entries:
        raise HomologyResourceLimit(
            "Cohomology multiplication matrices exceed the matrix-entry budget"
        )

    chain_bases = _chain_bases(
        complex_,
        relative_to=relative_to,
        vertex_order=ordered_vertices,
        max_faces=max_faces,
    )
    degree_pivots = tuple(
        _cohomology_pivots(
            relative_to=relative_to,
            chain_bases=chain_bases,
            degree=degree,
            representatives=cohomology.cocycle_basis(degree),
            field=normalized_field,
            reduced=False,
        )
        for degree in range(len(cohomology.betti_numbers))
    )

    matrices: list[tuple[sympy.Matrix, ...]] = []
    zero = _zero(normalized_field)
    for left_degree, left_representatives in enumerate(
        cohomology.cocycle_representatives
    ):
        row: list[sympy.Matrix] = []
        for right_degree, right_representatives in enumerate(
            cohomology.cocycle_representatives
        ):
            target_degree = left_degree + right_degree
            target_dimension = cohomology.betti_number(target_degree)
            matrix = sympy.zeros(
                target_dimension,
                len(left_representatives) * len(right_representatives),
            )
            if matrix.cols and target_dimension:
                target_basis = chain_bases.get(target_degree, ())
                target_pivots, target_class_pivots = degree_pivots[target_degree]

                for left_index, left_representative in enumerate(left_representatives):
                    left_values = left_representative.as_dict()
                    for right_index, right_representative in enumerate(
                        right_representatives
                    ):
                        right_values = right_representative.as_dict()
                        product: dict[int, CohomologyScalar] = {}
                        for simplex_index, simplex in enumerate(target_basis):
                            front = simplex[: left_degree + 1]
                            back = simplex[left_degree:]
                            left_value = left_values.get(front, zero)
                            right_value = right_values.get(back, zero)
                            coefficient = left_value * right_value
                            if coefficient:
                                product[simplex_index] = coefficient

                        product = _normalize_sparse_vector(product, normalized_field)
                        coordinates = _coordinates_mod_coboundaries(
                            product,
                            target_pivots,
                            target_class_pivots,
                            target_dimension,
                            normalized_field,
                        )
                        column = left_index * len(right_representatives) + right_index
                        for output_index, coefficient in enumerate(coordinates):
                            matrix[output_index, column] = coefficient
            row.append(matrix)
        matrices.append(tuple(row))

    unit_coordinates: tuple[CohomologyScalar, ...] | None = None
    degree_zero_basis = chain_bases.get(0, ())
    if degree_zero_basis and (relative_to is None or not relative_to.vertex_set):
        pivots, class_pivots = degree_pivots[0]
        constant_zero_cochain = {
            index: _one(normalized_field) for index in range(len(degree_zero_basis))
        }
        unit_coordinates = _coordinates_mod_coboundaries(
            constant_zero_cochain,
            pivots,
            class_pivots,
            cohomology.betti_number(0),
            normalized_field,
        )

    return CohomologyRingResult(
        cohomology,
        tuple(matrices),
        unit_coordinates,
    )
