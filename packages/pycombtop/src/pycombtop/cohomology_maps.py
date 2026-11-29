"""Exact induced maps and finite group actions on simplicial cohomology.

Cohomology is contravariant: a simplicial map X -> Y induces
H^n(Y; F) -> H^n(X; F). Matrices are expressed in the explicit cocycle
bases returned by simplicial_cohomology.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass

import sympy

from .cohomology import (
    CocycleRepresentative,
    CohomologyScalar,
    _coboundary_columns,
    _insert_span_vector,
    _normalize_sparse_vector,
    _subtract_scaled_sparse_vector,
    _zero,
    simplicial_cohomology,
)
from .group_actions import PermutationAction
from .homology import (
    DEFAULT_MAX_FACES,
    CoefficientField,
    _chain_bases,
    _normalize_field,
)
from .simplex import SimplicialComplex
from .simplicial_maps import (
    SimplicialMap,
    _ordered_vertices,
    induced_chain_map,
    simplicial_chain_basis,
)


@dataclass(frozen=True, slots=True)
class CohomologyMapResult:
    """The matrix of a field-coefficient cohomology pullback.

    For a simplicial map f: X -> Y, domain_basis is a basis of H^n(Y; F)
    and codomain_basis is a basis of H^n(X; F). The matrix has
    codomain_basis indexed by rows and domain_basis indexed by columns, so
    it represents f*: H^n(Y; F) -> H^n(X; F) on column vectors. The bases
    are explicit cocycle representatives.
    """

    degree: int
    field: CoefficientField
    domain_basis: tuple[CocycleRepresentative, ...]
    codomain_basis: tuple[CocycleRepresentative, ...]
    matrix: sympy.Matrix

    @property
    def domain_dimension(self) -> int:
        """Return dim H^degree(Y; F), the dimension of the pullback domain."""
        return len(self.domain_basis)

    @property
    def codomain_dimension(self) -> int:
        """Return dim H^degree(X; F), the dimension of the pullback codomain."""
        return len(self.codomain_basis)


@dataclass(frozen=True, slots=True)
class CohomologyActionResult:
    """Matrices of a finite simplicial group action on field cohomology.

    generator_matrices[i] corresponds to action.generators[i]. They form
    the standard left action on cohomology: g acts by (g^{-1})*. The common
    basis is the explicit cocycle basis returned by simplicial_cohomology.
    """

    degree: int
    field: CoefficientField
    basis: tuple[CocycleRepresentative, ...]
    generator_matrices: tuple[sympy.Matrix, ...]


def _cohomology_vertex_order(
    complex_: SimplicialComplex,
    vertex_order: Iterable[Hashable] | None,
) -> tuple[Hashable, ...]:
    """Mirror simplicial_cohomology's stable-order and ambiguous-label rules."""
    if vertex_order is not None:
        return _ordered_vertices(complex_.vertex_set, tuple(vertex_order))
    try:
        return _ordered_vertices(complex_.vertex_set, None)
    except ValueError:
        # simplicial_cohomology deliberately has this orientation-independent
        # fallback for labels whose stable representations are ambiguous.
        return tuple(complex_.vertex_set)


def _validate_relative_subcomplex(
    ambient: SimplicialComplex,
    relative_to: SimplicialComplex | None,
    name: str,
) -> None:
    """Check subcomplex inclusion without enumerating its faces."""
    if relative_to is None:
        return
    for facet in relative_to.facet_set:
        if not any(facet <= ambient_facet for ambient_facet in ambient.facet_set):
            raise ValueError(f"{name} must be a subcomplex of its ambient complex")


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
        frozenset(simplex): index
        for index, simplex in enumerate(
            simplicial_chain_basis(
                simplicial_map.source, degree, vertex_order=source_order
            )
        )
    }
    target_positions = {
        frozenset(simplex): index
        for index, simplex in enumerate(
            simplicial_chain_basis(
                simplicial_map.target, degree, vertex_order=target_order
            )
        )
    }
    source_columns = [source_positions[frozenset(face)] for face in source_basis]
    target_rows = [target_positions[frozenset(face)] for face in target_basis]
    return ambient.extract(target_rows, source_columns)


def _representative_vector(
    representative: CocycleRepresentative,
    positions: dict[tuple[Hashable, ...], int],
    field: CoefficientField,
) -> dict[int, CohomologyScalar]:
    """Convert a sparse simplex-indexed cocycle to chain-basis coordinates."""
    vector = {
        positions[simplex]: coefficient
        for simplex, coefficient in representative.coefficients
    }
    return _normalize_sparse_vector(vector, field)


def _cohomology_pivots(
    *,
    relative_to: SimplicialComplex | None,
    chain_bases: dict[int, tuple[tuple[Hashable, ...], ...]],
    degree: int,
    representatives: tuple[CocycleRepresentative, ...],
    field: CoefficientField,
    reduced: bool,
) -> tuple[dict[int, dict[int, CohomologyScalar]], dict[int, int]]:
    """Build an echelon basis of coboundaries plus chosen cohomology classes."""
    degree_basis = chain_bases.get(degree, ())
    has_augmentation = reduced and (relative_to is None or not relative_to.facet_set)
    if degree == 0 and has_augmentation:
        incoming_basis: tuple[tuple[Hashable, ...], ...] = ((),)
    else:
        incoming_basis = chain_bases.get(degree - 1, ())

    pivots: dict[int, dict[int, CohomologyScalar]] = {}
    for coboundary in _coboundary_columns(incoming_basis, degree_basis):
        _insert_span_vector(coboundary, pivots, field)

    positions = {simplex: index for index, simplex in enumerate(degree_basis)}
    class_pivots: dict[int, int] = {}
    for class_index, representative in enumerate(representatives):
        vector = _representative_vector(representative, positions, field)
        inserted = _insert_span_vector(vector, pivots, field)
        if inserted is None:
            raise ArithmeticError(
                "cohomology representatives are dependent modulo coboundaries"
            )
        class_pivots[max(inserted)] = class_index
    return pivots, class_pivots


def _coordinates_mod_coboundaries(
    vector: dict[int, CohomologyScalar],
    pivots: dict[int, dict[int, CohomologyScalar]],
    class_pivots: dict[int, int],
    dimension: int,
    field: CoefficientField,
) -> tuple[CohomologyScalar, ...]:
    """Express a cocycle in the selected cohomology basis modulo boundaries."""
    residual = _normalize_sparse_vector(vector, field)
    coordinates = [_zero(field) for _ in range(dimension)]

    while residual:
        pivot = max(residual)
        pivot_vector = pivots.get(pivot)
        if pivot_vector is None:
            raise ArithmeticError(
                "the pulled-back cochain is not spanned by cocycles and coboundaries"
            )
        coefficient = residual[pivot]
        class_index = class_pivots.get(pivot)
        if class_index is not None:
            updated = coordinates[class_index] + coefficient
            if field != "Q":
                assert type(field) is int
                updated = int(updated) % field
            coordinates[class_index] = updated
        residual = _subtract_scaled_sparse_vector(
            residual, pivot_vector, coefficient, field
        )

    return tuple(coordinates)


def induced_cohomology_map(
    simplicial_map: SimplicialMap,
    degree: int,
    *,
    field: CoefficientField = 2,
    reduced: bool = True,
    source_relative_to: SimplicialComplex | None = None,
    target_relative_to: SimplicialComplex | None = None,
    source_vertex_order: Iterable[Hashable] | None = None,
    target_vertex_order: Iterable[Hashable] | None = None,
    max_faces: int = DEFAULT_MAX_FACES,
) -> CohomologyMapResult:
    """Compute the exact map induced on field cohomology by a simplicial map.

    A simplicial map f: X -> Y induces the contravariant pullback
    f*: H^degree(Y; F) -> H^degree(X; F). The matrix is exact over Q or
    GF(p), with rows indexed by the returned basis of H^degree(X; F) and
    columns indexed by the returned basis of H^degree(Y; F).

    Optional subcomplexes specify a map of pairs (X, A) -> (Y, B). The map
    must send A into B. Both the absolute and relative computations use the
    same reduced-relative convention as simplicial_cohomology. Source and
    target vertex orders determine simplex orientations; when omitted, the
    same stable-order fallback as simplicial_cohomology is used. Exceeding
    max_faces raises HomologyResourceLimit.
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
    normalized_field = _normalize_field(field)

    _validate_relative_subcomplex(
        simplicial_map.source, source_relative_to, "source_relative_to"
    )
    _validate_relative_subcomplex(
        simplicial_map.target, target_relative_to, "target_relative_to"
    )
    _validate_map_of_pairs(
        simplicial_map, source_relative_to, target_relative_to
    )

    source_order = _cohomology_vertex_order(simplicial_map.source, source_vertex_order)
    target_order = _cohomology_vertex_order(simplicial_map.target, target_vertex_order)

    source_cohomology = simplicial_cohomology(
        simplicial_map.source,
        field=normalized_field,
        reduced=reduced,
        relative_to=source_relative_to,
        vertex_order=source_order,
        max_faces=max_faces,
    )
    target_cohomology = simplicial_cohomology(
        simplicial_map.target,
        field=normalized_field,
        reduced=reduced,
        relative_to=target_relative_to,
        vertex_order=target_order,
        max_faces=max_faces,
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

    chain_map = _relative_chain_map(
        simplicial_map,
        degree,
        source_basis,
        target_basis,
        source_order,
        target_order,
    )
    chain_entries = chain_map.todok()

    source_representatives = source_cohomology.cocycle_basis(degree)
    target_representatives = target_cohomology.cocycle_basis(degree)
    source_pivots, source_class_pivots = _cohomology_pivots(
        relative_to=source_relative_to,
        chain_bases=source_chains,
        degree=degree,
        representatives=source_representatives,
        field=normalized_field,
        reduced=reduced,
    )
    source_positions = {simplex: index for index, simplex in enumerate(source_basis)}
    target_positions = {simplex: index for index, simplex in enumerate(target_basis)}

    matrix = sympy.zeros(len(source_representatives), len(target_representatives))
    for column, representative in enumerate(target_representatives):
        target_vector = _representative_vector(
            representative, target_positions, normalized_field
        )
        pulled_back: dict[int, CohomologyScalar] = {}
        for (target_index, source_index), chain_coefficient in chain_entries.items():
            coefficient = target_vector.get(target_index)
            if coefficient is None:
                continue
            value = coefficient * int(chain_coefficient)
            if normalized_field != "Q":
                assert type(normalized_field) is int
                value = int(value) % normalized_field
            if value:
                updated = pulled_back.get(source_index, _zero(normalized_field)) + value
                if normalized_field != "Q":
                    assert type(normalized_field) is int
                    updated = int(updated) % normalized_field
                if updated:
                    pulled_back[source_index] = updated
                else:
                    pulled_back.pop(source_index, None)

        coordinates = _coordinates_mod_coboundaries(
            pulled_back,
            source_pivots,
            source_class_pivots,
            len(source_representatives),
            normalized_field,
        )
        for row, coefficient in enumerate(coordinates):
            matrix[row, column] = coefficient

    if len(source_positions) != len(source_basis):
        raise ArithmeticError("source cochain basis contains duplicate simplices")

    return CohomologyMapResult(
        degree,
        normalized_field,
        target_representatives,
        source_representatives,
        matrix,
    )


def induced_cohomology_action(
    action: PermutationAction,
    complex_: SimplicialComplex,
    degree: int,
    *,
    field: CoefficientField = 2,
    reduced: bool = True,
    relative_to: SimplicialComplex | None = None,
    vertex_order: Iterable[Hashable] | None = None,
    max_faces: int = DEFAULT_MAX_FACES,
) -> CohomologyActionResult:
    """Compute generator matrices for a finite simplicial group action.

    action must preserve the complex and, when supplied, the relative
    subcomplex. Its i-th generator matrix corresponds to the standard left
    cohomology action of that generator, namely (g^{-1})*. Matrices act on
    column coordinates in the common basis of cohomology in the specified degree. This
    inverse-pullback convention turns the contravariant cohomology functor
    into a left representation. The group is not enumerated.
    """
    if not isinstance(action, PermutationAction):
        raise TypeError("action must be a PermutationAction")
    if not isinstance(complex_, SimplicialComplex):
        raise TypeError("complex_ must be a SimplicialComplex")
    if type(degree) is not int or degree < 0:
        raise ValueError("degree must be a nonnegative integer")
    if relative_to is not None and not isinstance(relative_to, SimplicialComplex):
        raise TypeError("relative_to must be a SimplicialComplex or None")

    normalized_field = _normalize_field(field)
    explicit_order = _cohomology_vertex_order(complex_, vertex_order)
    if relative_to is None:
        action.validate_complex(complex_)
    else:
        action.validate_invariant_subcomplex(complex_, relative_to)

    if not action.generators:
        cohomology = simplicial_cohomology(
            complex_,
            field=normalized_field,
            reduced=reduced,
            relative_to=relative_to,
            vertex_order=explicit_order,
            max_faces=max_faces,
        )
        return CohomologyActionResult(
            degree,
            normalized_field,
            cohomology.cocycle_basis(degree),
            (),
        )

    matrices: list[sympy.Matrix] = []
    common_basis: tuple[CocycleRepresentative, ...] | None = None
    for generator in action.generators:
        inverse = generator**-1
        vertex_map = {
            vertex: action.elements[inverse(action.index[vertex])]
            for vertex in complex_.vertex_set
        }
        simplicial_map = SimplicialMap(complex_, complex_, vertex_map)
        result = induced_cohomology_map(
            simplicial_map,
            degree,
            field=normalized_field,
            reduced=reduced,
            source_relative_to=relative_to,
            target_relative_to=relative_to,
            source_vertex_order=explicit_order,
            target_vertex_order=explicit_order,
            max_faces=max_faces,
        )
        if common_basis is None:
            common_basis = result.codomain_basis
        elif result.codomain_basis != common_basis:
            raise ArithmeticError(
                "group generators produced inconsistent cohomology bases"
            )
        matrices.append(result.matrix)

    assert common_basis is not None
    return CohomologyActionResult(
        degree,
        normalized_field,
        common_basis,
        tuple(matrices),
    )
