"""Conservative comparison of finite simplicial homotopy types.

Positive answers require a verified simplicial homotopy-equivalence
certificate. Negative answers require a mismatch in a selected homotopy
invariant: reduced homology over a selected coefficient field, a positive
Steenrod-square rank, a graded cohomology multiplication-map rank, an
integral cohomology group, or a homomorphism count into a selected finite
permutation group. Optional comparisons are disabled by default. Matching
invariant profiles without a verified certificate are inconclusive.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

import networkx as nx
import sympy
from sympy.combinatorics import PermutationGroup

from .cohomology import integral_simplicial_cohomology
from .cohomology_ring import simplicial_cohomology_ring
from .finite_quotients import count_presentation_homomorphisms
from .fundamental_group import cellular_presentation, reduce_cellular_presentation
from .homology import (
    CoefficientField,
    HomologyBackend,
    HomologyResult,
    _normalize_field,
    _rank_mod_prime,
    simplicial_homology,
)
from .homology_backend import HomologyResourceLimit
from .simplex import SimplicialComplex
from .simplicial_maps import (
    SimplicialHomotopyEquivalenceCertificate,
    verify_simplicial_homotopy_equivalence,
)
from .steenrod import simplicial_steenrod_squares


class HomotopyComparisonStatus(Enum):
    """Strength of a comparison between two finite complexes."""

    PROVED_EQUIVALENT = "proved_equivalent"
    PROVED_NOT_EQUIVALENT = "proved_not_equivalent"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True)
class HomotopyComparisonResult:
    """A conservative, auditable result of comparing two complexes.

    field_profiles stores (field, source_betti, target_betti) triples for
    every completed comparison. Profiles are reduced Betti numbers with
    trailing zeroes removed. steenrod_profiles stores
    (degree, square, source_rank, target_rank) quadruples for completed
    positive Steenrod-square comparisons; ranks are computed over GF(2).
    cohomology_ring_profiles stores (field, left_degree, right_degree,
    source_rank, target_rank) tuples for completed cup-product comparisons.
    integral_cohomology_profiles stores (degree, source_free_rank,
    source_torsion, target_free_rank, target_torsion) tuples. Finite-quotient
    profiles store (target_group_order, source_hom_count, target_hom_count).
    A positive result stores the verified simplicial homotopy-equivalence
    certificate. A negative result is justified by a mismatch in one of the
    selected homotopy invariants.
    """

    status: HomotopyComparisonStatus
    reason: str
    field_profiles: tuple[
        tuple[CoefficientField, tuple[int, ...], tuple[int, ...]], ...
    ] = ()
    certificate: SimplicialHomotopyEquivalenceCertificate | None = None
    diagnostic: str | None = None
    steenrod_profiles: tuple[tuple[int, int, int, int], ...] = ()
    cohomology_ring_profiles: tuple[
        tuple[CoefficientField, int, int, int, int], ...
    ] = ()
    integral_cohomology_profiles: tuple[
        tuple[int, int, tuple[int, ...], int, tuple[int, ...]], ...
    ] = ()
    finite_quotient_profiles: tuple[tuple[int, int, int], ...] = ()

    @property
    def is_equivalent(self) -> bool | None:
        """Return True/False for proved outcomes and None if inconclusive."""
        if self.status is HomotopyComparisonStatus.PROVED_EQUIVALENT:
            return True
        if self.status is HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT:
            return False
        return None


def _trim_profile(result: HomologyResult) -> tuple[int, ...]:
    profile = list(result.betti_numbers)
    while profile and profile[-1] == 0:
        profile.pop()
    return tuple(profile)


def _matrix_rank_over_field(matrix: sympy.Matrix, field: CoefficientField) -> int:
    """Return the exact rank of a cohomology matrix over its coefficient field."""
    if not isinstance(field, int):
        return int(matrix.rank())

    rows, columns = matrix.shape
    sparse_columns = (
        {
            row: value
            for row in range(rows)
            if (value := int(matrix[row, column]) % field)
        }
        for column in range(columns)
    )
    return _rank_mod_prime(sparse_columns, field)


def _matrix_rank_mod_two(matrix: sympy.Matrix) -> int:
    """Return the exact rank of a 0/1 matrix over GF(2)."""
    return _matrix_rank_over_field(matrix, 2)


def compare_homotopy(
    source: SimplicialComplex,
    target: SimplicialComplex,
    *,
    certificate: SimplicialHomotopyEquivalenceCertificate | None = None,
    fields: Iterable[CoefficientField] = (2, "Q"),
    backend: HomologyBackend = "auto",
    max_faces: int = 100_000,
    compare_steenrod_squares: bool = False,
    max_steenrod_matrix_entries: int = 250_000,
    max_steenrod_operation_terms: int = 2_000_000,
    compare_cohomology_rings: bool = False,
    max_cohomology_product_entries: int = 250_000,
    compare_integral_cohomology: bool = False,
    max_integral_boundary_entries: int = 250_000,
    finite_quotient_groups: Iterable[PermutationGroup] = (),
    max_finite_quotient_assignments: int = 1_000_000,
    max_finite_quotient_presentation_letters: int = 1_000_000,
) -> HomotopyComparisonResult:
    """Compare finite simplicial complexes without overclaiming.

    A supplied certificate is independently verified first. If it verifies,
    the result is PROVED_EQUIVALENT and no homology or optional obstruction
    calculations are needed.

    Otherwise, exact reduced homology is compared over each requested field
    (by default GF(2) and Q). A mismatch over any one field proves that the
    complexes are not homotopy equivalent. If compare_steenrod_squares is
    true, the ranks of all positive mod-2 Steenrod squares are compared as
    additional homotopy obstructions. Since Steenrod operations are natural,
    a rank mismatch proves non-equivalence. The fields argument must then
    include GF(2).

    If compare_cohomology_rings is true, the ranks of the graded
    multiplication maps H^p tensor H^q -> H^(p+q) are compared over every
    selected field. These ranks are basis-independent; a mismatch proves
    that the graded cohomology rings are not isomorphic. Matching ranks are
    only a partial ring fingerprint and remain inconclusive. If
    compare_integral_cohomology is true, free ranks and torsion invariant
    factors of integral cohomology are compared degree by degree. A mismatch
    proves non-equivalence; matching integral groups remain inconclusive.

    If finite_quotient_groups is nonempty, each entry must be a finite
    SymPy PermutationGroup. Both input complexes must be connected. The
    comparison extracts their 2-skeleta, constructs cellular presentations,
    and applies bounded elementary generator-relator eliminations. It then
    counts homomorphisms from each fundamental group into each supplied
    finite group. Different counts for any one group prove that the
    fundamental groups are not isomorphic, hence that the spaces are not
    homotopy equivalent. Matching counts are inconclusive and do not
    establish group isomorphism. The resulting finite_quotient_profiles
    are ordered like finite_quotient_groups and contain (target group order,
    source count, target count).

    The presentation-reduction and homomorphism-enumeration computations
    are bounded by max_finite_quotient_presentation_letters and
    max_finite_quotient_assignments, respectively. If either budget is
    exhausted, the comparison is inconclusive; no partial homomorphism count
    is reported. Finite quotients are explicit targets supplied by the
    caller: this routine does not search for quotients or decide group
    isomorphism.

    If all requested invariant profiles agree and no certificate verifies,
    the result is INCONCLUSIVE. Agreement of any finite collection of these
    invariants does not prove homotopy equivalence. Increase fields to test
    additional prime characteristics; no finite default field list detects
    all possible torsion.

    Homology and presentation resource exhaustion is converted into an
    inconclusive result. Other invalid inputs, including invalid coefficient
    fields and invalid finite-group targets, raise their usual TypeError or
    ValueError.
    """
    if not isinstance(source, SimplicialComplex) or not isinstance(
        target, SimplicialComplex
    ):
        raise TypeError("source and target must be SimplicialComplex instances")
    if not source.vertex_set or not target.vertex_set:
        raise ValueError("homotopy comparison requires nonempty realizations")

    selected_fields = tuple(_normalize_field(field) for field in fields)
    if not selected_fields:
        raise ValueError("fields must contain at least one coefficient field")
    if len(set(selected_fields)) != len(selected_fields):
        raise ValueError("fields must not contain duplicates")
    if type(compare_steenrod_squares) is not bool:
        raise TypeError("compare_steenrod_squares must be boolean")
    if type(max_steenrod_matrix_entries) is not int or max_steenrod_matrix_entries < 1:
        raise ValueError("max_steenrod_matrix_entries must be a positive integer")
    if (
        type(max_steenrod_operation_terms) is not int
        or max_steenrod_operation_terms < 1
    ):
        raise ValueError("max_steenrod_operation_terms must be a positive integer")
    if compare_steenrod_squares and 2 not in selected_fields:
        raise ValueError("fields must include 2 when comparing Steenrod squares")
    if type(compare_cohomology_rings) is not bool:
        raise TypeError("compare_cohomology_rings must be boolean")
    if (
        type(max_cohomology_product_entries) is not int
        or max_cohomology_product_entries < 1
    ):
        raise ValueError("max_cohomology_product_entries must be a positive integer")
    if type(compare_integral_cohomology) is not bool:
        raise TypeError("compare_integral_cohomology must be boolean")
    if (
        type(max_integral_boundary_entries) is not int
        or max_integral_boundary_entries < 1
    ):
        raise ValueError("max_integral_boundary_entries must be a positive integer")
    selected_quotient_groups = tuple(finite_quotient_groups)
    if any(
        not isinstance(group, PermutationGroup) for group in selected_quotient_groups
    ):
        raise TypeError(
            "finite_quotient_groups must contain PermutationGroup instances"
        )
    if (
        type(max_finite_quotient_assignments) is not int
        or max_finite_quotient_assignments < 1
    ):
        raise ValueError("max_finite_quotient_assignments must be a positive integer")
    if (
        type(max_finite_quotient_presentation_letters) is not int
        or max_finite_quotient_presentation_letters < 1
    ):
        raise ValueError(
            "max_finite_quotient_presentation_letters must be a positive integer"
        )

    certificate_diagnostic = None
    if certificate is not None:
        if not isinstance(certificate, SimplicialHomotopyEquivalenceCertificate):
            raise TypeError("certificate must be a simplicial homotopy certificate")
        if verify_simplicial_homotopy_equivalence(source, target, certificate):
            return HomotopyComparisonResult(
                status=HomotopyComparisonStatus.PROVED_EQUIVALENT,
                reason=(
                    "A supplied simplicial homotopy-equivalence certificate "
                    "was independently verified."
                ),
                certificate=certificate,
            )
        certificate_diagnostic = (
            "The supplied homotopy-equivalence certificate did not verify."
        )

    profiles: list[tuple[CoefficientField, tuple[int, ...], tuple[int, ...]]] = []
    for field in selected_fields:
        try:
            source_result = simplicial_homology(
                source, field=field, reduced=True, backend=backend, max_faces=max_faces
            )
            target_result = simplicial_homology(
                target, field=field, reduced=True, backend=backend, max_faces=max_faces
            )
        except HomologyResourceLimit as error:
            return HomotopyComparisonResult(
                status=HomotopyComparisonStatus.INCONCLUSIVE,
                reason=(
                    "The homology comparison exceeded its configured resource limit."
                ),
                field_profiles=tuple(profiles),
                diagnostic=(
                    f"{certificate_diagnostic} {error}"
                    if certificate_diagnostic
                    else str(error)
                ),
            )

        source_profile = _trim_profile(source_result)
        target_profile = _trim_profile(target_result)
        profiles.append((field, source_profile, target_profile))
        if source_profile != target_profile:
            coefficient_label = "Q" if field == "Q" else f"GF({field})"
            return HomotopyComparisonResult(
                status=HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT,
                reason=(
                    f"Reduced homology differs over {coefficient_label}; "
                    "homotopy-equivalent complexes have isomorphic homology "
                    "over every coefficient field."
                ),
                field_profiles=tuple(profiles),
                diagnostic=certificate_diagnostic,
            )

    steenrod_profiles: list[tuple[int, int, int, int]] = []
    if compare_steenrod_squares:
        try:
            source_squares = simplicial_steenrod_squares(
                source,
                reduced=True,
                max_faces=max_faces,
                max_matrix_entries=max_steenrod_matrix_entries,
                max_operation_terms=max_steenrod_operation_terms,
            )
            target_squares = simplicial_steenrod_squares(
                target,
                reduced=True,
                max_faces=max_faces,
                max_matrix_entries=max_steenrod_matrix_entries,
                max_operation_terms=max_steenrod_operation_terms,
            )
        except HomologyResourceLimit as error:
            return HomotopyComparisonResult(
                status=HomotopyComparisonStatus.INCONCLUSIVE,
                reason=(
                    "The Steenrod-square comparison exceeded its configured "
                    "resource limit."
                ),
                field_profiles=tuple(profiles),
                diagnostic=(
                    f"{certificate_diagnostic} {error}"
                    if certificate_diagnostic
                    else str(error)
                ),
            )

        max_degree = max(
            len(source_squares.betti_numbers),
            len(target_squares.betti_numbers),
        )
        for degree in range(max_degree):
            for square in range(1, degree + 1):
                source_rank = _matrix_rank_mod_two(
                    source_squares.square_matrix(degree, square)
                )
                target_rank = _matrix_rank_mod_two(
                    target_squares.square_matrix(degree, square)
                )
                steenrod_profiles.append((degree, square, source_rank, target_rank))
                if source_rank != target_rank:
                    return HomotopyComparisonResult(
                        status=HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT,
                        reason=(
                            f"Steenrod square Sq^{square}: H^{degree} -> "
                            f"H^{degree + square} has different ranks over GF(2); "
                            "homotopy equivalences preserve Steenrod operations."
                        ),
                        field_profiles=tuple(profiles),
                        steenrod_profiles=tuple(steenrod_profiles),
                        diagnostic=certificate_diagnostic,
                    )

    cohomology_ring_profiles: list[tuple[CoefficientField, int, int, int, int]] = []
    diagnostic: str | None = certificate_diagnostic
    ring_mismatch: tuple[CoefficientField, int, int, int, int] | None = None
    if compare_cohomology_rings:
        try:
            for field in selected_fields:
                source_ring = simplicial_cohomology_ring(
                    source,
                    field=field,
                    max_faces=max_faces,
                    max_product_entries=max_cohomology_product_entries,
                )
                target_ring = simplicial_cohomology_ring(
                    target,
                    field=field,
                    max_faces=max_faces,
                    max_product_entries=max_cohomology_product_entries,
                )
                max_degree = max(source_ring.max_dimension, target_ring.max_dimension)
                for left_degree in range(max_degree + 1):
                    for right_degree in range(max_degree - left_degree + 1):
                        source_rank = _matrix_rank_over_field(
                            source_ring.cup_product_matrix(left_degree, right_degree),
                            field,
                        )
                        target_rank = _matrix_rank_over_field(
                            target_ring.cup_product_matrix(left_degree, right_degree),
                            field,
                        )
                        profile = (
                            field,
                            left_degree,
                            right_degree,
                            source_rank,
                            target_rank,
                        )
                        cohomology_ring_profiles.append(profile)
                        if source_rank != target_rank and ring_mismatch is None:
                            ring_mismatch = profile
        except HomologyResourceLimit as error:
            if ring_mismatch is None:
                return HomotopyComparisonResult(
                    status=HomotopyComparisonStatus.INCONCLUSIVE,
                    reason=(
                        "The cohomology-ring comparison exceeded its configured "
                        "resource limit."
                    ),
                    field_profiles=tuple(profiles),
                    diagnostic=(
                        f"{certificate_diagnostic} {error}"
                        if certificate_diagnostic
                        else str(error)
                    ),
                    steenrod_profiles=tuple(steenrod_profiles),
                    cohomology_ring_profiles=tuple(cohomology_ring_profiles),
                )
            resource_diagnostic = (
                "The cohomology-ring comparison stopped after a rank mismatch "
                f"because its resource limit was reached: {error}"
            )
            diagnostic = (
                f"{certificate_diagnostic} {resource_diagnostic}"
                if certificate_diagnostic
                else resource_diagnostic
            )
        else:
            diagnostic = certificate_diagnostic

        if ring_mismatch is not None:
            field, left_degree, right_degree, _, _ = ring_mismatch
            coefficient_label = "Q" if field == "Q" else f"GF({field})"
            return HomotopyComparisonResult(
                status=HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT,
                reason=(
                    f"The cup-product map H^{left_degree} x "
                    f"H^{right_degree} -> "
                    f"H^{left_degree + right_degree} has different "
                    f"ranks over {coefficient_label}; homotopy "
                    "equivalences induce isomorphisms of graded "
                    "cohomology rings."
                ),
                field_profiles=tuple(profiles),
                diagnostic=diagnostic,
                steenrod_profiles=tuple(steenrod_profiles),
                cohomology_ring_profiles=tuple(cohomology_ring_profiles),
            )

    integral_cohomology_profiles: list[
        tuple[int, int, tuple[int, ...], int, tuple[int, ...]]
    ] = []
    if compare_integral_cohomology:
        try:
            source_integral = integral_simplicial_cohomology(
                source,
                reduced=True,
                max_faces=max_faces,
                max_boundary_entries=max_integral_boundary_entries,
            )
            target_integral = integral_simplicial_cohomology(
                target,
                reduced=True,
                max_faces=max_faces,
                max_boundary_entries=max_integral_boundary_entries,
            )
        except HomologyResourceLimit as error:
            return HomotopyComparisonResult(
                status=HomotopyComparisonStatus.INCONCLUSIVE,
                reason=(
                    "The integral cohomology comparison exceeded its configured "
                    "resource limit."
                ),
                field_profiles=tuple(profiles),
                diagnostic=(
                    f"{certificate_diagnostic} {error}"
                    if certificate_diagnostic
                    else str(error)
                ),
                steenrod_profiles=tuple(steenrod_profiles),
                cohomology_ring_profiles=tuple(cohomology_ring_profiles),
            )

        max_degree = max(source_integral.max_dimension, target_integral.max_dimension)
        for degree in range(max_degree + 1):
            source_rank = source_integral.betti_number(degree)
            target_rank = target_integral.betti_number(degree)
            source_torsion = source_integral.torsion_invariants_in_degree(degree)
            target_torsion = target_integral.torsion_invariants_in_degree(degree)
            integral_cohomology_profiles.append(
                (
                    degree,
                    source_rank,
                    source_torsion,
                    target_rank,
                    target_torsion,
                )
            )
            if source_rank != target_rank or source_torsion != target_torsion:
                return HomotopyComparisonResult(
                    status=HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT,
                    reason=(
                        f"Integral cohomology differs in degree {degree}: "
                        "the free ranks or torsion invariant factors are not "
                        "isomorphic; homotopy equivalences preserve integral "
                        "cohomology groups."
                    ),
                    field_profiles=tuple(profiles),
                    diagnostic=diagnostic,
                    steenrod_profiles=tuple(steenrod_profiles),
                    cohomology_ring_profiles=tuple(cohomology_ring_profiles),
                    integral_cohomology_profiles=tuple(integral_cohomology_profiles),
                )

    finite_quotient_profiles: list[tuple[int, int, int]] = []
    if selected_quotient_groups:
        skeletons = []
        for complex_ in (source, target):
            graph = nx.Graph()
            graph.add_nodes_from(complex_.vertex_set)
            graph.add_edges_from(tuple(face) for face in complex_.faces_of_dimension(1))
            if not graph or not nx.is_connected(graph):
                raise ValueError(
                    "finite-quotient comparison requires connected complexes"
                )
            two_skeleton_facets = [
                set(face)
                for dimension in (1, 2)
                for face in complex_.faces_of_dimension(dimension)
            ]
            two_skeleton_facets.extend({vertex} for vertex in complex_.vertex_set)
            skeletons.append(
                SimplicialComplex(complex_.vertex_set, two_skeleton_facets)
            )
        try:
            source_reduction = reduce_cellular_presentation(
                cellular_presentation(skeletons[0]),
                max_total_letters=max_finite_quotient_presentation_letters,
            )
            target_reduction = reduce_cellular_presentation(
                cellular_presentation(skeletons[1]),
                max_total_letters=max_finite_quotient_presentation_letters,
            )
            if source_reduction.limited or target_reduction.limited:
                return HomotopyComparisonResult(
                    status=HomotopyComparisonStatus.INCONCLUSIVE,
                    reason=(
                        "The finite-quotient presentation simplification exceeded "
                        "its configured letter budget."
                    ),
                    field_profiles=tuple(profiles),
                    diagnostic=(
                        "Source letters: "
                        f"{sum(map(len, source_reduction.reduced.relators))}; "
                        "target letters: "
                        f"{sum(map(len, target_reduction.reduced.relators))}; "
                        f"budget: {max_finite_quotient_presentation_letters}."
                    ),
                    steenrod_profiles=tuple(steenrod_profiles),
                    cohomology_ring_profiles=tuple(cohomology_ring_profiles),
                    integral_cohomology_profiles=tuple(integral_cohomology_profiles),
                )
            source_presentation = source_reduction.reduced
            target_presentation = target_reduction.reduced
            for group in selected_quotient_groups:
                source_count = count_presentation_homomorphisms(
                    source_presentation,
                    group,
                    max_assignments=max_finite_quotient_assignments,
                )
                target_count = count_presentation_homomorphisms(
                    target_presentation,
                    group,
                    max_assignments=max_finite_quotient_assignments,
                )
                if source_count.limited or target_count.limited:
                    return HomotopyComparisonResult(
                        status=HomotopyComparisonStatus.INCONCLUSIVE,
                        reason=(
                            "The finite-quotient homomorphism comparison exceeded "
                            "its configured assignment budget."
                        ),
                        field_profiles=tuple(profiles),
                        diagnostic=(
                            "Target group order "
                            f"{int(group.order())}; "
                            f"source assignments {source_count.total_assignments}, "
                            f"target assignments {target_count.total_assignments}, "
                            f"budget {max_finite_quotient_assignments}."
                        ),
                        steenrod_profiles=tuple(steenrod_profiles),
                        cohomology_ring_profiles=tuple(cohomology_ring_profiles),
                        integral_cohomology_profiles=tuple(
                            integral_cohomology_profiles
                        ),
                        finite_quotient_profiles=tuple(finite_quotient_profiles),
                    )
                assert source_count.count is not None
                assert target_count.count is not None
                finite_profile = (
                    int(group.order()),
                    source_count.count,
                    target_count.count,
                )
                finite_quotient_profiles.append(finite_profile)
                if source_count.count != target_count.count:
                    return HomotopyComparisonResult(
                        status=HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT,
                        reason=(
                            "The fundamental groups have different numbers of "
                            "homomorphisms to a selected finite permutation group; "
                            "homotopy equivalences induce isomorphisms of "
                            "fundamental groups."
                        ),
                        field_profiles=tuple(profiles),
                        diagnostic=diagnostic,
                        steenrod_profiles=tuple(steenrod_profiles),
                        cohomology_ring_profiles=tuple(cohomology_ring_profiles),
                        integral_cohomology_profiles=tuple(
                            integral_cohomology_profiles
                        ),
                        finite_quotient_profiles=tuple(finite_quotient_profiles),
                    )
        except HomologyResourceLimit as error:
            return HomotopyComparisonResult(
                status=HomotopyComparisonStatus.INCONCLUSIVE,
                reason="The finite-quotient comparison exceeded a resource limit.",
                field_profiles=tuple(profiles),
                diagnostic=str(error),
                steenrod_profiles=tuple(steenrod_profiles),
                cohomology_ring_profiles=tuple(cohomology_ring_profiles),
                integral_cohomology_profiles=tuple(integral_cohomology_profiles),
                finite_quotient_profiles=tuple(finite_quotient_profiles),
            )

    if (
        compare_steenrod_squares
        and compare_cohomology_rings
        and compare_integral_cohomology
    ):
        inconclusive_reason = (
            "The requested reduced homology profiles, positive Steenrod-square "
            "ranks, graded cohomology multiplication-map ranks, and integral "
            "cohomology groups agree, but no homotopy-equivalence certificate "
            "was supplied. Agreement of these invariants does not prove "
            "homotopy equivalence."
        )
    elif compare_steenrod_squares and compare_cohomology_rings:
        inconclusive_reason = (
            "The requested reduced homology profiles, positive Steenrod-square "
            "ranks, and graded cohomology multiplication-map ranks agree, but "
            "no homotopy-equivalence certificate was supplied. Agreement of "
            "these invariants does not prove homotopy equivalence."
        )
    elif compare_cohomology_rings and compare_integral_cohomology:
        inconclusive_reason = (
            "The requested reduced homology, graded cohomology multiplication-map, "
            "and integral cohomology profiles agree, but no homotopy-equivalence "
            "certificate was supplied. Agreement of these invariants does not "
            "prove homotopy equivalence."
        )
    elif compare_steenrod_squares and compare_integral_cohomology:
        inconclusive_reason = (
            "The requested reduced homology, positive Steenrod-square, and "
            "integral cohomology profiles agree, but no homotopy-equivalence "
            "certificate was supplied. Agreement of these invariants does not "
            "prove homotopy equivalence."
        )
    elif compare_integral_cohomology:
        inconclusive_reason = (
            "The requested reduced homology and integral cohomology profiles "
            "agree, but no homotopy-equivalence certificate was supplied. "
            "Agreement of these invariants does not prove homotopy equivalence."
        )
    elif compare_cohomology_rings:
        inconclusive_reason = (
            "The requested reduced homology profiles and graded cohomology "
            "multiplication-map ranks agree, but no homotopy-equivalence "
            "certificate was supplied. Agreement of these invariants does not "
            "prove homotopy equivalence."
        )
    elif compare_steenrod_squares:
        inconclusive_reason = (
            "The requested reduced homology profiles and positive Steenrod-square "
            "ranks agree, but no homotopy-equivalence certificate was supplied. "
            "Agreement of these invariants does not prove homotopy equivalence."
        )
    else:
        inconclusive_reason = (
            "The requested reduced homology profiles agree, but no "
            "homotopy-equivalence certificate was supplied. Agreement of "
            "these invariants does not prove homotopy equivalence."
        )
    if selected_quotient_groups:
        inconclusive_reason += (
            " The selected finite-quotient homomorphism counts also agree; "
            "agreement of these counts does not prove homotopy equivalence."
        )
    return HomotopyComparisonResult(
        status=HomotopyComparisonStatus.INCONCLUSIVE,
        reason=inconclusive_reason,
        field_profiles=tuple(profiles),
        steenrod_profiles=tuple(steenrod_profiles),
        cohomology_ring_profiles=tuple(cohomology_ring_profiles),
        diagnostic=certificate_diagnostic,
        integral_cohomology_profiles=tuple(integral_cohomology_profiles),
        finite_quotient_profiles=tuple(finite_quotient_profiles),
    )
