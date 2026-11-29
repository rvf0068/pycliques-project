"""Tests for conservative comparisons of simplicial homotopy types."""

import pycombtop
import pytest
import sympy
from pycombtop.homology_backend import HomologyResourceLimit


def circle() -> pycombtop.SimplicialComplex:
    return pycombtop.SimplicialComplex(
        {0, 1, 2},
        [{0, 1}, {1, 2}, {0, 2}],
    )


def point() -> pycombtop.SimplicialComplex:
    return pycombtop.SimplicialComplex({"p"}, [{"p"}])


def _kuehnel_cp2() -> pycombtop.SimplicialComplex:
    """Return Kühnel's nine-vertex triangulation of the complex projective plane."""

    def vertex(x: int, y: int) -> int:
        return 3 * x + y

    special = [{vertex(x, y) for y in range(3)} for x in range(3)]
    nonvertical = [
        {vertex(x, (slope * x + intercept) % 3) for x in range(3)}
        for slope in range(3)
        for intercept in range(3)
    ]
    facets = []
    for first_slope in range(3):
        for second_slope in range(first_slope + 1, 3):
            first_lines = nonvertical[3 * first_slope : 3 * first_slope + 3]
            second_lines = nonvertical[3 * second_slope : 3 * second_slope + 3]
            for first in first_lines:
                for second in second_lines:
                    facets.append(first | second)
    for index in range(3):
        next_line = special[(index + 1) % 3]
        for omitted in next_line:
            facets.append(special[index] | (next_line - {omitted}))
    return pycombtop.SimplicialComplex(set(range(9)), facets)


def _moore_space_z3() -> pycombtop.SimplicialComplex:
    """Triangulate the mapping cone of the degree-three map S^1 -> S^1."""
    facets = []
    for index in range(9):
        current = 9 + index % 3
        following = 9 + (index + 1) % 3
        facets.append({index, (index + 1) % 9, following})
        facets.append({index, current, following})
    for index in range(9):
        facets.append({12, index, (index + 1) % 9})
    return pycombtop.SimplicialComplex(set(range(13)), facets)


def _torus_homology_wedge() -> pycombtop.SimplicialComplex:
    """Return S^1 wedge S^1 wedge S^2 with disjoint labels off the basepoint."""
    first_circle = pycombtop.sphere_complex(1)
    second_circle = pycombtop.sphere_complex(1)
    second_circle_base = min(second_circle.vertex_set)
    second_circle_labels = {
        vertex: f"circle-{vertex}" for vertex in second_circle.base_set
    }
    second_circle = pycombtop.relabel_complex(second_circle, second_circle_labels)
    basepoint = min(first_circle.vertex_set)
    two_circles = pycombtop.wedge_sum(
        first_circle,
        second_circle,
        basepoint,
        second_circle_labels[second_circle_base],
    )

    sphere = pycombtop.sphere_complex(2)
    sphere_base = min(sphere.vertex_set)
    sphere_labels = {vertex: f"sphere-{vertex}" for vertex in sphere.base_set}
    sphere = pycombtop.relabel_complex(sphere, sphere_labels)
    return pycombtop.wedge_sum(
        two_circles, sphere, basepoint, sphere_labels[sphere_base]
    )


def _sphere_2_wedge_sphere_4() -> pycombtop.SimplicialComplex:
    """Return S^2 wedge S^4 with disjoint vertex labels away from the basepoint."""
    first = pycombtop.sphere_complex(2)
    second = pycombtop.sphere_complex(4)
    second_base = min(second.vertex_set)
    rename = {vertex: f"right-{vertex}" for vertex in second.base_set}
    second = pycombtop.relabel_complex(second, rename)
    return pycombtop.wedge_sum(
        first, second, min(first.vertex_set), rename[second_base]
    )


def test_homology_mismatch_proves_not_homotopy_equivalent():
    result = pycombtop.compare_homotopy(circle(), point(), backend="python")

    assert result.status is pycombtop.HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT
    assert result.is_equivalent is False
    assert result.field_profiles[0] == (2, (0, 1), ())
    assert "GF(2)" in result.reason


def test_matching_homology_without_certificate_is_inconclusive():
    source = circle()
    target = pycombtop.SimplicialComplex(
        {"a", "b", "c", "d"},
        [{"a", "b"}, {"b", "c"}, {"c", "d"}, {"d", "a"}],
    )

    result = pycombtop.compare_homotopy(source, target, backend="python")

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.is_equivalent is None
    assert result.field_profiles == ((2, (0, 1), (0, 1)), ("Q", (0, 1), (0, 1)))
    assert "does not prove" in result.reason


def test_verified_certificate_proves_equivalence_without_homology():
    source = pycombtop.SimplicialComplex({0, 1}, [{0, 1}])
    target = point()
    forward = pycombtop.SimplicialMap(source, target, {0: "p", 1: "p"})
    backward = pycombtop.SimplicialMap(target, source, {"p": 0})
    certificate = pycombtop.simplicial_homotopy_equivalence_certificate(
        forward, backward
    )

    result = pycombtop.compare_homotopy(
        source,
        target,
        certificate=certificate,
        max_faces=1,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.PROVED_EQUIVALENT
    assert result.is_equivalent is True
    assert result.certificate is certificate
    assert result.field_profiles == ()


def test_invalid_certificate_falls_back_to_homology_obstruction():
    edge = pycombtop.SimplicialComplex({0, 1}, [{0, 1}])
    target = point()
    forward = pycombtop.SimplicialMap(edge, target, {0: "p", 1: "p"})
    backward = pycombtop.SimplicialMap(target, edge, {"p": 0})
    certificate = pycombtop.simplicial_homotopy_equivalence_certificate(
        forward, backward
    )

    result = pycombtop.compare_homotopy(
        circle(),
        target,
        certificate=certificate,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT
    assert result.diagnostic == (
        "The supplied homotopy-equivalence certificate did not verify."
    )


def test_homology_resource_limit_is_inconclusive():
    result = pycombtop.compare_homotopy(
        circle(), point(), max_faces=5, backend="python"
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.is_equivalent is None
    assert "resource limit" in result.reason


def test_fields_must_be_nonempty_and_unique():
    source = circle()

    with pytest.raises(ValueError, match="at least one"):
        pycombtop.compare_homotopy(source, source, fields=())

    with pytest.raises(ValueError, match="duplicates"):
        pycombtop.compare_homotopy(source, source, fields=(2, 2))


def test_empty_realizations_are_rejected():
    empty_complexes = (
        pycombtop.SimplicialComplex(set(), []),
        pycombtop.SimplicialComplex(set(), [set()]),
    )

    for empty in empty_complexes:
        with pytest.raises(ValueError, match="nonempty realizations"):
            pycombtop.compare_homotopy(empty, point())


def test_fields_are_validated_even_when_certificate_verifies():
    source = pycombtop.SimplicialComplex({0, 1}, [{0, 1}])
    target = point()
    forward = pycombtop.SimplicialMap(source, target, {0: "p", 1: "p"})
    backward = pycombtop.SimplicialMap(target, source, {"p": 0})
    certificate = pycombtop.simplicial_homotopy_equivalence_certificate(
        forward, backward
    )

    with pytest.raises(ValueError, match="at least one"):
        pycombtop.compare_homotopy(source, target, certificate=certificate, fields=())

    with pytest.raises(ValueError, match="duplicates"):
        pycombtop.compare_homotopy(
            source, target, certificate=certificate, fields=(2, 2)
        )

    with pytest.raises(ValueError, match="prime integer"):
        pycombtop.compare_homotopy(source, target, certificate=certificate, fields=(4,))


def test_resource_limit_preserves_rejected_certificate_diagnostic():
    source = circle()
    target = point()
    edge = pycombtop.SimplicialComplex({0, 1}, [{0, 1}])
    forward = pycombtop.SimplicialMap(edge, target, {0: "p", 1: "p"})
    backward = pycombtop.SimplicialMap(target, edge, {"p": 0})
    certificate = pycombtop.simplicial_homotopy_equivalence_certificate(
        forward, backward
    )

    result = pycombtop.compare_homotopy(
        source,
        target,
        certificate=certificate,
        max_faces=5,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.diagnostic is not None
    assert "certificate did not verify" in result.diagnostic
    assert "face budget" in result.diagnostic


def test_cohomology_ring_rank_mismatch_proves_not_homotopy_equivalent():
    projective_plane = _kuehnel_cp2()
    sphere_wedge = _sphere_2_wedge_sphere_4()

    homology_only = pycombtop.compare_homotopy(
        projective_plane, sphere_wedge, backend="python"
    )
    assert homology_only.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE

    enriched = pycombtop.compare_homotopy(
        projective_plane,
        sphere_wedge,
        compare_cohomology_rings=True,
        backend="python",
    )

    assert enriched.status is pycombtop.HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT
    assert enriched.is_equivalent is False
    assert (2, 2, 2, 1, 0) in enriched.cohomology_ring_profiles
    assert ("Q", 2, 2, 1, 0) in enriched.cohomology_ring_profiles
    assert "cup-product map" in enriched.reason

    rational = pycombtop.compare_homotopy(
        projective_plane,
        sphere_wedge,
        fields=("Q",),
        compare_cohomology_rings=True,
        backend="python",
    )
    assert rational.status is pycombtop.HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT
    assert ("Q", 2, 2, 1, 0) in rational.cohomology_ring_profiles


def test_torus_and_sphere_wedge_are_separated_by_the_cup_product():
    torus = pycombtop.torus_complex()
    sphere_wedge = _torus_homology_wedge()

    homology_only = pycombtop.compare_homotopy(torus, sphere_wedge, backend="python")
    assert homology_only.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert homology_only.field_profiles == (
        (2, (0, 2, 1), (0, 2, 1)),
        ("Q", (0, 2, 1), (0, 2, 1)),
    )

    enriched = pycombtop.compare_homotopy(
        torus,
        sphere_wedge,
        compare_cohomology_rings=True,
        backend="python",
    )

    assert enriched.status is pycombtop.HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT
    assert enriched.is_equivalent is False
    assert (2, 1, 1, 1, 0) in enriched.cohomology_ring_profiles
    assert ("Q", 1, 1, 1, 0) in enriched.cohomology_ring_profiles
    assert "cup-product map H^1 x H^1" in enriched.reason


def test_cohomology_ring_rank_profiles_are_relabeling_invariant():
    projective_plane = _kuehnel_cp2()
    sphere_wedge = _sphere_2_wedge_sphere_4()
    relabelled = pycombtop.relabel_complex(
        projective_plane,
        {vertex: f"v-{8 - vertex}" for vertex in projective_plane.base_set},
    )

    standard = pycombtop.compare_homotopy(
        projective_plane,
        sphere_wedge,
        compare_cohomology_rings=True,
        backend="python",
    )
    reordered = pycombtop.compare_homotopy(
        relabelled,
        sphere_wedge,
        compare_cohomology_rings=True,
        backend="python",
    )

    assert standard.status is pycombtop.HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT
    assert reordered.status is standard.status
    assert reordered.cohomology_ring_profiles == standard.cohomology_ring_profiles


def test_matching_cohomology_ring_rank_profiles_remain_inconclusive():
    projective_plane = _kuehnel_cp2()

    result = pycombtop.compare_homotopy(
        projective_plane,
        projective_plane,
        compare_cohomology_rings=True,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.is_equivalent is None
    assert result.cohomology_ring_profiles
    assert all(
        source_rank == target_rank
        for _, _, _, source_rank, target_rank in result.cohomology_ring_profiles
    )


def test_cohomology_ring_resource_limit_is_inconclusive():
    projective_plane = _kuehnel_cp2()

    result = pycombtop.compare_homotopy(
        projective_plane,
        projective_plane,
        compare_cohomology_rings=True,
        max_cohomology_product_entries=1,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.cohomology_ring_profiles == ()
    assert "cohomology-ring comparison" in result.reason
    assert "matrix-entry budget" in (result.diagnostic or "")


def test_ring_resource_limit_after_rank_mismatch_preserves_proof(monkeypatch):
    complex_ = _kuehnel_cp2()

    class StubRing:
        max_dimension = 4

        def __init__(self, degree_two_product_rank: int) -> None:
            self.degree_two_product_rank = degree_two_product_rank

        def cup_product_matrix(
            self, left_degree: int, right_degree: int
        ) -> sympy.Matrix:
            if (left_degree, right_degree) == (2, 2):
                return sympy.Matrix([[self.degree_two_product_rank]])
            return sympy.zeros(0, 0)

    calls = 0

    def stub_cohomology_ring(
        complex_: pycombtop.SimplicialComplex,
        *,
        field: int | str,
        max_faces: int,
        max_product_entries: int,
    ) -> StubRing:
        nonlocal calls
        if field == "Q":
            raise HomologyResourceLimit("rational ring budget exhausted")
        calls += 1
        return StubRing(1 if calls == 1 else 0)

    monkeypatch.setattr(
        "pycombtop.homotopy_comparison.simplicial_cohomology_ring",
        stub_cohomology_ring,
    )

    result = pycombtop.compare_homotopy(
        complex_,
        complex_,
        compare_cohomology_rings=True,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT
    assert (2, 2, 2, 1, 0) in result.cohomology_ring_profiles
    assert "resource limit was reached" in (result.diagnostic or "")


def test_cohomology_ring_comparison_validates_options():
    projective_plane = _kuehnel_cp2()

    with pytest.raises(TypeError, match="compare_cohomology_rings must be boolean"):
        pycombtop.compare_homotopy(
            projective_plane,
            projective_plane,
            compare_cohomology_rings=1,
        )
    with pytest.raises(ValueError, match="max_cohomology_product_entries"):
        pycombtop.compare_homotopy(
            projective_plane,
            projective_plane,
            max_cohomology_product_entries=0,
        )


def test_steenrod_rank_mismatch_proves_not_homotopy_equivalent():
    projective_plane = _kuehnel_cp2()
    sphere_wedge = _sphere_2_wedge_sphere_4()

    homology_only = pycombtop.compare_homotopy(
        projective_plane, sphere_wedge, backend="python"
    )
    assert homology_only.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert homology_only.field_profiles == (
        (2, (0, 0, 1, 0, 1), (0, 0, 1, 0, 1)),
        ("Q", (0, 0, 1, 0, 1), (0, 0, 1, 0, 1)),
    )

    enriched = pycombtop.compare_homotopy(
        projective_plane,
        sphere_wedge,
        backend="python",
        compare_steenrod_squares=True,
    )
    assert enriched.status is pycombtop.HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT
    assert enriched.is_equivalent is False
    assert (2, 2, 1, 0) in enriched.steenrod_profiles
    assert "Steenrod square Sq^2" in enriched.reason


def test_steenrod_comparison_is_invariant_under_vertex_relabeling():
    projective_plane = _kuehnel_cp2()
    sphere_wedge = _sphere_2_wedge_sphere_4()
    relabelled = pycombtop.relabel_complex(
        projective_plane,
        {vertex: f"v-{8 - vertex}" for vertex in projective_plane.base_set},
    )

    standard = pycombtop.compare_homotopy(
        projective_plane,
        sphere_wedge,
        compare_steenrod_squares=True,
        backend="python",
    )
    reordered = pycombtop.compare_homotopy(
        relabelled,
        sphere_wedge,
        compare_steenrod_squares=True,
        backend="python",
    )

    assert standard.status is pycombtop.HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT
    assert reordered.status is standard.status
    assert reordered.steenrod_profiles == standard.steenrod_profiles


def test_steenrod_comparison_limits_and_validation():
    projective_plane = _kuehnel_cp2()
    sphere_wedge = _sphere_2_wedge_sphere_4()

    limited = pycombtop.compare_homotopy(
        projective_plane,
        sphere_wedge,
        compare_steenrod_squares=True,
        max_steenrod_operation_terms=1,
        backend="python",
    )
    assert limited.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert limited.steenrod_profiles == ()
    assert "Steenrod-square comparison" in limited.reason
    assert "cup-i term budget" in (limited.diagnostic or "")

    with pytest.raises(ValueError, match="include 2"):
        pycombtop.compare_homotopy(
            projective_plane,
            sphere_wedge,
            fields=("Q",),
            compare_steenrod_squares=True,
        )
    with pytest.raises(TypeError, match="must be boolean"):
        pycombtop.compare_homotopy(
            projective_plane,
            sphere_wedge,
            compare_steenrod_squares=1,
        )
    with pytest.raises(ValueError, match="max_steenrod_matrix_entries"):
        pycombtop.compare_homotopy(
            projective_plane,
            sphere_wedge,
            max_steenrod_matrix_entries=0,
        )
    with pytest.raises(ValueError, match="max_steenrod_operation_terms"):
        pycombtop.compare_homotopy(
            projective_plane,
            sphere_wedge,
            max_steenrod_operation_terms=0,
        )


def test_matching_homology_and_steenrod_ranks_remain_inconclusive():
    projective_plane = _kuehnel_cp2()

    result = pycombtop.compare_homotopy(
        projective_plane,
        projective_plane,
        compare_steenrod_squares=True,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.is_equivalent is None
    assert result.steenrod_profiles
    assert all(source == target for _, _, source, target in result.steenrod_profiles)


def test_steenrod_matrix_entry_budget_is_inconclusive():
    projective_plane = _kuehnel_cp2()
    sphere_wedge = _sphere_2_wedge_sphere_4()

    result = pycombtop.compare_homotopy(
        projective_plane,
        sphere_wedge,
        compare_steenrod_squares=True,
        max_steenrod_matrix_entries=1,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert "Steenrod-square comparison" in result.reason
    assert "matrix-entry budget" in (result.diagnostic or "")


def test_rejected_certificate_diagnostic_survives_steenrod_inconclusive_result():
    edge = pycombtop.SimplicialComplex({0, 1}, [{0, 1}])
    target = point()
    forward = pycombtop.SimplicialMap(edge, target, {0: "p", 1: "p"})
    backward = pycombtop.SimplicialMap(target, edge, {"p": 0})
    certificate = pycombtop.simplicial_homotopy_equivalence_certificate(
        forward, backward
    )

    result = pycombtop.compare_homotopy(
        circle(),
        circle(),
        certificate=certificate,
        compare_steenrod_squares=True,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.diagnostic == (
        "The supplied homotopy-equivalence certificate did not verify."
    )


def test_integral_cohomology_detects_odd_primary_torsion_missed_by_default_fields():
    moore = _moore_space_z3()
    point_complex = point()

    ordinary = pycombtop.compare_homotopy(moore, point_complex, backend="python")
    assert ordinary.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert ordinary.field_profiles == ((2, (), ()), ("Q", (), ()))

    enriched = pycombtop.compare_homotopy(
        moore,
        point_complex,
        compare_integral_cohomology=True,
        backend="python",
    )

    assert enriched.status is pycombtop.HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT
    assert enriched.is_equivalent is False
    assert (2, 0, (3,), 0, ()) in enriched.integral_cohomology_profiles
    assert "Integral cohomology differs in degree 2" in enriched.reason


def test_matching_integral_cohomology_profiles_remain_inconclusive():
    moore = _moore_space_z3()

    result = pycombtop.compare_homotopy(
        moore,
        moore,
        compare_integral_cohomology=True,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.is_equivalent is None
    assert result.integral_cohomology_profiles
    assert all(
        profile[1] == profile[3] and profile[2] == profile[4]
        for profile in result.integral_cohomology_profiles
    )


def test_integral_cohomology_resource_limit_is_inconclusive():
    moore = _moore_space_z3()

    result = pycombtop.compare_homotopy(
        moore,
        moore,
        compare_integral_cohomology=True,
        max_integral_boundary_entries=1,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.integral_cohomology_profiles == ()
    assert "integral cohomology comparison" in result.reason
    assert "matrix-entry budget" in (result.diagnostic or "")


def test_integral_cohomology_comparison_validates_options():
    moore = _moore_space_z3()

    with pytest.raises(TypeError, match="compare_integral_cohomology must be boolean"):
        pycombtop.compare_homotopy(moore, moore, compare_integral_cohomology=1)
    with pytest.raises(ValueError, match="max_integral_boundary_entries"):
        pycombtop.compare_homotopy(moore, moore, max_integral_boundary_entries=0)


@pytest.mark.parametrize(
    ("compare_steenrod_squares", "compare_cohomology_rings"),
    [
        (True, True),
        (False, True),
        (True, False),
    ],
)
def test_integral_cohomology_combined_comparison_diagnostics(
    compare_steenrod_squares: bool,
    compare_cohomology_rings: bool,
):
    result = pycombtop.compare_homotopy(
        point(),
        point(),
        compare_steenrod_squares=compare_steenrod_squares,
        compare_cohomology_rings=compare_cohomology_rings,
        compare_integral_cohomology=True,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.is_equivalent is None
    assert result.integral_cohomology_profiles
    assert "integral cohomology" in result.reason
    assert "does not prove homotopy equivalence" in result.reason


def test_integral_resource_limit_preserves_invalid_certificate_diagnostic():
    edge = pycombtop.SimplicialComplex({0, 1}, [{0, 1}])
    target = point()
    forward = pycombtop.SimplicialMap(edge, target, {0: "p", 1: "p"})
    backward = pycombtop.SimplicialMap(target, edge, {"p": 0})
    certificate = pycombtop.simplicial_homotopy_equivalence_certificate(
        forward, backward
    )

    result = pycombtop.compare_homotopy(
        _moore_space_z3(),
        target,
        certificate=certificate,
        compare_integral_cohomology=True,
        max_integral_boundary_entries=1,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.diagnostic is not None
    assert "certificate did not verify" in result.diagnostic
    assert "matrix-entry budget" in result.diagnostic
