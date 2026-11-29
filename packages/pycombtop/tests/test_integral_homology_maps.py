"""Tests for exact induced maps on integral simplicial homology."""

import importlib
from typing import Any

import pytest

pycombtop: Any = importlib.import_module("pycombtop")

RP2_FACETS = [
    {1, 2, 3},
    {1, 2, 4},
    {1, 3, 5},
    {1, 4, 6},
    {1, 5, 6},
    {2, 3, 6},
    {2, 4, 5},
    {2, 5, 6},
    {3, 4, 5},
    {3, 4, 6},
]


def test_identity_induces_identity_on_projective_plane_torsion():
    projective_plane = pycombtop.SimplicialComplex({1, 2, 3, 4, 5, 6}, RP2_FACETS)
    identity = pycombtop.SimplicialMap(
        projective_plane,
        projective_plane,
        {vertex: vertex for vertex in projective_plane.vertex_set},
    )

    induced = pycombtop.induced_integral_homology_map(identity, 1)

    assert isinstance(induced, pycombtop.IntegralHomologyMapResult)
    assert induced.source_torsion_invariants == (2,)
    assert induced.target_torsion_invariants == (2,)
    assert induced.source_betti_number == 0
    assert induced.target_betti_number == 0
    assert induced.matrix.tolist() == [[1]]

    reduced_h0 = pycombtop.induced_integral_homology_map(identity, 0)
    assert reduced_h0.source_betti_number == 0
    assert reduced_h0.matrix.shape == (0, 0)

    ordinary_h0 = pycombtop.induced_integral_homology_map(identity, 0, reduced=False)
    assert ordinary_h0.source_betti_number == 1
    assert ordinary_h0.matrix.tolist() == [[1]]


def test_relative_interval_reflection_induces_minus_identity():
    interval = pycombtop.SimplicialComplex({0, 1}, [{0, 1}])
    boundary = pycombtop.SimplicialComplex({0, 1}, [{0}, {1}])
    reflection = pycombtop.SimplicialMap(interval, interval, {0: 1, 1: 0})

    induced = pycombtop.induced_integral_homology_map(
        reflection,
        1,
        source_relative_to=boundary,
        target_relative_to=boundary,
    )

    assert induced.source_betti_number == 1
    assert induced.source_torsion_invariants == ()
    assert induced.target_betti_number == 1
    assert induced.target_torsion_invariants == ()
    assert induced.matrix.tolist() == [[-1]]


def test_map_to_point_kills_projective_plane_torsion_in_degree_one():
    projective_plane = pycombtop.SimplicialComplex({1, 2, 3, 4, 5, 6}, RP2_FACETS)
    point = pycombtop.SimplicialComplex({"*"}, [{"*"}])
    constant = pycombtop.SimplicialMap(
        projective_plane,
        point,
        dict.fromkeys(projective_plane.vertex_set, "*"),
    )

    induced = pycombtop.induced_integral_homology_map(constant, 1)

    assert induced.source_torsion_invariants == (2,)
    assert induced.target_torsion_invariants == ()
    assert induced.matrix.shape == (0, 1)


def test_induced_integral_homology_map_validates_map_of_pairs():
    interval = pycombtop.SimplicialComplex({0, 1}, [{0, 1}])
    endpoint = pycombtop.SimplicialComplex({0, 1}, [{0}])
    other_endpoint = pycombtop.SimplicialComplex({0, 1}, [{1}])
    identity = pycombtop.SimplicialMap(interval, interval, {0: 0, 1: 1})

    with pytest.raises(ValueError, match="source relative subcomplex"):
        pycombtop.induced_integral_homology_map(
            identity,
            1,
            source_relative_to=endpoint,
        )

    with pytest.raises(ValueError, match="source relative subcomplex"):
        pycombtop.induced_integral_homology_map(
            identity,
            1,
            source_relative_to=endpoint,
            target_relative_to=other_endpoint,
        )


def test_induced_integral_homology_map_validates_arguments_and_budgets():
    point = pycombtop.SimplicialComplex({0}, [{0}])
    identity = pycombtop.SimplicialMap(point, point, {0: 0})

    with pytest.raises(TypeError, match="SimplicialMap"):
        pycombtop.induced_integral_homology_map(None, 0)
    with pytest.raises(ValueError, match="degree"):
        pycombtop.induced_integral_homology_map(identity, True)
    with pytest.raises(ValueError, match="degree"):
        pycombtop.induced_integral_homology_map(identity, -1)
    with pytest.raises(ValueError, match="max_faces"):
        pycombtop.induced_integral_homology_map(identity, 0, max_faces=0)
    with pytest.raises(ValueError, match="max_boundary_entries"):
        pycombtop.induced_integral_homology_map(identity, 0, max_boundary_entries=0)
    interval = pycombtop.SimplicialComplex({0, 1}, [{0, 1}])
    interval_identity = pycombtop.SimplicialMap(interval, interval, {0: 0, 1: 1})
    with pytest.raises(pycombtop.HomologyResourceLimit, match="face enumeration"):
        pycombtop.induced_integral_homology_map(interval_identity, 0, max_faces=1)

    triangle = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    triangle_identity = pycombtop.SimplicialMap(triangle, triangle, {0: 0, 1: 1, 2: 2})
    with pytest.raises(pycombtop.HomologyResourceLimit, match="matrix-entry budget"):
        pycombtop.induced_integral_homology_map(
            triangle_identity, 1, max_boundary_entries=1
        )

    many_points = pycombtop.SimplicialComplex(
        set(range(50)), [{vertex} for vertex in range(50)]
    )
    many_points_identity = pycombtop.SimplicialMap(
        many_points, many_points, {vertex: vertex for vertex in many_points.vertex_set}
    )
    with pytest.raises(pycombtop.HomologyResourceLimit, match="Smith transformation"):
        pycombtop.induced_integral_homology_map(
            many_points_identity, 0, max_boundary_entries=1_000
        )


def _assert_matrices_agree_as_abelian_group_maps(actual, expected, torsion):
    """Compare homomorphism matrices, reducing torsion target rows modulo orders."""
    assert actual.shape == expected.shape
    for row in range(actual.rows):
        if row < len(torsion):
            order = torsion[row]
            assert all(
                (int(actual[row, column]) - int(expected[row, column])) % order == 0
                for column in range(actual.cols)
            )
        else:
            assert actual[row, :] == expected[row, :]


def test_integral_homology_maps_are_functorial_with_torsion():
    projective_plane = pycombtop.projective_plane_complex()
    shifted_facets = [
        {vertex + 6 for vertex in facet} for facet in projective_plane.facet_set
    ]
    double = pycombtop.SimplicialComplex(
        range(12), [*projective_plane.facet_set, *shifted_facets]
    )

    include_first = pycombtop.SimplicialMap(
        projective_plane, double, {vertex: vertex for vertex in range(6)}
    )
    fold = pycombtop.SimplicialMap(
        double, projective_plane, {vertex: vertex % 6 for vertex in range(12)}
    )
    composite = pycombtop.SimplicialMap(
        projective_plane,
        projective_plane,
        {vertex: fold(include_first(vertex)) for vertex in range(6)},
    )

    include_map = pycombtop.induced_integral_homology_map(
        include_first, 1, source_vertex_order=range(6), target_vertex_order=range(12)
    )
    fold_map = pycombtop.induced_integral_homology_map(
        fold, 1, source_vertex_order=range(12), target_vertex_order=range(6)
    )
    composite_map = pycombtop.induced_integral_homology_map(
        composite, 1, source_vertex_order=range(6), target_vertex_order=range(6)
    )

    assert include_map.source_torsion_invariants == (2,)
    assert include_map.target_torsion_invariants == (2, 2)
    assert fold_map.source_torsion_invariants == (2, 2)
    assert fold_map.target_torsion_invariants == (2,)
    identity = pycombtop.SimplicialMap(
        projective_plane,
        projective_plane,
        {vertex: vertex for vertex in range(6)},
    )
    identity_map = pycombtop.induced_integral_homology_map(
        identity, 1, source_vertex_order=range(6), target_vertex_order=range(6)
    )
    assert composite_map.matrix == identity_map.matrix

    _assert_matrices_agree_as_abelian_group_maps(
        fold_map.matrix * include_map.matrix,
        composite_map.matrix,
        composite_map.target_torsion_invariants,
    )
