"""Tests for exact induced maps on integral simplicial homology."""

import pytest

from pycombtop import (
    HomologyResourceLimit,
    IntegralHomologyMapResult,
    SimplicialComplex,
    SimplicialMap,
    induced_integral_homology_map,
)
from sympy import Matrix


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
    projective_plane = SimplicialComplex({1, 2, 3, 4, 5, 6}, RP2_FACETS)
    identity = SimplicialMap(
        projective_plane,
        projective_plane,
        {vertex: vertex for vertex in projective_plane.vertex_set},
    )

    induced = induced_integral_homology_map(identity, 1)

    assert isinstance(induced, IntegralHomologyMapResult)
    assert induced.source_torsion_invariants == (2,)
    assert induced.target_torsion_invariants == (2,)
    assert induced.source_betti_number == 0
    assert induced.target_betti_number == 0
    assert induced.matrix == Matrix([[1]])


def test_relative_interval_reflection_induces_minus_identity():
    interval = SimplicialComplex({0, 1}, [{0, 1}])
    boundary = SimplicialComplex({0, 1}, [{0}, {1}])
    reflection = SimplicialMap(interval, interval, {0: 1, 1: 0})

    induced = induced_integral_homology_map(
        reflection,
        1,
        source_relative_to=boundary,
        target_relative_to=boundary,
    )

    assert induced.source_betti_number == 1
    assert induced.source_torsion_invariants == ()
    assert induced.target_betti_number == 1
    assert induced.target_torsion_invariants == ()
    assert induced.matrix == Matrix([[-1]])


def test_map_to_point_kills_projective_plane_torsion_in_degree_one():
    projective_plane = SimplicialComplex({1, 2, 3, 4, 5, 6}, RP2_FACETS)
    point = SimplicialComplex({"*"}, [{"*"}])
    constant = SimplicialMap(
        projective_plane,
        point,
        dict.fromkeys(projective_plane.vertex_set, "*"),
    )

    induced = induced_integral_homology_map(constant, 1)

    assert induced.source_torsion_invariants == (2,)
    assert induced.target_torsion_invariants == ()
    assert induced.matrix.shape == (0, 1)


def test_induced_integral_homology_map_validates_map_of_pairs():
    interval = SimplicialComplex({0, 1}, [{0, 1}])
    endpoint = SimplicialComplex({0, 1}, [{0}])
    other_endpoint = SimplicialComplex({0, 1}, [{1}])
    identity = SimplicialMap(interval, interval, {0: 0, 1: 1})

    with pytest.raises(ValueError, match="source relative subcomplex"):
        induced_integral_homology_map(
            identity,
            1,
            source_relative_to=endpoint,
        )

    with pytest.raises(ValueError, match="source relative subcomplex"):
        induced_integral_homology_map(
            identity,
            1,
            source_relative_to=endpoint,
            target_relative_to=other_endpoint,
        )


def test_induced_integral_homology_map_validates_arguments_and_budgets():
    point = SimplicialComplex({0}, [{0}])
    identity = SimplicialMap(point, point, {0: 0})

    with pytest.raises(TypeError, match="SimplicialMap"):
        induced_integral_homology_map(None, 0)
    with pytest.raises(ValueError, match="degree"):
        induced_integral_homology_map(identity, True)
    with pytest.raises(ValueError, match="degree"):
        induced_integral_homology_map(identity, -1)
    with pytest.raises(ValueError, match="max_faces"):
        induced_integral_homology_map(identity, 0, max_faces=0)
    with pytest.raises(ValueError, match="max_boundary_entries"):
        induced_integral_homology_map(identity, 0, max_boundary_entries=0)
    interval = SimplicialComplex({0, 1}, [{0, 1}])
    interval_identity = SimplicialMap(interval, interval, {0: 0, 1: 1})
    with pytest.raises(HomologyResourceLimit, match="face enumeration"):
        induced_integral_homology_map(interval_identity, 0, max_faces=1)

    triangle = SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    triangle_identity = SimplicialMap(triangle, triangle, {0: 0, 1: 1, 2: 2})
    with pytest.raises(HomologyResourceLimit, match="matrix-entry budget"):
        induced_integral_homology_map(
            triangle_identity, 1, max_boundary_entries=1
        )
