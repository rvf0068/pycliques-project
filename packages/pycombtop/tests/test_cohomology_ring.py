"""Tests for Alexander--Whitney products on simplicial cohomology."""

from __future__ import annotations

import importlib
from typing import Any

import pytest

pycombtop: Any = importlib.import_module("pycombtop")


def test_circle_cohomology_ring_has_a_unit_and_zero_generator_square():
    circle = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}])

    for field in (2, 3, "Q"):
        ring = pycombtop.simplicial_cohomology_ring(circle, field=field)

        assert ring.betti_numbers == (1, 1)
        assert ring.cohomology.reduced is False
        assert ring.unit_coordinates == (1,)
        assert ring.cup_product(0, 0, 1, 0) == (1,)
        assert ring.cup_product(1, 0, 0, 0) == (1,)
        assert ring.cup_product(1, 0, 1, 0) == ()
        assert ring.cup_product_matrix(1, 1).shape == (0, 1)
        assert ring.field == field


def test_projective_plane_square_detects_the_mod_two_cohomology_ring():
    projective_plane = pycombtop.projective_plane_complex()

    ring = pycombtop.simplicial_cohomology_ring(projective_plane, field=2)

    assert ring.betti_numbers == (1, 1, 1)
    assert ring.cup_product_matrix(1, 1).shape == (1, 1)
    assert ring.cup_product(1, 0, 1, 0) == (1,)
    assert ring.unit_coordinates == (1,)


def test_torus_products_are_graded_commutative_over_the_rationals():
    torus = pycombtop.torus_complex()
    ring = pycombtop.simplicial_cohomology_ring(torus, field="Q")

    assert ring.betti_numbers == (1, 2, 1)
    assert ring.cup_product_matrix(1, 1).shape == (1, 4)
    assert ring.cup_product_matrix(1, 1).rank() == 1
    for left_index in range(2):
        for right_index in range(2):
            product = ring.cup_product(1, left_index, 1, right_index)
            reverse = ring.cup_product(1, right_index, 1, left_index)
            assert product == tuple(-coefficient for coefficient in reverse)
        assert ring.cup_product(1, left_index, 1, left_index) == (0,)


def test_relative_cup_product_is_defined_on_the_quotient_cochains():
    projective_plane = pycombtop.projective_plane_complex()
    point_vertex = next(iter(projective_plane.vertex_set))
    point = pycombtop.SimplicialComplex({point_vertex}, [{point_vertex}])

    ring = pycombtop.simplicial_cohomology_ring(
        projective_plane, field=2, relative_to=point
    )

    assert ring.betti_numbers == (0, 1, 1)
    assert ring.unit_coordinates is None
    assert ring.cup_product(1, 0, 1, 0) == (1,)


def test_cohomology_ring_respects_an_explicit_vertex_order():
    projective_plane = pycombtop.projective_plane_complex()
    order = list(reversed(sorted(projective_plane.vertex_set)))

    ring = pycombtop.simplicial_cohomology_ring(
        projective_plane, field=2, vertex_order=order
    )

    assert ring.betti_numbers == (1, 1, 1)
    assert ring.cup_product(1, 0, 1, 0) == (1,)


def test_empty_complex_has_no_cohomology_ring_basis_or_unit():
    empty = pycombtop.SimplicialComplex(set(), [])

    ring = pycombtop.simplicial_cohomology_ring(empty)

    assert ring.betti_numbers == ()
    assert ring.cup_product_matrices == ()
    assert ring.unit_coordinates is None
    assert ring.max_dimension == -1


def test_cohomology_ring_result_validates_degrees_and_basis_indices():
    circle = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}])
    ring = pycombtop.simplicial_cohomology_ring(circle)

    assert ring.cup_product_matrix(5, 0).shape == (0, 0)
    with pytest.raises(ValueError, match="left_degree"):
        ring.cup_product_matrix(-1, 0)
    with pytest.raises(ValueError, match="right_degree"):
        ring.cup_product_matrix(0, 1.0)
    with pytest.raises(IndexError, match="left_index"):
        ring.cup_product(1, 1, 0, 0)
    with pytest.raises(IndexError, match="right_index"):
        ring.cup_product(0, 0, 1, 1)
    with pytest.raises(ValueError, match="basis indices"):
        ring.cup_product(0, True, 1, 0)


def test_cohomology_ring_validates_inputs_and_reuses_face_budget():
    triangle = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    circle = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}])
    unrelated = pycombtop.SimplicialComplex({0, 1, 3}, [{0, 1, 3}])

    with pytest.raises(pycombtop.HomologyResourceLimit):
        pycombtop.simplicial_cohomology_ring(triangle, max_faces=6)
    with pytest.raises(pycombtop.HomologyResourceLimit, match="matrix-entry"):
        pycombtop.simplicial_cohomology_ring(circle, max_product_entries=2)
    assert pycombtop.simplicial_cohomology_ring(
        circle, max_product_entries=3
    ).betti_numbers == (1, 1)
    with pytest.raises(TypeError, match="complex_"):
        pycombtop.simplicial_cohomology_ring([{0, 1}])
    with pytest.raises(TypeError, match="relative_to"):
        pycombtop.simplicial_cohomology_ring(triangle, relative_to=[])
    with pytest.raises(ValueError, match="subcomplex"):
        pycombtop.simplicial_cohomology_ring(triangle, relative_to=unrelated)
    with pytest.raises(ValueError, match="prime"):
        pycombtop.simplicial_cohomology_ring(triangle, field=4)
    with pytest.raises(ValueError, match="vertex_order"):
        pycombtop.simplicial_cohomology_ring(triangle, vertex_order=[0, 1])
    with pytest.raises(ValueError, match="max_faces"):
        pycombtop.simplicial_cohomology_ring(triangle, max_faces=0)
    with pytest.raises(ValueError, match="max_product_entries"):
        pycombtop.simplicial_cohomology_ring(triangle, max_product_entries=0)
