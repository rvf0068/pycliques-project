"""Tests for Alexander--Whitney products on simplicial cohomology."""

from __future__ import annotations

import importlib
from typing import Any

import pytest
import sympy

pycombtop: Any = importlib.import_module("pycombtop")


def _multiply(
    ring: Any,
    left_degree: int,
    left: tuple[Any, ...],
    right_degree: int,
    right: tuple[Any, ...],
) -> tuple[Any, ...]:
    """Multiply arbitrary basis-coordinate vectors using a ring matrix."""
    right_dimension = ring.cohomology.betti_number(right_degree)
    tensor_coordinates = [
        left[i] * right[j]
        for i in range(len(left))
        for j in range(right_dimension)
    ]
    product = ring.cup_product_matrix(left_degree, right_degree) * sympy.Matrix(
        tensor_coordinates
    )
    return tuple(product)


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


def test_associativity_and_unit_on_a_disconnected_complex():
    complex_ = pycombtop.SimplicialComplex(
        {0, 1, 2, 3},
        [{0, 1}, {1, 2}, {0, 2}, {3}],
    )
    ring = pycombtop.simplicial_cohomology_ring(complex_, field="Q")

    assert ring.betti_numbers == (2, 1)
    assert ring.unit_coordinates is not None
    for degree, dimension in enumerate(ring.betti_numbers):
        for basis_index in range(dimension):
            basis_vector = tuple(
                1 if index == basis_index else 0 for index in range(dimension)
            )
            assert _multiply(ring, 0, ring.unit_coordinates, degree, basis_vector) == (
                basis_vector
            )
            assert _multiply(ring, degree, basis_vector, 0, ring.unit_coordinates) == (
                basis_vector
            )

    for left_degree, left_dimension in enumerate(ring.betti_numbers):
        for middle_degree, middle_dimension in enumerate(ring.betti_numbers):
            for right_degree, right_dimension in enumerate(ring.betti_numbers):
                if left_degree + middle_degree + right_degree > ring.max_dimension:
                    continue
                for left_index in range(left_dimension):
                    left = tuple(
                        1 if index == left_index else 0
                        for index in range(left_dimension)
                    )
                    for middle_index in range(middle_dimension):
                        middle = tuple(
                            1 if index == middle_index else 0
                            for index in range(middle_dimension)
                        )
                        for right_index in range(right_dimension):
                            right = tuple(
                                1 if index == right_index else 0
                                for index in range(right_dimension)
                            )
                            left_product = _multiply(
                                ring, left_degree, left, middle_degree, middle
                            )
                            left_associated = _multiply(
                                ring,
                                left_degree + middle_degree,
                                left_product,
                                right_degree,
                                right,
                            )
                            right_product = _multiply(
                                ring, middle_degree, middle, right_degree, right
                            )
                            right_associated = _multiply(
                                ring,
                                left_degree,
                                left,
                                middle_degree + right_degree,
                                right_product,
                            )
                            assert left_associated == right_associated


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
