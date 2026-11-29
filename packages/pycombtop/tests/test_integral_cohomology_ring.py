"""Tests for exact integral Alexander--Whitney cohomology products."""

from __future__ import annotations

import importlib
from typing import Any

import pytest
import sympy

pycombtop: Any = importlib.import_module("pycombtop")


def _multiply(
    ring: Any,
    left_degree: int,
    left: tuple[int, ...],
    right_degree: int,
    right: tuple[int, ...],
) -> tuple[int, ...]:
    """Multiply arbitrary Smith-basis coordinate vectors."""
    right_count = len(ring.cohomology.cocycle_basis(right_degree))
    tensor_coordinates = [
        left[i] * right[j] for i in range(len(left)) for j in range(right_count)
    ]
    result = ring.cup_product_matrix(left_degree, right_degree) * sympy.Matrix(
        tensor_coordinates
    )
    return tuple(int(value) for value in result)


def test_circle_integral_cohomology_ring_has_unit_and_zero_square():
    circle = pycombtop.SimplicialComplex(
        {0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}]
    )

    ring = pycombtop.simplicial_integral_cohomology_ring(circle)

    assert ring.betti_numbers == (1, 1)
    assert ring.torsion_invariants == ((), ())
    assert ring.unit_coordinates is not None
    assert abs(ring.unit_coordinates[0]) == 1
    assert ring.cup_product(0, 0, 1, 0)[0] * ring.unit_coordinates[0] == 1
    assert ring.cup_product(1, 0, 0, 0)[0] * ring.unit_coordinates[0] == 1
    assert ring.cup_product(1, 0, 1, 0) == ()
    assert ring.cup_product_matrix(1, 1).shape == (0, 1)


def test_projective_plane_integral_torsion_is_preserved_by_unit():
    projective_plane = pycombtop.projective_plane_complex()

    ring = pycombtop.simplicial_integral_cohomology_ring(projective_plane)

    assert ring.betti_numbers == (1, 0, 0)
    assert ring.torsion_invariants == ((), (), (2,))
    assert ring.cohomology.cocycle_basis(2)[0].order == 2
    assert ring.unit_coordinates is not None
    assert abs(ring.unit_coordinates[0]) == 1
    assert ring.cup_product(0, 0, 2, 0)[0] * ring.unit_coordinates[0] == 1
    assert ring.cup_product(2, 0, 0, 0)[0] * ring.unit_coordinates[0] == 1
    assert ring.cup_product_matrix(2, 2).shape == (0, 1)


def test_torus_integral_intersection_pairing_is_unimodular_and_skew():
    torus = pycombtop.torus_complex()

    ring = pycombtop.simplicial_integral_cohomology_ring(torus)

    assert ring.betti_numbers == (1, 2, 1)
    assert ring.torsion_invariants == ((), (), ())
    pairing = ring.cup_product_matrix(1, 1)
    assert pairing.shape == (1, 4)
    assert pairing[0, 0] == pairing[0, 3] == 0
    assert pairing[0, 1] == -pairing[0, 2]
    assert abs(int(pairing[0, 1])) == 1
    for index in range(2):
        assert ring.cup_product(1, index, 1, index) == (0,)


def test_relative_integral_product_uses_quotient_cochains():
    torus = pycombtop.torus_complex()
    vertex = next(iter(torus.vertex_set))
    point = pycombtop.SimplicialComplex({vertex}, [{vertex}])

    ring = pycombtop.simplicial_integral_cohomology_ring(
        torus, relative_to=point
    )

    assert ring.betti_numbers == (0, 2, 1)
    assert ring.unit_coordinates is None
    assert ring.cup_product_matrix(1, 1).shape == (1, 4)
    assert abs(int(ring.cup_product_matrix(1, 1)[0, 1])) == 1


def test_unit_and_associativity_on_a_disconnected_complex():
    complex_ = pycombtop.SimplicialComplex(
        {0, 1, 2, 3},
        [{0, 1}, {1, 2}, {0, 2}, {3}],
    )
    ring = pycombtop.simplicial_integral_cohomology_ring(complex_)

    assert ring.betti_numbers == (2, 1)
    assert ring.unit_coordinates is not None
    dimensions = [
        len(ring.cohomology.cocycle_basis(degree))
        for degree in range(ring.max_dimension + 1)
    ]
    for degree, dimension in enumerate(dimensions):
        for basis_index in range(dimension):
            basis_vector = tuple(
                1 if index == basis_index else 0 for index in range(dimension)
            )
            assert _multiply(
                ring, 0, ring.unit_coordinates, degree, basis_vector
            ) == basis_vector
            assert _multiply(
                ring, degree, basis_vector, 0, ring.unit_coordinates
            ) == basis_vector

    for p, p_dimension in enumerate(dimensions):
        for q, q_dimension in enumerate(dimensions):
            for r, r_dimension in enumerate(dimensions):
                if p + q + r > ring.max_dimension:
                    continue
                for i in range(p_dimension):
                    left = tuple(int(j == i) for j in range(p_dimension))
                    for j in range(q_dimension):
                        middle = tuple(int(k == j) for k in range(q_dimension))
                        for k in range(r_dimension):
                            right = tuple(int(m == k) for m in range(r_dimension))
                            first = _multiply(ring, p, left, q, middle)
                            lhs = _multiply(ring, p + q, first, r, right)
                            second = _multiply(ring, q, middle, r, right)
                            rhs = _multiply(ring, p, left, q + r, second)
                            assert lhs == rhs


def test_integral_ring_is_invariant_under_a_changed_vertex_order():
    torus = pycombtop.torus_complex()
    order = tuple(reversed(sorted(torus.vertex_set)))

    ring = pycombtop.simplicial_integral_cohomology_ring(
        torus, vertex_order=order
    )

    assert ring.betti_numbers == (1, 2, 1)
    pairing = ring.cup_product_matrix(1, 1)
    assert pairing.shape == (1, 4)
    assert abs(int(pairing[0, 1])) == 1
    assert pairing[0, 1] == -pairing[0, 2]


def test_empty_complex_has_no_integral_cohomology_ring_or_unit():
    empty = pycombtop.SimplicialComplex(set(), [])

    ring = pycombtop.simplicial_integral_cohomology_ring(empty)

    assert ring.betti_numbers == ()
    assert ring.cup_product_matrices == ()
    assert ring.unit_coordinates is None
    assert ring.max_dimension == -1


def test_integral_ring_result_validates_degrees_and_indices():
    circle = pycombtop.SimplicialComplex(
        {0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}]
    )
    ring = pycombtop.simplicial_integral_cohomology_ring(circle)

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


def test_integral_ring_validates_inputs_and_resource_budgets():
    triangle = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    circle = pycombtop.SimplicialComplex(
        {0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}]
    )
    unrelated = pycombtop.SimplicialComplex({0, 1, 3}, [{0, 1, 3}])

    with pytest.raises(pycombtop.HomologyResourceLimit):
        pycombtop.simplicial_integral_cohomology_ring(triangle, max_faces=6)
    with pytest.raises(pycombtop.HomologyResourceLimit, match="matrix-entry"):
        pycombtop.simplicial_integral_cohomology_ring(
            circle, max_product_entries=2
        )
    assert pycombtop.simplicial_integral_cohomology_ring(
        circle, max_product_entries=3
    ).betti_numbers == (1, 1)
    with pytest.raises(pycombtop.HomologyResourceLimit):
        pycombtop.simplicial_integral_cohomology_ring(
            circle, max_boundary_entries=1
        )
    with pytest.raises(TypeError, match="complex_"):
        pycombtop.simplicial_integral_cohomology_ring([{0, 1}])
    with pytest.raises(TypeError, match="relative_to"):
        pycombtop.simplicial_integral_cohomology_ring(circle, relative_to=[])
    with pytest.raises(ValueError, match="subcomplex"):
        pycombtop.simplicial_integral_cohomology_ring(
            triangle, relative_to=unrelated
        )
    with pytest.raises(ValueError, match="vertex_order"):
        pycombtop.simplicial_integral_cohomology_ring(
            triangle, vertex_order=[0, 1]
        )
    with pytest.raises(ValueError, match="max_faces"):
        pycombtop.simplicial_integral_cohomology_ring(triangle, max_faces=0)
    with pytest.raises(ValueError, match="max_product_entries"):
        pycombtop.simplicial_integral_cohomology_ring(
            triangle, max_product_entries=0
        )
    with pytest.raises(ValueError, match="max_boundary_entries"):
        pycombtop.simplicial_integral_cohomology_ring(
            triangle, max_boundary_entries=0
        )
