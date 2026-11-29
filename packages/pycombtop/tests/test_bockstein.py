"""Tests for primary Bockstein operations on simplicial cohomology."""

from __future__ import annotations

import importlib
from typing import Any

import pytest
import sympy

pycombtop: Any = importlib.import_module("pycombtop")


def _moore_space_z3() -> Any:
    """Triangulate the mapping cone of the degree-three map S^1 -> S^1."""
    facets = []
    for index in range(9):
        current = 9 + index % 3
        following = 9 + (index + 1) % 3
        facets.append({index, (index + 1) % 9, following})
        facets.append({index, current, following})
    for index in range(3):
        current = 9 + index
        following = 9 + (index + 1) % 3
        facets.append({12, current, following})
    return pycombtop.SimplicialComplex(set(range(13)), facets)


def _multiply(
    ring: Any,
    left_degree: int,
    left: tuple[int, ...],
    right_degree: int,
    right: tuple[int, ...],
) -> tuple[int, ...]:
    """Multiply cohomology coordinate vectors over the ring's field."""
    right_dimension = ring.cohomology.betti_number(right_degree)
    tensor = [
        left[i] * right[j] for i in range(len(left)) for j in range(right_dimension)
    ]
    product = ring.cup_product_matrix(left_degree, right_degree) * sympy.Matrix(tensor)
    return tuple(int(value) % ring.cohomology.field for value in product)


def _apply(operation: Any, degree: int, vector: tuple[int, ...]) -> tuple[int, ...]:
    """Apply the Bockstein matrix to a cohomology coordinate vector."""
    result = operation.bockstein_matrix(degree) * sympy.Matrix(vector)
    return tuple(int(value) % operation.field for value in result)


def test_projective_plane_bockstein_is_nonzero_and_equals_sq1():
    projective_plane = pycombtop.projective_plane_complex()
    bockstein = pycombtop.simplicial_bockstein(projective_plane, reduced=False)
    squares = pycombtop.simplicial_steenrod_squares(projective_plane, reduced=False)

    assert bockstein.field == 2
    assert bockstein.reduced is False
    assert bockstein.betti_numbers == (1, 1, 1)
    assert bockstein.bockstein_matrix(0) == sympy.zeros(1, 1)
    assert bockstein.bockstein_matrix(1) == sympy.Matrix([[1]])
    assert bockstein.bockstein_matrix(1) == squares.square_matrix(1, 1)
    assert bockstein.bockstein_matrix(2).shape == (0, 1)


def test_klein_bottle_bockstein_detects_integral_two_torsion():
    klein = pycombtop.klein_bottle_complex()
    bockstein = pycombtop.simplicial_bockstein(klein, reduced=False)

    assert bockstein.betti_numbers == (1, 2, 1)
    assert bockstein.bockstein_matrix(1).shape == (1, 2)
    assert bockstein.bockstein_matrix(1).rank() == 1
    assert bockstein.bockstein_matrix(0) == sympy.zeros(2, 1)



def test_odd_primary_bockstein_detects_three_torsion():
    moore_space = _moore_space_z3()
    integral = pycombtop.integral_simplicial_cohomology(
        moore_space, reduced=False
    )
    bockstein = pycombtop.simplicial_bockstein(
        moore_space, prime=3, reduced=False
    )

    assert integral.betti_numbers == (1, 0, 0)
    assert integral.torsion_invariants == ((), (), (3,))
    assert bockstein.betti_numbers == (1, 1, 1)
    assert bockstein.bockstein_matrix(1) == sympy.Matrix([[1]])


def test_bockstein_vanishes_on_torus_for_two_and_three():
    torus = pycombtop.torus_complex()

    for prime in (2, 3):
        bockstein = pycombtop.simplicial_bockstein(torus, prime=prime, reduced=False)
        assert bockstein.betti_numbers == (1, 2, 1)
        for degree in range(len(bockstein.betti_numbers)):
            assert bockstein.bockstein_matrix(degree) == sympy.zeros(
                bockstein.betti_numbers[degree + 1]
                if degree + 1 < len(bockstein.betti_numbers)
                else 0,
                bockstein.betti_numbers[degree],
            )


def test_bockstein_supports_relative_and_reduced_cohomology():
    projective_plane = pycombtop.projective_plane_complex()
    vertex = next(iter(projective_plane.vertex_set))
    point = pycombtop.SimplicialComplex({vertex}, [{vertex}])

    reduced = pycombtop.simplicial_bockstein(projective_plane)
    relative = pycombtop.simplicial_bockstein(projective_plane, relative_to=point)

    assert reduced.reduced is True
    assert reduced.betti_numbers == (0, 1, 1)
    assert reduced.bockstein_matrix(1) == sympy.Matrix([[1]])
    assert relative.relative is True
    assert relative.betti_numbers == (0, 1, 1)
    assert relative.bockstein_matrix(1) == sympy.Matrix([[1]])


def test_bockstein_squares_to_zero_in_all_degrees():
    for complex_ in (
        pycombtop.projective_plane_complex(),
        pycombtop.klein_bottle_complex(),
        pycombtop.torus_complex(),
    ):
        result = pycombtop.simplicial_bockstein(complex_, reduced=False)
        for degree in range(len(result.bockstein_matrices) - 1):
            composite = result.bockstein_matrix(degree + 1) * result.bockstein_matrix(
                degree
            )
            assert all(int(value) % result.field == 0 for value in composite)


def test_mod_two_bockstein_is_a_derivation_of_the_cup_product():
    projective_plane = pycombtop.projective_plane_complex()
    operation = pycombtop.simplicial_bockstein(projective_plane, reduced=False)
    ring = pycombtop.simplicial_cohomology_ring(projective_plane, field=2)
    dimensions = ring.betti_numbers

    for p, p_dimension in enumerate(dimensions):
        for q, q_dimension in enumerate(dimensions):
            if p + q > ring.cohomology.max_dimension:
                continue
            for i in range(p_dimension):
                left = tuple(int(index == i) for index in range(p_dimension))
                for j in range(q_dimension):
                    right = tuple(int(index == j) for index in range(q_dimension))
                    beta_product = _apply(
                        operation, p + q, _multiply(ring, p, left, q, right)
                    )
                    first = _multiply(ring, p + 1, _apply(operation, p, left), q, right)
                    second = _multiply(
                        ring, p, left, q + 1, _apply(operation, q, right)
                    )
                    expected = tuple(
                        (first[index] + second[index]) % 2
                        for index in range(len(beta_product))
                    )
                    assert beta_product == expected


def test_bockstein_is_invariant_under_vertex_ordering():
    projective_plane = pycombtop.projective_plane_complex()
    standard = pycombtop.simplicial_bockstein(projective_plane, reduced=False)
    reordered = pycombtop.simplicial_bockstein(
        projective_plane,
        reduced=False,
        vertex_order=tuple(reversed(sorted(projective_plane.vertex_set))),
    )

    assert standard.betti_numbers == reordered.betti_numbers
    for degree in range(len(standard.bockstein_matrices)):
        assert standard.bockstein_matrix(degree) == reordered.bockstein_matrix(degree)


def test_bockstein_empty_complex_and_matrix_access_validation():
    empty = pycombtop.SimplicialComplex(set(), [])
    result = pycombtop.simplicial_bockstein(empty)

    assert result.betti_numbers == ()
    assert result.bockstein_matrices == ()
    assert result.bockstein_matrix(0).shape == (0, 0)
    with pytest.raises(ValueError, match="degree"):
        result.bockstein_matrix(-1)
    with pytest.raises(ValueError, match="degree"):
        result.bockstein_matrix(True)


def test_bockstein_validates_inputs_and_resource_budgets():
    klein = pycombtop.klein_bottle_complex()
    projective_plane = pycombtop.projective_plane_complex()
    unrelated = pycombtop.SimplicialComplex({20, 21}, [{20, 21}])

    for invalid_prime in (0, 1, 4, True, "Q"):
        with pytest.raises(ValueError):
            pycombtop.simplicial_bockstein(klein, prime=invalid_prime)
    with pytest.raises(TypeError, match="complex_"):
        pycombtop.simplicial_bockstein([{0, 1}])
    with pytest.raises(TypeError, match="relative_to"):
        pycombtop.simplicial_bockstein(klein, relative_to=[])
    with pytest.raises(ValueError, match="subcomplex"):
        pycombtop.simplicial_bockstein(klein, relative_to=unrelated)
    with pytest.raises(TypeError, match="reduced"):
        pycombtop.simplicial_bockstein(klein, reduced=1)
    with pytest.raises(ValueError, match="vertex_order"):
        pycombtop.simplicial_bockstein(klein, vertex_order=[0, 1])
    with pytest.raises(ValueError, match="max_faces"):
        pycombtop.simplicial_bockstein(klein, max_faces=0)
    with pytest.raises(ValueError, match="max_matrix_entries"):
        pycombtop.simplicial_bockstein(klein, max_matrix_entries=0)
    with pytest.raises(ValueError, match="max_boundary_entries"):
        pycombtop.simplicial_bockstein(klein, max_boundary_entries=0)
    with pytest.raises(ValueError, match="max_operation_terms"):
        pycombtop.simplicial_bockstein(klein, max_operation_terms=0)
    with pytest.raises(pycombtop.HomologyResourceLimit, match="face"):
        pycombtop.simplicial_bockstein(klein, max_faces=2)
    with pytest.raises(pycombtop.HomologyResourceLimit, match="matrix-entry"):
        pycombtop.simplicial_bockstein(klein, max_matrix_entries=1)
    with pytest.raises(pycombtop.HomologyResourceLimit, match="coboundary"):
        pycombtop.simplicial_bockstein(projective_plane, max_boundary_entries=1)
    with pytest.raises(pycombtop.HomologyResourceLimit, match="operation-term"):
        pycombtop.simplicial_bockstein(projective_plane, max_operation_terms=1)
