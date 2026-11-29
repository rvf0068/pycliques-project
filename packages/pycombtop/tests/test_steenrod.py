"""Tests for simplicial mod-2 Steenrod squares."""

from __future__ import annotations

import importlib
from typing import Any

import pytest
import sympy

pycombtop: Any = importlib.import_module("pycombtop")


def _kuehnel_cp2_facets() -> list[set[int]]:
    """Build Kühnel's nine-vertex triangulation of the complex projective plane.

    Use the affine plane over GF(3), with the three vertical lines as the
    distinguished parallel class. The facets are unions of intersecting
    nonvertical lines and the nine prescribed pairs of distinguished lines.
    """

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
    return facets


def test_projective_plane_has_nonzero_degree_one_square():
    projective_plane = pycombtop.projective_plane_complex()
    squares = pycombtop.simplicial_steenrod_squares(projective_plane, reduced=False)
    ring = pycombtop.simplicial_cohomology_ring(projective_plane, field=2)

    assert squares.field == 2
    assert squares.reduced is False
    assert squares.betti_numbers == (1, 1, 1)
    assert squares.square_matrix(0, 0) == sympy.eye(1)
    assert squares.square_matrix(1, 0) == sympy.eye(1)
    assert squares.square_matrix(1, 1).shape == (1, 1)
    assert squares.square_matrix(1, 1) == sympy.Matrix([[1]])
    assert tuple(squares.square_matrix(1, 1)[:, 0]) == ring.cup_product(1, 0, 1, 0)


def test_kuehnel_projective_plane_has_nonzero_sq2_in_degree_two():
    facets = _kuehnel_cp2_facets()
    assert len(facets) == 36
    projective_plane = pycombtop.SimplicialComplex(set(range(9)), facets)

    squares = pycombtop.simplicial_steenrod_squares(projective_plane, reduced=False)
    ring = pycombtop.simplicial_cohomology_ring(projective_plane, field=2)

    assert squares.betti_numbers == (1, 0, 1, 0, 1)
    assert squares.square_matrix(2, 0) == sympy.eye(1)
    assert squares.square_matrix(2, 1).shape == (0, 1)
    assert squares.square_matrix(2, 2) == sympy.Matrix([[1]])
    assert tuple(squares.square_matrix(2, 2)[:, 0]) == ring.cup_product(2, 0, 2, 0)


def test_steenrod_squares_support_reduced_and_relative_cohomology():
    projective_plane = pycombtop.projective_plane_complex()
    vertex = next(iter(projective_plane.vertex_set))
    point = pycombtop.SimplicialComplex({vertex}, [{vertex}])

    reduced = pycombtop.simplicial_steenrod_squares(projective_plane)
    relative = pycombtop.simplicial_steenrod_squares(
        projective_plane, relative_to=point
    )

    assert reduced.reduced is True
    assert reduced.betti_numbers == (0, 1, 1)
    assert reduced.square_matrix(1, 1) == sympy.Matrix([[1]])
    assert relative.relative is True
    assert relative.betti_numbers == (0, 1, 1)
    assert relative.square_matrix(1, 1) == sympy.Matrix([[1]])


def test_cp2_top_square_agrees_in_reduced_and_relative_cohomology():
    projective_plane = pycombtop.SimplicialComplex(
        set(range(9)), _kuehnel_cp2_facets()
    )
    vertex = next(iter(projective_plane.vertex_set))
    point = pycombtop.SimplicialComplex({vertex}, [{vertex}])

    reduced = pycombtop.simplicial_steenrod_squares(projective_plane)
    relative = pycombtop.simplicial_steenrod_squares(
        projective_plane, relative_to=point
    )
    relative_ring = pycombtop.simplicial_cohomology_ring(
        projective_plane, field=2, relative_to=point
    )

    assert reduced.reduced is True
    assert reduced.relative is False
    assert reduced.betti_numbers == (0, 0, 1, 0, 1)
    assert reduced.square_matrix(2, 2) == sympy.Matrix([[1]])

    assert relative.reduced is True
    assert relative.relative is True
    assert relative.betti_numbers == (0, 0, 1, 0, 1)
    assert relative.square_matrix(2, 2) == sympy.Matrix([[1]])
    assert tuple(relative.square_matrix(2, 2)[:, 0]) == (
        relative_ring.cup_product(2, 0, 2, 0)
    )


def test_positive_squares_vanish_on_torus_degree_one_classes():
    torus = pycombtop.torus_complex()
    squares = pycombtop.simplicial_steenrod_squares(torus, reduced=False)

    assert squares.betti_numbers == (1, 2, 1)
    assert squares.square_matrix(1, 0) == sympy.eye(2)
    assert squares.square_matrix(1, 1) == sympy.zeros(1, 2)
    assert squares.square_matrix(0, 1) == sympy.zeros(2, 1)


def test_steenrod_squares_are_invariant_under_vertex_reordering():
    projective_plane = pycombtop.SimplicialComplex(set(range(9)), _kuehnel_cp2_facets())
    standard = pycombtop.simplicial_steenrod_squares(projective_plane, reduced=False)
    reversed_order = pycombtop.simplicial_steenrod_squares(
        projective_plane,
        reduced=False,
        vertex_order=list(reversed(range(9))),
    )

    assert standard.betti_numbers == reversed_order.betti_numbers
    assert standard.square_matrix(2, 2) == reversed_order.square_matrix(2, 2)


def test_steenrod_square_instability_and_matrix_access_validation():
    circle = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}])
    squares = pycombtop.simplicial_steenrod_squares(circle, reduced=False)

    assert squares.betti_numbers == (1, 1)
    assert squares.square_matrix(0, 1) == sympy.zeros(1, 1)
    assert squares.square_matrix(1, 2) == sympy.zeros(0, 1)
    assert squares.square_matrix(8, 0) == sympy.zeros(0, 0)
    with pytest.raises(ValueError, match="degree"):
        squares.square_matrix(-1, 0)
    with pytest.raises(ValueError, match="square"):
        squares.square_matrix(1, -1)
    with pytest.raises(ValueError, match="degree"):
        squares.square_matrix(True, 0)
    with pytest.raises(ValueError, match="square"):
        squares.square_matrix(1, True)


def test_empty_complex_has_empty_steenrod_result():
    empty = pycombtop.SimplicialComplex(set(), [])
    squares = pycombtop.simplicial_steenrod_squares(empty)

    assert squares.betti_numbers == ()
    assert squares.square_matrices == ()
    assert squares.square_matrix(0, 0).shape == (0, 0)


def test_steenrod_square_resource_limits_and_input_validation():
    circle = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}])
    projective_plane = pycombtop.projective_plane_complex()
    unrelated = pycombtop.SimplicialComplex({10, 11}, [{10, 11}])

    with pytest.raises(pycombtop.HomologyResourceLimit):
        pycombtop.simplicial_steenrod_squares(circle, max_faces=2)
    with pytest.raises(pycombtop.HomologyResourceLimit, match="matrix-entry"):
        pycombtop.simplicial_steenrod_squares(
            circle, reduced=False, max_matrix_entries=1
        )
    with pytest.raises(pycombtop.HomologyResourceLimit, match="cup-i term"):
        pycombtop.simplicial_steenrod_squares(
            projective_plane, reduced=False, max_operation_terms=1
        )
    with pytest.raises(TypeError, match="complex_"):
        pycombtop.simplicial_steenrod_squares([{0, 1}])
    with pytest.raises(TypeError, match="relative_to"):
        pycombtop.simplicial_steenrod_squares(circle, relative_to=[])
    with pytest.raises(ValueError, match="subcomplex"):
        pycombtop.simplicial_steenrod_squares(circle, relative_to=unrelated)
    with pytest.raises(TypeError, match="reduced"):
        pycombtop.simplicial_steenrod_squares(circle, reduced=1)
    with pytest.raises(ValueError, match="vertex_order"):
        pycombtop.simplicial_steenrod_squares(circle, vertex_order=[0, 1])
    with pytest.raises(ValueError, match="max_matrix_entries"):
        pycombtop.simplicial_steenrod_squares(circle, max_matrix_entries=0)
    with pytest.raises(ValueError, match="max_operation_terms"):
        pycombtop.simplicial_steenrod_squares(circle, max_operation_terms=0)
