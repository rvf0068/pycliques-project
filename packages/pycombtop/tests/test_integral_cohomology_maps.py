"""Tests for induced maps on integral simplicial cohomology."""

from __future__ import annotations

import importlib
from typing import Any

import pytest
import sympy

pycombtop: Any = importlib.import_module("pycombtop")
integral_cohomology_maps = importlib.import_module(
    "pycombtop.integral_cohomology_maps"
)


def test_integral_cohomology_private_smith_helpers_cover_invalid_inputs_and_budgets():
    smith_column_lattice_data = (
        integral_cohomology_maps._smith_column_lattice_data
    )
    solve_smith_column_lattice = (
        integral_cohomology_maps._solve_smith_column_lattice
    )
    representative_vector = integral_cohomology_maps._representative_vector

    with pytest.raises(pycombtop.HomologyResourceLimit, match="class lattice"):
        smith_column_lattice_data(sympy.SparseMatrix(2, 2, {}), 3)
    with pytest.raises(pycombtop.HomologyResourceLimit, match="Smith transformation"):
        smith_column_lattice_data(sympy.SparseMatrix(3, 1, {}), 4)

    empty_row_data = smith_column_lattice_data(sympy.SparseMatrix(0, 2, {}), 4)
    empty_column_data = smith_column_lattice_data(sympy.SparseMatrix(2, 0, {}), 4)
    assert empty_row_data[0].shape == (0, 2)
    assert empty_row_data[1] == sympy.eye(0)
    assert empty_row_data[2] == sympy.eye(2)
    assert empty_column_data[0].shape == (2, 0)
    assert empty_column_data[1] == sympy.eye(2)
    assert empty_column_data[2] == sympy.eye(0)

    matrix = sympy.SparseMatrix([[2]])
    valid_smith_data = smith_column_lattice_data(matrix, 4)
    with pytest.raises(ValueError, match="vector dimension"):
        solve_smith_column_lattice(
            matrix, sympy.Matrix([1, 2]), valid_smith_data
        )
    with pytest.raises(ArithmeticError, match="invalid zero diagonal"):
        solve_smith_column_lattice(
            matrix,
            sympy.Matrix([1]),
            (sympy.zeros(1, 1), sympy.eye(1), sympy.eye(1), 1),
        )
    with pytest.raises(ArithmeticError, match="integral class lattice"):
        solve_smith_column_lattice(matrix, sympy.Matrix([1]), valid_smith_data)

    zero_row_matrix = sympy.SparseMatrix([[0, 0]])
    zero_row_data = smith_column_lattice_data(zero_row_matrix, 4)
    with pytest.raises(ArithmeticError, match="not a cocycle"):
        solve_smith_column_lattice(
            zero_row_matrix, sympy.Matrix([1]), zero_row_data
        )

    with pytest.raises(ArithmeticError, match="exact reconstruction"):
        solve_smith_column_lattice(
            sympy.SparseMatrix([[1]]),
            sympy.Matrix([1]),
            (sympy.Matrix([[1]]), sympy.eye(1), sympy.Matrix([[2]]), 1),
        )

    bad_representative = pycombtop.IntegralCocycleRepresentative(
        degree=1, coefficients=(((99,), 1),), order=None
    )
    with pytest.raises(ArithmeticError, match="outside its chain basis"):
        representative_vector(bad_representative, ((0, 1),))


def _circle(vertices: tuple[int, ...] = (0, 1, 2)) -> Any:
    return pycombtop.SimplicialComplex(
        set(vertices),
        [
            {vertices[index], vertices[(index + 1) % len(vertices)]}
            for index in range(len(vertices))
        ],
    )


def test_identity_preserves_projective_plane_torsion_generator():
    projective_plane = pycombtop.projective_plane_complex()
    identity = pycombtop.SimplicialMap(
        projective_plane,
        projective_plane,
        {vertex: vertex for vertex in projective_plane.vertex_set},
    )

    result = pycombtop.induced_integral_cohomology_map(identity, 2)

    assert result.domain_torsion_invariants == (2,)
    assert result.codomain_torsion_invariants == (2,)
    assert result.domain_free_rank == result.codomain_free_rank == 0
    assert result.domain_basis[0].order == result.codomain_basis[0].order == 2
    assert result.matrix == sympy.eye(1)


def test_identity_is_identity_on_torus_integral_cohomology():
    torus = pycombtop.torus_complex()
    identity = pycombtop.SimplicialMap(
        torus, torus, {vertex: vertex for vertex in torus.vertex_set}
    )

    degree_one = pycombtop.induced_integral_cohomology_map(identity, 1)
    degree_two = pycombtop.induced_integral_cohomology_map(identity, 2)

    assert degree_one.domain_free_rank == degree_one.codomain_free_rank == 2
    assert degree_one.matrix == sympy.eye(2)
    assert degree_two.domain_free_rank == degree_two.codomain_free_rank == 1
    assert degree_two.matrix == sympy.eye(1)


def test_independent_vertex_orders_record_the_orientation_change():
    circle = _circle()
    identity = pycombtop.SimplicialMap(
        circle, circle, {vertex: vertex for vertex in circle.vertex_set}
    )

    result = pycombtop.induced_integral_cohomology_map(
        identity,
        1,
        source_vertex_order=(2, 1, 0),
        target_vertex_order=(0, 1, 2),
    )

    assert result.matrix == sympy.Matrix([[-1]])


def test_orientation_reversing_circle_map_has_integral_degree_minus_one():
    circle = _circle()
    reflection = pycombtop.SimplicialMap(circle, circle, {0: 0, 1: 2, 2: 1})

    result = pycombtop.induced_integral_cohomology_map(reflection, 1)

    assert result.domain_free_rank == result.codomain_free_rank == 1
    assert result.matrix == sympy.Matrix([[-1]])


def test_two_sheeted_circle_cover_induces_multiplication_by_two():
    source = _circle(tuple(range(6)))
    target = _circle()
    covering = pycombtop.SimplicialMap(
        source, target, {vertex: vertex % 3 for vertex in source.vertex_set}
    )

    result = pycombtop.induced_integral_cohomology_map(covering, 1)

    assert result.matrix == sympy.Matrix([[2]])


def test_integral_cohomology_pullback_is_contravariant_under_composition():
    source = _circle(tuple(range(6)))
    middle = _circle()
    target = _circle()
    covering = pycombtop.SimplicialMap(
        source, middle, {vertex: vertex % 3 for vertex in source.vertex_set}
    )
    reflection = pycombtop.SimplicialMap(middle, target, {0: 0, 1: 2, 2: 1})
    composite = pycombtop.SimplicialMap(
        source,
        target,
        {vertex: reflection(covering(vertex)) for vertex in source.vertex_set},
    )

    covering_map = pycombtop.induced_integral_cohomology_map(covering, 1).matrix
    reflection_map = pycombtop.induced_integral_cohomology_map(reflection, 1).matrix
    composite_map = pycombtop.induced_integral_cohomology_map(composite, 1).matrix

    assert composite_map == covering_map * reflection_map
    assert composite_map == sympy.Matrix([[-2]])


def test_constant_circle_map_kills_integral_first_cohomology():
    circle = _circle()
    constant = pycombtop.SimplicialMap(circle, circle, {0: 0, 1: 0, 2: 0})

    result = pycombtop.induced_integral_cohomology_map(constant, 1)

    assert result.matrix == sympy.zeros(1, 1)


def test_pullback_from_projective_plane_to_a_point_kills_the_torsion_class():
    point = pycombtop.SimplicialComplex({"*"}, [{"*"}])
    projective_plane = pycombtop.projective_plane_complex()
    inclusion = pycombtop.SimplicialMap(point, projective_plane, {"*": 0})

    result = pycombtop.induced_integral_cohomology_map(inclusion, 2)

    assert result.domain_torsion_invariants == (2,)
    assert result.codomain_torsion_invariants == ()
    assert result.matrix.shape == (0, 1)


def test_relative_integral_cohomology_pullback_for_a_map_of_pairs():
    disk = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    boundary = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}])
    identity = pycombtop.SimplicialMap(disk, disk, {0: 0, 1: 1, 2: 2})

    result = pycombtop.induced_integral_cohomology_map(
        identity,
        2,
        source_relative_to=boundary,
        target_relative_to=boundary,
    )

    assert result.matrix == sympy.eye(1)
    assert result.domain_free_rank == result.codomain_free_rank == 1


def test_reduced_and_ordinary_integral_degree_zero_pullbacks():
    point = pycombtop.SimplicialComplex({"p"}, [{"p"}])
    identity = pycombtop.SimplicialMap(point, point, {"p": "p"})

    reduced = pycombtop.induced_integral_cohomology_map(identity, 0)
    ordinary = pycombtop.induced_integral_cohomology_map(identity, 0, reduced=False)

    assert reduced.matrix.shape == (0, 0)
    assert ordinary.matrix == sympy.eye(1)


def test_ambient_chain_map_budget_applies_before_relative_restriction():
    disk = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    identity = pycombtop.SimplicialMap(disk, disk, {0: 0, 1: 1, 2: 2})

    with pytest.raises(pycombtop.HomologyResourceLimit, match="ambient chain map"):
        pycombtop.induced_integral_cohomology_map(
            identity,
            1,
            source_relative_to=disk,
            target_relative_to=disk,
            max_boundary_entries=1,
        )


def test_induced_integral_cohomology_map_validates_arguments_pairs_and_budgets():
    disk = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    boundary = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}])
    identity = pycombtop.SimplicialMap(disk, disk, {0: 0, 1: 1, 2: 2})
    unrelated = pycombtop.SimplicialComplex({0, 1, 3}, [{0, 1, 3}])
    edge = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}])

    with pytest.raises(TypeError, match="SimplicialMap"):
        pycombtop.induced_integral_cohomology_map(object(), 1)
    with pytest.raises(ValueError, match="degree"):
        pycombtop.induced_integral_cohomology_map(identity, True)
    with pytest.raises(ValueError, match="degree"):
        pycombtop.induced_integral_cohomology_map(identity, -1)
    with pytest.raises(TypeError, match="reduced"):
        pycombtop.induced_integral_cohomology_map(identity, 2, reduced=1)
    with pytest.raises(TypeError, match="source_relative_to"):
        pycombtop.induced_integral_cohomology_map(
            identity, 2, source_relative_to=object()
        )
    with pytest.raises(TypeError, match="target_relative_to"):
        pycombtop.induced_integral_cohomology_map(
            identity, 2, target_relative_to=object()
        )
    with pytest.raises(ValueError, match="source_relative_to"):
        pycombtop.induced_integral_cohomology_map(
            identity, 2, source_relative_to=unrelated
        )
    with pytest.raises(ValueError, match="target_relative_to"):
        pycombtop.induced_integral_cohomology_map(
            identity, 2, target_relative_to=unrelated
        )
    with pytest.raises(ValueError, match="source relative subcomplex"):
        pycombtop.induced_integral_cohomology_map(
            identity,
            2,
            source_relative_to=boundary,
            target_relative_to=edge,
        )
    with pytest.raises(ValueError, match="max_faces"):
        pycombtop.induced_integral_cohomology_map(identity, 2, max_faces=0)
    with pytest.raises(ValueError, match="max_boundary_entries"):
        pycombtop.induced_integral_cohomology_map(identity, 2, max_boundary_entries=0)
    with pytest.raises(pycombtop.HomologyResourceLimit):
        pycombtop.induced_integral_cohomology_map(identity, 1, max_boundary_entries=1)
