"""Tests for induced simplicial cohomology maps and group actions."""

from __future__ import annotations

import importlib
from typing import Any

import pytest
import sympy
from sympy.combinatorics import Permutation

pycombtop: Any = importlib.import_module("pycombtop")


def _circle(vertices: tuple[int, ...] = (0, 1, 2)) -> Any:
    return pycombtop.SimplicialComplex(
        set(vertices),
        [
            {vertices[index], vertices[(index + 1) % len(vertices)]}
            for index in range(len(vertices))
        ],
    )


def test_identity_cohomology_pullback_over_rational_and_finite_fields():
    circle = _circle()
    identity = pycombtop.SimplicialMap(
        circle, circle, {vertex: vertex for vertex in circle.vertex_set}
    )

    for field in (2, 3, "Q"):
        result = pycombtop.induced_cohomology_map(identity, 1, field=field)
        assert result.field == field
        assert result.domain_dimension == result.codomain_dimension == 1
        assert result.matrix == sympy.eye(1)
        assert len(result.domain_basis) == len(result.codomain_basis) == 1


@pytest.mark.parametrize(
    ("field", "expected"),
    ((2, 1), (3, 2), ("Q", -1)),
)
def test_orientation_reversing_map_has_degree_minus_one(field, expected):
    circle = _circle()
    reflection = pycombtop.SimplicialMap(circle, circle, {0: 0, 1: 2, 2: 1})

    result = pycombtop.induced_cohomology_map(reflection, 1, field=field)
    assert result.matrix == sympy.Matrix([[expected]])


def test_two_sheeted_circle_cover_induces_multiplication_by_two():
    source = _circle(tuple(range(6)))
    target = _circle()
    covering = pycombtop.SimplicialMap(
        source, target, {vertex: vertex % 3 for vertex in source.vertex_set}
    )

    for field, expected in ((2, 0), (3, 2), ("Q", 2)):
        result = pycombtop.induced_cohomology_map(covering, 1, field=field)
        assert result.matrix == sympy.Matrix([[expected]])


def test_cohomology_pullback_is_contravariant_under_composition():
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

    covering_map = pycombtop.induced_cohomology_map(covering, 1, field="Q").matrix
    reflection_map = pycombtop.induced_cohomology_map(reflection, 1, field="Q").matrix
    composite_map = pycombtop.induced_cohomology_map(composite, 1, field="Q").matrix

    assert composite_map == covering_map * reflection_map
    assert composite_map == sympy.Matrix([[-2]])


def test_relative_cohomology_pullback_for_a_map_of_pairs():
    disk = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    boundary = _circle()
    identity = pycombtop.SimplicialMap(
        disk, disk, {vertex: vertex for vertex in disk.vertex_set}
    )

    result = pycombtop.induced_cohomology_map(
        identity,
        2,
        field="Q",
        source_relative_to=boundary,
        target_relative_to=boundary,
    )
    assert result.matrix == sympy.eye(1)
    assert result.domain_dimension == result.codomain_dimension == 1


def test_reduced_and_ordinary_degree_zero_pullbacks():
    point = pycombtop.SimplicialComplex({"p"}, [{"p"}])
    identity = pycombtop.SimplicialMap(point, point, {"p": "p"})

    reduced = pycombtop.induced_cohomology_map(identity, 0)
    ordinary = pycombtop.induced_cohomology_map(identity, 0, reduced=False)
    assert reduced.matrix.shape == (0, 0)
    assert ordinary.matrix == sympy.eye(1)


def test_dihedral_group_action_gives_the_standard_left_cohomology_representation():
    circle = _circle()
    rotation = Permutation([1, 2, 0], size=3)
    reflection = Permutation([0, 2, 1], size=3)
    action = pycombtop.PermutationAction((0, 1, 2), (rotation, reflection))

    result = pycombtop.induced_cohomology_action(action, circle, 1, field="Q")
    rotation_matrix, reflection_matrix = result.generator_matrices
    identity = sympy.eye(1)

    assert action.group.order() == 6
    assert rotation_matrix == identity
    assert reflection_matrix == -identity
    assert rotation_matrix**3 == identity
    assert reflection_matrix**2 == identity
    assert (
        reflection_matrix * rotation_matrix * reflection_matrix == rotation_matrix**-1
    )


def test_nontrivial_reduced_zero_cohomology_representation():
    discrete = pycombtop.SimplicialComplex({0, 1, 2}, [{0}, {1}, {2}])
    rotation = Permutation([1, 2, 0], size=3)
    reflection = Permutation([0, 2, 1], size=3)
    action = pycombtop.PermutationAction((0, 1, 2), (rotation, reflection))

    result = pycombtop.induced_cohomology_action(action, discrete, 0, field="Q")
    rotation_matrix, reflection_matrix = result.generator_matrices
    identity = sympy.eye(2)

    assert result.basis
    assert rotation_matrix.shape == reflection_matrix.shape == (2, 2)
    assert rotation_matrix**3 == identity
    assert reflection_matrix**2 == identity
    assert (
        reflection_matrix * rotation_matrix * reflection_matrix == rotation_matrix**-1
    )


def test_relative_group_action_uses_invariant_subcomplex():
    disk = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    boundary = _circle()
    action = pycombtop.PermutationAction(
        (0, 1, 2),
        (
            Permutation([1, 2, 0], size=3),
            Permutation([0, 2, 1], size=3),
        ),
    )

    result = pycombtop.induced_cohomology_action(
        action, disk, 2, field="Q", relative_to=boundary
    )
    rotation_matrix, reflection_matrix = result.generator_matrices
    assert rotation_matrix == sympy.eye(1)
    assert reflection_matrix == -sympy.eye(1)


def test_invalid_maps_pairs_fields_degrees_and_budgets_are_rejected():
    disk = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    boundary = _circle()
    identity = pycombtop.SimplicialMap(
        disk, disk, {vertex: vertex for vertex in disk.vertex_set}
    )
    edge = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}])
    unrelated = pycombtop.SimplicialComplex({0, 1, 3}, [{0, 1, 3}])

    with pytest.raises(ValueError, match="degree"):
        pycombtop.induced_cohomology_map(identity, -1)
    with pytest.raises(ValueError, match="prime"):
        pycombtop.induced_cohomology_map(identity, 2, field=4)
    with pytest.raises(TypeError, match="reduced"):
        pycombtop.induced_cohomology_map(identity, 2, reduced=1)
    with pytest.raises(ValueError, match="subcomplex"):
        pycombtop.induced_cohomology_map(identity, 2, source_relative_to=unrelated)
    with pytest.raises(ValueError, match="source relative subcomplex"):
        pycombtop.induced_cohomology_map(
            identity,
            2,
            source_relative_to=boundary,
            target_relative_to=edge,
            max_faces=1,
        )
    with pytest.raises(ValueError, match="source relative subcomplex"):
        pycombtop.induced_cohomology_map(identity, 2, source_relative_to=boundary)
    with pytest.raises(ValueError, match="max_faces"):
        pycombtop.induced_cohomology_map(identity, 2, max_faces=0)



def test_degenerate_edge_map_and_independent_vertex_orientations():
    source = _circle((0, 1, 2, 3))
    target = _circle()
    collapse_one_edge = pycombtop.SimplicialMap(
        source, target, {0: 0, 1: 0, 2: 1, 3: 2}
    )

    result = pycombtop.induced_cohomology_map(
        collapse_one_edge,
        1,
        field="Q",
        source_vertex_order=(0, 1, 2, 3),
        target_vertex_order=(0, 1, 2),
    )
    assert result.matrix == sympy.eye(1)

    circle = _circle()
    identity = pycombtop.SimplicialMap(
        circle, circle, {vertex: vertex for vertex in circle.vertex_set}
    )
    orientation_change = pycombtop.induced_cohomology_map(
        identity,
        1,
        field="Q",
        source_vertex_order=(2, 1, 0),
        target_vertex_order=(0, 1, 2),
    )
    assert orientation_change.matrix == sympy.Matrix([[-1]])


def test_ambiguous_vertex_labels_use_the_cohomology_order_fallback():
    class AmbiguousVertex:
        def __repr__(self):
            return "ambiguous"

    first = AmbiguousVertex()
    second = AmbiguousVertex()
    complex_ = pycombtop.SimplicialComplex({first, second}, [{first, second}])
    identity = pycombtop.SimplicialMap(
        complex_, complex_, {first: first, second: second}
    )

    result = pycombtop.induced_cohomology_map(
        identity, 0, field="Q", reduced=False
    )
    assert result.matrix == sympy.eye(1)


def test_target_relative_subcomplex_validation_and_empty_source_pair():
    disk = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    boundary = _circle()
    identity = pycombtop.SimplicialMap(
        disk, disk, {vertex: vertex for vertex in disk.vertex_set}
    )
    unrelated = pycombtop.SimplicialComplex({0, 1, 3}, [{0, 1, 3}])
    empty = pycombtop.SimplicialComplex(set(), [])

    with pytest.raises(TypeError, match="target_relative_to"):
        pycombtop.induced_cohomology_map(identity, 2, target_relative_to=object())
    with pytest.raises(ValueError, match="target_relative_to"):
        pycombtop.induced_cohomology_map(
            identity, 2, target_relative_to=unrelated
        )
    with pytest.raises(ValueError, match="vertex_order"):
        pycombtop.induced_cohomology_map(
            identity, 2, source_vertex_order=(0, 0, 2)
        )
    with pytest.raises(ValueError, match="vertex_order"):
        pycombtop.induced_cohomology_map(
            identity, 2, target_vertex_order=(0, 1)
        )

    relative = pycombtop.induced_cohomology_map(
        identity,
        2,
        field="Q",
        source_relative_to=empty,
        target_relative_to=boundary,
    )
    assert relative.matrix.shape == (0, 1)


def test_trivial_group_action_returns_the_cohomology_basis_without_matrices():
    circle = _circle()
    action = pycombtop.PermutationAction((0, 1, 2), ())
    result = pycombtop.induced_cohomology_action(
        action, circle, 1, field="Q"
    )
    ordinary = pycombtop.simplicial_cohomology(circle, field="Q")
    assert result.basis == ordinary.cocycle_basis(1)
    assert result.generator_matrices == ()


def test_group_action_rejects_invalid_arguments_and_resource_limits():
    circle = _circle()
    action = pycombtop.PermutationAction((0, 1, 2), ())

    with pytest.raises(TypeError, match="PermutationAction"):
        pycombtop.induced_cohomology_action(object(), circle, 1)
    with pytest.raises(TypeError, match="SimplicialComplex"):
        pycombtop.induced_cohomology_action(action, object(), 1)
    with pytest.raises(ValueError, match="degree"):
        pycombtop.induced_cohomology_action(action, circle, -1)
    with pytest.raises(ValueError, match="prime"):
        pycombtop.induced_cohomology_action(action, circle, 1, field=4)
    with pytest.raises(TypeError, match="relative_to"):
        pycombtop.induced_cohomology_action(
            action, circle, 1, relative_to=object()
        )
    with pytest.raises(ValueError, match="vertex_order"):
        pycombtop.induced_cohomology_action(
            action, circle, 1, vertex_order=(0, 0, 2)
        )
    with pytest.raises(ValueError, match="max_faces"):
        pycombtop.induced_cohomology_action(
            action, circle, 1, max_faces=0
        )

def test_group_action_rejects_noninvariant_complex_or_relative_subcomplex():
    circle = _circle()
    action = pycombtop.PermutationAction((0, 1, 2), (Permutation([0, 2, 1], size=3),))
    noninvariant_complex = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}])
    noninvariant_edge = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}])

    with pytest.raises(ValueError, match="preserve the simplicial complex"):
        pycombtop.induced_cohomology_action(action, noninvariant_complex, 1)
    with pytest.raises(ValueError, match="invariant"):
        pycombtop.induced_cohomology_action(
            action, circle, 1, relative_to=noninvariant_edge
        )
