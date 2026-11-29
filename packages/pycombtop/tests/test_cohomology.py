"""Tests for exact simplicial cohomology and cocycle representatives."""

from __future__ import annotations

import importlib
from fractions import Fraction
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


def _assert_cocycle_representatives_are_cocycles(
    complex_: Any,
    result: Any,
    *,
    relative_to: Any = None,
    vertex_order: list[Any] | None = None,
) -> None:
    """Check every returned cochain is killed by its coboundary matrix."""
    from pycombtop.cohomology import _coboundary_columns
    from pycombtop.homology import _chain_bases
    from pycombtop.simplicial_maps import _ordered_vertices

    if vertex_order is None:
        try:
            ordered_vertices = _ordered_vertices(complex_.vertex_set, None)
        except ValueError:
            ordered_vertices = tuple(complex_.vertex_set)
    else:
        ordered_vertices = _ordered_vertices(complex_.vertex_set, vertex_order)
    bases = _chain_bases(
        complex_,
        relative_to=relative_to,
        vertex_order=ordered_vertices,
        max_faces=pycombtop.homology_backend.DEFAULT_MAX_FACES,
    )

    for degree, representatives in enumerate(result.cocycle_representatives):
        source_basis = bases.get(degree, ())
        coboundary_columns = _coboundary_columns(
            source_basis, bases.get(degree + 1, ())
        )
        positions = {simplex: index for index, simplex in enumerate(source_basis)}
        for representative in representatives:
            assert representative.degree == degree
            cochain = {
                positions[simplex]: coefficient
                for simplex, coefficient in representative.coefficients
            }
            coboundary: dict[int, int | Fraction] = {}
            for source_index, column in enumerate(coboundary_columns):
                coefficient = cochain.get(source_index, 0)
                for target_index, value in column.items():
                    coboundary[target_index] = (
                        coboundary.get(target_index, 0) + coefficient * value
                    )
            if result.field != "Q":
                coboundary = {
                    index: value % result.field for index, value in coboundary.items()
                }
            assert not any(coboundary.values())


def test_cohomology_of_circle_has_explicit_rational_and_finite_field_cocycles():
    circle = pycombtop.SimplicialComplex(
        {0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}]
    )

    for field in (2, 3, "Q"):
        result = pycombtop.simplicial_cohomology(circle, field=field)
        assert result.betti_numbers == (0, 1)
        assert result.max_dimension == 1
        assert result.betti_number(1) == 1
        assert result.betti_number(5) == 0
        assert len(result.cocycle_basis(1)) == 1
        assert len(result.cocycle_basis(2)) == 0
        assert len(result.cocycle_representatives[1]) == result.betti_numbers[1]
        assert result.backend == "python"
        assert result.relative is False
        _assert_cocycle_representatives_are_cocycles(circle, result)

    rational = pycombtop.simplicial_cohomology(circle, field="Q")
    assert all(
        isinstance(coefficient, Fraction)
        for _, coefficient in rational.cocycle_basis(1)[0].coefficients
    )
    assert rational.cocycle_basis(1)[0].as_dict()


def test_reduced_and_ordinary_cohomology_in_degree_zero():
    point = pycombtop.SimplicialComplex({"p"}, [{"p"}])
    disconnected = pycombtop.SimplicialComplex(
        {"left", "right"}, [{"left"}, {"right"}]
    )

    assert pycombtop.simplicial_cohomology(point).betti_numbers == (0,)
    ordinary_point = pycombtop.simplicial_cohomology(point, reduced=False)
    assert ordinary_point.betti_numbers == (1,)
    assert ordinary_point.cocycle_basis(0)[0].as_dict() == {
        ("p",): 1,
    }

    reduced = pycombtop.simplicial_cohomology(disconnected, field="Q")
    ordinary = pycombtop.simplicial_cohomology(
        disconnected, field="Q", reduced=False
    )
    assert reduced.betti_numbers == (1,)
    assert ordinary.betti_numbers == (2,)
    assert len(reduced.cocycle_basis(0)) == 1
    assert len(ordinary.cocycle_basis(0)) == 2
    _assert_cocycle_representatives_are_cocycles(disconnected, reduced)
    _assert_cocycle_representatives_are_cocycles(disconnected, ordinary)


def test_projective_plane_cohomology_detects_characteristic_two():
    projective_plane = pycombtop.SimplicialComplex(
        {1, 2, 3, 4, 5, 6}, RP2_FACETS
    )

    mod_two = pycombtop.simplicial_cohomology(projective_plane, field=2)
    mod_three = pycombtop.simplicial_cohomology(projective_plane, field=3)
    rational = pycombtop.simplicial_cohomology(projective_plane, field="Q")

    assert mod_two.betti_numbers == (0, 1, 1)
    assert mod_three.betti_numbers == (0, 0, 0)
    assert rational.betti_numbers == (0, 0, 0)
    assert len(mod_two.cocycle_basis(1)) == 1
    assert len(mod_two.cocycle_basis(2)) == 1
    _assert_cocycle_representatives_are_cocycles(projective_plane, mod_two)


def test_cohomology_dimensions_agree_with_homology_for_standard_surfaces():
    complexes = (
        pycombtop.projective_plane_complex(),
        pycombtop.torus_complex(),
        pycombtop.klein_bottle_complex(),
    )
    for complex_ in complexes:
        for field in (2, 3, "Q"):
            cohomology = pycombtop.simplicial_cohomology(complex_, field=field)
            homology = pycombtop.simplicial_homology(
                complex_, field=field, backend="python"
            )
            assert cohomology.betti_numbers == homology.betti_numbers
            assert (
                tuple(map(len, cohomology.cocycle_representatives))
                == cohomology.betti_numbers
            )
            _assert_cocycle_representatives_are_cocycles(complex_, cohomology)


def test_relative_cohomology_of_pairs_and_void_subcomplex():
    disk = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    boundary = pycombtop.SimplicialComplex(
        {0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}]
    )
    point = pycombtop.SimplicialComplex({0}, [{0}])
    void = pycombtop.SimplicialComplex(set(), [])

    disk_pair = pycombtop.simplicial_cohomology(
        disk, relative_to=boundary, field="Q"
    )
    circle_pair = pycombtop.simplicial_cohomology(
        boundary, relative_to=point, field="Q"
    )
    reduced_absolute = pycombtop.simplicial_cohomology(boundary, field="Q")
    reduced_void_pair = pycombtop.simplicial_cohomology(
        boundary, relative_to=void, field="Q"
    )

    assert disk_pair.betti_numbers == (0, 0, 1)
    assert disk_pair.relative is True
    assert circle_pair.betti_numbers == (0, 1)
    assert circle_pair.relative is True
    assert reduced_void_pair.betti_numbers == reduced_absolute.betti_numbers
    assert disk_pair.cocycle_basis(2)
    _assert_cocycle_representatives_are_cocycles(
        disk, disk_pair, relative_to=boundary
    )
    _assert_cocycle_representatives_are_cocycles(
        boundary, circle_pair, relative_to=point
    )


def test_empty_complexes_and_ghost_vertices_follow_homology_conventions():
    void = pycombtop.SimplicialComplex({"ghost"}, [])
    empty_face = pycombtop.SimplicialComplex(set(), [set()])
    ghosted = pycombtop.SimplicialComplex({"actual", "ghost"}, [{"actual"}])

    assert pycombtop.simplicial_cohomology(void).betti_numbers == ()
    assert pycombtop.simplicial_cohomology(empty_face).betti_numbers == ()
    assert pycombtop.simplicial_cohomology(ghosted).betti_numbers == (0,)
    ordinary = pycombtop.simplicial_cohomology(ghosted, reduced=False)
    assert ordinary.betti_numbers == (1,)
    assert ordinary.cocycle_basis(0)[0].as_dict() == {("actual",): 1}


def test_ambiguous_labels_and_explicit_vertex_order():
    class SameRepr:
        def __repr__(self) -> str:
            return "same"

    first, second, third = SameRepr(), SameRepr(), SameRepr()
    circle = pycombtop.SimplicialComplex(
        {first, second, third},
        [{first, second}, {second, third}, {first, third}],
    )

    default_order = pycombtop.simplicial_cohomology(circle)
    explicit = pycombtop.simplicial_cohomology(
        circle, vertex_order=[first, second, third]
    )
    assert default_order.betti_numbers == explicit.betti_numbers == (0, 1)
    _assert_cocycle_representatives_are_cocycles(
        circle, explicit, vertex_order=[first, second, third]
    )


def test_cohomology_face_budget_and_input_validation():
    triangle = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    unrelated = pycombtop.SimplicialComplex({0, 1, 3}, [{0, 1, 3}])

    with pytest.raises(pycombtop.HomologyResourceLimit):
        pycombtop.simplicial_cohomology(triangle, max_faces=6)
    assert pycombtop.simplicial_cohomology(
        triangle, max_faces=7
    ).betti_numbers == (0, 0, 0)
    with pytest.raises(TypeError, match="complex_"):
        pycombtop.simplicial_cohomology([{0, 1}])
    with pytest.raises(TypeError, match="relative_to"):
        pycombtop.simplicial_cohomology(triangle, relative_to=[])
    with pytest.raises(TypeError, match="reduced"):
        pycombtop.simplicial_cohomology(triangle, reduced=1)
    with pytest.raises(ValueError, match="subcomplex"):
        pycombtop.simplicial_cohomology(triangle, relative_to=unrelated)
    with pytest.raises(ValueError, match="prime"):
        pycombtop.simplicial_cohomology(triangle, field=4)
    with pytest.raises(ValueError, match="prime"):
        pycombtop.simplicial_cohomology(triangle, field=True)
    with pytest.raises(ValueError, match="max_faces"):
        pycombtop.simplicial_cohomology(triangle, max_faces=0)
    with pytest.raises(ValueError, match="vertex_order"):
        pycombtop.simplicial_cohomology(triangle, vertex_order=[0, 1])


def test_cohomology_result_accessors_validate_degrees():
    circle = pycombtop.SimplicialComplex(
        {0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}]
    )
    result = pycombtop.simplicial_cohomology(circle)

    assert result.max_dimension == 1
    assert result.betti_number(1) == 1
    assert result.cocycle_basis(1)
    assert result.cocycle_basis(4) == ()
    with pytest.raises(ValueError, match="degree"):
        result.betti_number(-1)
    with pytest.raises(ValueError, match="degree"):
        result.betti_number(1.0)
    with pytest.raises(ValueError, match="degree"):
        result.cocycle_basis(-1)
    with pytest.raises(ValueError, match="degree"):
        result.cocycle_basis(True)
