"""Tests for integral simplicial cohomology and the universal coefficient theorem."""

from __future__ import annotations

import pycombtop
import pytest
import sympy


def _assert_integral_cocycle(complex_, representative):
    """Check the integral cocycle equation on every simplex one degree up."""
    vertex_order = tuple(sorted(complex_.vertex_set))
    vertex_ranks = {vertex: index for index, vertex in enumerate(vertex_order)}
    values = representative.as_dict()
    for simplex in pycombtop.simplicial_chain_basis(
        complex_, representative.degree + 1, vertex_order=vertex_order
    ):
        ordered = tuple(sorted(simplex, key=vertex_ranks.__getitem__))
        coboundary_value = sum(
            (-1) ** position
            * values.get(ordered[:position] + ordered[position + 1 :], 0)
            for position in range(len(ordered))
        )
        assert coboundary_value == 0


def _smith_invariants(matrix):
    """Return the nonzero invariant factors of an integer matrix."""
    if matrix.rows == 0 or matrix.cols == 0:
        return ()
    normal = sympy.matrices.normalforms.smith_normal_form(
        sympy.Matrix(matrix), domain=sympy.ZZ
    )
    return tuple(
        abs(int(normal[index, index]))
        for index in range(min(normal.rows, normal.cols))
        if normal[index, index] != 0
    )


def _assert_integral_class_order(complex_, representative):
    """Verify a cocycle's finite order or infinite order modulo coboundaries."""
    vertex_order = tuple(sorted(complex_.vertex_set))
    vertex_ranks = {vertex: index for index, vertex in enumerate(vertex_order)}
    basis = pycombtop.simplicial_chain_basis(
        complex_, representative.degree, vertex_order=vertex_order
    )
    coefficients = representative.as_dict()
    vector = sympy.Matrix(
        [
            coefficients.get(tuple(sorted(simplex, key=vertex_ranks.__getitem__)), 0)
            for simplex in basis
        ]
    )
    coboundaries = pycombtop.simplicial_boundary_matrix(
        complex_, representative.degree, vertex_order=vertex_order
    ).T

    if representative.order is None:
        assert coboundaries.rank() < coboundaries.row_join(vector).rank()
        return

    original_invariants = _smith_invariants(coboundaries)
    assert (
        _smith_invariants(coboundaries.row_join(representative.order * vector))
        == original_invariants
    )
    for prime in sympy.factorint(representative.order):
        smaller_multiple = representative.order // prime
        assert (
            _smith_invariants(coboundaries.row_join(smaller_multiple * vector))
            != original_invariants
        )


def test_projective_plane_integral_cohomology_detects_degree_shifted_torsion():
    projective_plane = pycombtop.projective_plane_complex()

    reduced = pycombtop.integral_simplicial_cohomology(projective_plane)
    ordinary = pycombtop.integral_simplicial_cohomology(projective_plane, reduced=False)

    assert reduced.betti_numbers == (0, 0, 0)
    assert reduced.torsion_invariants == ((), (), (2,))
    assert ordinary.betti_numbers == (1, 0, 0)
    assert ordinary.torsion_invariants == ((), (), (2,))
    assert reduced.torsion_invariants_in_degree(2) == (2,)
    assert reduced.torsion_invariants_in_degree(8) == ()
    assert reduced.max_dimension == 2
    assert reduced.backend == "sympy"


def test_integral_cocycle_generators_record_torsion_and_free_orders():
    projective_plane = pycombtop.projective_plane_complex()
    projective_plane_cohomology = pycombtop.integral_simplicial_cohomology(
        projective_plane
    )
    torsion_generator = projective_plane_cohomology.cocycle_basis(2)[0]
    assert torsion_generator.degree == 2
    assert torsion_generator.order == 2
    assert torsion_generator.as_dict()
    _assert_integral_cocycle(projective_plane, torsion_generator)
    _assert_integral_class_order(projective_plane, torsion_generator)

    torus = pycombtop.torus_complex()
    torus_cohomology = pycombtop.integral_simplicial_cohomology(torus)
    assert torus_cohomology.betti_numbers == (0, 2, 1)
    assert len(torus_cohomology.cocycle_basis(1)) == 2
    assert len(torus_cohomology.cocycle_basis(2)) == 1
    for degree in (1, 2):
        for generator in torus_cohomology.cocycle_basis(degree):
            assert generator.order is None
            _assert_integral_cocycle(torus, generator)
            _assert_integral_class_order(torus, generator)

    klein = pycombtop.klein_bottle_complex()
    klein_cohomology = pycombtop.integral_simplicial_cohomology(klein)
    assert klein_cohomology.cocycle_basis(1)[0].order is None
    assert klein_cohomology.cocycle_basis(2)[0].order == 2
    for degree in (1, 2):
        for generator in klein_cohomology.cocycle_basis(degree):
            _assert_integral_cocycle(klein, generator)
            _assert_integral_class_order(klein, generator)


def test_reduced_integral_degree_zero_representatives_use_augmentation():
    disconnected = pycombtop.SimplicialComplex({0, 1}, [{0}, {1}])

    reduced = pycombtop.integral_simplicial_cohomology(disconnected)
    ordinary = pycombtop.integral_simplicial_cohomology(disconnected, reduced=False)

    assert reduced.betti_numbers == (1,)
    assert len(reduced.cocycle_basis(0)) == 1
    assert reduced.cocycle_basis(0)[0].order is None
    _assert_integral_cocycle(disconnected, reduced.cocycle_basis(0)[0])
    assert ordinary.betti_numbers == (2,)
    assert len(ordinary.cocycle_basis(0)) == 2


def test_surface_cohomology_groups_follow_the_universal_coefficient_theorem():
    torus = pycombtop.integral_simplicial_cohomology(pycombtop.torus_complex())
    klein = pycombtop.integral_simplicial_cohomology(pycombtop.klein_bottle_complex())

    assert torus.betti_numbers == (0, 2, 1)
    assert torus.torsion_invariants == ((), (), ())
    assert klein.betti_numbers == (0, 1, 0)
    assert klein.torsion_invariants == ((), (), (2,))


def test_integral_cohomology_dimensions_agree_with_field_cohomology():
    complexes = (
        pycombtop.projective_plane_complex(),
        pycombtop.torus_complex(),
        pycombtop.klein_bottle_complex(),
    )
    for complex_ in complexes:
        for reduced in (True, False):
            integral = pycombtop.integral_simplicial_cohomology(
                complex_, reduced=reduced
            )
            for field in (2, 3, "Q"):
                field_cohomology = pycombtop.simplicial_cohomology(
                    complex_, field=field, reduced=reduced
                )
                assert (
                    integral.betti_numbers_over(field) == field_cohomology.betti_numbers
                )


def test_relative_integral_cohomology_of_pairs_and_void_subcomplex():
    disk = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    boundary = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}])
    point = pycombtop.SimplicialComplex({0}, [{0}])
    void = pycombtop.SimplicialComplex(set(), [])

    disk_pair = pycombtop.integral_simplicial_cohomology(disk, relative_to=boundary)
    circle_pair = pycombtop.integral_simplicial_cohomology(boundary, relative_to=point)
    void_pair = pycombtop.integral_simplicial_cohomology(boundary, relative_to=void)

    assert disk_pair.betti_numbers == (0, 0, 1)
    assert disk_pair.torsion_invariants == ((), (), ())
    relative_top_generator = disk_pair.cocycle_basis(2)[0]
    assert relative_top_generator.order is None
    assert relative_top_generator.as_dict()
    assert disk_pair.relative is True
    assert circle_pair.betti_numbers == (0, 1)
    assert circle_pair.torsion_invariants == ((), ())
    assert circle_pair.relative is True
    absolute = pycombtop.integral_simplicial_cohomology(boundary)
    assert void_pair.betti_numbers == absolute.betti_numbers
    assert void_pair.torsion_invariants == absolute.torsion_invariants


def test_relative_uct_profiles_agree_with_field_cohomology():
    disk = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    boundary = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}])
    point = pycombtop.SimplicialComplex({0}, [{0}])

    for complex_, relative_to in ((disk, boundary), (boundary, point)):
        integral = pycombtop.integral_simplicial_cohomology(
            complex_, relative_to=relative_to
        )
        for field in (2, 3, "Q"):
            result = pycombtop.simplicial_cohomology(
                complex_, relative_to=relative_to, field=field
            )
            assert integral.betti_numbers_over(field) == result.betti_numbers


def test_empty_complexes_and_ghost_labels_keep_existing_integral_conventions():
    void = pycombtop.SimplicialComplex({"ghost"}, [])
    empty_face = pycombtop.SimplicialComplex(set(), [set()])
    ghosted = pycombtop.SimplicialComplex({"actual", "ghost"}, [{"actual"}])

    assert pycombtop.integral_simplicial_cohomology(void).betti_numbers == ()
    assert pycombtop.integral_simplicial_cohomology(void).cocycle_basis(0) == ()
    assert pycombtop.integral_simplicial_cohomology(empty_face).betti_numbers == ()
    ghost_result = pycombtop.integral_simplicial_cohomology(ghosted)
    assert ghost_result.betti_numbers == (0,)
    assert ghost_result.torsion_invariants == ((),)


def test_integral_cohomology_result_accessors_and_field_profiles_validate():
    complex_ = pycombtop.SimplicialComplex({0}, [{0}])
    result = pycombtop.integral_simplicial_cohomology(complex_)

    assert result.betti_number(0) == 0
    assert result.betti_number(4) == 0
    assert result.torsion_invariants_in_degree(4) == ()
    assert result.cocycle_basis(4) == ()
    assert result.betti_numbers_over("Q") == (0,)
    assert result.betti_numbers_over(2) == (0,)
    for invalid_field in (0, 1, 4, True, "F2"):
        with pytest.raises(ValueError, match="field"):
            result.betti_numbers_over(invalid_field)
    with pytest.raises(ValueError, match="degree"):
        result.betti_number(-1)
    with pytest.raises(ValueError, match="degree"):
        result.torsion_invariants_in_degree(1.0)
    with pytest.raises(ValueError, match="degree"):
        result.cocycle_basis(-1)


def test_integral_cohomology_reuses_homology_validation_and_resource_budgets():
    triangle = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
    unrelated = pycombtop.SimplicialComplex({0, 1, 3}, [{0, 1, 3}])

    with pytest.raises(pycombtop.HomologyResourceLimit):
        pycombtop.integral_simplicial_cohomology(triangle, max_faces=6)
    with pytest.raises(pycombtop.HomologyResourceLimit, match="matrix-entry"):
        pycombtop.integral_simplicial_cohomology(triangle, max_boundary_entries=8)
    with pytest.raises(ValueError, match="subcomplex"):
        pycombtop.integral_simplicial_cohomology(triangle, relative_to=unrelated)
    with pytest.raises(ValueError, match="max_faces"):
        pycombtop.integral_simplicial_cohomology(triangle, max_faces=0)
    with pytest.raises(ValueError, match="max_boundary_entries"):
        pycombtop.integral_simplicial_cohomology(triangle, max_boundary_entries=0)
    with pytest.raises(TypeError, match="complex_"):
        pycombtop.integral_simplicial_cohomology([])


def test_integral_cohomology_explicit_vertex_order_is_respected():
    class SameRepr:
        def __repr__(self) -> str:
            return "same"

    first, second = SameRepr(), SameRepr()
    edge = pycombtop.SimplicialComplex({first, second}, [{first, second}])
    default = pycombtop.integral_simplicial_cohomology(edge)
    ordered = pycombtop.integral_simplicial_cohomology(
        edge, vertex_order=[first, second]
    )
    assert default.betti_numbers == ordered.betti_numbers == (0, 0)
    assert default.torsion_invariants == ordered.torsion_invariants == ((), ())
