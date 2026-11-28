"""Tests for exact integral equivariant homology."""

import pycombtop
import pytest
import sympy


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


def _integral_equivariant_homology(*args, **kwargs):
    module = __import__(
        "pyhomrep", fromlist=["IntegralEquivariantHomology"]
    )
    return module.IntegralEquivariantHomology(*args, **kwargs)


def test_integral_group_action_on_projective_plane_torsion():
    projective_plane = pycombtop.SimplicialComplex({1, 2, 3, 4, 5, 6}, RP2_FACETS)
    involution = sympy.combinatorics.Permutation([0, 1, 3, 2, 5, 4])
    action = pycombtop.PermutationAction((1, 2, 3, 4, 5, 6), [involution])
    homology = _integral_equivariant_homology(projective_plane, action)

    generator_map = homology.generator_maps(1)[0]
    element_map = homology.induced_map(involution, 1)

    assert generator_map.source_torsion_invariants == (2,)
    assert generator_map.target_torsion_invariants == (2,)
    assert generator_map.source_betti_number == 0
    assert generator_map.target_betti_number == 0
    assert generator_map.matrix == sympy.Matrix([[1]])
    assert element_map == generator_map
    assert homology.induced_map(sympy.combinatorics.Permutation(size=6), 1).matrix == sympy.Matrix([[1]])


def test_integral_action_on_relative_interval_orientation_class():
    interval = pycombtop.SimplicialComplex((0, 1), [{0, 1}])
    boundary = pycombtop.SimplicialComplex((0, 1), [{0}, {1}])
    reflection = sympy.combinatorics.Permutation([1, 0])
    action = pycombtop.PermutationAction((0, 1), [reflection])
    homology = _integral_equivariant_homology(
        interval, action, relative_to=boundary
    )

    induced = homology.induced_map(reflection, 1)

    assert induced.source_betti_number == 1
    assert induced.source_torsion_invariants == ()
    assert induced.matrix == sympy.sympy.Matrix([[-1]])
    assert homology.generator_maps(1) == (induced,)


def test_integral_equivariant_homology_supports_reduced_homology():
    disconnected = pycombtop.SimplicialComplex({0, 1}, [{0}, {1}])
    swap = sympy.combinatorics.Permutation([1, 0])
    action = pycombtop.PermutationAction((0, 1), [swap])
    homology = _integral_equivariant_homology(disconnected, action, reduced=True)

    induced = homology.induced_map(swap, 0)

    assert induced.source_betti_number == 1
    assert induced.source_torsion_invariants == ()
    assert induced.matrix == sympy.sympy.Matrix([[-1]])


def test_integral_equivariant_homology_validates_action_and_element():
    path = pycombtop.SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}])
    invalid = pycombtop.PermutationAction((0, 1, 2), [sympy.combinatorics.Permutation([1, 2, 0])])
    with pytest.raises(ValueError, match="preserve the simplicial complex"):
        _integral_equivariant_homology(path, invalid)

    discrete = pycombtop.SimplicialComplex({0, 1, 2}, [{0}, {1}, {2}])
    action = pycombtop.PermutationAction((0, 1, 2), [sympy.combinatorics.Permutation([1, 0, 2])])
    homology = _integral_equivariant_homology(discrete, action)
    transposition = sympy.combinatorics.Permutation([1, 0, 2])

    with pytest.raises(ValueError, match="not in the acting group"):
        homology.induced_map(sympy.combinatorics.Permutation([1, 2, 0]), 0)
    with pytest.raises(ValueError, match="degree must be"):
        homology.induced_map(transposition, -1)
    with pytest.raises(ValueError, match="degree must be"):
        homology.induced_map(transposition, True)


def test_integral_equivariant_homology_validates_relative_subcomplex():
    interval = pycombtop.SimplicialComplex({0, 1}, [{0, 1}])
    endpoint = pycombtop.SimplicialComplex({0}, [{0}])
    swap_action = pycombtop.PermutationAction((0, 1), [sympy.combinatorics.Permutation([1, 0])])

    with pytest.raises(ValueError, match="relative complex must be invariant"):
        _integral_equivariant_homology(
            interval, swap_action, relative_to=endpoint
        )


def test_integral_equivariant_homology_forwards_resource_limits():
    interval = pycombtop.SimplicialComplex({0, 1}, [{0, 1}])
    identity_action = pycombtop.PermutationAction((0, 1), [])
    homology = _integral_equivariant_homology(
        interval, identity_action, max_faces=1
    )
    resource_limit = __import__("pycombtop").HomologyResourceLimit

    with pytest.raises(resource_limit, match="face enumeration"):
        homology.induced_map(sympy.combinatorics.Permutation(size=2), 0)
