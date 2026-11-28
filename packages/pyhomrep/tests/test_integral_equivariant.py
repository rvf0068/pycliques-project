"""Tests for exact integral homology actions."""

import pytest
from pycombtop import PermutationAction, SimplicialComplex
from sympy import Matrix
from sympy.combinatorics import Permutation

from pyhomrep import IntegralEquivariantHomology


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


def test_integral_group_action_on_projective_plane_torsion():
    projective_plane = SimplicialComplex({1, 2, 3, 4, 5, 6}, RP2_FACETS)
    involution = Permutation([0, 1, 3, 2, 5, 4])
    action = PermutationAction((1, 2, 3, 4, 5, 6), [involution])
    homology = IntegralEquivariantHomology(projective_plane, action)

    generator_map = homology.generator_maps(1)[0]
    element_map = homology.induced_map(involution, 1)

    assert generator_map.source_torsion_invariants == (2,)
    assert generator_map.target_torsion_invariants == (2,)
    assert generator_map.source_betti_number == 0
    assert generator_map.target_betti_number == 0
    assert generator_map.matrix == Matrix([[1]])
    assert element_map == generator_map
    assert homology.induced_map(Permutation(size=6), 1).matrix == Matrix([[1]])


def test_integral_action_on_relative_interval_orientation_class():
    interval = SimplicialComplex((0, 1), [{0, 1}])
    boundary = SimplicialComplex((0, 1), [{0}, {1}])
    reflection = Permutation([1, 0])
    action = PermutationAction((0, 1), [reflection])
    homology = IntegralEquivariantHomology(
        interval, action, relative_to=boundary
    )

    induced = homology.induced_map(reflection, 1)

    assert induced.source_betti_number == 1
    assert induced.source_torsion_invariants == ()
    assert induced.matrix == Matrix([[-1]])
    assert homology.generator_maps(1) == (induced,)


def test_integral_equivariant_homology_supports_reduced_homology():
    disconnected = SimplicialComplex({0, 1}, [{0}, {1}])
    swap = Permutation([1, 0])
    action = PermutationAction((0, 1), [swap])
    homology = IntegralEquivariantHomology(disconnected, action, reduced=True)

    induced = homology.induced_map(swap, 0)

    assert induced.source_betti_number == 1
    assert induced.source_torsion_invariants == ()
    assert induced.matrix == Matrix([[-1]])


def test_integral_equivariant_homology_validates_action_and_element():
    path = SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}])
    invalid = PermutationAction((0, 1, 2), [Permutation([1, 2, 0])])
    with pytest.raises(ValueError, match="preserve the simplicial complex"):
        IntegralEquivariantHomology(path, invalid)

    discrete = SimplicialComplex({0, 1, 2}, [{0}, {1}, {2}])
    action = PermutationAction((0, 1, 2), [Permutation([1, 0, 2])])
    homology = IntegralEquivariantHomology(discrete, action)
    transposition = Permutation([1, 0, 2])

    with pytest.raises(ValueError, match="not in the acting group"):
        homology.induced_map(Permutation([1, 2, 0]), 0)
    with pytest.raises(ValueError, match="degree must be"):
        homology.induced_map(transposition, -1)
    with pytest.raises(ValueError, match="degree must be"):
        homology.induced_map(transposition, True)


def test_integral_equivariant_homology_validates_relative_subcomplex():
    interval = SimplicialComplex({0, 1}, [{0, 1}])
    endpoint = SimplicialComplex({0}, [{0}])
    swap_action = PermutationAction((0, 1), [Permutation([1, 0])])

    with pytest.raises(ValueError, match="relative complex must be invariant"):
        IntegralEquivariantHomology(
            interval, swap_action, relative_to=endpoint
        )


def test_integral_equivariant_homology_forwards_resource_limits():
    interval = SimplicialComplex({0, 1}, [{0, 1}])
    identity_action = PermutationAction((0, 1), [])
    homology = IntegralEquivariantHomology(
        interval, identity_action, max_faces=1
    )

    from pycombtop import HomologyResourceLimit

    with pytest.raises(HomologyResourceLimit, match="face enumeration"):
        homology.induced_map(Permutation(size=2), 0)
