"""Tests for exact integral equivariant homology."""

import pytest

pycombtop = __import__("pycombtop")
sympy = __import__("sympy")


PermutationAction = pycombtop.PermutationAction
SimplicialComplex = pycombtop.SimplicialComplex
Permutation = __import__("sympy.combinatorics", fromlist=["Permutation"]).Permutation
Matrix = sympy.Matrix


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
    module = __import__("pyhomrep", fromlist=["IntegralEquivariantHomology"])
    return module.IntegralEquivariantHomology(*args, **kwargs)


def test_integral_group_action_on_projective_plane_torsion():
    projective_plane = SimplicialComplex({1, 2, 3, 4, 5, 6}, RP2_FACETS)
    involution = Permutation([0, 1, 3, 2, 5, 4])
    action = PermutationAction((1, 2, 3, 4, 5, 6), [involution])
    homology = _integral_equivariant_homology(projective_plane, action)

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
    homology = _integral_equivariant_homology(interval, action, relative_to=boundary)

    induced = homology.induced_map(reflection, 1)

    assert induced.source_betti_number == 1
    assert induced.source_torsion_invariants == ()
    assert induced.matrix == sympy.Matrix([[-1]])
    assert homology.generator_maps(1) == (induced,)


def test_integral_equivariant_homology_supports_reduced_homology():
    disconnected = SimplicialComplex({0, 1}, [{0}, {1}])
    swap = Permutation([1, 0])
    action = PermutationAction((0, 1), [swap])
    homology = _integral_equivariant_homology(disconnected, action, reduced=True)

    induced = homology.induced_map(swap, 0)

    assert induced.source_betti_number == 1
    assert induced.source_torsion_invariants == ()
    assert induced.matrix == sympy.Matrix([[-1]])


def test_integral_equivariant_homology_validates_action_and_element():
    path = SimplicialComplex({0, 1, 2}, [{0, 1}, {1, 2}])
    invalid = PermutationAction((0, 1, 2), [Permutation([1, 2, 0])])
    with pytest.raises(ValueError, match="preserve the simplicial complex"):
        _integral_equivariant_homology(path, invalid)

    discrete = SimplicialComplex({0, 1, 2}, [{0}, {1}, {2}])
    action = PermutationAction((0, 1, 2), [Permutation([1, 0, 2])])
    homology = _integral_equivariant_homology(discrete, action)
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
        _integral_equivariant_homology(interval, swap_action, relative_to=endpoint)


def test_integral_equivariant_homology_forwards_resource_limits():
    interval = SimplicialComplex({0, 1}, [{0, 1}])
    identity_action = PermutationAction((0, 1), [])
    homology = _integral_equivariant_homology(interval, identity_action, max_faces=1)
    resource_limit = __import__("pycombtop").HomologyResourceLimit

    with pytest.raises(resource_limit, match="face enumeration"):
        homology.induced_map(Permutation(size=2), 0)


def test_integral_equivariant_homology_validates_constructor_arguments():
    interval = SimplicialComplex((0, 1), [{0, 1}])
    identity_action = PermutationAction((0, 1), [])

    with pytest.raises(TypeError, match="complex_ must be"):
        _integral_equivariant_homology(object(), identity_action)
    with pytest.raises(TypeError, match="action must be"):
        _integral_equivariant_homology(interval, object())
    with pytest.raises(TypeError, match="reduced must be"):
        _integral_equivariant_homology(interval, identity_action, reduced=1)
    with pytest.raises(TypeError, match="relative_to must be"):
        _integral_equivariant_homology(interval, identity_action, relative_to=object())
    with pytest.raises(ValueError, match="max_faces must be"):
        _integral_equivariant_homology(interval, identity_action, max_faces=0)
    with pytest.raises(ValueError, match="max_faces must be"):
        _integral_equivariant_homology(interval, identity_action, max_faces=True)
    with pytest.raises(ValueError, match="max_boundary_entries must be"):
        _integral_equivariant_homology(
            interval, identity_action, max_boundary_entries=0
        )
    with pytest.raises(ValueError, match="max_boundary_entries must be"):
        _integral_equivariant_homology(
            interval, identity_action, max_boundary_entries=True
        )


def test_integral_equivariant_homology_validates_permutation_argument():
    interval = SimplicialComplex((0, 1), [{0, 1}])
    identity_action = PermutationAction((0, 1), [])
    homology = _integral_equivariant_homology(interval, identity_action)

    with pytest.raises(TypeError, match="permutation must be"):
        homology.induced_map(object(), 0)
    with pytest.raises(ValueError, match="degree exceeds the action-set size"):
        homology.induced_map(Permutation([1, 0, 2]), 0)


def test_rational_invariant_betti_number_matches_signed_orbit_chains():
    from pyhomrep import OrbitChainComplex

    circle = SimplicialComplex((0, 1, 2), [{0, 1}, {1, 2}, {0, 2}])
    rotation = Permutation([1, 2, 0])
    rotation_action = PermutationAction((0, 1, 2), [rotation])
    rotation_homology = _integral_equivariant_homology(circle, rotation_action)
    rotation_orbits = OrbitChainComplex(circle, rotation_action)

    assert rotation_homology.rational_invariant_betti_number(1) == 1
    assert rotation_orbits.betti_number(1) == 1

    reflection = Permutation([1, 0, 2])
    reflection_action = PermutationAction((0, 1, 2), [reflection])
    reflection_homology = _integral_equivariant_homology(circle, reflection_action)
    reflection_orbits = OrbitChainComplex(circle, reflection_action)

    assert reflection_homology.rational_invariant_betti_number(1) == 0
    assert reflection_orbits.betti_number(1) == 0


def test_rational_invariant_betti_number_discards_integral_torsion():
    projective_plane = SimplicialComplex({1, 2, 3, 4, 5, 6}, RP2_FACETS)
    involution = Permutation([0, 1, 3, 2, 5, 4])
    action = PermutationAction((1, 2, 3, 4, 5, 6), [involution])
    homology = _integral_equivariant_homology(projective_plane, action)

    assert homology.generator_maps(1)[0].source_torsion_invariants == (2,)
    assert homology.rational_invariant_betti_number(1) == 0


def test_rational_invariant_betti_number_validates_degree():
    interval = SimplicialComplex((0, 1), [{0, 1}])
    action = PermutationAction((0, 1), [])
    homology = _integral_equivariant_homology(interval, action)

    with pytest.raises(ValueError, match="degree must be"):
        homology.rational_invariant_betti_number(-1)
    with pytest.raises(ValueError, match="degree must be"):
        homology.rational_invariant_betti_number(True)


def test_rational_invariant_betti_number_for_trivial_group_action():
    circle = SimplicialComplex((0, 1, 2), [{0, 1}, {1, 2}, {0, 2}])
    trivial_action = PermutationAction((0, 1, 2), [])
    homology = _integral_equivariant_homology(circle, trivial_action)

    assert homology.rational_invariant_betti_number(1) == 1
    assert homology.rational_invariant_betti_number(2) == 0


def test_rational_invariant_betti_number_intersects_multiple_generator_fixed_spaces():
    from pyhomrep import OrbitChainComplex

    circle = SimplicialComplex((0, 1, 2), [{0, 1}, {1, 2}, {0, 2}])
    rotation = Permutation([1, 2, 0])
    reflection = Permutation([1, 0, 2])
    dihedral_action = PermutationAction((0, 1, 2), [rotation, reflection])
    homology = _integral_equivariant_homology(circle, dihedral_action)
    orbit_chains = OrbitChainComplex(circle, dihedral_action)

    rotation_map, reflection_map = homology.generator_maps(1)
    assert rotation_map.matrix == Matrix([[1]])
    assert reflection_map.matrix == Matrix([[-1]])
    assert homology.rational_invariant_betti_number(1) == 0
    assert orbit_chains.betti_number(1) == 0


def _assert_endomorphism_matrices_agree_mod_torsion(actual, expected, torsion):
    """Compare endomorphism matrices in Smith generators."""
    assert actual.shape == expected.shape
    for row in range(actual.rows):
        if row < len(torsion):
            order = torsion[row]
            assert all(
                (int(actual[row, column]) - int(expected[row, column])) % order == 0
                for column in range(actual.cols)
            )
        else:
            assert actual[row, :] == expected[row, :]


def test_integral_group_relations_hold_on_torsion_homology():
    projective_plane = pycombtop.projective_plane_complex()
    facets = list(projective_plane.facet_set)
    facets.extend(
        {vertex + 6 for vertex in facet} for facet in projective_plane.facet_set
    )
    disjoint_union = SimplicialComplex(range(12), facets)

    swap_copies = Permutation(list(range(6, 12)) + list(range(6)))
    action = PermutationAction(tuple(range(12)), [swap_copies])
    homology = _integral_equivariant_homology(disjoint_union, action)

    generator_map = homology.generator_maps(1)[0]
    identity_map = homology.induced_map(Permutation(size=12), 1)

    assert generator_map.source_torsion_invariants == (2, 2)
    assert generator_map.target_torsion_invariants == (2, 2)
    _assert_endomorphism_matrices_agree_mod_torsion(
        generator_map.matrix * generator_map.matrix,
        identity_map.matrix,
        identity_map.target_torsion_invariants,
    )


def test_integral_rational_invariants_match_orbit_chains_on_sphere():
    from pyhomrep import OrbitChainComplex

    sphere = pycombtop.sphere_complex(2)
    transposition = Permutation([1, 0, 2, 3])
    four_cycle = Permutation([1, 2, 3, 0])
    action = PermutationAction(tuple(range(4)), [transposition, four_cycle])

    homology = _integral_equivariant_homology(sphere, action)
    orbit_chains = OrbitChainComplex(sphere, action)

    for degree in range(3):
        assert homology.rational_invariant_betti_number(
            degree
        ) == orbit_chains.betti_number(degree)

    assert tuple(result.matrix for result in homology.generator_maps(2)) == (
        Matrix([[-1]]),
        Matrix([[-1]]),
    )


def test_integral_equivariant_homology_on_rank_selected_boolean_order_complex():
    poset = pycombtop.boolean_lattice(3, ranks=(1, 2))
    ground_generators = (
        {0: 1, 1: 0, 2: 2},
        {0: 1, 1: 2, 2: 0},
    )
    generator_maps = tuple(
        {
            face: frozenset(permutation[vertex] for vertex in face)
            for face in poset
        }
        for permutation in ground_generators
    )
    action = pycombtop.poset_automorphism_action(poset, generator_maps)
    complex_ = pycombtop.order_complex(poset)
    homology = _integral_equivariant_homology(complex_, action)
    from pyhomrep import OrbitChainComplex

    orbit_chains = OrbitChainComplex(complex_, action)

    transposition, three_cycle = action.generators
    transposition_map = homology.induced_map(transposition, 1)
    three_cycle_map = homology.induced_map(three_cycle, 1)

    assert transposition_map.source_betti_number == 1
    assert transposition_map.source_torsion_invariants == ()
    assert transposition_map.matrix == Matrix([[-1]])
    assert three_cycle_map.matrix == Matrix([[1]])
    assert (
        homology.rational_invariant_betti_number(0) == orbit_chains.betti_number(0) == 1
    )
    assert (
        homology.rational_invariant_betti_number(1) == orbit_chains.betti_number(1) == 0
    )
