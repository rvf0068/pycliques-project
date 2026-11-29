import pytest
from pycombtop import (
    PermutationAction,
    Poset,
    SimplicialComplex,
    boolean_lattice,
    order_complex,
    partition_lattice,
    poset_automorphism_action,
)
from sympy.combinatorics import Permutation, PermutationGroup


def test_permutation_action_on_labeled_set():
    action = PermutationAction(
        ("a", "b", "c"),
        [Permutation([1, 0, 2]), Permutation([1, 2, 0])],
    )

    assert action.group.order() == 6
    assert action.orbit("a") == ("a", "b", "c")
    assert action.orbits() == (("a", "b", "c"),)
    assert action.fixed_points() == ()
    assert action.stabilizer("a").order() == 2
    assert action.image("a", Permutation([0, 2, 1])) == "a"
    assert action.is_invariant({"a", "b", "c"})
    assert not action.is_invariant({"a"})


def test_accepts_sympy_permutation_group():
    group = PermutationGroup([Permutation([1, 0, 2])])
    action = PermutationAction(("left", "right", "fixed"), group)

    assert action.group.order() == 2
    assert action.fixed_points() == ("fixed",)
    assert action.image("left", Permutation([1, 0, 2])) == "right"
    with pytest.raises(ValueError, match="not in the acting group"):
        action.image("left", Permutation([0, 2, 1]))


def test_trivial_action_and_empty_generators():
    action = PermutationAction(("x", "y"), [])
    assert action.group.order() == 1
    assert action.orbits() == (("x",), ("y",))
    assert action.fixed_points() == ("x", "y")


def test_action_validates_simplicial_automorphisms():
    complex_ = SimplicialComplex(
        {"a", "b", "c"}, facet_set=[{"a", "b"}, {"b", "c"}, {"a", "c"}]
    )
    action = PermutationAction(("a", "b", "c"), [Permutation([1, 2, 0])])
    action.validate_complex(complex_)

    invalid = PermutationAction(("a", "b", "c"), [Permutation([1, 0, 2])])
    path = SimplicialComplex({"a", "b", "c"}, facet_set=[{"a", "b"}, {"b", "c"}])
    with pytest.raises(ValueError, match="preserve the simplicial complex"):
        invalid.validate_complex(path)


def test_action_validates_poset_automorphisms():
    poset = boolean_lattice(2)
    elements = poset.elements
    index = {x: i for i, x in enumerate(elements)}

    def swap(x):
        return frozenset(1 - v for v in x)

    generator = Permutation([index[swap(x)] for x in elements], size=len(elements))
    PermutationAction(elements, [generator]).validate_poset(poset)

    chain = Poset((0, 1, 2), ((0, 1), (1, 2)))
    invalid = PermutationAction(chain.elements, [Permutation([2, 1, 0])])
    with pytest.raises(ValueError, match="poset automorphism"):
        invalid.validate_poset(chain)


def test_invariant_subcomplex_validation():
    ambient = SimplicialComplex({0, 1, 2}, facet_set=[{0, 1}, {1, 2}, {0, 2}])
    action = PermutationAction((0, 1, 2), [Permutation([1, 2, 0])])
    invariant = SimplicialComplex({0, 1, 2}, facet_set=[{0}, {1}, {2}])
    action.validate_invariant_subcomplex(ambient, invariant)

    mismatched = PermutationAction((0, 1), [Permutation([1, 0])])
    with pytest.raises(ValueError, match="action elements must equal"):
        mismatched.validate_invariant_subcomplex(ambient, invariant)

    path = SimplicialComplex({0, 1, 2}, facet_set=[{0, 1}, {1, 2}])
    nonautomorphism = PermutationAction((0, 1, 2), [Permutation([1, 2, 0])])
    with pytest.raises(ValueError, match="preserve the simplicial complex"):
        nonautomorphism.validate_invariant_subcomplex(path, invariant)

    noninvariant = SimplicialComplex({0}, facet_set=[{0}])
    with pytest.raises(ValueError, match="must be invariant"):
        action.validate_invariant_subcomplex(ambient, noninvariant)


def test_poset_automorphism_action_on_rank_selected_boolean_lattice():
    poset = boolean_lattice(3, ranks=(1, 2))
    ground_generators = (
        {0: 1, 1: 0, 2: 2},
        {0: 1, 1: 2, 2: 0},
    )
    generator_maps = tuple(
        {face: frozenset(permutation[vertex] for vertex in face) for face in poset}
        for permutation in ground_generators
    )

    action = poset_automorphism_action(poset, generator_maps)

    assert action.elements == poset.elements
    assert action.group.order() == 6
    action.validate_poset(poset)
    action.validate_complex(order_complex(poset))


def test_poset_automorphism_action_validates_generator_maps():
    chain = Poset((0, 1, 2), ((0, 1), (1, 2)))

    with pytest.raises(TypeError, match="poset must be"):
        poset_automorphism_action(object(), ())
    with pytest.raises(TypeError, match="iterable of mappings"):
        poset_automorphism_action(chain, {0: 0, 1: 1, 2: 2})
    with pytest.raises(TypeError, match="iterable of mappings"):
        poset_automorphism_action(chain, object())
    with pytest.raises(TypeError, match="each generator map must be a mapping"):
        poset_automorphism_action(chain, (object(),))
    with pytest.raises(TypeError, match="generator map images must be hashable"):
        poset_automorphism_action(chain, ({0: [], 1: 1, 2: 2},))
    with pytest.raises(ValueError, match="must be total"):
        poset_automorphism_action(chain, ({0: 0, 1: 1},))
    with pytest.raises(ValueError, match="must be a bijection"):
        poset_automorphism_action(chain, ({0: 0, 1: 0, 2: 2},))
    with pytest.raises(ValueError, match="poset automorphism"):
        poset_automorphism_action(chain, ({0: 2, 1: 1, 2: 0},))

    trivial = poset_automorphism_action(chain, ())
    assert trivial.group.order() == 1


def test_poset_automorphism_action_on_rank_selected_partition_lattice():
    poset = partition_lattice(4, ranks=(1, 2))
    ground_generators = (
        {0: 1, 1: 0, 2: 2, 3: 3},
        {0: 1, 1: 2, 2: 3, 3: 0},
    )
    generator_maps = tuple(
        {
            part: frozenset(
                frozenset(permutation[vertex] for vertex in block) for block in part
            )
            for part in poset
        }
        for permutation in ground_generators
    )

    action = poset_automorphism_action(poset, generator_maps)

    assert action.group.order() == 24
    action.validate_complex(order_complex(poset))
