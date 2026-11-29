import pytest
from pycombtop import (
    Poset,
    PosetHomotopyCertificate,
    PosetHomotopyEquivalenceCertificate,
    PosetMap,
    compose_poset_maps,
    identity_poset_map,
    verify_poset_homotopy_certificate,
    verify_poset_homotopy_equivalence,
)


def test_poset_map_validation_and_read_only_mapping():
    chain = Poset((0, 1), ((0, 1),))
    point = Poset(("p",))

    mapping = PosetMap(chain, point, {0: "p", 1: "p"})
    assert mapping(0) == "p"
    assert dict(mapping.element_map) == {0: "p", 1: "p"}
    assert type(mapping.element_map).__name__ == "mappingproxy"

    with pytest.raises(TypeError, match="source and target"):
        PosetMap(object(), point, {})
    with pytest.raises(TypeError, match="element_map"):
        PosetMap(chain, point, ())
    with pytest.raises(ValueError, match="exactly source.elements"):
        PosetMap(chain, point, {0: "p"})
    with pytest.raises(ValueError, match="target.elements"):
        PosetMap(chain, point, {0: "p", 1: "q"})
    with pytest.raises(TypeError, match="images must be hashable"):
        PosetMap(chain, point, {0: [], 1: []})
    with pytest.raises(ValueError, match="order-preserving"):
        PosetMap(chain, chain, {0: 1, 1: 0})


def test_poset_map_composition_identity_and_order_complex_bridge():
    source = Poset((0, 1, 2), ((0, 1), (1, 2)))
    middle = Poset(("a", "b"), (("a", "b"),))
    target = Poset(("false", "true"), (("false", "true"),))

    first = PosetMap(source, middle, {0: "a", 1: "a", 2: "b"})
    second = PosetMap(middle, target, {"a": "false", "b": "true"})
    composite = compose_poset_maps(first, second)

    assert {x: composite(x) for x in source} == {
        0: "false",
        1: "false",
        2: "true",
    }
    assert compose_poset_maps(identity_poset_map(source), first) == first
    assert compose_poset_maps(first, identity_poset_map(middle)) == first
    with pytest.raises(ValueError, match="target of first"):
        compose_poset_maps(first, identity_poset_map(target))
    with pytest.raises(TypeError, match="PosetMap"):
        compose_poset_maps(first, object())

    simplicial_map = first.to_simplicial_map()
    assert simplicial_map.image_simplex({0, 1, 2}) == {"a", "b"}


def test_poset_homotopy_certificate_accepts_pointwise_zig_zag():
    chain = Poset((0, 1, 2), ((0, 1), (1, 2)))
    constant_0 = PosetMap(chain, chain, {0: 0, 1: 0, 2: 0})
    constant_1 = PosetMap(chain, chain, {0: 1, 1: 1, 2: 1})
    constant_2 = PosetMap(chain, chain, {0: 2, 1: 2, 2: 2})
    identity = identity_poset_map(chain)

    certificate = PosetHomotopyCertificate(
        (constant_0, constant_1, constant_2, identity)
    )
    assert verify_poset_homotopy_certificate(certificate)
    assert verify_poset_homotopy_certificate(PosetHomotopyCertificate((identity,)))


def test_poset_homotopy_certificate_rejects_incomparable_or_incompatible_maps():
    diamond = Poset(
        ("0", "a", "b", "1"),
        (("0", "a"), ("0", "b"), ("a", "1"), ("b", "1")),
    )
    source = Poset((0, 1), ((0, 1),))
    first = PosetMap(source, diamond, {0: "a", 1: "1"})
    second = PosetMap(source, diamond, {0: "b", 1: "1"})
    assert not verify_poset_homotopy_certificate(
        PosetHomotopyCertificate((first, second))
    )

    other_source = Poset((0, 1), ((1, 0),))
    incompatible = PosetMap(other_source, diamond, {0: "1", 1: "a"})
    assert not verify_poset_homotopy_certificate(
        PosetHomotopyCertificate((first, incompatible))
    )
    assert not verify_poset_homotopy_certificate(PosetHomotopyCertificate(()))
    assert not verify_poset_homotopy_certificate(object())


def test_poset_homotopy_equivalence_certificate_for_chain_to_point():
    chain = Poset((0, 1, 2), ((0, 1), (1, 2)))
    point = Poset(("p",))
    forward = PosetMap(chain, point, {0: "p", 1: "p", 2: "p"})
    backward = PosetMap(point, chain, {"p": 0})

    constant_0 = compose_poset_maps(forward, backward)
    constant_1 = PosetMap(chain, chain, {0: 1, 1: 1, 2: 1})
    constant_2 = PosetMap(chain, chain, {0: 2, 1: 2, 2: 2})
    source_homotopy = PosetHomotopyCertificate(
        (constant_0, constant_1, constant_2, identity_poset_map(chain))
    )
    target_homotopy = PosetHomotopyCertificate(
        (compose_poset_maps(backward, forward), identity_poset_map(point))
    )

    certificate = PosetHomotopyEquivalenceCertificate(
        forward,
        backward,
        source_homotopy,
        target_homotopy,
    )
    assert verify_poset_homotopy_equivalence(certificate)

    wrong_endpoints = PosetHomotopyEquivalenceCertificate(
        forward,
        backward,
        PosetHomotopyCertificate((identity_poset_map(chain),)),
        target_homotopy,
    )
    assert not verify_poset_homotopy_equivalence(wrong_endpoints)

    malformed = PosetHomotopyEquivalenceCertificate(
        forward,
        backward,
        source_homotopy,
        PosetHomotopyCertificate(()),
    )
    assert not verify_poset_homotopy_equivalence(malformed)
    assert not verify_poset_homotopy_equivalence(object())


def test_poset_homotopy_equivalence_rejects_incompatible_maps():
    first = Poset((0,))
    second = Poset(("a",))
    third = Poset(("b",))
    forward = PosetMap(first, second, {0: "a"})
    wrong_backward = PosetMap(third, first, {"b": 0})
    certificate = PosetHomotopyEquivalenceCertificate(
        forward,
        wrong_backward,
        PosetHomotopyCertificate((identity_poset_map(first),)),
        PosetHomotopyCertificate((identity_poset_map(second),)),
    )
    assert not verify_poset_homotopy_equivalence(certificate)


def test_poset_adjunction_produces_finite_space_homotopy_equivalence():
    from pycombtop import (
        PosetAdjunctionCertificate,
        poset_homotopy_equivalence_from_adjunction,
        verify_poset_adjunction_certificate,
    )

    source = Poset((0, 1, 2), ((0, 1), (1, 2)))
    target = Poset(("a", "b"), (("a", "b"),))
    left = PosetMap(source, target, {0: "a", 1: "a", 2: "b"})
    right = PosetMap(target, source, {"a": 1, "b": 2})
    adjunction = PosetAdjunctionCertificate(left, right)

    assert verify_poset_adjunction_certificate(adjunction)
    equivalence = poset_homotopy_equivalence_from_adjunction(adjunction)
    assert verify_poset_homotopy_equivalence(equivalence)
    assert equivalence.forward == left
    assert equivalence.backward == right
    assert equivalence.source_homotopy.maps == (
        compose_poset_maps(left, right),
        identity_poset_map(source),
    )
    assert equivalence.target_homotopy.maps == (
        compose_poset_maps(right, left),
        identity_poset_map(target),
    )


def test_poset_adjunction_verifier_rejects_invalid_pairs_and_empty_case():
    from pycombtop import (
        PosetAdjunctionCertificate,
        poset_homotopy_equivalence_from_adjunction,
        verify_poset_adjunction_certificate,
    )

    source = Poset((0, 1), ((0, 1),))
    target = Poset(("a", "b"), (("a", "b"),))
    left = PosetMap(source, target, {0: "a", 1: "b"})
    bad_right = PosetMap(target, source, {"a": 0, "b": 0})
    invalid = PosetAdjunctionCertificate(left, bad_right)

    assert not verify_poset_adjunction_certificate(invalid)
    with pytest.raises(ValueError, match="verified poset adjunction"):
        poset_homotopy_equivalence_from_adjunction(invalid)

    # The unit holds, but the counit fails at target element "a".
    counit_source = Poset((0, 1), ((0, 1),))
    counit_target = Poset(("a", "b"), (("a", "b"),))
    counit_left = PosetMap(counit_source, counit_target, {0: "b", 1: "b"})
    counit_right = PosetMap(counit_target, counit_source, {"a": 0, "b": 1})
    assert not verify_poset_adjunction_certificate(
        PosetAdjunctionCertificate(counit_left, counit_right)
    )
    assert not verify_poset_adjunction_certificate(object())

    empty = Poset(())
    empty_map = PosetMap(empty, empty, {})
    empty_adjunction = PosetAdjunctionCertificate(empty_map, empty_map)
    assert verify_poset_adjunction_certificate(empty_adjunction)
    assert verify_poset_homotopy_equivalence(
        poset_homotopy_equivalence_from_adjunction(empty_adjunction)
    )


def test_poset_adjunction_verifier_rejects_malformed_maps_and_endpoints():
    from typing import cast

    from pycombtop import (
        PosetAdjunctionCertificate,
        verify_poset_adjunction_certificate,
    )

    source = Poset((0, 1), ((0, 1),))
    target = Poset(("a", "b"), (("a", "b"),))
    left = PosetMap(source, target, {0: "a", 1: "b"})
    right = PosetMap(target, source, {"a": 0, "b": 1})

    malformed = PosetAdjunctionCertificate(cast(PosetMap, object()), right)
    assert not verify_poset_adjunction_certificate(malformed)

    other_source = Poset(("x", "y"), (("x", "y"),))
    mismatched_right = PosetMap(target, other_source, {"a": "x", "b": "y"})
    assert not verify_poset_adjunction_certificate(
        PosetAdjunctionCertificate(left, mismatched_right)
    )
