import pytest
from pycombtop import (
    Poset,
    PosetClosureOperatorCertificate,
    PosetInteriorOperatorCertificate,
    PosetMap,
    poset_adjunction_from_closure_operator,
    poset_adjunction_from_interior_operator,
    poset_homotopy_equivalence_from_adjunction,
    quillen_fiber_certificate_from_adjunction,
    verify_poset_adjunction_certificate,
    verify_poset_closure_operator,
    verify_poset_homotopy_equivalence,
    verify_poset_interior_operator,
    verify_quillen_fiber_certificate,
)


def test_closure_operator_induces_fixed_point_adjunction_and_certificates():
    poset = Poset((0, 1, 2), ((0, 1), (1, 2)))
    closure = PosetMap(poset, poset, {0: 1, 1: 1, 2: 2})
    certificate = PosetClosureOperatorCertificate(closure)

    assert verify_poset_closure_operator(certificate)
    adjunction = poset_adjunction_from_closure_operator(certificate)
    fixed = adjunction.left_adjoint.target
    assert fixed.elements == (1, 2)
    assert dict(adjunction.left_adjoint.element_map) == {0: 1, 1: 1, 2: 2}
    assert dict(adjunction.right_adjoint.element_map) == {1: 1, 2: 2}
    assert verify_poset_adjunction_certificate(adjunction)

    equivalence = poset_homotopy_equivalence_from_adjunction(adjunction)
    assert verify_poset_homotopy_equivalence(equivalence)
    fibers = quillen_fiber_certificate_from_adjunction(adjunction)
    assert verify_quillen_fiber_certificate(
        poset,
        fixed,
        closure.element_map,
        fibers,
    )


def test_interior_operator_induces_fixed_point_adjunction_and_certificates():
    poset = Poset((0, 1, 2, 3), ((0, 1), (1, 2), (2, 3)))
    interior = PosetMap(poset, poset, {0: 0, 1: 0, 2: 2, 3: 2})
    certificate = PosetInteriorOperatorCertificate(interior)

    assert verify_poset_interior_operator(certificate)
    adjunction = poset_adjunction_from_interior_operator(certificate)
    fixed = adjunction.left_adjoint.source
    assert fixed.elements == (0, 2)
    assert dict(adjunction.left_adjoint.element_map) == {0: 0, 2: 2}
    assert dict(adjunction.right_adjoint.element_map) == {
        0: 0,
        1: 0,
        2: 2,
        3: 2,
    }
    assert verify_poset_adjunction_certificate(adjunction)

    equivalence = poset_homotopy_equivalence_from_adjunction(adjunction)
    assert verify_poset_homotopy_equivalence(equivalence)
    fibers = quillen_fiber_certificate_from_adjunction(adjunction)
    assert verify_quillen_fiber_certificate(
        fixed,
        poset,
        adjunction.left_adjoint.element_map,
        fibers,
    )


def test_closure_operator_verifier_rejects_invalid_and_malformed_inputs():
    chain = Poset((0, 1), ((0, 1),))
    interior_only = PosetMap(chain, chain, {0: 0, 1: 0})
    assert not verify_poset_closure_operator(
        PosetClosureOperatorCertificate(interior_only)
    )
    with pytest.raises(ValueError, match="verified poset closure operator"):
        poset_adjunction_from_closure_operator(
            PosetClosureOperatorCertificate(interior_only)
        )

    longer_chain = Poset((0, 1, 2), ((0, 1), (1, 2)))
    non_idempotent = PosetMap(longer_chain, longer_chain, {0: 1, 1: 2, 2: 2})
    assert not verify_poset_closure_operator(
        PosetClosureOperatorCertificate(non_idempotent)
    )
    assert not verify_poset_closure_operator(object())

    other = Poset((0, 1))
    non_endomorphism = PosetMap(chain, other, {0: 0, 1: 0})
    assert not verify_poset_closure_operator(
        PosetClosureOperatorCertificate(non_endomorphism)
    )


def test_interior_operator_verifier_rejects_invalid_and_malformed_inputs():
    chain = Poset((0, 1), ((0, 1),))
    closure_only = PosetMap(chain, chain, {0: 1, 1: 1})
    assert not verify_poset_interior_operator(
        PosetInteriorOperatorCertificate(closure_only)
    )
    with pytest.raises(ValueError, match="verified poset interior operator"):
        poset_adjunction_from_interior_operator(
            PosetInteriorOperatorCertificate(closure_only)
        )

    longer_chain = Poset((0, 1, 2), ((0, 1), (1, 2)))
    non_idempotent = PosetMap(longer_chain, longer_chain, {0: 0, 1: 0, 2: 1})
    assert not verify_poset_interior_operator(
        PosetInteriorOperatorCertificate(non_idempotent)
    )
    assert not verify_poset_interior_operator(object())


def test_empty_poset_has_empty_closure_and_interior_operators():
    empty = Poset(())
    identity = PosetMap(empty, empty, {})
    closure = PosetClosureOperatorCertificate(identity)
    interior = PosetInteriorOperatorCertificate(identity)

    assert verify_poset_closure_operator(closure)
    assert verify_poset_interior_operator(interior)
    assert verify_poset_adjunction_certificate(
        poset_adjunction_from_closure_operator(closure)
    )
    assert verify_poset_adjunction_certificate(
        poset_adjunction_from_interior_operator(interior)
    )


def test_adjunction_constructor_rejects_malformed_certificate():
    with pytest.raises(ValueError, match="verified poset closure operator"):
        poset_adjunction_from_closure_operator(object())
    with pytest.raises(ValueError, match="verified poset interior operator"):
        poset_adjunction_from_interior_operator(object())


def test_operator_verifiers_reject_malformed_operator_payloads():
    from typing import cast

    assert not verify_poset_closure_operator(
        PosetClosureOperatorCertificate(cast(PosetMap, object()))
    )
    assert not verify_poset_interior_operator(
        PosetInteriorOperatorCertificate(cast(PosetMap, object()))
    )


def test_operator_verifier_rejects_an_image_outside_the_endomorphism_poset():
    poset = Poset((0,))
    other = Poset((1,))
    operator = PosetMap(poset, other, {0: 1})

    # Simulate a forged PosetMap whose endpoints are reset after construction.
    operator.target = poset
    assert not verify_poset_closure_operator(PosetClosureOperatorCertificate(operator))


def test_operator_verifier_fails_closed_on_relation_errors(monkeypatch):
    from collections.abc import Hashable

    poset = Poset((0,))
    operator = PosetMap(poset, poset, {0: 0})

    def failing_leq(self: Poset, lower: Hashable, upper: Hashable) -> bool:
        raise ValueError("synthetic malformed relation")

    monkeypatch.setattr(Poset, "leq", failing_leq)
    assert not verify_poset_closure_operator(PosetClosureOperatorCertificate(operator))


def test_operator_verifiers_revalidate_mutated_maps():
    diamond = Poset(
        ("0", "a", "b", "1"),
        (("0", "a"), ("0", "b"), ("a", "1"), ("b", "1")),
    )
    identity = {point: point for point in diamond}

    forged_closure = PosetMap(diamond, diamond, identity)
    forged_closure._element_map = {
        "0": "b",
        "a": "a",
        "b": "b",
        "1": "1",
    }
    closure_certificate = PosetClosureOperatorCertificate(forged_closure)
    assert not verify_poset_closure_operator(closure_certificate)
    with pytest.raises(ValueError, match="verified poset closure operator"):
        poset_adjunction_from_closure_operator(closure_certificate)

    forged_interior = PosetMap(diamond, diamond, identity)
    forged_interior._element_map = {
        "0": "0",
        "a": "a",
        "b": "b",
        "1": "a",
    }
    interior_certificate = PosetInteriorOperatorCertificate(forged_interior)
    assert not verify_poset_interior_operator(interior_certificate)
    with pytest.raises(ValueError, match="verified poset interior operator"):
        poset_adjunction_from_interior_operator(interior_certificate)

    malformed_domain = PosetMap(diamond, diamond, identity)
    malformed_domain._element_map = {"0": "0", "a": "a", "b": "b"}
    assert not verify_poset_closure_operator(
        PosetClosureOperatorCertificate(malformed_domain)
    )


def test_operator_verifiers_reject_malformed_element_map_payloads():
    poset = Poset((0,))
    closure = PosetMap(poset, poset, {0: 0})
    object.__setattr__(closure, "_element_map", [])
    assert not verify_poset_closure_operator(PosetClosureOperatorCertificate(closure))

    interior = PosetMap(poset, poset, {0: 0})
    object.__setattr__(interior, "_element_map", [])
    interior_certificate = PosetInteriorOperatorCertificate(interior)
    assert not verify_poset_interior_operator(interior_certificate)
