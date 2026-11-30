"""Tests for finite-quotient homomorphism obstructions."""

import pycombtop
import pytest
from sympy.combinatorics import Permutation, PermutationGroup


def symmetric_group_3():
    return PermutationGroup(Permutation(0, 1), Permutation(0, 1, 2))


def _torus_homology_wedge():
    """Return S^1 wedge S^1 wedge S^2."""
    first = pycombtop.sphere_complex(1)
    second = pycombtop.sphere_complex(1)
    second_base = min(second.vertex_set)
    rename = {vertex: f"circle-{vertex}" for vertex in second.base_set}
    second = pycombtop.relabel_complex(second, rename)
    base = min(first.vertex_set)
    two_circles = pycombtop.wedge_sum(first, second, base, rename[second_base])
    sphere = pycombtop.sphere_complex(2)
    sphere_base = min(sphere.vertex_set)
    sphere_rename = {vertex: f"sphere-{vertex}" for vertex in sphere.base_set}
    sphere = pycombtop.relabel_complex(sphere, sphere_rename)
    return pycombtop.wedge_sum(two_circles, sphere, base, sphere_rename[sphere_base])


def test_count_homomorphisms_from_free_group():
    presentation = pycombtop.CellularPresentation((1, 2), ())
    result = pycombtop.count_presentation_homomorphisms(
        presentation, symmetric_group_3()
    )

    assert result.count == 36
    assert result.assignments_examined == 36
    assert not result.limited


def test_count_homomorphisms_from_cyclic_order_two_group():
    presentation = pycombtop.CellularPresentation((1,), ((1, 1),))
    result = pycombtop.count_presentation_homomorphisms(
        presentation, symmetric_group_3()
    )

    # The images are the identity and the three transpositions.
    assert result.count == 4


def test_trivial_presentation_has_one_homomorphism():
    presentation = pycombtop.CellularPresentation((), ((),))
    result = pycombtop.count_presentation_homomorphisms(
        presentation, symmetric_group_3()
    )

    assert result.count == 1


def test_assignment_budget_returns_unknown_not_partial_count():
    presentation = pycombtop.CellularPresentation((1, 2), ())
    result = pycombtop.count_presentation_homomorphisms(
        presentation, symmetric_group_3(), max_assignments=35
    )

    assert result.count is None
    assert result.limited
    assert result.assignments_examined == 0
    assert result.total_assignments == 36


def test_invalid_inputs_are_rejected():
    presentation = pycombtop.CellularPresentation((1,), ())
    with pytest.raises(TypeError, match="CellularPresentation"):
        pycombtop.count_presentation_homomorphisms(object(), symmetric_group_3())
    with pytest.raises(TypeError, match="PermutationGroup"):
        pycombtop.count_presentation_homomorphisms(presentation, object())
    with pytest.raises(ValueError, match="positive integer"):
        pycombtop.count_presentation_homomorphisms(
            presentation, symmetric_group_3(), max_assignments=0
        )


def test_finite_quotients_distinguish_torus_from_same_homology_wedge():
    torus = pycombtop.torus_complex()
    wedge = _torus_homology_wedge()
    group = symmetric_group_3()

    result = pycombtop.compare_homotopy(
        torus,
        wedge,
        fields=(2, "Q"),
        finite_quotient_groups=(group,),
        backend="python",
    )

    assert result.field_profiles == (
        (2, (0, 2, 1), (0, 2, 1)),
        ("Q", (0, 2, 1), (0, 2, 1)),
    )
    assert result.status is pycombtop.HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT
    assert result.finite_quotient_profiles == ((6, 18, 36),)


def test_finite_quotient_budget_is_inconclusive():
    torus = pycombtop.torus_complex()
    wedge = _torus_homology_wedge()
    result = pycombtop.compare_homotopy(
        torus,
        wedge,
        finite_quotient_groups=(symmetric_group_3(),),
        max_finite_quotient_assignments=35,
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.finite_quotient_profiles == ()


def test_finite_quotients_require_connected_inputs():
    disconnected = pycombtop.SimplicialComplex({0, 1}, [{0}, {1}])
    with pytest.raises(ValueError, match="connected"):
        pycombtop.compare_homotopy(
            disconnected,
            disconnected,
            finite_quotient_groups=(symmetric_group_3(),),
            backend="python",
        )


def test_negative_generator_letters_are_evaluated_with_inverses():
    presentation = pycombtop.CellularPresentation((1,), ((1, -1),))
    result = pycombtop.count_presentation_homomorphisms(
        presentation, symmetric_group_3()
    )

    assert result.count == 6
    assert result.assignments_examined == 6


def test_matching_finite_quotient_counts_remain_inconclusive():
    point = pycombtop.SimplicialComplex({"p"}, [{"p"}])
    result = pycombtop.compare_homotopy(
        point,
        point,
        finite_quotient_groups=(symmetric_group_3(),),
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert result.finite_quotient_profiles == ((6, 1, 1),)
    assert "selected finite-quotient homomorphism counts also agree" in result.reason


@pytest.mark.parametrize("limited_call", [1, 2])
def test_finite_quotient_presentation_letter_budget_is_inconclusive(
    monkeypatch, limited_call
):
    from types import SimpleNamespace

    from pycombtop.fundamental_group import CellularPresentation

    calls = 0

    def stub_reduction(presentation, *, max_total_letters):
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            reduced=CellularPresentation((), ()),
            limited=calls == limited_call,
        )

    monkeypatch.setattr(
        "pycombtop.homotopy_comparison.reduce_cellular_presentation",
        stub_reduction,
    )
    torus = pycombtop.torus_complex()
    result = pycombtop.compare_homotopy(
        torus,
        torus,
        finite_quotient_groups=(symmetric_group_3(),),
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert "presentation simplification" in result.reason
    assert result.finite_quotient_profiles == ()
    assert calls == limited_call


def test_finite_quotient_resource_limit_is_inconclusive(monkeypatch):
    from pycombtop.homology_backend import HomologyResourceLimit

    def raise_resource_limit(complex_):
        raise HomologyResourceLimit("cellular presentation budget exhausted")

    monkeypatch.setattr(
        "pycombtop.homotopy_comparison.cellular_presentation",
        raise_resource_limit,
    )
    torus = pycombtop.torus_complex()
    result = pycombtop.compare_homotopy(
        torus,
        torus,
        finite_quotient_groups=(symmetric_group_3(),),
        backend="python",
    )

    assert result.status is pycombtop.HomotopyComparisonStatus.INCONCLUSIVE
    assert "finite-quotient comparison exceeded a resource limit" in result.reason
    assert "cellular presentation budget exhausted" in (result.diagnostic or "")
