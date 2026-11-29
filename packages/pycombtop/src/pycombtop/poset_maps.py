"""Maps and homotopies of finite posets (finite T0 spaces).

A homotopy is represented by a finite zig-zag of order-preserving maps
whose consecutive maps are pointwise comparable in one direction. These
certificates concern finite-space homotopy, not simplicial contiguity.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from .posets import Poset

if TYPE_CHECKING:
    from .simplicial_maps import SimplicialMap


class PosetMap:
    """An order-preserving map between finite posets.

    The map is defined on every source element and takes values in the
    target. Its order-preservation is checked at construction. The immutable
    element_map property exposes the actual label map.

    to_simplicial_map induces the associated simplicial map between order
    complexes using the existing SimplicialMap machinery.
    """

    __slots__ = ("source", "target", "_element_map")

    def __init__(
        self,
        source: Poset,
        target: Poset,
        element_map: Mapping[Hashable, Hashable],
    ) -> None:
        if not isinstance(source, Poset) or not isinstance(target, Poset):
            raise TypeError("source and target must be Poset instances")
        if not isinstance(element_map, Mapping):
            raise TypeError("element_map must be a mapping")

        mapping = dict(element_map)
        if set(mapping) != set(source):
            raise ValueError("element_map must be defined on exactly source.elements")
        try:
            if any(image not in target for image in mapping.values()):
                raise ValueError("every image must belong to target.elements")
        except TypeError as error:
            raise TypeError("element map images must be hashable") from error
        if not source.is_order_preserving(target, mapping):
            raise ValueError("element_map must be order-preserving")

        self.source = source
        self.target = target
        self._element_map: Mapping[Hashable, Hashable] = MappingProxyType(mapping)

    @property
    def element_map(self) -> Mapping[Hashable, Hashable]:
        """Read-only map on all source elements."""
        return self._element_map

    def __call__(self, element: Hashable) -> Hashable:
        """Evaluate the map at a source element."""
        return self._element_map[element]

    def to_simplicial_map(self) -> SimplicialMap:
        """Return the induced simplicial map between the order complexes.

        An order-preserving map sends every chain to a chain, allowing
        repetitions; the induced simplicial map removes repeated image
        vertices in the usual way.
        """
        from .posets import order_complex
        from .simplicial_maps import SimplicialMap

        return SimplicialMap(
            order_complex(self.source),
            order_complex(self.target),
            self.element_map,
        )

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, PosetMap)
            and self.source == other.source
            and self.target == other.target
            and dict(self.element_map) == dict(other.element_map)
        )

    def __repr__(self) -> str:
        return f"PosetMap({dict(self.element_map)!r})"


def identity_poset_map(poset: Poset) -> PosetMap:
    """Return the identity order-preserving map on poset."""
    if not isinstance(poset, Poset):
        raise TypeError("poset must be a Poset")
    return PosetMap(poset, poset, {element: element for element in poset})


def compose_poset_maps(first: PosetMap, second: PosetMap) -> PosetMap:
    """Compose maps in application order: return second after first."""
    if not isinstance(first, PosetMap) or not isinstance(second, PosetMap):
        raise TypeError("both arguments must be PosetMap instances")
    if first.target != second.source:
        raise ValueError("the target of first must equal the source of second")
    return PosetMap(
        first.source,
        second.target,
        {element: second(first(element)) for element in first.source},
    )


@dataclass(frozen=True)
class PosetHomotopyCertificate:
    """A replayable finite-space homotopy between a sequence of maps.

    Every map must have the same source and target. Each consecutive pair
    must be pointwise comparable in a single direction: either
    f(x) <= g(x) for every source point, or the reverse for every point.
    The direction may change between consecutive pairs.
    """

    maps: tuple[PosetMap, ...]


def verify_poset_homotopy_certificate(
    certificate: PosetHomotopyCertificate,
) -> bool:
    """Verify a finite zig-zag of pointwise comparable order maps."""
    if not isinstance(certificate, PosetHomotopyCertificate):
        return False
    if not isinstance(certificate.maps, tuple):
        return False
    maps = certificate.maps
    if not maps or any(not isinstance(mapping, PosetMap) for mapping in maps):
        return False

    first = maps[0]
    if any(
        mapping.source != first.source or mapping.target != first.target
        for mapping in maps[1:]
    ):
        return False

    for lower_or_upper, other in zip(maps, maps[1:]):
        pointwise_forward = all(
            first.target.leq(lower_or_upper(element), other(element))
            for element in first.source
        )
        pointwise_backward = all(
            first.target.leq(other(element), lower_or_upper(element))
            for element in first.source
        )
        if not (pointwise_forward or pointwise_backward):
            return False
    return True


@dataclass(frozen=True)
class PosetHomotopyEquivalenceCertificate:
    """Finite-space homotopy equivalence data between two finite posets.

    forward maps source to target and backward maps target to source.
    source_homotopy must run from backward after forward to the identity
    on source. target_homotopy must run from forward after backward to
    the identity on target.
    """

    forward: PosetMap
    backward: PosetMap
    source_homotopy: PosetHomotopyCertificate
    target_homotopy: PosetHomotopyCertificate


def verify_poset_homotopy_equivalence(
    certificate: PosetHomotopyEquivalenceCertificate,
) -> bool:
    """Verify both inverse-map homotopies in a finite-space equivalence."""
    if not isinstance(certificate, PosetHomotopyEquivalenceCertificate):
        return False
    forward = certificate.forward
    backward = certificate.backward
    if not isinstance(forward, PosetMap) or not isinstance(backward, PosetMap):
        return False
    if forward.target != backward.source or backward.target != forward.source:
        return False

    source_homotopy = certificate.source_homotopy
    target_homotopy = certificate.target_homotopy
    if not verify_poset_homotopy_certificate(source_homotopy):
        return False
    if not verify_poset_homotopy_certificate(target_homotopy):
        return False

    source_maps = tuple(source_homotopy.maps)
    target_maps = tuple(target_homotopy.maps)
    source_identity = identity_poset_map(forward.source)
    target_identity = identity_poset_map(forward.target)
    source_composite = compose_poset_maps(forward, backward)
    target_composite = compose_poset_maps(backward, forward)

    return (
        source_maps[0] == source_composite
        and source_maps[-1] == source_identity
        and target_maps[0] == target_composite
        and target_maps[-1] == target_identity
    )


@dataclass(frozen=True)
class PosetAdjunctionCertificate:
    """A proposed adjunction between two finite posets.

    left_adjoint maps P to Q and right_adjoint maps Q to P. Verification
    checks the equivalent unit and counit inequalities:
    p <= right_adjoint(left_adjoint(p)) and
    left_adjoint(right_adjoint(q)) <= q.
    """

    left_adjoint: PosetMap
    right_adjoint: PosetMap


def verify_poset_adjunction_certificate(
    certificate: PosetAdjunctionCertificate,
) -> bool:
    """Verify a finite-poset adjunction by its unit and counit inequalities."""
    if not isinstance(certificate, PosetAdjunctionCertificate):
        return False
    left = certificate.left_adjoint
    right = certificate.right_adjoint
    if not isinstance(left, PosetMap) or not isinstance(right, PosetMap):
        return False
    if left.source != right.target or left.target != right.source:
        return False

    source, target = left.source, left.target
    return all(source.leq(point, right(left(point))) for point in source) and all(
        target.leq(left(right(point)), point) for point in target
    )


def poset_homotopy_equivalence_from_adjunction(
    certificate: PosetAdjunctionCertificate,
) -> PosetHomotopyEquivalenceCertificate:
    """Build a finite-space homotopy-equivalence certificate from an adjunction.

    The unit gives id_P <= right_adjoint after left_adjoint; the counit
    gives left_adjoint after right_adjoint <= id_Q. These pointwise
    comparisons are the two one-step homotopies required by the returned
    certificate.
    """
    if not verify_poset_adjunction_certificate(certificate):
        raise ValueError("expected a verified poset adjunction certificate")

    left = certificate.left_adjoint
    right = certificate.right_adjoint
    source_composite = compose_poset_maps(left, right)
    target_composite = compose_poset_maps(right, left)
    return PosetHomotopyEquivalenceCertificate(
        forward=left,
        backward=right,
        source_homotopy=PosetHomotopyCertificate(
            (source_composite, identity_poset_map(left.source))
        ),
        target_homotopy=PosetHomotopyCertificate(
            (target_composite, identity_poset_map(left.target))
        ),
    )


@dataclass(frozen=True)
class PosetClosureOperatorCertificate:
    """A proposed extensive, idempotent endomorphism of a finite poset."""

    operator: PosetMap


@dataclass(frozen=True)
class PosetInteriorOperatorCertificate:
    """A proposed reductive, idempotent endomorphism of a finite poset."""

    operator: PosetMap


def _verify_poset_idempotent_operator(operator: PosetMap, *, extensive: bool) -> bool:
    """Check an order endomorphism is idempotent and extensive or reductive."""
    if not isinstance(operator, PosetMap):
        return False
    source, target = operator.source, operator.target
    if (
        not isinstance(source, Poset)
        or not isinstance(target, Poset)
        or source != target
    ):
        return False

    try:
        if not source.is_order_preserving(target, operator.element_map):
            return False
        for point in source:
            image = operator(point)
            if image not in source or operator(image) != image:
                return False
            if extensive:
                if not source.leq(point, image):
                    return False
            elif not source.leq(image, point):
                return False
    except (AttributeError, KeyError, TypeError, ValueError):
        return False
    return True


def verify_poset_closure_operator(
    certificate: PosetClosureOperatorCertificate,
) -> bool:
    """Verify monotonicity, extensivity, and idempotence of a closure operator."""
    if not isinstance(certificate, PosetClosureOperatorCertificate):
        return False
    return _verify_poset_idempotent_operator(certificate.operator, extensive=True)


def verify_poset_interior_operator(
    certificate: PosetInteriorOperatorCertificate,
) -> bool:
    """Verify monotonicity, reductivity, and idempotence of an interior operator."""
    if not isinstance(certificate, PosetInteriorOperatorCertificate):
        return False
    return _verify_poset_idempotent_operator(certificate.operator, extensive=False)


def _fixed_point_subposet(operator: PosetMap) -> Poset:
    """Return the induced subposet of points fixed by an endomorphism."""
    return operator.source.induced(
        point for point in operator.source if operator(point) == point
    )


def poset_adjunction_from_closure_operator(
    certificate: PosetClosureOperatorCertificate,
) -> PosetAdjunctionCertificate:
    """Build the closure-map/inclusion adjunction on the fixed-point subposet.

    For a closure operator c, the corestriction c:P->Fix(c) is left adjoint
    to the inclusion Fix(c)->P.
    """
    if not verify_poset_closure_operator(certificate):
        raise ValueError("expected a verified poset closure operator")

    operator = certificate.operator
    fixed = _fixed_point_subposet(operator)
    left = PosetMap(
        operator.source,
        fixed,
        {point: operator(point) for point in operator.source},
    )
    right = PosetMap(fixed, operator.source, {point: point for point in fixed})
    return PosetAdjunctionCertificate(left, right)


def poset_adjunction_from_interior_operator(
    certificate: PosetInteriorOperatorCertificate,
) -> PosetAdjunctionCertificate:
    """Build the inclusion/interior-map adjunction on the fixed-point subposet.

    For an interior operator i, the inclusion Fix(i)->P is left adjoint to
    the corestriction i:P->Fix(i).
    """
    if not verify_poset_interior_operator(certificate):
        raise ValueError("expected a verified poset interior operator")

    operator = certificate.operator
    fixed = _fixed_point_subposet(operator)
    left = PosetMap(fixed, operator.source, {point: point for point in fixed})
    right = PosetMap(
        operator.source,
        fixed,
        {point: operator(point) for point in operator.source},
    )
    return PosetAdjunctionCertificate(left, right)
