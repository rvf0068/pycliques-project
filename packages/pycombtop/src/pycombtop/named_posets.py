"""Standard finite posets used in combinatorial and equivariant topology."""

from collections.abc import Hashable, Iterable, Iterator
from itertools import combinations

import networkx as nx
from sympy.combinatorics import Permutation
from sympy.utilities.iterables import multiset_partitions

from .posets import Poset

Partition = frozenset[frozenset[int]]


def _rank_bounds(
    n: int, lower: int, upper: int | None, proper: bool
) -> tuple[int, int]:
    """Validate a rank interval and optionally remove both extrema."""
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    if upper is None:
        upper = n
    if any(not isinstance(x, int) or isinstance(x, bool) for x in (lower, upper)):
        raise ValueError("rank bounds must be integers")
    if not 0 <= lower <= upper <= n:
        raise ValueError("rank bounds must satisfy 0 <= min_rank <= max_rank <= n")
    if proper:
        return max(1, lower), min(n - 1, upper)
    return lower, upper


def _selected_ranks(
    n: int,
    min_rank: int,
    max_rank: int | None,
    proper: bool,
    ranks: Iterable[int] | None,
) -> tuple[int, ...]:
    """Return the selected original ranks after applying all rank filters."""
    lower, upper = _rank_bounds(n, min_rank, max_rank, proper)
    allowed = set(range(lower, upper + 1))
    if ranks is None:
        return tuple(sorted(allowed))
    try:
        requested = tuple(ranks)
    except TypeError as error:
        raise ValueError("ranks must be an iterable of integers") from error
    if any(not isinstance(rank, int) or isinstance(rank, bool) for rank in requested):
        raise ValueError("ranks must contain only integers")
    if any(rank < 0 or rank > n for rank in requested):
        raise ValueError(f"ranks must lie between 0 and {n}")
    return tuple(sorted(allowed.intersection(requested)))


def boolean_lattice(
    ground: int | Iterable[Hashable],
    *,
    proper: bool = False,
    min_rank: int = 0,
    max_rank: int | None = None,
    ranks: Iterable[int] | None = None,
) -> Poset:
    """Boolean lattice ordered by inclusion, with optional rank selection.

    An integer n denotes the ground set range(n); alternatively supply
    distinct hashable labels. Rank is subset cardinality. The min_rank and
    max_rank arguments select an inclusive interval, while ranks can select
    any collection of original ranks. When both are supplied, their
    selections are intersected. The proper part additionally excludes the
    empty and full subsets, including in the degenerate cases.
    """
    labels: tuple[Hashable, ...]
    if isinstance(ground, int):
        if isinstance(ground, bool) or ground < 0:
            raise ValueError("ground size must be a nonnegative integer")
        labels = tuple(range(ground))
    else:
        labels = tuple(ground)
        if len(set(labels)) != len(labels):
            raise ValueError("ground labels must be distinct")
    selected_ranks = _selected_ranks(
        len(labels), min_rank, max_rank, proper, ranks
    )
    rank_faces = {
        rank: tuple(
            frozenset(face) for face in combinations(labels, rank)
        )
        for rank in selected_ranks
    }
    faces = tuple(face for rank in selected_ranks for face in rank_faces[rank])
    covers = (
        (frozenset(subset), face)
        for lower_rank, upper_rank in zip(selected_ranks, selected_ranks[1:])
        for face in rank_faces[upper_rank]
        for subset in combinations(face, lower_rank)
    )
    return Poset(faces, covers)


def _partitions(n: int) -> Iterator[Partition]:
    if n == 0:
        yield frozenset()
        return
    for part in multiset_partitions(list(range(n))):
        yield frozenset(frozenset(block) for block in part)


def nontrivial_partitions(n: int) -> list[Partition]:
    """Return proper partitions in the historical research enumeration order."""
    if n < 3:
        raise ValueError("n must be at least 3")
    return [part for part in _partitions(n) if 1 < len(part) < n]


def refines(a: Partition, b: Partition) -> bool:
    """Whether every block of a lies in a block of b (same ground set)."""
    return all(any(x <= y for y in b) for x in a)


def _partition_refinements(
    partition: Partition, target_block_count: int
) -> Iterator[Partition]:
    """Generate refinements of a partition with a prescribed block count."""
    blocks = tuple(sorted(partition, key=lambda block: tuple(sorted(block))))
    if not len(blocks) <= target_block_count <= sum(map(len, blocks)):
        return

    def split(
        index: int,
        remaining: int,
        pieces: tuple[frozenset[int], ...],
    ) -> Iterator[Partition]:
        if index == len(blocks):
            if remaining == 0:
                yield frozenset(pieces)
            return

        block = blocks[index]
        rest = blocks[index + 1 :]
        minimum = max(1, remaining - sum(map(len, rest)))
        maximum = min(len(block), remaining - len(rest))
        for count in range(minimum, maximum + 1):
            for decomposition in multiset_partitions(sorted(block), count):
                new_pieces = pieces + tuple(
                    frozenset(piece) for piece in decomposition
                )
                yield from split(index + 1, remaining - count, new_pieces)

    yield from split(0, target_block_count, ())


def _partition_poset(parts: list[Partition]) -> Poset:
    allowed = set(parts)

    def edges() -> Iterator[tuple[Partition, Partition]]:
        for finer in parts:
            for a, b in combinations(finer, 2):
                coarser = (finer - {a, b}) | {a | b}
                if coarser in allowed:
                    yield finer, coarser

    return Poset(parts, edges())


def _rank_selected_partition_poset(parts: list[Partition], n: int) -> Poset:
    """Build the induced order when selected partition ranks have gaps."""
    selected_ranks = sorted({n - len(part) for part in parts})
    preceding_rank = {
        upper: lower for lower, upper in zip(selected_ranks, selected_ranks[1:])
    }

    def edges() -> Iterator[tuple[Partition, Partition]]:
        for coarser in parts:
            lower_rank = preceding_rank.get(n - len(coarser))
            if lower_rank is None:
                continue
            target_block_count = n - lower_rank
            for finer in _partition_refinements(coarser, target_block_count):
                yield finer, coarser

    return Poset(parts, edges())


def partition_lattice(
    n: int,
    *,
    proper: bool = False,
    min_rank: int = 0,
    max_rank: int | None = None,
    ranks: Iterable[int] | None = None,
) -> Poset:
    """Set partitions of range(n), ordered by refinement.

    The finest partition is the minimum; rank is n minus the block count.
    The maximum rank is max(0, n-1). The min_rank and max_rank arguments
    select an inclusive interval, while ranks can select any collection of
    original ranks. When both are supplied, their selections are
    intersected. The proper part additionally removes both extrema.
    Labels are frozensets of nonempty frozenset blocks.
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    maximum_rank = max(0, n - 1)
    selected_ranks = _selected_ranks(
        maximum_rank, min_rank, max_rank, proper, ranks
    )
    selected = set(selected_ranks)
    parts = [part for part in _partitions(n) if n - len(part) in selected]
    if len(selected_ranks) < 2 or all(
        upper == lower + 1
        for lower, upper in zip(selected_ranks, selected_ranks[1:])
    ):
        return _partition_poset(parts)
    return _rank_selected_partition_poset(parts, n)


def partition_graph(n: int) -> tuple[nx.Graph, list[Partition]]:
    """Historical indexed comparability graph of the proper partition lattice."""
    parts = nontrivial_partitions(n)
    graph = _partition_poset(parts).comparability_graph()
    indexed = nx.relabel_nodes(graph, {part: i for i, part in enumerate(parts)})
    return indexed, parts


def induced_permutation(
    g: Permutation, n: int, parts: list[Partition], index: dict[Partition, int]
) -> Permutation:
    """Permutation of partition indices induced by a permutation of range(n)."""
    g = Permutation(g.array_form, size=n)
    img = [
        index[frozenset(frozenset(g(x) for x in block) for block in p)] for p in parts
    ]
    return Permutation(img, size=len(parts))
