"""Search the order-9 indeterminate list for K^3(G) -> O_4 retractions.

Run from the repository root with:

    python research/deep_octahedron_order9.py

The input file is read-only. Results are written to
deep_octahedron_order9.txt in the repository root.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx

from pycliques.retractions import verify_retraction_witness
from pycliques.small import classify_clique_behavior


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "indeterminate_order_9.txt"
DEFAULT_OUTPUT = ROOT / "deep_octahedron_order9.txt"


def read_indeterminate_graphs(path: Path) -> list[tuple[int, str]]:
    """Read rows in the indeterminate-file format."""
    entries: list[tuple[int, str]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            fields = stripped.split()
            if len(fields) < 3:
                raise ValueError(
                    f"{path}:{line_number}: expected at least three fields"
                )
            try:
                index = int(fields[0])
            except ValueError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid graph index {fields[0]!r}"
                ) from exc
            entries.append((index, fields[2]))
    return entries


def inspect_graph(index: int, graph6: str) -> str:
    """Run the focused K^3 -> O_4 search and report certificate verification."""
    graph = nx.from_graph6_bytes(graph6.encode("ascii"))
    result = classify_clique_behavior(
        graph,
        tries=4,
        bound=80,
        clockwork_depth=0,
        retraction_depth=0,
        octahedron_retract_iterates=(3,),
        octahedron_dimensions=(4,),
        octahedron_max_patterns=5_000,
        octahedron_max_states=100_000,
        octahedron_max_assignments=500_000,
    )

    certificate = result.certificate
    rule = certificate.rule if certificate is not None else "-"
    verified = "not-applicable"

    if certificate is not None and certificate.rule == "octahedron_retraction":
        if (
            certificate.source is None
            or certificate.target is None
            or not isinstance(certificate.map, tuple)
        ):
            verified = "FAIL"
        else:
            is_valid = verify_retraction_witness(
                certificate.source,
                certificate.target,
                certificate.map,
            )
            verified = "yes" if is_valid else "NO"

    return (
        f"{index} {graph6} {result.verdict.name} "
        f"rule={rule} verified={verified} "
        f"bound_exceeded={result.bound_exceeded} "
        f"reason={result.reason}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Search order-9 indeterminate graphs for K^3 -> O_4 retractions."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"indeterminate graph file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"result file (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(
            f"input file not found: {args.input}. "
            "Place indeterminate_order_9.txt in the repository root or pass --input."
        )

    if args.input.resolve() == args.output.resolve():
        parser.error(
            "--output must differ from --input; refusing to overwrite the input file"
        )

    entries = read_indeterminate_graphs(args.input)
    if not entries:
        parser.error(f"no graph records found in {args.input}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        output.write(
            "# index graph6 verdict rule verified bound_exceeded reason\n"
        )
        for index, graph6 in entries:
            try:
                line = inspect_graph(index, graph6)
            except Exception as exc:  # Continue the batch if one record fails.
                line = f"{index} {graph6} ERROR {type(exc).__name__}: {exc}"
            print(line, flush=True)
            output.write(line + "\n")
            output.flush()

    print(f"Results saved to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
