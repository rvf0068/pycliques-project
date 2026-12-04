"""Broaden the order-9 clique-behavior search on the residual graphs.

Run from the repository root:

    python research/classify_order9_residual.py

The input format is the one used by deep_octahedron_order9.py. The default
input, indeterminate_order_9.txt, is a local research data file and is not
committed to the repository. Results are appended as JSON Lines, one record
per completed stage, so an interrupted run can be resumed.

This is a bounded search. In particular, EXHAUSTED means that the selected
finite target families and target-order window were completely searched; it
does not establish that no other divergent retraction exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import networkx as nx

from pycliques import CliqueSequence, count_maximal_cliques
from pycliques.small import Verdict, classify_clique_behavior
from pycliques.targeted_retractions import (
    FAMILIES,
    TargetSearchStatus,
    search_targeted_retractions,
    verify_targeted_retraction,
)
from pycombtop import recursive_betti_upper_bounds


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "indeterminate_order_9.txt"
DEFAULT_OUTPUT = ROOT / "research" / "order9_residual_results.jsonl"
_RUN_METADATA: dict[str, Any] = {}


def read_indeterminate_graphs(path: Path) -> list[tuple[int, str]]:
    """Read graph records in the indeterminate-order file format."""
    entries: list[tuple[int, str]] = []
    seen: set[int] = set()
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
            if index in seen:
                raise ValueError(f"{path}:{line_number}: duplicate graph index {index}")
            seen.add(index)
            graph6 = fields[2]
            # Validate the encoding now, before starting a long batch.
            try:
                nx.from_graph6_bytes(graph6.encode("ascii"))
            except (UnicodeEncodeError, nx.NetworkXException, ValueError) as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid graph6 encoding {graph6!r}"
                ) from exc
            entries.append((index, graph6))
    return entries


def load_progress(
    path: Path, *, run_signature: str
) -> tuple[set[int], dict[int, set[int]], set[int]]:
    """Return progress after validating the exact input and run configuration.

    A final incomplete JSON line is discarded. This makes an abrupt process
    termination safe without silently accepting malformed complete records.
    """
    classified: set[int] = set()
    iterates: dict[int, set[int]] = {}
    finished: set[int] = set()
    if not path.exists():
        return classified, iterates, finished

    with path.open("r+", encoding="utf-8") as stream:
        lines = stream.readlines()
        if lines and not lines[-1].endswith("\n"):
            lines.pop()
            stream.seek(0)
            stream.truncate()
            stream.writelines(lines)
            stream.flush()

    if not lines:
        return classified, iterates, finished
    try:
        header = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}:1: malformed run-configuration record") from exc
    if header.get("event") != "run_config":
        raise ValueError(
            f"{path} has no run-configuration header; use --no-resume "
            "or choose a new output path"
        )
    if header.get("run_signature") != run_signature:
        raise ValueError(
            f"{path} belongs to a different input or parameter configuration; "
            "use --no-resume or choose a new output path"
        )

    for line_number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path}:{line_number}: malformed complete JSON record"
            ) from exc
        index = record.get("graph_index")
        if not isinstance(index, int):
            raise ValueError(f"{path}:{line_number}: missing graph_index")
        if record.get("run_signature") != run_signature:
            raise ValueError(
                f"{path}:{line_number}: checkpoint has a different run signature"
            )
        event = record.get("event")
        if event == "classification":
            classified.add(index)
            # Recover a definitive classifier result if interruption occurred
            # after its durable record but before any separate completion event.
            if record.get("verdict") != Verdict.INDETERMINATE.name:
                finished.add(index)
        elif event == "iterate":
            iterates.setdefault(index, set()).add(record["iterate"])
        elif event == "finished":
            finished.add(index)
    return classified, iterates, finished


def append_record(path: Path, record: dict[str, Any]) -> None:
    """Append and flush one self-contained, configuration-stamped record."""
    stamped = {**_RUN_METADATA, **record}
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(stamped, sort_keys=True) + "\n")
        stream.flush()


def classify_initial(
    graph: nx.Graph, *, tries: int, bound: int
) -> dict[str, Any]:
    """Run the ordinary fast classifier before the broader target search."""
    result = classify_clique_behavior(
        graph,
        tries=tries,
        bound=bound,
        # Keep the standard direct clockwork and reference-graph tests.
        # The separate LNP06/coaffination stage was already run on this list.
        clockwork_depth=2,
        retraction_depth=2,
    )
    certificate = result.certificate
    return {
        "event": "classification",
        "verdict": result.verdict.name,
        "reason": result.reason,
        "iterations_checked": result.iterations_checked,
        "bound_exceeded": result.bound_exceeded,
        "certificate_rule": certificate.rule if certificate is not None else None,
        "classifier_parameters": {
            "tries": tries,
            "bound": bound,
            "clockwork_depth": 2,
            "retraction_depth": 2,
        },
    }


def inspect_iterate(
    graph: nx.Graph,
    *,
    graph_index: int,
    graph6: str,
    iterate: int,
    max_target_order: int,
    max_patterns: int,
    max_states: int,
    max_assignments: int,
    homology_states: int,
    tries: int,
    bound: int,
) -> tuple[dict[str, Any], bool]:
    """Search one pared iterate; return its record and whether it proves divergence."""
    bounds = recursive_betti_upper_bounds(
        graph,
        max_degree=None,
        max_states=homology_states,
        adaptive_pivots=2,
    )
    target_results = search_targeted_retractions(
        graph,
        families=FAMILIES,
        betti_upper_bounds=bounds.upper_bounds,
        max_target_order=max_target_order,
        max_patterns=max_patterns,
        max_states=max_states,
        max_assignments=max_assignments,
    )

    families: dict[str, Any] = {}
    divergent = False
    for family, result in target_results.items():
        verified = False
        if result.status is TargetSearchStatus.FOUND:
            verified = verify_targeted_retraction(graph, result)
            if not verified:
                raise RuntimeError(
                    f"independent verification failed for {result.target_kind}"
                )
            divergent = True
        families[family] = {
            "status": result.status.name,
            "verified": verified,
            "target_kind": result.target_kind,
            "patterns_checked": result.patterns_checked,
            "induced_targets_checked": result.induced_targets_checked,
            "states_explored": result.states_explored,
            "assignments_tried": result.assignments_tried,
            "reason": result.reason,
        }

    return (
        {
            "event": "iterate",
            "graph_index": graph_index,
            "graph6": graph6,
            "iterate": iterate,
            "order": graph.number_of_nodes(),
            "size": graph.number_of_edges(),
            "homology_upper_bounds": bounds.upper_bounds,
            "homology_states": bounds.states_explored,
            "homology_limited": bounds.is_limited,
            "reduced_euler_characteristic": bounds.reduced_euler_characteristic,
            "search_budgets": {
                "max_target_order": max_target_order,
                "max_patterns_per_family": max_patterns,
                "max_states_per_family": max_states,
                "max_assignments_per_family": max_assignments,
                "homology_states": homology_states,
                "tries": tries,
                "bound": bound,
            },
            "families": families,
        },
        divergent,
    )


def run_graph(
    index: int,
    graph6: str,
    *,
    output: Path,
    classified: set[int],
    completed_iterates: dict[int, set[int]],
    tries: int,
    bound: int,
    max_target_order: int,
    max_patterns: int,
    max_states: int,
    max_assignments: int,
    homology_states: int,
    preflight_index: int,
    count_states: int,
) -> None:
    """Resume and process one graph, checkpointing every stage."""
    graph = nx.from_graph6_bytes(graph6.encode("ascii"))

    if index not in classified:
        try:
            classification = classify_initial(graph, tries=tries, bound=bound)
            classification.update({"graph_index": index, "graph6": graph6})
            append_record(output, classification)
            classified.add(index)
            print(
                f"{index} classifier={classification['verdict']} "
                f"reason={classification['reason']}",
                flush=True,
            )
            if classification["verdict"] != Verdict.INDETERMINATE.name:
                append_record(
                    output,
                    {
                        "event": "finished",
                        "graph_index": index,
                        "graph6": graph6,
                        "outcome": classification["verdict"].lower(),
                        "reason": "certified by the standard clique-behavior classifier",
                    },
                )
                return
        except Exception as exc:
            append_record(
                output,
                {
                    "event": "classification_error",
                    "graph_index": index,
                    "graph6": graph6,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            print(f"{index} classifier ERROR {type(exc).__name__}: {exc}", flush=True)
            # The required first stage did not complete. Leave the graph
            # unfinished so the next invocation retries this classifier.
            return

    # Reconstruct the sequence deterministically. Level zero is completely
    # pared, and each subsequent level is the completely pared clique graph.
    sequence = CliqueSequence(
        graph,
        bound=bound,
        pare_initial=True,
        relabel=True,
    )
    already_done = completed_iterates.get(index, set())
    failed_iterates: set[int] = set()

    for iterate in range(tries):
        if iterate == 1 and index == preflight_index:
            initial_pared = sequence[0]
            exact_count = count_maximal_cliques(
                initial_pared,
                max_states=count_states,
            )
            append_record(
                output,
                {
                    "event": "clique_count_preflight",
                    "graph_index": index,
                    "graph6": graph6,
                    "source_iterate": 0,
                    "next_iterate": 1,
                    "exact_count": exact_count,
                    "count_states": count_states,
                },
            )
            if exact_count is not None and exact_count > bound:
                append_record(
                    output,
                    {
                        "event": "finished",
                        "graph_index": index,
                        "graph6": graph6,
                        "outcome": "inconclusive_exact_count_exceeds_bound",
                        "next_iterate_order": exact_count,
                        "reason": (
                            "the exact number of maximal cliques exceeds the "
                            "configured construction bound"
                        ),
                    },
                )
                print(
                    f"{index} exact next-iterate order={exact_count} exceeds bound={bound}",
                    flush=True,
                )
                return

        current = sequence[iterate]
        if current is None:
            if failed_iterates:
                print(
                    f"{index} stopped at iterate {iterate}; "
                    f"earlier iterate errors still need retry: {sorted(failed_iterates)}",
                    flush=True,
                )
                return
            append_record(
                output,
                {
                    "event": "finished",
                    "graph_index": index,
                    "graph6": graph6,
                    "outcome": "inconclusive_bound",
                    "last_available_iterate": sequence.graph_count - 1,
                    "reason": "clique-count or edge bound prevented construction of the next pared iterate",
                },
            )
            print(f"{index} stopped at iterate {iterate}: clique bound", flush=True)
            return

        if iterate in already_done:
            continue

        try:
            record, divergent = inspect_iterate(
                current,
                graph_index=index,
                graph6=graph6,
                iterate=iterate,
                max_target_order=max_target_order,
                max_patterns=max_patterns,
                max_states=max_states,
                max_assignments=max_assignments,
                homology_states=homology_states,
                tries=tries,
                bound=bound,
            )
            append_record(output, record)
            completed_iterates.setdefault(index, set()).add(iterate)
            statuses = ",".join(
                f"{name}:{data['status']}" for name, data in record["families"].items()
            )
            print(
                f"{index} iterate={iterate} order={record['order']} "
                f"targets={statuses} homology_limited={record['homology_limited']}",
                flush=True,
            )
            if divergent:
                append_record(
                    output,
                    {
                        "event": "finished",
                        "graph_index": index,
                        "graph6": graph6,
                        "outcome": "divergent",
                        "iterate": iterate,
                        "reason": "independently verified retraction onto a named divergent target",
                    },
                )
                return
        except Exception as exc:
            failed_iterates.add(iterate)
            append_record(
                output,
                {
                    "event": "iterate_error",
                    "graph_index": index,
                    "graph6": graph6,
                    "iterate": iterate,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            print(
                f"{index} iterate={iterate} ERROR {type(exc).__name__}: {exc}",
                flush=True,
            )
            # Do not mark this iterate complete; a resumed run retries it.

    if failed_iterates:
        print(
            f"{index} incomplete; iterate errors will be retried: "
            f"{sorted(failed_iterates)}",
            flush=True,
        )
        return

    append_record(
        output,
        {
            "event": "finished",
            "graph_index": index,
            "graph6": graph6,
            "outcome": "indeterminate_finite_window",
            "iterates_checked": tries,
            "reason": (
                "no certificate found in the tested iterates and target families; "
                "this finite search does not prove convergence"
            ),
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Broaden the order-9 residual clique-behavior search."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tries", type=int, default=9,
                        help="number of pared iterates, including level zero (default: 9)")
    parser.add_argument("--bound", type=int, default=80,
                        help="maximum clique count at each step (default: 80)")
    parser.add_argument("--max-target-order", type=int, default=16)
    parser.add_argument("--max-patterns", type=int, default=50_000)
    parser.add_argument("--max-states", type=int, default=100_000)
    parser.add_argument("--max-assignments", type=int, default=500_000)
    parser.add_argument("--homology-states", type=int, default=100_000)
    parser.add_argument(
        "--preflight-index",
        type=int,
        default=260910,
        help="graph index whose first clique-graph order is counted exactly (0 disables)",
    )
    parser.add_argument("--count-states", type=int, default=1_000_000)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="start a fresh output file instead of resuming existing JSONL results",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(
            f"input file not found: {args.input}. "
            "Place indeterminate_order_9.txt in the repository root or pass --input."
        )
    if args.input.resolve() == args.output.resolve():
        parser.error("--output must differ from --input; refusing to overwrite input")
    if args.tries < 1 or args.bound < 1:
        parser.error("--tries and --bound must be positive")
    if min(
        args.max_target_order,
        args.max_patterns,
        args.max_states,
        args.max_assignments,
        args.homology_states,
        args.count_states,
    ) < 1:
        parser.error("all search budgets must be positive")

    entries = read_indeterminate_graphs(args.input)
    if not entries:
        parser.error(f"no graph records found in {args.input}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.no_resume and args.output.exists():
        args.output.unlink()

    run_configuration = {
        "schema_version": 1,
        "input_path": str(args.input.resolve()),
        "graphs": [
            {"graph_index": index, "graph6": graph6}
            for index, graph6 in entries
        ],
        "parameters": {
            "tries": args.tries,
            "bound": args.bound,
            "max_target_order": args.max_target_order,
            "max_patterns": args.max_patterns,
            "max_states": args.max_states,
            "max_assignments": args.max_assignments,
            "homology_states": args.homology_states,
            "preflight_index": args.preflight_index,
            "count_states": args.count_states,
            "families": list(FAMILIES),
            "clockwork_depth": 2,
            "retraction_depth": 2,
            "adaptive_homology_pivots": 2,
            "pare_initial": True,
            "relabel": True,
        },
    }
    canonical_config = json.dumps(
        run_configuration, sort_keys=True, separators=(",", ":")
    )
    run_signature = hashlib.sha256(canonical_config.encode("utf-8")).hexdigest()
    _RUN_METADATA.update({"run_signature": run_signature})

    if args.output.exists() and args.output.stat().st_size > 0:
        classified, completed_iterates, finished = load_progress(
            args.output, run_signature=run_signature
        )
    else:
        classified, completed_iterates, finished = set(), {}, set()
        append_record(
            args.output,
            {
                "event": "run_config",
                "run_signature": run_signature,
                "run_configuration": run_configuration,
            },
        )

    # If interruption truncated the very first header record, load_progress
    # has removed it and left an empty file. Restore the header before appending
    # any checkpoints.
    if args.output.stat().st_size == 0:
        append_record(
            args.output,
            {
                "event": "run_config",
                "run_signature": run_signature,
                "run_configuration": run_configuration,
            },
        )

    for index, graph6 in entries:
        if index in finished:
            print(f"{index} already finished; skipping", flush=True)
            continue
        run_graph(
            index,
            graph6,
            output=args.output,
            classified=classified,
            completed_iterates=completed_iterates,
            tries=args.tries,
            bound=args.bound,
            max_target_order=args.max_target_order,
            max_patterns=args.max_patterns,
            max_states=args.max_states,
            max_assignments=args.max_assignments,
            homology_states=args.homology_states,
            preflight_index=args.preflight_index,
            count_states=args.count_states,
        )

    print(f"Progress and results saved to {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
