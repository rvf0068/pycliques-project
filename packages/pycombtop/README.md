# pycombtop

Build simplicial complexes from generating faces and use reductions, matchings, homology and covering graphs to study their topology. Install from the repository root with `uv sync` or `pip install ./packages/pycliques ./packages/pycombtop`.

The exact simplicial homology API has a portable pure-Python backend and can use GUDHI as an accelerator. The default installation does not require GUDHI; when it is absent, `backend="auto"` falls back to exact sparse boundary reduction. To install the accelerated backend where a compatible GUDHI distribution is available, use:

```bash
pip install "pycombtop[gudhi]"
```

To select the backend explicitly, pass `backend="gudhi"` or `backend="python"` to `simplicial_homology`. The GUDHI backend supports absolute homology over prime fields; relative pairs and rational coefficients use the Python backend.

```python
import networkx as nx
from pycombtop import homotopy_type_with_verdict

result = homotopy_type_with_verdict(nx.cycle_graph(5))
assert result.proved_wedge.spheres == {1: 1}
```

Use `kind` to distinguish a proved wedge, reduced Betti numbers over GF(2), and a limited calculation. Both homotopy entry points require a nonempty geometric realization. The void complex has no faces and the clique complex of the empty graph has the empty face alone.

For exact simplicial homology, use `simplicial_homology(X, field=2)`. Select a prime field with `field=p`, rational coefficients with `field="Q"`, or the portable exact reducer with `backend="python"`. Relative homology is available with `relative_to=A`. The automatic backend uses GUDHI when appropriate and falls back to the pure-Python implementation.

[Certified reductions and references](https://github.com/rvf0068/pycliques-project/blob/main/docs/certified_homotopy.md)

## Integral homology

Use `integral_simplicial_homology(X)` for exact homology over the integers.
The result separates the free rank (`betti_numbers`) from the torsion
invariant factors (`torsion_invariants`). For example, the projective plane
has reduced integral homology `H_1 = Z/2`, although its rational Betti
numbers are all zero. Relative pairs are supported through `relative_to=A`.

Smith normal form is computed exactly with SymPy. The
`max_boundary_entries` parameter bounds the size of each boundary matrix
used in that calculation; exceeding a resource limit raises
`HomologyResourceLimit` rather than returning partial homology.

The integral result also provides `betti_numbers_over(field)`, which
recovers the Betti profile over `"Q"` or a prime field `GF(p)` from the
universal coefficient theorem, without recomputing boundary matrices. For
`GF(p)`, a torsion invariant divisible by `p` contributes one dimension
in its own degree and one in the next degree. This works with the same
reduced and relative conventions as the integral calculation. For example,
the `Z/2` in `H_1(RP^2; Z)` accounts for both nonzero reduced mod-2
Betti numbers of the projective plane.

The induced map on integral homology is available through
`induced_integral_homology_map(f, degree)`. It also accepts maps of pairs
using `source_relative_to` and `target_relative_to`. The result records
the source and target free ranks and torsion invariant factors, together
with an integer matrix in Smith-normal-form generators. Nontrivial torsion
generators precede free generators; entries in target torsion rows are
understood modulo the corresponding target invariant factor. This supplies
the exact homomorphism, not merely its effect on Betti numbers.
Because the Smith decomposition also constructs square unimodular
transformation matrices, `max_boundary_entries` bounds those matrices as
well as the boundary and homology-presentation matrices.
