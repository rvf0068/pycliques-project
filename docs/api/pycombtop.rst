pycombtop
=========

.. automodule:: pycombtop
   :no-members:
   :show-inheritance:

Simplex
-------

.. automodule:: pycombtop.simplex
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

S-Collapses
-----------

.. automodule:: pycombtop.s_collapses
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Unified simplicial homology
---------------------------

Use simplicial_homology for exact homology of a finite simplicial complex or
a pair. The coefficient field is GF(p), where p is prime, or the rationals
(selected with field="Q"). This reports field Betti numbers, not integral
torsion. The portable Python backend uses exact sparse boundary reduction;
the automatic backend prefers GUDHI for absolute prime-field calculations
when it is available. Relative pairs currently use the Python backend.

The convenience function betti_numbers_sc remains the reduced mod-2 profile
for a general complex. It now uses the same homology interface.

.. code-block:: python

   from pycombtop import (
       SimplicialComplex,
       simplicial_homology,
   )

   X = SimplicialComplex(
       {1, 2, 3, 4, 5, 6},
       [
           {1, 2, 3}, {1, 2, 4}, {1, 3, 5}, {1, 4, 6}, {1, 5, 6},
           {2, 3, 6}, {2, 4, 5}, {2, 5, 6}, {3, 4, 5}, {3, 4, 6},
       ],
   )
   assert simplicial_homology(X, field=2).betti_numbers == (0, 1, 1)
   assert simplicial_homology(X, field="Q").betti_numbers == (0, 0, 0)
   portable = simplicial_homology(X, field=3, backend="python")

For a pair (X, A), pass A as relative_to. Every facet of A must be a face
of X. Face enumeration is bounded by max_faces; exceeding the budget raises
HomologyResourceLimit rather than returning a partial profile.

Integral homology is computed by ``integral_simplicial_homology``. Its result
stores the free ranks and torsion invariant factors. The method
``IntegralHomologyResult.betti_numbers_over(field)`` derives the corresponding
field Betti profile over ``Q`` or ``GF(p)`` from the universal coefficient
theorem. This is a rank-level comparison; it does not construct integral
group-action matrices or the action on torsion subgroups.

.. automodule:: pycombtop.homology
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

.. automodule:: pycombtop.integral_homology_maps
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource


Simplicial cohomology
---------------------

Use simplicial_cohomology for exact cohomology of a finite simplicial complex
or a relative pair. The coefficient field is GF(p), where p is prime, or the
rationals (selected with field="Q"). Both reduced and ordinary conventions
are supported. Relative cohomology uses the quotient cochain complex and
follows the same reduced-relative convention as simplicial_homology.

Unlike a Betti profile alone, CohomologyResult also stores explicit sparse
cocycle representatives. For each degree, cocycle_basis(d) returns
representatives whose cohomology classes form a basis of H^d. Each
CocycleRepresentative stores nonzero coefficients on oriented simplices;
as_dict() returns a mapping from the ordered vertex tuple of each simplex
to its coefficient. Finite-field coefficients are canonical integers modulo
p, and rational coefficients are Fractions. The selected vertex_order
determines the displayed orientations and coordinates.

The implementation uses the duals of the existing exact simplicial boundary
maps and sparse Gaussian elimination over the selected field. It does not
infer cohomology from homology ranks, use floating-point arithmetic, or
require a second chain-basis implementation. The face budget raises
HomologyResourceLimit rather than returning partial data. Integral
cohomology is available through integral_simplicial_cohomology; induced
cohomology maps and cup products are subsequent increments.

.. code-block:: python

   from pycombtop import (
       projective_plane_complex,
       simplicial_cohomology,
   )

   X = projective_plane_complex()
   mod_two = simplicial_cohomology(X, field=2)
   rational = simplicial_cohomology(X, field="Q")

   assert mod_two.betti_numbers == (0, 1, 1)
   assert rational.betti_numbers == (0, 0, 0)
   alpha = mod_two.cocycle_basis(1)[0]
   assert alpha.degree == 1
   assert alpha.as_dict()

For a pair, pass the subcomplex as relative_to. Cocycle coefficients are
then supported on the quotient chain basis, so simplices belonging to the
relative subcomplex do not occur in the returned representatives.

.. automodule:: pycombtop.cohomology
   :members:
   :show-inheritance:
   :member-order: bysource


Integral simplicial cohomology
------------------------------

Use integral_simplicial_cohomology to compute H^n(X; Z), including its free
rank, torsion invariant factors, and explicit integral cocycle generators.
The universal coefficient theorem gives the split (noncanonical) group
decomposition

.. math::

   H^n(X;\mathbb Z) \cong
   \mathbb Z^{\beta_n} \oplus
   \operatorname{Tor}(H_{n-1}(X;\mathbb Z)).

The returned cocycle_basis(n) gives representatives in the oriented simplex
cochain basis. Each representative has sparse integer coefficients, exposed
by as_dict(). Its order is the torsion order when finite, or None for an
infinite-order generator. The generators form a Smith-normal-form direct-sum
decomposition (torsion first, then free generators); they are not canonical
and depend on the selected vertex order.

The implementation computes integral kernels and quotients using exact
unimodular Smith transformations, reusing the transformation routines used
by integral homology maps. The max_faces budget controls simplex enumeration;
max_boundary_entries controls boundary, relation, and Smith transformation
matrices. IntegralCohomologyResult.betti_numbers_over(field) applies the
cohomology universal coefficient theorem to recover dimensions over Q or
GF(p), including both tensor and Tor contributions. These profiles can be
checked directly against simplicial_cohomology.

.. code-block:: python

   from pycombtop import (
       integral_simplicial_cohomology,
       klein_bottle_complex,
   )

   H = integral_simplicial_cohomology(klein_bottle_complex())
   assert H.betti_numbers == (0, 1, 0)
   assert H.torsion_invariants == ((), (), (2,))
   assert H.betti_numbers_over(2) == (0, 2, 1)
   assert H.cocycle_basis(2)[0].order == 2

For the Klein bottle, the order-two torsion occurs in H^2, not H^1.
For a pair (X, A), pass A as relative_to. Reduced cohomology uses the
augmentation when the relative subcomplex is void; a nonvoid relative
subcomplex follows the ordinary relative convention.

Homotopy Type
-------------

.. automodule:: pycombtop.homotopy_type
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Fundamental Group
-----------------

.. automodule:: pycombtop.fundamental_group
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Relative Collapse
-----------------

.. automodule:: pycombtop.relative_collapse
   :members:
   :undoc-members:
   :show-inheritance:
   :member-order: bysource

Example: verifying a collapse certificate
------------------------------------------

This small graph has a relative elementary-collapse sequence from
:math:`X = \Delta(K(G))` to :math:`N(G)`. ``PROVED`` means that the sequence was replayed
successfully; ``INCONCLUSIVE`` means that the bounded search did not establish
a collapse. A verified collapse certificate is stronger than a homotopy
equivalence claim, while vanishing rational relative Betti numbers are only a
necessary condition and do not detect integral torsion.

.. code-block:: python

   import networkx as nx
   from pycliques import clique_graph
   from pycombtop import (
       CollapseStatus,
       clique_complex,
       nerve_of_cliques,
       relative_collapse,
       verify_relative_collapse,
   )

   G = nx.from_graph6_bytes(b"EElw")
   K = clique_graph(G)
   assert K is not None
   X = clique_complex(K)
   N = nerve_of_cliques(G)
   result = relative_collapse(X, N)
   assert result.status is CollapseStatus.PROVED
   assert verify_relative_collapse(X, N, result.pairs)

Indexed Relative Collapse
-------------------------

The greedy indexed engine enumerates only faces outside the preserved
subcomplex, and replays any complete certificate using direct coface tests.
It can be used before the original backtracking engine; a greedy dead end
or a relative-face budget exit is inconclusive.

.. automodule:: pycombtop.indexed_relative_collapse
   :members:
   :show-inheritance:
   :member-order: bysource


Uniform strong collapses
------------------------

A failed uniform-collapse search can still yield useful dominated-vertex
deletions. ``uniform_strong_collapse_reduction`` retains these moves
and an optional full cone certificate; ``verify_uniform_strong_collapse_prefix``
independently replays the moves without requiring a cone. If a prefix is
valid on an interval [M,E], it is valid on any nested interval: every
intermediate family of the latter was also in the former. In an individual
family, skip deletions whose removed vertex is absent. Restricting the
nested interval to the surviving vertices allows the search to resume
there. A partial prefix alone never proves contractibility.

.. automodule:: pycombtop.strong_collapses
   :members:
   :undoc-members:

Closed-trace contractibility
----------------------------

Use ``check_closed_trace_contractibility(index, strategy="vertex")`` to
search through vertex-orbit representatives directly, without first
enumerating maximal completes. The default ``strategy="maximal"`` retains
the existing maximal-complete-orbit strategy. The vertex strategy is
particularly useful for lazy indices of very large clique graphs. It may
still require many search nodes; a limit or unresolved trace is
inconclusive, not a counterexample to homotopy equivalence.

The optional ``strategy="bad_vertex"`` branches adaptively using
common incidence stars. A callback ``anchor_stabilizers(anchor)``
can supply incidence-preserving member permutations fixing each
anchor; these are validated by the index. The checker counts good
intermediate nodes toward its limit but need not test their
contractibility, since they have a common vertex. Bad nodes and
pruned intervals still require independently replayed certificates.

With ``inherit_prefixes=True``, reuse independently verified partial
collapse prefixes on nested intervals. The search checks both lower and
upper containment before reusing a projection, and resets its history
between orbit searches. Each successful suffix is independently replayed
on the projected family. The result records the number of inherited
checks. The default remains the original non-inheriting strategy.

.. automodule:: pycombtop.closed_trace_contractibility
   :members:
   :undoc-members:


Finite posets and LPV08 constructions
-------------------------------------

The finite-poset interface stores a partial order independently of its
order complex. Strict generating pairs are oriented from lower to upper;
isolated elements are supplied separately. The relation constructor checks
transitivity, and the matrix constructor requires a reflexive matrix.
There is no new dependency.

For the barycentric subdivision of a complex, use
``order_complex(face_poset(complex_))``. The face poset contains only actual
nonempty faces, not ghost vertices or the empty face. Construction of an
order complex enumerates maximal chains, not every chain. Materializing
face and interval posets can still be expensive: the order uses space
proportional to the number of comparable pairs, and a face poset may have
exponentially many elements.

The following reproduces the graph constructions of
Larrión, Pizaña and Villarroel-Flores, *Posets, clique graphs and their
homotopy type*, European Journal of Combinatorics 29 (2008), 334–342,
https://doi.org/10.1016/j.ejc.2006.04.012.

.. code-block:: python

   import networkx as nx
   from pycliques import clique_graph, homotopy_clique_graph
   from pycombtop import (
       beat_core,
       complete_poset,
       interval_poset,
       is_up_helly,
       mho,
       omega,
       order_complex,
       verify_beat_reduction,
   )

   G = nx.cycle_graph(4)
   P = complete_poset(G)
   assert nx.is_isomorphic(omega(P), G)
   assert nx.is_isomorphic(mho(P), clique_graph(G))
   assert nx.is_isomorphic(mho(interval_poset(P)), homotopy_clique_graph(G))
   assert is_up_helly(P)
   X = order_complex(P)
   reduction = beat_core(P)
   assert verify_beat_reduction(P, reduction)

The last assertion verifies a finite-space beat-point core, **not** a
classification of the homotopy type of the order complex. A one-point
beat core proves contractibility, but a larger core need not imply
noncontractibility of the order complex. Use the existing simplicial
homology, homotopy and discrete-Morse tools on ``X`` for such questions.

Other constructions include bounded complexes and their face posets,
the two Helly and Sperner conditions, atomic and coatomic projections,
join-increasing recognition, products, ideals, crosscuts, intervals,
conical contraction witnesses and Quillen lower fibers. The functions
``nice_fibers`` and ``lower_fibers`` return the actual subposets to be
tested; they do not declare a homotopy equivalence on the basis of
vanishing Betti numbers. The LPV08 conditions on bounded subsets are
understood for nonempty subsets, as is appropriate for face posets.

For graphs use the existing optimized ``pycliques.double_bound_graph(G)``
and ``pycliques.homotopy_clique_graph(G)`` rather than materializing
``complete_poset(G)`` only to construct those graphs. The general
``pycombtop.double_bound_graph(P)`` accepts a poset instead. Graph nodes
in the general constructions retain their poset labels (intervals are
endpoint pairs); NetworkX does not allow None as a node label. The
specialized closed-trace checker in ``pycombtop`` remains the preferred
implementation of the LPV08 Theorem 5.7 sufficient hypothesis for graphs.

.. automodule:: pycombtop.posets
   :members:
   :show-inheritance:
   :member-order: bysource


Finite-poset maps and homotopy
------------------------------

A **PosetMap(P, Q, mapping)** is a total order-preserving map on the
actual labels of P. Construction validates its domain, codomain, and
order-preservation. Use **compose_poset_maps** and **identity_poset_map**
for the map calculus. Every map also provides **to_simplicial_map()**,
which uses the existing SimplicialMap class between the order complexes
of P and Q.

For finite T0 spaces, a homotopy is represented by a finite zig-zag of
order-preserving maps in which each consecutive pair is pointwise
comparable in one direction across the entire source. The direction may
change along the zig-zag. **PosetHomotopyCertificate** stores the maps,
and **verify_poset_homotopy_certificate** replays these conditions.
A ``PosetHomotopyEquivalenceCertificate`` additionally supplies maps in
both directions and homotopies of both composites to the corresponding
identities; **verify_poset_homotopy_equivalence** checks the endpoints as
well as every intermediate comparison.

This is finite-space homotopy, not simplicial contiguity. An order homotopy
induces a homotopy on realizations of order complexes, but its consecutive
induced simplicial maps need not themselves be contiguous. The certificate
therefore does not silently substitute the existing simplicial-contiguity
criterion.

.. code-block:: python

   from pycombtop import (
       Poset, PosetMap, PosetHomotopyCertificate,
       PosetHomotopyEquivalenceCertificate, compose_poset_maps,
       identity_poset_map, verify_poset_homotopy_equivalence,
   )

   P = Poset((0, 1, 2), ((0, 1), (1, 2)))
   Q = Poset(("p",))
   forward = PosetMap(P, Q, {0: "p", 1: "p", 2: "p"})
   backward = PosetMap(Q, P, {"p": 0})
   constant_0 = compose_poset_maps(forward, backward)
   constant_1 = PosetMap(P, P, {0: 1, 1: 1, 2: 1})
   constant_2 = PosetMap(P, P, {0: 2, 1: 2, 2: 2})
   source_homotopy = PosetHomotopyCertificate((
       constant_0, constant_1, constant_2, identity_poset_map(P)
   ))
   target_homotopy = PosetHomotopyCertificate((
       compose_poset_maps(backward, forward), identity_poset_map(Q)
   ))
   certificate = PosetHomotopyEquivalenceCertificate(
       forward, backward, source_homotopy, target_homotopy
   )
   assert verify_poset_homotopy_equivalence(certificate)

.. automodule:: pycombtop.poset_maps
   :members:
   :show-inheritance:
   :member-order: bysource


Galois connections and Quillen fibers
-------------------------------------

A finite-poset adjunction consists of order-preserving maps
``f: P -> Q`` and ``g: Q -> P`` with ``f(p) <= q`` exactly when ``p <= g(q)``.
``PosetAdjunctionCertificate`` stores the two maps;
``verify_poset_adjunction_certificate`` checks the equivalent unit and
counit inequalities ``p <= g(f(p))`` and ``f(g(q)) <= q``.

A verified adjunction immediately supplies a finite-space homotopy
equivalence: the unit and counit are pointwise comparisons between the
two composites and the identity maps. Use
``poset_homotopy_equivalence_from_adjunction`` to build the existing
``PosetHomotopyEquivalenceCertificate``. No separate homotopy framework
is introduced.

The same adjunction gives a Quillen-A fiber certificate for the left
adjoint. For each q in Q, the lower fiber is exactly the principal
ideal ``P_{<= g(q)}``, so it has greatest element g(q) and is beat-reducible
to a singleton. The helper ``quillen_fiber_certificate_from_adjunction``
delegates the actual, replayable reductions to the existing Quillen-fiber
certificate code. The resulting Quillen certificate proves homotopy
equivalence of the order complexes by Quillen's Theorem A; this is a
simplicial-realization conclusion, distinct from the finite-space
homotopy certificate above.

.. code-block:: python

   from pycombtop import (
       Poset, PosetMap, PosetAdjunctionCertificate,
       verify_poset_adjunction_certificate,
       poset_homotopy_equivalence_from_adjunction,
       verify_poset_homotopy_equivalence,
       quillen_fiber_certificate_from_adjunction,
       verify_quillen_fiber_certificate,
   )

   P = Poset((0, 1, 2), ((0, 1), (1, 2)))
   Q = Poset(("a", "b"), (("a", "b"),))
   f = PosetMap(P, Q, {0: "a", 1: "a", 2: "b"})
   g = PosetMap(Q, P, {"a": 1, "b": 2})
   adjunction = PosetAdjunctionCertificate(f, g)

   assert verify_poset_adjunction_certificate(adjunction)
   finite_space_equivalence = poset_homotopy_equivalence_from_adjunction(
       adjunction
   )
   assert verify_poset_homotopy_equivalence(finite_space_equivalence)

   quillen = quillen_fiber_certificate_from_adjunction(adjunction)
   assert verify_quillen_fiber_certificate(P, Q, f.element_map, quillen)

.. automodule:: pycombtop.quillen_certificates
   :members:
   :show-inheritance:
   :member-order: bysource


Closure and interior operators
------------------------------

A closure operator on a finite poset is an order-preserving endomorphism
``c: P -> P`` that is extensive (``x <= c(x)``) and idempotent
(``c(c(x)) = c(x)``). Its fixed points form an induced subposet
``Fix(c)``. The corestriction ``c: P -> Fix(c)`` is left adjoint
to the inclusion ``Fix(c) -> P``. The certificate
``PosetClosureOperatorCertificate`` records the endomorphism, and
``verify_poset_closure_operator`` checks both inequalities and
idempotence. Monotonicity is already checked by ``PosetMap``.

Dually, an interior operator ``i: P -> P`` is reductive
(``i(x) <= x``) and idempotent. The inclusion
``Fix(i) -> P`` is left adjoint to the corestriction
``i: P -> Fix(i)``. Use
``PosetInteriorOperatorCertificate`` and
``verify_poset_interior_operator`` to validate it.

The helpers ``poset_adjunction_from_closure_operator`` and
``poset_adjunction_from_interior_operator`` construct the corresponding
``PosetAdjunctionCertificate``. The resulting adjunction can be passed
directly to ``poset_homotopy_equivalence_from_adjunction`` and
``quillen_fiber_certificate_from_adjunction``. Thus the fixed-point
reduction uses the existing finite-space homotopy and Quillen-A machinery.

.. code-block:: python

   from pycombtop import (
       Poset,
       PosetMap,
       PosetClosureOperatorCertificate,
       PosetInteriorOperatorCertificate,
       poset_adjunction_from_closure_operator,
       poset_adjunction_from_interior_operator,
       verify_poset_adjunction_certificate,
   )

   P = Poset((0, 1, 2), ((0, 1), (1, 2)))

   closure = PosetMap(P, P, {0: 1, 1: 1, 2: 2})
   closure_adjunction = poset_adjunction_from_closure_operator(
       PosetClosureOperatorCertificate(closure)
   )
   assert tuple(closure_adjunction.left_adjoint.target) == (1, 2)
   assert verify_poset_adjunction_certificate(closure_adjunction)

   interior = PosetMap(P, P, {0: 0, 1: 0, 2: 2})
   interior_adjunction = poset_adjunction_from_interior_operator(
       PosetInteriorOperatorCertificate(interior)
   )
   assert tuple(interior_adjunction.left_adjoint.source) == (0, 2)
   assert verify_poset_adjunction_certificate(interior_adjunction)

Named posets
------------

All named constructors return the same ``Poset`` type, so the existing
order-complex, finite-space and clique-graph tools apply without adapters.
The Boolean lattice uses subset cardinality as rank; the partition lattice
uses the number of elements minus the number of blocks. Both support
inclusive rank intervals through ``min_rank`` and ``max_rank``, as well as arbitrary
rank-selected subposets through ``ranks``. The ``ranks`` argument selects original
lattice ranks; it is intersected with the interval when both forms of
selection are supplied. Relations across omitted ranks are retained, so the
result is the induced subposet, not a deletion of cover edges that happen to
cross an omitted level. The ``proper`` option additionally removes the original
minimum and maximum.
The proper part of the Boolean lattice on four elements has the homotopy
type of a 2-sphere; the proper part of the partition lattice on four
elements has the homotopy type of a wedge of six circles.

.. code-block:: python

   from pycombtop import (
       betti_numbers_sc,
       boolean_lattice,
       order_complex,
       partition_lattice,
   )

   B = boolean_lattice(4, proper=True)
   assert betti_numbers_sc(order_complex(B)) == [0, 0, 1]
   Pi = partition_lattice(4, proper=True)
   assert betti_numbers_sc(order_complex(Pi)) == [0, 6]

   B_selected = boolean_lattice(4, ranks=(1, 3))
   assert len(B_selected) == 8
   assert B_selected.leq(frozenset({0}), frozenset({0, 1, 2}))

   Pi_selected = partition_lattice(4, ranks=(0, 2, 3))
   assert len(Pi_selected) == 9

The reusable partition enumeration, refinement, indexed comparability
graph and induced symmetric-group permutation helpers formerly in
``research.partition_lattice`` now live in ``pycombtop.named_posets``.
The research module still provides its original imports and CLI.

.. automodule:: pycombtop.named_posets
   :members:
   :show-inheritance:
   :member-order: bysource

Poset automorphisms and finite actions
--------------------------------------

Use ``poset_automorphism_action(P, generator_maps)`` to construct the existing
``PermutationAction`` from maps of poset labels. Each map must be a total
bijection of the elements and preserve the partial order. The resulting
action retains the order ``P.elements``, and therefore acts directly on the
vertices of ``order_complex(P)``. No separate poset-action or homology
representation class is needed.

For example, the symmetric group on three labels acts on the rank-selected
Boolean lattice with ranks 1 and 2:

.. code-block:: python

   from pycombtop import (
       boolean_lattice,
       order_complex,
       poset_automorphism_action,
   )

   P = boolean_lattice(3, ranks=(1, 2))
   swap = {0: 1, 1: 0, 2: 2}
   rotate = {0: 1, 1: 2, 2: 0}

   def induced_map(permutation):
       return {
           face: frozenset(permutation[v] for v in face)
           for face in P
       }

   action = poset_automorphism_action(P, [induced_map(swap), induced_map(rotate)])
   assert action.group.order() == 6
   action.validate_complex(order_complex(P))

The same constructor works for rank-selected partition lattices and
arbitrary finite posets. Pass the returned action to
``pyhomrep.EquivariantHomology``,
``pyhomrep.IntegralEquivariantHomology``, or
``pyhomrep.OrbitChainComplex`` after forming the order complex. The
action is checked against the order before it is returned.


Subgroup lattices and p-subgroup posets
---------------------------------------

The group constructors accept a SymPy finite permutation group, including
the standard constructors for cyclic, abelian, dihedral, alternating and
symmetric groups. Each label is a frozenset of actual group elements
(SymPy permutations), so distinct conjugate subgroups remain distinct.
The order is subgroup inclusion. Brown's poset includes all nontrivial
p-subgroups; Quillen's poset includes only the nontrivial elementary
abelian p-subgroups. The trivial subgroup is excluded in both cases,
but the whole group is included when it satisfies the defining condition.
A non-prime p is rejected. A prime not dividing the group order produces
an empty poset. Conjugation induces order automorphisms, available via
``subgroup_conjugation``.

.. code-block:: python

   from sympy.combinatorics.named_groups import CyclicGroup, SymmetricGroup
   from pycombtop import (
       brown_poset,
       quillen_poset,
       subgroup_lattice,
       order_complex,
   )

   C4 = CyclicGroup(4)
   assert len(brown_poset(C4, 2)) == 2
   assert len(quillen_poset(C4, 2)) == 1

   S3 = SymmetricGroup(3)
   assert len(subgroup_lattice(S3)) == 6
   Q = quillen_poset(S3, 2)
   assert len(Q) == 3
   X = order_complex(Q)

Enumeration extends generating sets exhaustively and can restrict the
search to p-groups or elementary abelian p-groups. It is not a conjugacy
class enumeration. The default bounds are group order 1000 and 10000
enumerated subgroups (including the trivial subgroup). Set either bound
to None to disable it. An exceeded bound raises
``SubgroupEnumerationLimit`` rather than returning an incomplete poset.
Even within these bounds, time and storage costs can grow substantially.
Finitely presented groups are not accepted directly: a finite permutation
representation can be supplied instead.

.. automodule:: pycombtop.subgroup_posets
   :members:
   :show-inheritance:
   :member-order: bysource


Graph multihomomorphism posets
------------------------------

For undirected graphs (loops allowed), Dochtermann's Hom poset consists
of nonempty set-valued vertex maps with every source edge mapped to a
complete cross-product of target edges. The order is pointwise inclusion.
See A. Dochtermann, *Hom complexes and homotopy theory in the category of
graphs*, European Journal of Combinatorics 30 (2009), 490-509,
https://doi.org/10.1016/j.ejc.2008.04.009.

Use ``hom_poset(G, H)`` to construct the poset, and
``hom_order_complex(G, H)`` for its order complex (the barycentric
subdivision of the polyhedral Hom complex). The existing
``hom_graph(G, H)`` is instead the compatibility graph on ordinary
homomorphisms. Its clique complex is not in general the order complex
itself, though it is homotopy equivalent by the nerve lemma.

.. code-block:: python

   import networkx as nx
   from pycombtop import hom_poset, order_complex, betti_numbers_sc

   P = hom_poset(nx.complete_graph(2), nx.complete_graph(3))
   assert len(P) == 12
   assert len(P.minimal_elements()) == 6
   assert len(P.maximal_elements()) == 6
   assert betti_numbers_sc(order_complex(P)) == [0, 1]
   C = P.comparability_graph()
   assert nx.is_isomorphic(C, nx.cycle_graph(12))

Each poset element is a frozenset of (vertex, frozenset of images)
pairs; ``dict(eta)`` recovers the set-valued map. Ordinary
homomorphisms correspond precisely to the minimal elements. The
shared backtracking engine preserves the edge convention, including
loops. Adjacent vertices can have equal images only when the
corresponding target vertex has a loop.

The default explicit-poset limit is 10000 elements. Exceeding it raises
``HomPosetLimit``, rather than returning an incomplete poset. The
iterator ``iter_multihomomorphisms`` does not materialize the order
and can be used to inspect individual maps. Empty domain gives one
empty mapping; a nonempty domain and empty target give no maps.

The related general bridges already exist as ``face_poset(X)``,
``complete_poset(G)``, ``order_complex(P)``, and
``P.comparability_graph()``. In particular, the comparability graph
has the order complex as its clique complex.

.. automodule:: pycombtop.hom_complex
   :members:
   :show-inheritance:
   :member-order: bysource


Standard complex operations
---------------------------

The standard operations work on the existing ``SimplicialComplex``
class. They preserve ambient labels (including ghost vertices) unless
otherwise stated. A join requires disjoint base sets; relabel explicitly
with ``relabel_complex``. Cone and suspension choose unused integer
labels by default. A wedge identifies two actual basepoint vertices
and rejects any other collisions. Face deletion removes all cofaces of
a specified face and retains its ambient labels; ordinary vertex
deletion still removes its label. The void complex (no facets) is
distinct from the complex with only the empty face, which is the join
identity on an empty base.

Alexander duality is relative to the entire ambient base set, not
only the actual vertices. The minimal nonfaces are computed by minimal
transversal enumeration of the complements of facets. Both can have
exponential output. Barycentric subdivision uses the existing face
poset and order complex, and drops ghosts.

.. code-block:: python

   from pycombtop import (
       alexander_dual,
       barycentric_subdivision,
       betti_numbers_sc,
       sphere_complex,
       suspension,
   )

   X = sphere_complex(1)
   assert alexander_dual(alexander_dual(X)) == X
   assert betti_numbers_sc(barycentric_subdivision(X)) == [0, 1]
   assert betti_numbers_sc(suspension(X)) == [0, 0, 1]

.. automodule:: pycombtop.complex_operations
   :members:
   :member-order: bysource

Simplicial maps, contiguity and chains
--------------------------------------

A SimplicialMap is specified on the actual vertices of its source; it may
identify vertices and collapse simplices. are_contiguous(f, g) checks
whether the union of the two images of every source simplex is a simplex.
For contiguous maps, prism_chain_homotopy constructs the standard chain
homotopy between their induced maps.

The chain bases are oriented and ordered using an explicit vertex_order
when supplied. Otherwise, a stable order is chosen for common immutable
labels; labels with ambiguous representations require an explicit order.
simplicial_boundary_matrix and induced_chain_map return exact integer
sympy.SparseMatrix objects. Their basis order is available through
simplicial_chain_basis. The boundary matrices use ordinary, unaugmented
simplicial chains, so the degree-zero boundary is zero.

.. code-block:: python

   from pycombtop import (
       SimplicialComplex,
       SimplicialMap,
       are_contiguous,
       induced_chain_map,
       prism_chain_homotopy,
   )

   X = SimplicialComplex({0, 1}, [{0, 1}])
   Y = SimplicialComplex({"a", "b", "c"}, [{"a", "b", "c"}])
   f = SimplicialMap(X, Y, {0: "a", 1: "b"})
   g = SimplicialMap(X, Y, {0: "b", 1: "c"})
   assert are_contiguous(f, g)
   P_0 = prism_chain_homotopy(f, g, 0)
   F_0 = induced_chain_map(f, 0)
   G_0 = induced_chain_map(g, 0)

.. automodule:: pycombtop.simplicial_maps
   :members:
   :show-inheritance:
   :member-order: bysource


Pairwise homotopy comparison
----------------------------

Use ``compare_homotopy(X, Y)`` for a conservative comparison of two
finite simplicial complexes. A supplied
``SimplicialHomotopyEquivalenceCertificate`` is independently verified
and proves homotopy equivalence when valid. Without such a certificate,
the function compares exact reduced homology over the requested fields
(default: GF(2) and Q). A mismatch over even one field proves that the
complexes are not homotopy equivalent. Agreement over the tested fields
is explicitly inconclusive; it is not promoted to a positive verdict.
Additional prime fields can be requested to test for more torsion.

For a stronger obstruction, set ``compare_steenrod_squares=True``.
The comparison then also checks the ranks over GF(2) of all positive
Steenrod squares ``Sq^k: H^n -> H^(n+k)``. These ranks are independent
of the chosen cohomology bases. A rank mismatch proves that the complexes
are not homotopy equivalent, by naturality of Steenrod operations. The
``fields`` argument must include 2 in this mode. Matching homology
profiles and Steenrod-square ranks remain inconclusive; they do not prove
homotopy equivalence.

For a graded-ring obstruction, set ``compare_cohomology_rings=True``.
For every field in ``fields``, the comparison computes the exact ordinary
cup products and compares the ranks of all maps
``H^p tensor H^q -> H^(p+q)``. These are the ranks of the linear maps induced
from the tensor products, so they are independent of the chosen cohomology
bases. A rank mismatch proves that the graded cohomology rings are not
isomorphic and hence that the complexes are not homotopy equivalent.
Agreement is only a partial ring fingerprint, not a graded-ring isomorphism
test, and remains inconclusive. A second standard regression compares the
torus with ``S^1 wedge S^1 wedge S^2``: their reduced Betti profiles agree,
but the rank of ``H^1 tensor H^1 -> H^2`` is one for the torus and zero for
the sphere wedge. Thus the ring obstruction is not specific to the
projective-plane example or to torsion phenomena.

For an additional torsion-sensitive obstruction, set
``compare_integral_cohomology=True``. The comparison computes reduced
integral cohomology and compares the free ranks and torsion invariant
factors in every degree. This can detect odd-primary torsion that the
default field checks over GF(2) and Q miss. For example, the Moore space
``M(Z/3, 1)`` and a point have identical reduced homology over GF(2) and
Q, but their integral cohomology differs by a ``Z/3`` summand in degree
two. The integral comparison therefore proves that they are not homotopy
equivalent. Matching integral cohomology groups remain inconclusive: the
groups alone do not determine homotopy type.

The integral Smith-form computation is bounded by
``max_integral_boundary_entries`` (default 250000). If that budget or the
face budget is exhausted, the comparison is inconclusive and records the
resource diagnostic. The option is disabled by default, like the Steenrod
and ring refinements, to keep ordinary comparisons inexpensive.

A further option tests finite quotients of the fundamental group. Supply
one or more SymPy `PermutationGroup` targets through
`finite_quotient_groups=(H1, H2, ...)`. The comparison takes the
2-skeleton (higher-dimensional simplices do not affect the fundamental
group), constructs a cellular presentation using the existing
`cellular_presentation` routine, and applies the existing elementary
presentation reductions before enumerating generator images. For each
target group it counts homomorphisms `pi_1(X) -> H` exactly. Different
counts prove that the fundamental groups are not isomorphic and therefore
that the spaces are not homotopy equivalent. Equal counts are inconclusive
and do not establish that the fundamental groups are isomorphic. The
reported `finite_quotient_profiles` follow the order of the supplied target
groups; each profile records the target group order, source count, and
target count.

Both the presentation simplification and the assignment enumeration are
bounded by `max_finite_quotient_presentation_letters` (default 1000000)
and `max_finite_quotient_assignments` (default 1000000), respectively.
If either budget is exhausted, the comparison is inconclusive rather than
returning a partial count. This option currently requires connected
complexes and is disabled by default. It is an explicit-target obstruction,
not an algorithm for finding finite quotients or deciding group isomorphism.

For a small illustration, the torus and
`S^1 wedge S^1 wedge S^2` have the same integral homology groups. Their
fundamental groups are `Z^2` and the free group of rank two. With
`H = S_3`, the numbers of homomorphisms are 18 and 36, respectively:
the first counts commuting pairs in `S_3`, while every pair determines a
homomorphism from the free group. Thus this finite-quotient test separates
these examples even when homology profiles agree.

.. automodule:: pycombtop.finite_quotients
   :members:
   :show-inheritance:

The homology face budget, Steenrod matrix-entry and cup-i term budgets, and
the cohomology multiplication-matrix budget
``max_cohomology_product_entries`` (default 250000 per ring computation)
return an inconclusive result when exhausted. The result records the profiles
actually compared and any diagnostic. No heuristic or matching invariant
profile is treated as a homotopy-equivalence proof.

.. code-block:: python

   from pycombtop import (
       HomotopyComparisonStatus,
       compare_homotopy,
       sphere_complex,
       SimplicialComplex,
   )

   circle = sphere_complex(1)
   point = SimplicialComplex({"p"}, [{"p"}])
   result = compare_homotopy(circle, point)
   assert result.status is HomotopyComparisonStatus.PROVED_NOT_EQUIVALENT

   # Equal homology profiles alone do not settle homotopy equivalence.
   same_profile = compare_homotopy(circle, sphere_complex(1))
   assert same_profile.status is HomotopyComparisonStatus.INCONCLUSIVE

.. automodule:: pycombtop.homotopy_comparison
   :members:
   :show-inheritance:
   :member-order: bysource


Named simplicial complexes
--------------------------

The named complexes provide standard inputs for research experiments.
The independence and matching complexes use clique complexes of the
complement graph and the matching graph, respectively. The matching
graph constructor now lives in ``pycliques.named`` and accepts a simple
graph or an integer (a complete graph on that many vertices); the
historical integer-based ``pyhomrep.matching_graph`` remains available.
Chessboard vertices are row/column pairs. The cross-polytope boundary
uses the existing octahedral graph construction. ``sphere_complex(d)``
uses the boundary of a simplex, which is not generally flag.

Surface constructors provide a six-vertex triangulation of the real
projective plane and 16-vertex grid triangulations of the torus and
Klein bottle. Regression tests verify vertex links, Euler
characteristics, orientability and mod-2 homology.

``vietoris_rips_complex(points, epsilon)`` is a small explicit Euclidean
Rips construction using an inclusive distance threshold. It preserves
distinct point indices even when coordinates coincide. It is not a
persistence implementation; GUDHI is better suited to large
filtrations.

These constructors and operations add no external dependencies or
native extensions. They are intended for finite explicit inputs, not
unbounded face enumeration. Existing installation requirements of
the workspace still apply.

.. automodule:: pycombtop.named_complexes
   :members:
   :member-order: bysource
