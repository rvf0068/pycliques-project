Simplicial cohomology maps and group actions
===============================================

For a simplicial map f: X -> Y, cohomology is contravariant: the induced
map is the pullback

.. math::

   f^*: H^n(Y;F) \longrightarrow H^n(X;F).

Use :func:`pycombtop.induced_cohomology_map` to compute this map over a
prime field or the rationals. The returned
:class:`pycombtop.CohomologyMapResult` contains its exact matrix and the
explicit cocycle bases that index its columns and rows. The domain basis is
for Y and the codomain basis is for X; thus the matrix has
dim H^n(X;F) rows and dim H^n(Y;F) columns.

.. code-block:: python

   import sympy
   from pycombtop import SimplicialComplex, SimplicialMap, induced_cohomology_map

   X = SimplicialComplex(
       set(range(6)),
       [{i, (i + 1) % 6} for i in range(6)],
   )
   Y = SimplicialComplex(
       {0, 1, 2},
       [{0, 1}, {1, 2}, {0, 2}],
   )
   two_fold_cover = SimplicialMap(
       X, Y, {vertex: vertex % 3 for vertex in X.vertex_set}
   )
   pullback = induced_cohomology_map(two_fold_cover, 1, field="Q")

   assert pullback.matrix == sympy.Matrix([[2]])
   assert pullback.domain_dimension == 1
   assert pullback.codomain_dimension == 1

The implementation takes the transpose of the oriented simplicial chain
map to form the cochain pullback. It then reduces each pulled-back cocycle
modulo coboundaries and expresses its class in the explicit basis returned
by :func:`pycombtop.simplicial_cohomology`. All arithmetic is exact over
Q or GF(p), including orientation signs and simplices collapsed by a
noninjective vertex map.

For composable maps X --f--> Y --g--> Z, the matrices satisfy

.. math::

   (g\circ f)^* = f^*\circ g^*.

The matrix convention is compatible with ordinary matrix multiplication:
the matrix for f is multiplied on the left of the matrix for g. This
contravariance is important when composing maps or interpreting group
actions.

Relative pairs
--------------

Optional source_relative_to and target_relative_to arguments specify a
map of pairs (X,A) -> (Y,B). Every simplex of A must map into B; otherwise
the function raises ValueError. The chain map is restricted to the quotient
chain bases, so simplices whose images lie in B contribute zero.

.. code-block:: python

   from pycombtop import (
       SimplicialComplex,
       SimplicialMap,
       induced_cohomology_map,
   )

   disk = SimplicialComplex({0, 1, 2}, [{0, 1, 2}])
   boundary = SimplicialComplex(
       {0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}]
   )
   identity = SimplicialMap(disk, disk, {0: 0, 1: 1, 2: 2})
   relative_pullback = induced_cohomology_map(
       identity,
       2,
       source_relative_to=boundary,
       target_relative_to=boundary,
   )
   assert relative_pullback.matrix.shape == (1, 1)

The reduced and relative conventions are inherited from
:func:`pycombtop.simplicial_cohomology`. Vertex orders may be supplied
independently for source and target complexes. The same stable-order
fallback as the cohomology routine is used when orders are omitted.

Integral cohomology with integer coefficients
---------------------------------------------

The integral analogue,
:func:`pycombtop.induced_integral_cohomology_map`, computes the same
contravariant pullback on the Smith-basis generators of the finitely generated
abelian groups:

.. math::

   f^*: H^n(Y;\mathbb Z) \longrightarrow H^n(X;\mathbb Z).

The returned :class:`pycombtop.IntegralCohomologyMapResult` uses the same
matrix orientation as the field-coefficient result. Domain generators (from
Y) index columns; codomain generators (from X) index rows. Torsion-row
entries are canonical residues modulo the corresponding codomain invariant
factor, while free rows are unrestricted integers.

.. code-block:: python

   from pycombtop import (
       projective_plane_complex,
       SimplicialMap,
       induced_integral_cohomology_map,
   )

   rp2 = projective_plane_complex()
   identity = SimplicialMap(rp2, rp2, {v: v for v in rp2.vertex_set})
   pullback = induced_integral_cohomology_map(identity, 2)

   assert pullback.domain_torsion_invariants == (2,)
   assert pullback.codomain_torsion_invariants == (2,)
   assert pullback.matrix.tolist() == [[1]]

The implementation applies the transpose of the oriented chain map to each
integral cocycle, then solves for its coordinates in the codomain cocycle
generators together with the integral coboundary lattice. This is an exact
Smith-form column-lattice calculation. It verifies that torsion generators
map to elements satisfying their defining orders. The result bases are
noncanonical and depend on the independently selected source and target
vertex orders.

Relative pairs, reduced degree zero, and resource limits follow
:func:`pycombtop.integral_simplicial_cohomology`. The max_faces and
max_boundary_entries arguments bound the same kinds of enumeration and
integer matrices as the integral homology and cohomology routines.

Finite group actions
--------------------

:func:`pycombtop.induced_cohomology_action` accepts a
:class:`pycombtop.PermutationAction` and returns the cohomology matrices
of its generators. The action must preserve the complex and, for relative
cohomology, the chosen relative subcomplex. It does not enumerate the group.

Since pullback reverses composition, the standard left representation of
a left action is defined by

.. math::

   g\cdot\alpha = (g^{-1})^*\alpha.

The i-th matrix in generator_matrices corresponds to the i-th generator
in the supplied PermutationAction. Matrices act on column coordinates in
the shared explicit cohomology basis. For a relative pair, the relative
subcomplex must be invariant under every generator.

.. code-block:: python

   from sympy.combinatorics import Permutation
   from pycombtop import (
       PermutationAction,
       induced_cohomology_action,
       SimplicialComplex,
   )

   circle = SimplicialComplex(
       {0, 1, 2}, [{0, 1}, {1, 2}, {0, 2}]
   )
   dihedral = PermutationAction(
       (0, 1, 2),
       (
           Permutation([1, 2, 0], size=3),
           Permutation([0, 2, 1], size=3),
       ),
   )
   action = induced_cohomology_action(dihedral, circle, 1, field="Q")
   assert action.generator_matrices[0][0, 0] == 1
   assert action.generator_matrices[1][0, 0] == -1

.. automodule:: pycombtop.cohomology_maps
   :members:
   :show-inheritance:
   :member-order: bysource
