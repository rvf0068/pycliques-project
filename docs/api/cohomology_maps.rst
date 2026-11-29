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
       simplicial_cohomology,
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
