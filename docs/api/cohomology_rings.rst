Simplicial cohomology rings
===========================

:func:\`pycombtop.simplicial_cohomology_ring\` computes ordinary simplicial
cohomology over a prime field or the rationals and equips it with the
Alexander--Whitney cup product. The arithmetic is exact.

For a p-cocycle alpha and a q-cocycle beta, the product is defined on an
oriented (p+q)-simplex by

.. math::

   (\alpha \smile \beta)([v_0,\ldots,v_{p+q}])
      = \alpha([v_0,\ldots,v_p])\,
        \beta([v_p,\ldots,v_{p+q}]).

The resulting cocycle is reduced modulo coboundaries and expressed in the
explicit cohomology bases returned by :func:\`pycombtop.simplicial_cohomology\`.
The cochain product is associative; on cohomology it is graded-commutative.

Projective plane over GF(2)
---------------------------

The cup square in the cohomology of the projective plane is a useful test
that distinguishes the ring from the additive cohomology groups alone.
With GF(2) coefficients, the degree-one generator has nonzero square:

.. code-block:: python

   from pycombtop import (
       projective_plane_complex,
       simplicial_cohomology_ring,
   )

   ring = simplicial_cohomology_ring(projective_plane_complex(), field=2)
   assert ring.betti_numbers == (1, 1, 1)
   assert ring.cup_product(1, 0, 1, 0) == (1,)
   assert ring.unit_coordinates == (1,)

The returned :class:\`pycombtop.CohomologyRingResult\` contains the underlying
:class:\`pycombtop.CohomologyResult\`, the multiplication matrices, and the
unit coordinates when there is a unit.

Multiplication matrices
-----------------------

The matrix :meth:\`pycombtop.CohomologyRingResult.cup_product_matrix\` for
degrees p and q represents

.. math::

   H^p(X;F) \otimes H^q(X;F) \longrightarrow H^{p+q}(X;F).

Rows use the selected basis of H^(p+q). Columns are indexed by ordered pairs
of basis elements (i,j), with i varying first and j varying second. Thus
the column for (i,j) is also available through
:meth:\`pycombtop.CohomologyRingResult.cup_product\`:

.. code-block:: python

   product_coordinates = ring.cup_product(
       left_degree=1,
       left_index=0,
       right_degree=1,
       right_index=0,
   )

For degrees whose sum exceeds the dimension of the complex, the
multiplication matrix has zero rows. A product method call then returns the
empty coordinate tuple.

Units and relative cohomology
-----------------------------

For an absolute complex, or a relative pair whose subcomplex has no
vertices, unit_coordinates gives the unit as a vector in the chosen H^0
basis. For a pair (X,A) with vertices in A, unit_coordinates is None:
relative cohomology rings need not be unital, and this API does not attempt
to detect special pairs for which a unit happens to exist.

The same Alexander--Whitney construction computes the relative product

.. math::

   H^p(X,A;F) \otimes H^q(X,A;F)
      \longrightarrow H^{p+q}(X,A;F).

The cochains are evaluated in the quotient chain bases, so cochains vanish
on simplices of A. For example, the cup square of the degree-one relative
class of (RP^2, point) is nonzero over GF(2).

This API computes ordinary, not reduced, cohomology. Coefficient fields and
vertex ordering follow the conventions of simplicial_cohomology. The
max_faces argument bounds simplex enumeration, while max_product_entries
bounds the total size of the multiplication matrices. Exceeding either limit
raises HomologyResourceLimit before the corresponding expensive operation.
Integral cup products are not included in this increment. The integral
cohomology API now exposes explicit cocycle generators, but it does not yet
compute their Alexander--Whitney products or an integral cohomology ring.

.. automodule:: pycombtop.cohomology_ring
   :members:
   :show-inheritance:
   :member-order: bysource
