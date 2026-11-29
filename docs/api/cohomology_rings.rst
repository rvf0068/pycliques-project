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
Integral cohomology rings
---------------------------

:func:`pycombtop.simplicial_integral_cohomology_ring` computes the same
Alexander--Whitney product over the integers, using the explicit Smith-basis
cocycle generators returned by :func:`pycombtop.integral_simplicial_cohomology`.
It preserves torsion rather than converting to a field.

The returned :class:`pycombtop.IntegralCohomologyRingResult` stores the
integral cohomology groups, multiplication matrices, and (when the pair has
a unit) the unit coordinates. Torsion generators precede free generators.
Output coordinates in torsion rows are reduced modulo their invariant
factors; free coordinates are unrestricted integers.

.. code-block:: python

   from pycombtop import (
       torus_complex,
       simplicial_integral_cohomology_ring,
   )

   ring = simplicial_integral_cohomology_ring(torus_complex())
   assert ring.betti_numbers == (1, 2, 1)
   assert ring.torsion_invariants == ((), (), ())
   pairing = ring.cup_product_matrix(1, 1)
   assert pairing.shape == (1, 4)
   assert abs(int(pairing[0, 1])) == 1
   assert pairing[0, 1] == -pairing[0, 2]

For the projective plane, integral cohomology has a degree-two
\(\mathbb Z/2\) summand. The integral ring retains this torsion generator,
and multiplication by the unit acts as the identity on it.

Relative products are computed on quotient cochains and have type

.. math::

   H^p(X,A;\mathbb Z) \otimes H^q(X,A;\mathbb Z)
      \longrightarrow H^{p+q}(X,A;\mathbb Z).

This API computes ordinary, not reduced, cohomology. The max_faces argument
bounds simplex enumeration, max_product_entries bounds the total size of
the multiplication matrices, and max_boundary_entries bounds the integral
Smith-form matrices. Exceeding a budget raises HomologyResourceLimit.

.. automodule:: pycombtop.cohomology_ring
   :members:
   :show-inheritance:
   :member-order: bysource

.. automodule:: pycombtop.integral_cohomology_ring
   :members:
   :show-inheritance:
   :member-order: bysource


Primary Bockstein operations
----------------------------

:func:`pycombtop.simplicial_bockstein` computes the primary Bockstein
operation on cohomology with coefficients in a prime field. It is the
connecting homomorphism associated to

.. math::

   0 \longrightarrow \mathbb F_p
     \longrightarrow \mathbb Z/p^2
     \longrightarrow \mathbb F_p
     \longrightarrow 0.

At the cochain level, lift a mod-\(p\) cocycle to an integral cochain,
apply the integral coboundary, divide by \(p\), and reduce modulo \(p\).
The resulting class is independent of the chosen lift and represents

.. math::

   \beta_p : H^n(X;\mathbb F_p)
      \longrightarrow H^{n+1}(X;\mathbb F_p).

The implementation supports ordinary and reduced cohomology, relative
pairs, and any prime characteristic. It reuses the existing explicit
cohomology bases and exact oriented boundary matrices. The operation
squares to zero. For \(p=2\), it agrees with \(Sq^1\); it is also a
graded derivation of the Alexander--Whitney cup product.

For example, on the projective plane the mod-two Bockstein sends the
degree-one generator to its nonzero degree-two cup square:

.. code-block:: python

   from pycombtop import (
       projective_plane_complex,
       simplicial_bockstein,
       simplicial_steenrod_squares,
   )

   projective_plane = projective_plane_complex()
   beta = simplicial_bockstein(projective_plane, reduced=False)
   squares = simplicial_steenrod_squares(projective_plane, reduced=False)
   assert beta.bockstein_matrix(1) == squares.square_matrix(1, 1)

The Klein bottle provides a second example: its degree-one mod-two
cohomology has dimension two, and the Bockstein to degree two has rank one,
detecting the \(\mathbb Z/2\) summand in integral cohomology. On the torus
the Bockstein vanishes, since its integral cohomology is torsion-free.

Odd-primary torsion is tested on the Moore space \(M(\mathbb Z/3,1)\), the
mapping cone of a degree-three map of the circle. Its integral second
cohomology is \(\mathbb Z/3\), and \(\beta_3:H^1(-;\mathbb F_3)\to
H^2(-;\mathbb F_3)\) is nonzero. Thus the implementation is tested on
nonzero Bockstein classes at both the prime two and an odd prime.

The result stores the underlying :class:`pycombtop.CohomologyResult`
and one matrix per degree. Rows index the target basis and columns the
source basis. Matrix entries are canonical residues modulo \(p\).
The max_faces, max_matrix_entries, max_boundary_entries, and
max_operation_terms arguments bound enumeration and exact computation;
exceeding a limit raises :class:`pycombtop.HomologyResourceLimit`.

.. automodule:: pycombtop.bockstein
   :members:
   :show-inheritance:
   :member-order: bysource
