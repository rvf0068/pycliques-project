Simplicial Steenrod squares
===========================

:func:`pycombtop.simplicial_steenrod_squares` computes all Steenrod squares
on the mod-2 cohomology of a finite simplicial complex. It uses exact
simplicial cup-i products and the explicit cocycle bases from
:func:`pycombtop.simplicial_cohomology`.

Definition by cup-i products
----------------------------

For a class x in H^n(X; GF(2)), the kth Steenrod square is

.. math::

   Sq^k(x) = [x \smile_{n-k} x], \qquad 0 \leq k \leq n.

Let sigma = [v_0,\ldots,v_{n+k}] be an (n+k)-simplex, and let
U = {u_1 < \cdots < u_{2k}} range over subsets of its vertex positions.
Partition U into

.. math::

   U^0 = \{u_j \in U : u_j \equiv j \pmod 2\}, \qquad
   U^1 = U \setminus U^0.

The cup-i coproduct formula evaluates the cochain representative on the
faces obtained by deleting ``U^0`` and ``U^1``, respectively, and sums the products
over the admissible subsets with ``|U^0| = |U^1| = k``. This is the
simplicial formula of Medina-Mardones.

The implementation uses this formula on the quotient cochains for relative
pairs as well. The resulting cocycle is reduced modulo coboundaries and
expressed in the existing cohomology basis. Arithmetic is exact over GF(2).

Projective plane example
------------------------

For the standard six-vertex triangulation of the real projective plane,
H^1(RP^2; GF(2)) and H^2(RP^2; GF(2)) are one-dimensional. The degree-one
generator has nonzero square, so Sq^1 is nonzero:

.. code-block:: python

   from pycombtop import (
       projective_plane_complex,
       simplicial_steenrod_squares,
   )

   squares = simplicial_steenrod_squares(
       projective_plane_complex(),
       reduced=False,
   )
   assert squares.betti_numbers == (1, 1, 1)
   assert squares.square_matrix(1, 0).shape == (1, 1)
   assert squares.square_matrix(1, 0)[0, 0] == 1
   assert squares.square_matrix(1, 1)[0, 0] == 1

For the nine-vertex triangulation of CP^2, the degree-two generator has
nonzero Sq^2. This example is covered by the package tests.

Result matrices
---------------

:class:`pycombtop.SteenrodSquaresResult` stores the underlying
:class:`pycombtop.CohomologyResult` and the square matrices. The matrix
returned by square_matrix(n, k) represents

.. math::

   Sq^k : H^n(X; \mathbb F_2) \longrightarrow
          H^{n+k}(X; \mathbb F_2).

Rows are indexed by the chosen basis of the target cohomology group;
columns are indexed by the chosen source basis. Matrix entries are integers
0 and 1, interpreted over GF(2). Do not interpret a matrix rank using
ordinary rational arithmetic.

The instability relations are enforced: Sq^0 is the identity and Sq^k
vanishes on H^n when k > n. The top square satisfies
Sq^n(x) = x cup x.

Reduced and relative cohomology
-------------------------------

By default, reduced cohomology is used, matching
:func:`pycombtop.simplicial_cohomology`. Set reduced=False for ordinary
cohomology. Passing relative_to=A computes the operations on
H^*(X,A; GF(2)); A must be a subcomplex of X.

Resource limits
---------------

max_faces bounds the number of distinct nonempty simplices enumerated.
max_matrix_entries bounds the total number of entries in all returned
matrices. max_operation_terms bounds the candidate subsets examined by the
cup-i formula. Sq^0 is returned as the identity without cup-i enumeration.
Exceeding any budget raises
:class:`pycombtop.HomologyResourceLimit`; no partial result is returned.

The explicit-face implementation is intended for finite complexes within
these budgets. The separate symbolic Morse Sq^2 implementation remains the
low-memory option for large clique complexes handled by the integral Morse
certificate pipeline.

Reference
---------

A. M. Medina-Mardones, *New formulas for the cup-i products and fast
computation of Steenrod squares*, Computational Geometry 109 (2023),
article 101921. DOI: https://doi.org/10.1016/j.comgeo.2022.101921.

.. automodule:: pycombtop.steenrod
   :members:
   :show-inheritance:
   :member-order: bysource
