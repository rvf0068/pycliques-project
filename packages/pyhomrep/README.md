# pyhomrep

Group representations on the homology of simplicial complexes.

## Tutorial: decomposing H_r(K; ℂ) into irreducible S_n-modules

Let K be a simplicial complex on the vertices `0, 1, ..., n-1` that is
invariant under the symmetric group S_n permuting the vertices. Then S_n acts
on each homology group H_r(K; ℂ), and we want its decomposition into
irreducibles (Specht modules).

### 1. Define the complex with `pycombtop`

A `SimplicialComplex` is built from a base set plus either a list of facets or
a membership predicate, which must be invariant under vertex permutations.

```python
from pycombtop import SimplicialComplex

n = 4
# All subsets of {0,1,2,3} with at most 2 elements: K_4 as a 1-dimensional complex.
K = SimplicialComplex(range(n), function=lambda s: len(s) <= 2)
```

Other `pycombtop` constructors (`clique_complex`, `neighborhood_complex`,
`complex_of_forests`, ...) also work, as long as the vertices are the integers
`0, ..., n-1` and the construction is S_n-invariant. For instance,
`clique_complex(matching_graph(n))` is the matching complex of K_n.

### 2. Decompose the r-th homology

```python
from pyhomrep import decompose_p_homology

r = 1
mult = decompose_p_homology(K, n, r)
print({lam: m for lam, m in mult.items() if m != 0})
# {(2, 1, 1): 1}
```

The result is a dictionary indexed by partitions λ of n (as tuples);
`mult[λ]` is the multiplicity of the irreducible module S^λ in H_r(K; ℂ).
Here H_1(K_4) has rank 3 and is the irreducible S^(2,1,1).

To get all degrees at once, use `decompose_into_irreducibles(K, n)`, which
returns `{r: {λ: multiplicity}}` for `r = 0, ..., dim K`.

### 3. Sanity check

The character at the identity is the dimension of H_r, i.e. the Betti number:

```python
from sympy import Matrix
from sympy.combinatorics import Permutation
from pyhomrep import character_p_homology

print(character_p_homology(K, r, Permutation(n - 1)))  # 3
```

Another example, the matching complex of K_5:

```python
from pycombtop import clique_complex
from pyhomrep import decompose_p_homology, matching_graph

M = clique_complex(matching_graph(5))
print(decompose_p_homology(M, 5, 1))
# multiplicity 1 for (3, 1, 1), 0 for every other partition
```

### How it works

For each cycle type of S_n, the character of a representative on H_r is
`character_kernel(K, r, g) - character_image(K, r+1, g)` (trace on cycles minus
trace on boundaries). It is then expanded in the irreducible characters
(computed with the Murnaghan–Nakayama rule), weighting by conjugacy class sizes.

### Notes

* The vertices must be exactly `0, ..., n-1`; S_n acts by permuting them.
* The legacy character backend uses numerical SVD with integer rounding;
  the signed-orbit backend below uses exact rational ranks.


## Exact signed-orbit homology

For a finite simplicial group action, use `OrbitChainComplex` with explicit
generator maps on vertex labels. It computes rational coinvariant chains
using sparse integer boundaries and exact ranks. In characteristic zero,
coinvariant and invariant homology have the same dimension. Orientation-
reversing simplex stabilizers contribute no chain generator. Set
`reduced=True` for augmented chains and `relative=Y` for a relative complex.

For symmetric-group representations, `decompose_young_homology` uses the
Jacobi–Trudi formula and Young-subgroup invariants instead of dense character
matrices. For example:

```python
from pycombtop import clique_complex
from pyhomrep import bouc_decomposition, decompose_young_homology, matching_graph

n = 5
M = clique_complex(matching_graph(n))

def action(g, edge):
    return tuple(sorted(g(i) if i < g.size else i for i in edge))

assert decompose_young_homology(M, n, 1, action, reduced=True) == (
    bouc_decomposition(n, 1)
)
```

The same approach with `decompose_young_homology_map` computes the kernel,
image and cokernel of a simplicial map intertwining two explicit actions.
Only the requested skeleton is enumerated; this is not an implicit
orbit-generation algorithm and the trivial subgroup can still be expensive.
The existing SVD-based routines remain available. `YoungTableaux.CMNR`
now uses cached rim-hook recursion rather than enumerating tableaux.


## Exact homology characters for general finite actions

The symmetric-group decomposition routines above are specialized to the
symmetric group. For a general finite permutation group, evaluate the character
of an individual group element on rational homology with
`EquivariantHomology`. It accepts arbitrary vertex labels, validates the
action, and uses exact rational linear algebra. It does not enumerate the group
or decompose the result into irreducibles.

For example, the symmetric group on four vertices acts on the boundary of a
tetrahedron. Its action on the top homology is the sign representation:

```python
from pycombtop import PermutationAction, SimplicialComplex
from pyhomrep import EquivariantHomology
from sympy.combinatorics import Permutation

vertices = ("a", "b", "c", "d")
boundary = SimplicialComplex(
    vertices, facet_set=[set(vertices) - {v} for v in vertices]
)
transposition = Permutation([1, 0, 2, 3])
four_cycle = Permutation([1, 2, 3, 0])
action = PermutationAction(vertices, [transposition, four_cycle])
homology = EquivariantHomology(boundary, action)

assert homology.character(Permutation(size=4), 2) == 1
assert homology.character(transposition, 2) == -1
```

Pass `reduced=True` to compute characters on reduced homology. Character
evaluation is cached across repeated calls for the same action and complex.

The same object also returns exact matrices for individual group elements in
a computed basis of rational homology. Boundaries are extended to a basis of
cycles, so coordinates are taken in the quotient by boundaries:

```python
from sympy import Matrix

rho = homology.representation_matrix(transposition, 2)
assert rho == Matrix([[-1]])  # top homology is the sign representation
```

The basis is fixed by the ordered simplex basis and cached by degree. This
provides a concrete matrix model of the representation without enumerating
the acting group. It does not perform irreducible decomposition.
The legacy symmetric-group routines remain available; this exact interface
provides a general-purpose alternative for character values, not a general
irreducible-representation decomposition algorithm.


For stabilizer calculations, `decompose_induced_character(n, weights, order)`
uses Frobenius reciprocity. The weights are sums of the subgroup character
over elements of each ambient symmetric-group cycle type.


### Equivariant homology of poset order complexes

Finite poset automorphisms can be passed into the existing equivariant
homology tools through `poset_automorphism_action`. Its input maps use the
actual poset labels; the resulting `PermutationAction` uses
`poset.elements` order, which is also the vertex set of
`order_complex(poset)`. The same action is then shared by rational
homology, integral homology, and signed orbit chains.

For the Boolean lattice on three elements restricted to ranks 1 and 2,
the order complex is a six-cycle. The natural \\(S_3\\)-action induces the
sign representation on its first homology:

```python
from pycombtop import (
    boolean_lattice,
    order_complex,
    poset_automorphism_action,
)
from pyhomrep import (
    EquivariantHomology,
    IntegralEquivariantHomology,
    OrbitChainComplex,
)
from sympy import Matrix

poset = boolean_lattice(3, ranks=(1, 2))
swap = {0: 1, 1: 0, 2: 2}
rotate = {0: 1, 1: 2, 2: 0}

def induced_map(permutation):
    return {
        face: frozenset(permutation[vertex] for vertex in face)
        for face in poset
    }

action = poset_automorphism_action(
    poset, [induced_map(swap), induced_map(rotate)]
)
complex_ = order_complex(poset)

rational = EquivariantHomology(complex_, action)
integral = IntegralEquivariantHomology(complex_, action)
orbit_chains = OrbitChainComplex(complex_, action)

transposition, three_cycle = action.generators
assert rational.representation_matrix(transposition, 1) == Matrix([[-1]])
assert rational.representation_matrix(three_cycle, 1) == Matrix([[1]])
assert integral.induced_map(transposition, 1).matrix == Matrix([[-1]])
assert integral.induced_map(three_cycle, 1).matrix == Matrix([[1]])
assert integral.rational_invariant_betti_number(1) == orbit_chains.betti_number(1) == 0
```

The constructor checks that each supplied map is a total bijective order
automorphism. It returns the existing action type rather than creating a
separate poset representation framework. The same approach applies to
rank-selected partition lattices and other finite posets.


### Equivariant simplicial self-maps

An equivariant simplicial self-map induces a linear map on rational homology
that commutes with the action of every group element. The exact interface
below checks equivariance on the supplied action generators and returns the
induced matrix in the same deterministic homology basis used for the
representation matrices:

```python
from pycombtop import PermutationAction, SimplicialComplex, SimplicialMap
from pyhomrep import EquivariantHomology
from sympy import Matrix
from sympy.combinatorics import Permutation

cycle = SimplicialComplex(
    {0, 1, 2, 3},
    facet_set=[{0, 1}, {1, 2}, {2, 3}, {0, 3}],
)
reflection = Permutation([0, 3, 2, 1])
action = PermutationAction((0, 1, 2, 3), [reflection])
mapping = SimplicialMap(
    cycle, cycle, {0: 0, 1: 3, 2: 2, 3: 1}
)
homology = EquivariantHomology(cycle, action)

induced = homology.induced_homology_map(mapping, 1)
assert induced == Matrix([[-1]])
```

This first interface handles self-maps of the acted-on complex. Maps between
different complexes with independently represented actions require an
explicit common acting-group identification and are not inferred from
generator-list positions.


### Equivariant maps between different complexes

```python
from pycombtop import PermutationAction, SimplicialComplex, SimplicialMap
from pyhomrep import EquivariantHomology
from sympy.combinatorics import Permutation

source = SimplicialComplex(
    ("a", "b", "c", "d"),
    facet_set=[{"a", "b"}, {"b", "c"}, {"c", "d"}, {"a", "d"}],
)
target = SimplicialComplex(
    ("w", "x", "y", "z"),
    facet_set=[{"w", "x"}, {"x", "y"}, {"y", "z"}, {"w", "z"}],
)
rotation = Permutation([1, 2, 3, 0])
source_action = PermutationAction(("a", "b", "c", "d"), [rotation])
# The inverse rotation generates the same subgroup of S_4.
target_action = PermutationAction(
    ("w", "x", "y", "z"), [Permutation([3, 0, 1, 2])]
)
mapping = SimplicialMap(
    source, target, {"a": "w", "b": "x", "c": "y", "d": "z"}
)
source_homology = EquivariantHomology(source, source_action)
target_homology = EquivariantHomology(target, target_action)

F = source_homology.induced_homology_map_to(target_homology, mapping, 1)
```

The method requires an explicit common permutation model: both actions
must have the same number of ordered positions, and the source group must be
a subgroup of the target group in the symmetric group on those positions.
The ordered vertex lists specify the position-by-position correspondence.
Membership of the source generators in the target group verifies subgroup
inclusion without enumerating either group. The target is thereby regarded as
a source-group space by restriction, and the simplicial map is checked for
equivariance under the source generators. Different generating sets are
allowed. This does not infer arbitrary abstract group homomorphisms. Both
homology objects must use the same reduced or ordinary convention. The
returned matrix may be rectangular and intertwines the restricted
source-group representations.


### Relative equivariant homology

Pass an invariant subcomplex with `relative_to` to compute exact rational
homology representations of a pair `(X, A)`. The action must preserve both
the ambient complex and the subcomplex. Relative chains use the quotient basis
of simplices in `X` that are not in `A`; no augmentation is applied when
`A` is nonempty, even if `reduced=True`.

```python
from pycombtop import PermutationAction, SimplicialComplex
from pyhomrep import EquivariantHomology
from sympy.combinatorics import Permutation

interval = SimplicialComplex((0, 1), facet_set=[{0, 1}])
boundary = SimplicialComplex((0, 1), facet_set=[{0}, {1}])
swap = Permutation([1, 0])
action = PermutationAction((0, 1), [swap])
relative_homology = EquivariantHomology(
    interval, action, relative_to=boundary
)

assert relative_homology.character(swap, 1) == -1
```

The induced-map methods also accept maps of pairs: every simplex of the
source relative subcomplex must map into the target relative subcomplex.


### Exact integral equivariant homology

`IntegralEquivariantHomology` extends the finite-group action interface to
integral homology, where torsion is retained rather than discarded by passing
to a field. It reuses `PermutationAction` and
`pycombtop.induced_integral_homology_map`; it does not enumerate the acting
group.

For each requested group element, `induced_map(g, r)` returns an
`IntegralHomologyMapResult`. Its matrix is expressed in Smith-normal-form
generators: torsion summands come first, followed by free summands, and
entries in a torsion row are interpreted modulo that summand's invariant
factor. Thus this is not, in general, an ordinary integer matrix
representation. `generator_maps(r)` evaluates the supplied generators in
their original order. Results are cached by group element and degree.

For example, the standard six-vertex triangulation of the real projective
plane has (H_1(\\mathbb{RP}^2;\\mathbb Z) \\cong \\mathbb Z/2).
The involution below is a simplicial automorphism, and its induced map is
computed on the torsion generator:

```python
from pycombtop import PermutationAction, SimplicialComplex
from pyhomrep import IntegralEquivariantHomology
from sympy.combinatorics import Permutation

facets = [
    {1, 2, 3}, {1, 2, 4}, {1, 3, 5}, {1, 4, 6}, {1, 5, 6},
    {2, 3, 6}, {2, 4, 5}, {2, 5, 6}, {3, 4, 5}, {3, 4, 6},
]
projective_plane = SimplicialComplex({1, 2, 3, 4, 5, 6}, facets)
involution = Permutation([0, 1, 3, 2, 5, 4])
action = PermutationAction((1, 2, 3, 4, 5, 6), [involution])
homology = IntegralEquivariantHomology(projective_plane, action)

induced = homology.induced_map(involution, 1)
assert induced.source_torsion_invariants == (2,)
assert induced.matrix.tolist() == [[1]]
```

The same interface supports reduced and relative integral homology. For a
relative interval ((I, \\partial I)), reflection acts by (-1) on the
free generator of (H_1(I,\\partial I;\\mathbb Z)). Resource limits for
face enumeration and Smith transformations are forwarded to the underlying
integral homology-map routine.

The group action is inherited functorially from the simplicial automorphisms,
so its defining group relations hold on homology. The current interface
provides exact maps for requested elements and supplied generators; it does
not yet decompose modules over group rings or classify integral
representations.


The integral action interface also provides
`rational_invariant_betti_number(r)`. It computes the dimension of the
fixed subspace of \(H_r(X;\mathbb{Q})\) from the free-to-free blocks of the
integral generator maps. For a finite group, this agrees with
`OrbitChainComplex.betti_number(r)`, which computes rational signed
coinvariant homology. Torsion is retained by the integral maps themselves
but disappears upon rationalization. This comparison does **not** identify
integral invariants or integral coinvariants with homology of the integral
orbit-chain complex.
