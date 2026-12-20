r"""
Expectation values of operators in Gaussian states by Wick's theorem.

Migrated from the mean-field states of quantax (``_reformat_fermion_op``,
``_reformat_spin_op`` and ``_expectation_from_rho``). The code is shared by the
mean-field states of this package, which evaluate
:math:`\langle \phi | O | \phi \rangle`, and by `quantax_extension.vafqmc`, which
evaluates mixed estimators
:math:`\langle \phi_L | O | \phi_R \rangle / \langle \phi_L | \phi_R \rangle`
between two different states. In both cases, all contractions are read from one
matrix

.. math::

    C_{ab} = \frac{\langle \phi_L | \Psi_a \Psi_b | \phi_R \rangle}
    {\langle \phi_L | \phi_R \rangle}, \qquad
    \Psi = (c_1, ..., c_M, c_1^\dagger, ..., c_M^\dagger),

so that an operator string only has to be translated to indices of :math:`\Psi`.
The evaluation has two steps:

- `wick_terms` translates a `quantax.operator.Operator` to index strings. It only
  depends on the operator and the lattice.
- `wick_expectation` contracts the strings with the matrix :math:`C` of a state,
  which `contraction_matrix` builds from the one-body density matrices.
"""

from __future__ import annotations
from typing import NamedTuple
from itertools import chain, product
import numpy as np
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike, DTypeLike
from quantax.global_defs import get_sites
from quantax.operator import Operator
from quantax.sites import Sites


class WickTerms(NamedTuple):
    """Operator strings of equal length in the Nambu index of every operator."""

    #: Coefficients of the strings, shape ``(nterms,)``.
    coef: np.ndarray | jax.Array
    #: Indices of the operators in :math:`\Psi`, shape ``(nterms, length)``.
    idx: np.ndarray | jax.Array


# A site operator on site i is the sum of the strings
# factor * Psi_{i + offsets[0]} Psi_{i + offsets[1]} ... over a list of
# (factor, offsets).
_SiteRule = list[tuple[complex, tuple[int, ...]]]


def _site_rules(sites: Sites) -> dict[str, _SiteRule]:
    """The strings of every supported site operator of the lattice."""
    M = sites.Nfmodes
    if sites.is_fermion:
        return {"I": [(1, ())], "+": [(1, (M,))], "-": [(1, (0,))], "n": [(1, (M, 0))]}

    # Spins as Abrikosov fermions, S^a_i = sum_st c^+_is S^a_st c_it. The mode i is
    # the spin-up fermion of site i and the mode i + N the spin-down one.
    N = sites.Nsites
    uu, ud, du, dd = (M, 0), (M, N), (M + N, 0), (M + N, N)
    return {
        "I": [(1, ())],
        "+": [(1, ud)],
        "-": [(1, du)],
        "x": [(0.5, ud), (0.5, du)],
        "y": [(-0.5j, ud), (0.5j, du)],
        "z": [(0.5, uu), (-0.5, dd)],
    }


def wick_terms(operator: Operator) -> tuple[WickTerms, ...]:
    """
    Translate a `quantax.operator.Operator` to strings of Nambu indices, grouped by
    their length.

    On a fermion lattice, the operator strings may contain ``+``, ``-``, ``n`` and
    ``I``. On a spin lattice, the spins are mapped to Abrikosov fermions, with the
    spin-up fermion of site ``i`` in the mode ``i`` and the spin-down one in the mode
    ``i + Nsites``, and the strings may contain ``+``, ``-``, ``x``, ``y``, ``z`` and
    ``I``. Strings with an odd number of fermion operators have no expectation
    value in a Gaussian state and are dropped.
    """
    sites = get_sites()
    rules = _site_rules(sites)

    groups: dict[int, tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for term in operator.op_list:
        for op in term.opstr:
            if op not in rules:
                kind = "fermion" if sites.is_fermion else "spin"
                supported = ", ".join(f"'{o}'" for o in rules)
                raise NotImplementedError(
                    f"Wick contraction of the {kind} operator '{op}' is not "
                    f"implemented. The supported operators are {supported}."
                )
        strength = np.asarray(term.strength, dtype=np.complex128)
        nterms, nops = strength.size, len(term.opstr)
        # a few times faster than np.asarray on the nested lists of quantax
        inds = np.fromiter(chain.from_iterable(term.indices), np.int64, nterms * nops)
        inds = inds.reshape(nterms, nops)
        # a site operator with several strings multiplies the number of strings
        for choice in product(*(rules[op] for op in term.opstr)):
            columns = [
                inds[:, p] + offset
                for p, (_, offsets) in enumerate(choice)
                for offset in offsets
            ]
            length = len(columns)
            if length % 2 == 1:
                continue
            factor = np.prod([f for f, _ in choice])
            coefs, idxs = groups.setdefault(length, ([], []))
            coefs.append(factor * strength)
            idxs.append(np.stack(columns, axis=1) if columns else inds[:, :0])

    out = []
    for length in sorted(groups):
        coef = np.concatenate(groups[length][0])
        idx = np.concatenate(groups[length][1]).astype(np.int32)
        # real coefficients keep the estimators of real states real; imaginary
        # parts of rounding errors are dropped, as quantax does for its operators
        if np.all(np.abs(np.imag(coef)) <= 1e-12 * np.abs(coef)):
            coef = np.real(coef)
        out.append(WickTerms(coef, idx))
    return tuple(out)


def contraction_matrix(
    rho: jax.Array, kappa: jax.Array | None = None, *, transposed: bool = False
) -> jax.Array:
    r"""
    The contraction matrix :math:`C` of shape ``(..., 2M, 2M)``, see the module
    docstring, from the one-body density matrices of shape ``(..., M, M)``.

    :param rho:
        The normal part :math:`\rho_{ab} = \langle c_a^\dagger c_b \rangle`.
    :param kappa:
        The anomalous part
        :math:`\kappa_{ab} = \langle c_a^\dagger c_b^\dagger \rangle` of a paired
        state, with :math:`\langle c_a c_b \rangle = -\kappa_{ab}^*`. This relation
        only holds for the expectation value in one state, not for mixed estimators.
        ``None`` for a state without pairing.
    :param transposed:
        Whether ``rho`` is given as its transpose
        :math:`\langle c_b^\dagger c_a \rangle`, which is what
        :math:`\Phi_R (\Phi_L^\dagger \Phi_R)^{-1} \Phi_L^\dagger` of two
        determinants gives. :math:`C` contains both :math:`\rho` and
        :math:`\rho^T`, so either form costs one transposition. Transposing the
        argument beforehand instead adds a second one to the derivative of
        :math:`C`, which the compiler doesn't remove.
    """
    if kappa is None:
        pair = unpair = jnp.zeros_like(rho)
    else:
        pair, unpair = kappa, -kappa.conj()
    eye = jnp.eye(rho.shape[-1], dtype=rho.dtype)
    # the blocks <c c>, <c c^+> and <c^+ c>, <c^+ c^+>
    if transposed:
        top = jnp.concatenate([unpair, eye - rho], axis=-1)
        bottom = jnp.concatenate([jnp.matrix_transpose(rho), pair], axis=-1)
    else:
        top = jnp.concatenate([unpair, eye - jnp.matrix_transpose(rho)], axis=-1)
        bottom = jnp.concatenate([rho, pair], axis=-1)
    return jnp.concatenate([top, bottom], axis=-2)


def _contract(C: jax.Array, idx: np.ndarray | jax.Array) -> jax.Array | float:
    """<Psi_{i_1} ... Psi_{i_2k}> for every row of idx, expanded along the first
    operator: sum_j (-1)^j <Psi_{i_1} Psi_{i_j}> <the others>."""
    length = idx.shape[1]
    if length == 0:
        return 1.0
    if length == 2:
        return C[..., idx[:, 0], idx[:, 1]]
    out = 0.0
    for j in range(1, length):
        # selected by static columns, so that idx may also be a traced array
        rest = idx[:, [k for k in range(1, length) if k != j]]
        term = C[..., idx[:, 0], idx[:, j]] * _contract(C, rest)
        out = out + term if j % 2 == 1 else out - term
    return out


def _as_precision(coef: ArrayLike, dtype: DTypeLike) -> jax.Array:
    """The coefficients in the precision of ``dtype``. They stay real if they are."""
    real = jnp.finfo(dtype).dtype
    if jnp.iscomplexobj(coef):
        return jnp.asarray(coef, jnp.result_type(real, jnp.complex64))
    return jnp.asarray(coef, real)


def wick_expectation(C: jax.Array, terms: tuple[WickTerms, ...]) -> jax.Array:
    """
    The expectation value of the operator given by ``terms`` from the contraction
    matrix ``C`` of shape ``(..., 2M, 2M)``, see the module docstring. The leading
    dimensions of ``C`` are kept. The result is complex if ``C`` or a coefficient is
    complex, and has the precision of ``C``.

    The arrays of ``terms`` may be constants or traced arguments of a compiled
    function. In the latter case, the function is compiled once for all operators
    with the same number of strings of every length.
    """
    out = jnp.zeros(C.shape[:-2], C.dtype)
    for coef, idx in terms:
        if idx.shape[1] == 0:
            out = out + jnp.sum(_as_precision(coef, C.dtype))
        else:
            vals = _contract(C, idx)
            out = out + jnp.sum(vals * _as_precision(coef, C.dtype), axis=-1)
    return out


def _matchings(slots: list[int]) -> list[tuple[int, list[tuple[int, int]]]]:
    """The perfect matchings of the positions ``slots`` of an operator string with
    their signs in the Wick expansion: a pair ``(s, t)`` with ``s < t`` contracts to
    ``C[idx_s, idx_t]``, expanded along the first operator as in `_contract`."""
    if not slots:
        return [(1, [])]
    first, rest = slots[0], slots[1:]
    out = []
    for j, other in enumerate(rest):
        sign = 1 if j % 2 == 0 else -1
        for s, pairs in _matchings(rest[:j] + rest[j + 1 :]):
            out.append((sign * s, [(first, other)] + pairs))
    return out


def _summed_string(
    C: jax.Array,
    slots: list[tuple[str, int, bool]],
    sizes: dict[str, int],
    weights: list[tuple[jax.Array, str]],
    normal_only: bool,
) -> jax.Array:
    r"""
    :math:`\sum_{u, v, ...} w(u, v, ...) \langle \Psi_{o_1 + u_1} \Psi_{o_2 + u_2} ... \rangle`
    for strings whose operators run over index variables, by Wick's theorem. Every
    matching of the operators is one `jnp.einsum` over the variables, so a sum over
    many strings costs a few matrix products instead of one term per string.

    :param slots:
        One ``(variable, offset, creation)`` per operator of the string: the
        operator is :math:`\Psi_{offset + v}` for the value ``v`` of the variable,
        a letter, and ``creation`` tells whether it is a :math:`c^\dagger`.
    :param sizes: The range of every variable.
    :param weights: ``(array, letters)``: the factors of the summand.
    :param normal_only:
        Whether :math:`\langle c c \rangle = \langle c^\dagger c^\dagger \rangle = 0`,
        e.g. for determinants, so that the matchings with such pairs are skipped.
    """
    out = jnp.zeros(C.shape[:-2], C.dtype)
    for sign, pairs in _matchings(list(range(len(slots)))):
        if normal_only and any(slots[s][2] == slots[t][2] for s, t in pairs):
            continue
        operands, subscripts = [], []
        for s, t in pairs:
            (u, ou, _), (v, ov, _) = slots[s], slots[t]
            block = C[..., ou : ou + sizes[u], ov : ov + sizes[v]]
            if u == v:
                operands.append(jnp.diagonal(block, axis1=-2, axis2=-1))
                subscripts.append("..." + u)
            else:
                operands.append(block)
                subscripts.append("..." + u + v)
        for w, letters in weights:
            operands.append(w)
            subscripts.append(letters)
        term = jnp.einsum(",".join(subscripts) + "->...", *operands)
        out = out + term if sign > 0 else out - term
    return out


def hubbard_square(
    C: jax.Array, K: ArrayLike, U: ArrayLike, normal_only: bool = False
) -> jax.Array:
    r"""
    The expectation value of :math:`H^2` for the Hubbard Hamiltonian
    :math:`H = \sum_{ab} K_{ab} c_a^\dagger c_b + \sum_i U_i n_{i\uparrow} n_{i\downarrow}`
    on a spinful fermion lattice, from the contraction matrix ``C`` of shape
    ``(..., 2M, 2M)``. The mode ``a = i`` is the spin-up mode of site ``i`` and
    ``a = i + M / 2`` the spin-down one.

    :math:`H^2` has far too many strings for `wick_expectation` on large lattices.
    Here every matching of the Wick expansion of the four products
    :math:`T T`, :math:`T V`, :math:`V T` and :math:`V V` of the one-body part
    :math:`T` and the interaction :math:`V` is summed over the modes and sites as
    a matrix product: the cost is :math:`O(M^3)`, about that of one propagation
    step of a determinant.

    :param K: The one-body matrix, shape ``(M, M)``.
    :param U: The on-site repulsion, shape ``(M / 2,)``.
    :param normal_only:
        Whether :math:`C` has no anomalous contractions, as for determinants: the
        matchings with :math:`\langle c c \rangle` or
        :math:`\langle c^\dagger c^\dagger \rangle` are skipped.
    """
    M = C.shape[-1] // 2
    N = M // 2
    sizes = dict(a=M, b=M, c=M, d=M, i=N, j=N)
    K = _as_precision(K, jnp.result_type(C.dtype, jnp.asarray(K).dtype))
    U = _as_precision(U, C.dtype)

    def one_body(a, b):
        return [(a, M, True), (b, 0, False)], [(K, a + b)]

    def interaction(i):
        slots = [(i, M, True), (i, 0, False), (i, M + N, True), (i, N, False)]
        return slots, [(U, i)]

    T1, T2, V1, V2 = (
        one_body("a", "b"),
        one_body("c", "d"),
        interaction("i"),
        interaction("j"),
    )
    out = jnp.zeros(C.shape[:-2], jnp.result_type(C.dtype, K.dtype))
    for (s1, w1), (s2, w2) in [(T1, T2), (T1, V1), (V1, T1), (V1, V2)]:
        out = out + _summed_string(C, s1 + s2, sizes, w1 + w2, normal_only)
    return out
