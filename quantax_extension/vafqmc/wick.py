r"""
Expectation values of operators in Gaussian states by Wick's theorem.

Migrated from the mean-field states of quantax (``_reformat_fermion_op`` and
``_expectation_from_rho``) and generalised to mixed estimators
:math:`\langle \phi_L | O | \phi_R \rangle / \langle \phi_L | \phi_R \rangle`
between two different states, for which the four kinds of contractions are
independent of each other. They are all read from one matrix

.. math::

    C_{ab} = \frac{\langle \phi_L | \Psi_a \Psi_b | \phi_R \rangle}
    {\langle \phi_L | \phi_R \rangle}, \qquad
    \Psi = (c_1, ..., c_M, c_1^\dagger, ..., c_M^\dagger),

so that an operator string only has to be translated to indices of :math:`\Psi`.
"""

from __future__ import annotations
from typing import NamedTuple
import numpy as np
import jax
import jax.numpy as jnp
from quantax.global_defs import get_sites
from quantax.operator import Operator


class WickTerms(NamedTuple):
    """Operator strings of equal length in the Nambu index of every operator."""

    #: Coefficients of the strings, shape ``(nterms,)``.
    coef: np.ndarray
    #: Indices of the operators in :math:`\Psi`, shape ``(nterms, length)``.
    idx: np.ndarray


def wick_terms(operator: Operator) -> tuple[WickTerms, ...]:
    """
    Translate a fermionic `quantax.operator.Operator` to strings of Nambu indices,
    grouped by their length. The operator strings may contain ``+``, ``-``, ``n``
    and ``I``.
    """
    sites = get_sites()
    if not sites.is_fermion:
        raise NotImplementedError("Wick contractions are only for fermion systems.")
    M = sites.Nfmodes

    groups: dict[int, tuple[list, list]] = {}
    for term in operator.op_list:
        for J, inds in zip(term.strength, term.indices):
            string = []
            for op, i in zip(term.opstr, inds):
                i = int(i)
                if op == "I":
                    continue
                elif op == "+":
                    string.append(M + i)
                elif op == "-":
                    string.append(i)
                elif op == "n":
                    string += [M + i, i]
                else:
                    raise NotImplementedError(
                        f"The operator '{op}' is not supported in Wick contractions, "
                        "use '+', '-', 'n' and 'I'."
                    )
            if len(string) % 2 == 1:
                continue  # an odd string has no expectation value
            coefs, idxs = groups.setdefault(len(string), ([], []))
            coefs.append(J)
            idxs.append(string)

    out = []
    for length in sorted(groups):
        coefs, idxs = groups[length]
        coefs = np.asarray(coefs)
        if np.allclose(coefs.imag, 0):
            coefs = coefs.real
        idxs = np.asarray(idxs, dtype=np.int32).reshape(len(coefs), length)
        out.append(WickTerms(coefs, idxs))
    return tuple(out)


def _contract(C: jax.Array, idx: np.ndarray) -> jax.Array | float:
    """<Psi_{i_1} ... Psi_{i_2k}> for every row of idx, expanded along the first
    operator: sum_j (-1)^j <Psi_{i_1} Psi_{i_j}> <the others>."""
    length = idx.shape[1]
    if length == 0:
        return 1.0
    if length == 2:
        return C[..., idx[:, 0], idx[:, 1]]
    out = 0.0
    for j in range(1, length):
        rest = np.delete(idx, [0, j], axis=1)
        term = C[..., idx[:, 0], idx[:, j]] * _contract(C, rest)
        out = out + term if j % 2 == 1 else out - term
    return out


def wick_expectation(C: jax.Array, terms: tuple[WickTerms, ...]) -> jax.Array:
    """
    The expectation value of the operator given by ``terms`` from the contraction
    matrix ``C`` of shape ``(..., 2M, 2M)``, see the module docstring. The leading
    dimensions of ``C`` are kept.
    """
    out = jnp.zeros(C.shape[:-2], C.dtype)
    for coef, idx in terms:
        if idx.shape[1] == 0:
            out = out + np.sum(coef)
        else:
            vals = _contract(C, idx)
            out = out + jnp.sum(vals * jnp.asarray(coef, C.dtype), axis=-1)
    return out


def hubbard_wick_terms(K: np.ndarray, U: np.ndarray) -> tuple[WickTerms, ...]:
    r"""
    The Wick strings of
    :math:`\sum_{ab} K_{ab} c_a^\dagger c_b + \sum_i U_i n_{i\uparrow} n_{i\downarrow}`.
    """
    M = K.shape[0]
    N = M // 2
    a, b = np.nonzero(K)
    hop = WickTerms(K[a, b], np.stack([M + a, b], axis=1).astype(np.int32))
    i = np.arange(N)
    idx = np.stack([M + i, i, M + N + i, N + i], axis=1).astype(np.int32)
    return (hop, WickTerms(np.asarray(U, dtype=np.float64), idx))
