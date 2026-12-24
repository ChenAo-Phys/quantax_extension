r"""
Projectors on the occupied orbitals of the mean-field states, with hand-written
derivatives.

A mean-field state is defined by the projector :math:`P` on its occupied orbitals, from
which the one-body density matrices follow. The derivatives below use
:math:`P^2 = P`: a change of the orbitals only matters outside of the occupied space.
This takes a few matrix products, fewer than the automatic derivative of the matrix
inverse, and no further factorisation. They are defined by `jax.custom_jvp`, so that
the forward mode, the reverse mode and higher derivatives all work.
"""

from __future__ import annotations
import jax
import jax.numpy as jnp


def _hc(x: jax.Array) -> jax.Array:
    """The Hermitian conjugate."""
    return x.conj().T


@jax.custom_jvp
def det_projector(U: jax.Array) -> jax.Array:
    r"""
    The projector :math:`P = U (U^\dagger U)^{-1} U^\dagger` on the columns of ``U``.
    The density matrix of the determinant is
    :math:`\left< c_i^\dagger c_j \right> = P_{ji}`.
    """
    return U @ jnp.linalg.inv(_hc(U) @ U) @ _hc(U)


@det_projector.defjvp
def _det_projector_jvp(primals, tangents):
    # dP = (1 - P) dU Y^+ + h.c. with Y = U (U^+ U)^-1
    (U,), (dU,) = primals, tangents
    Y = U @ jnp.linalg.inv(_hc(U) @ U)
    dP = (dU - Y @ (_hc(U) @ dU)) @ _hc(Y)
    return Y @ _hc(U), dP + _hc(dP)


@jax.custom_jvp
def pair_projector(F: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""
    The blocks :math:`(Q, K, R)` of the projector

    .. math::

        P = \begin{pmatrix} Q & K \\ K^\dagger & R \end{pmatrix}, \qquad
        R = (1 + F^\dagger F)^{-1}, \quad K = F R, \quad Q = F R F^\dagger,

    on the columns of :math:`(F, 1)^T`, the occupied orbitals of the paired state with
    the pairing matrix ``F`` in the Nambu space.

    ``F`` is large if some modes are almost fully occupied. The blocks are computed from
    orthonormal orbitals, as the inverse in ``R`` loses its precision for such an ``F``.
    """
    M = F.shape[1]
    orbitals = jnp.concatenate([F, jnp.eye(M, dtype=F.dtype)])
    orbitals = jnp.linalg.qr(orbitals)[0]
    V, U = orbitals[:M], orbitals[M:]
    return V @ _hc(V), V @ _hc(U), U @ _hc(U)


@pair_projector.defjvp
def _pair_projector_jvp(primals, tangents):
    # dP = (1 - P) dW (R K^+ ...) + h.c. with dW = (dF, 0)^T, written in blocks
    (F,), (dF,) = primals, tangents
    Q, K, R = pair_projector(F)
    dFR, dFK = dF @ R, dF @ _hc(K)
    dQ = dFK - Q @ dFK
    dK = dFR - Q @ dFR - _hc(dFK) @ K
    dR = -_hc(K) @ dFR
    return (Q, K, R), (dQ + _hc(dQ), dK, dR + _hc(dR))
