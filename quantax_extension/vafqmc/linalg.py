"""
Linear algebra kernels of VAFQMC.

- `slogdet_inv`: sign, log|det| and inverse from a single LU factorisation, by
  ``fermix.slogdet(..., return_inv=True)``.
- `eigh`: ``jnp.linalg.eigh`` with a second solver for the rare matrices on which
  cuSOLVER fails.
- `lowest_eigvecs`, `expm_hermitian`: functions of a Hermitian matrix with derivative
  rules that stay finite for degenerate spectra, unlike the derivative of
  ``jnp.linalg.eigh`` which divides by all eigenvalue differences.
"""

from __future__ import annotations
import functools
import warnings
import jax
import jax.numpy as jnp
from jax.lax.linalg import EighImplementation
import fermix
from fermix import FermixFallbackWarning


def _mT(x: jax.Array) -> jax.Array:
    return jnp.swapaxes(x, -1, -2)


def _mH(x: jax.Array) -> jax.Array:
    return jnp.swapaxes(x, -1, -2).conj()


# ------------------------------------------------------------------ slogdet + inverse
def slogdet_inv(A: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """
    Sign, log|det| and inverse of matrices of shape ``(..., n, n)``, computed from a
    single LU factorisation by fermix. Differentiable to any order, with
    ``d inv = -inv dA inv``.

    :return:
        ``(sign, logabs, inverse)`` with the conventions of ``jnp.linalg.slogdet``.
        An exactly singular matrix gives ``(0, -inf)`` and a zero inverse.

    .. note::
        The batch is always passed explicitly to the kernels, so this function
        should be called on batched inputs instead of being wrapped by ``jax.vmap``.
    """
    batch = A.shape[:-2]
    n = A.shape[-1]
    with warnings.catch_warnings():
        # the generic path off a GPU is intended, e.g. in tests
        warnings.simplefilter("ignore", FermixFallbackWarning)
        sign, logabs, inv = fermix.slogdet(A.reshape(-1, n, n), return_inv=True)
    return sign.reshape(batch), logabs.reshape(batch), inv.reshape(*batch, n, n)


# ------------------------------------------------------------- eigendecomposition
def _eigh_default(H: jax.Array) -> tuple[jax.Array, jax.Array]:
    w, V = jnp.linalg.eigh(H)
    return w, V


def _eigh_jacobi(H: jax.Array) -> tuple[jax.Array, jax.Array]:
    V, w = jax.lax.linalg.eigh(H, implementation=EighImplementation.JACOBI)
    return w, V


def _with_fallback(primary, fallback):
    """``primary``, or ``fallback`` if any eigenvalue of the batch is not finite."""

    @jax.custom_batching.custom_vmap
    def f(H):
        w, V = primary(H)
        # JAX fills the output of a decomposition with a nonzero cuSOLVER info with NaN
        ok = jnp.all(jnp.isfinite(w))
        return jax.lax.cond(ok, lambda _: (w, V), fallback, H)

    @f.def_vmap
    def f_vmap(axis_size, in_batched, H):
        # One check for the whole batch. Under a plain vmap the batched predicate
        # would turn the cond into a select, which runs the fallback every time.
        return f(H), (True, True)

    return f


_eigh_cuda = _with_fallback(_eigh_default, _eigh_jacobi)


def eigh(H: jax.Array) -> tuple[jax.Array, jax.Array]:
    """
    ``jnp.linalg.eigh`` of Hermitian matrices of shape ``(..., D, D)``, which returns
    ``(w, V)`` with ascending eigenvalues ``w``.

    On CUDA, the default solver (cuSOLVER ``syevd``) fails on rare matrices and JAX
    then returns all NaN, e.g. for one 256 x 256 reference generator of the 16x16
    stripe, deterministically on A100 but not on GH200. A batch with a failed
    decomposition is then decomposed again by Jacobi rotations (cuSOLVER
    ``syevj``). A matrix with non-finite entries still gives NaN. Other platforms
    call ``jnp.linalg.eigh`` directly.
    """
    return jax.lax.platform_dependent(H, cuda=_eigh_cuda, default=_eigh_default)


# ------------------------------------------------------------- invariant subspaces
@functools.lru_cache(maxsize=None)
def _lowest_fn(k: int):
    @jax.custom_jvp
    def f(H):
        _, V = eigh(H)
        return V[:, :k]

    @f.defjvp
    def f_jvp(primals, tangents):
        (H,), (dH,) = primals, tangents
        w, V = eigh(H)
        Vo, Vv = V[:, :k], V[:, k:]
        # first-order perturbation theory between occupied and empty levels only.
        # Rotations inside the occupied space are a gauge of the subspace and are
        # set to zero, which keeps the rule finite for degenerate occupied levels.
        num = _mH(Vv) @ dH @ Vo
        den = w[None, :k] - w[k:, None]
        return Vo, Vv @ (num / den)

    return f


def lowest_eigvecs(H: jax.Array, k: int) -> jax.Array:
    """
    An orthonormal basis ``(D, k)`` of the invariant subspace of the ``k`` lowest
    eigenvalues of the Hermitian matrix ``H``.

    The derivative is the one of the subspace: only the mixing between the ``k``
    lowest and the other levels is differentiated. It is exact for every function
    that depends on the subspace alone, i.e. that is invariant under a unitary
    change of basis, and it requires a gap between the levels ``k - 1`` and ``k``
    but no gap inside either group.
    """
    return _lowest_fn(int(k))(H)


def spectral_gap(H: jax.Array, k: int) -> jax.Array:
    """The gap between the levels ``k - 1`` and ``k`` of the Hermitian matrix ``H``."""
    w = eigh(H)[0]
    return w[k] - w[k - 1]


# -------------------------------------------------------------- matrix exponential
def _sinhc(x: jax.Array) -> jax.Array:
    small = jnp.abs(x) < 1e-4
    xs = jnp.where(small, 1.0, x)
    return jnp.where(small, 1.0 + x * x / 6.0, jnp.sinh(xs) / xs)


def _expm_parts(H: jax.Array, ts: jax.Array):
    w, V = eigh(H)
    f = jnp.exp(-ts[:, None] * w[None, :])
    out = jnp.einsum("ik,tk,jk->tij", V, f, V.conj())
    return w, V, f, out


@jax.custom_jvp
def expm_hermitian(H: jax.Array, ts: jax.Array) -> jax.Array:
    """
    The matrix exponentials ``exp(-t H)`` of a Hermitian matrix ``H`` of shape
    ``(D, D)`` for all ``t`` in the 1D array ``ts``, stacked to ``(len(ts), D, D)``.
    All of them come from one eigendecomposition.

    The derivative with respect to ``H`` uses the divided differences of the
    exponential (Daleckii-Krein formula), which are finite for degenerate
    eigenvalues.
    """
    return _expm_parts(H, ts)[3]


@expm_hermitian.defjvp
def _expm_hermitian_jvp(primals, tangents):
    H, ts = primals
    dH, dts = tangents
    w, V, f, out = _expm_parts(H, ts)
    t = ts[:, None, None]
    half_sum = (w[:, None] + w[None, :]) / 2
    half_diff = (w[:, None] - w[None, :]) / 2
    # (f(a) - f(b)) / (a - b) = -t exp(-t (a + b) / 2) sinh(x) / x, x = t (a - b) / 2
    loewner = -t * jnp.exp(-t * half_sum[None]) * _sinhc(t * half_diff[None])
    A = _mH(V) @ dH @ V
    dout = jnp.einsum("ik,tkl,jl->tij", V, loewner * A[None], V.conj())
    dout_t = jnp.einsum("ik,tk,jk->tij", V, -w[None, :] * f, V.conj())
    return out, dout + dout_t * dts[:, None, None]
