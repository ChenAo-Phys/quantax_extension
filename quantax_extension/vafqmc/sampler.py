from __future__ import annotations
from dataclasses import dataclass
import functools
import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import lax
from jax.typing import ArrayLike
import equinox as eqx
from quantax.global_defs import get_subkeys
from quantax.utils import shmap, to_distributed_array
from .backend import Backend
from .linalg import slogdet_inv
from .model import Shared, slogdet_inv_blocks
from .state import AFState


@dataclass
class AFSamples:
    """
    Auxiliary-field samples with the quantities measured on them. Everything but
    ``fields`` is filled by the functions computing it, e.g. the optimizers.
    """

    #: Field configurations, shape ``(nsamples, 2, nlayers, Nsites)``.
    fields: jax.Array
    #: Phase of the weight of every sample.
    sign: jax.Array | None = None
    #: Local energy of every sample.
    eloc: jax.Array | None = None

    @property
    def nsamples(self) -> int:
        return self.fields.shape[0]


def _det_adj4(R: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Determinant and adjugate of a batch of 4x4 matrices, by the Laplace
    expansion in the 2x2 minors ``s`` of the first two rows and ``c`` of the last
    two rows."""
    a = [[R[..., i, j] for j in range(4)] for i in range(4)]
    s0 = a[0][0] * a[1][1] - a[1][0] * a[0][1]
    s1 = a[0][0] * a[1][2] - a[1][0] * a[0][2]
    s2 = a[0][0] * a[1][3] - a[1][0] * a[0][3]
    s3 = a[0][1] * a[1][2] - a[1][1] * a[0][2]
    s4 = a[0][1] * a[1][3] - a[1][1] * a[0][3]
    s5 = a[0][2] * a[1][3] - a[1][2] * a[0][3]
    c0 = a[2][0] * a[3][1] - a[3][0] * a[2][1]
    c1 = a[2][0] * a[3][2] - a[3][0] * a[2][2]
    c2 = a[2][0] * a[3][3] - a[3][0] * a[2][3]
    c3 = a[2][1] * a[3][2] - a[3][1] * a[2][2]
    c4 = a[2][1] * a[3][3] - a[3][1] * a[2][3]
    c5 = a[2][2] * a[3][3] - a[3][2] * a[2][3]
    det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
    adj = [
        [
            a[1][1] * c5 - a[1][2] * c4 + a[1][3] * c3,
            -a[0][1] * c5 + a[0][2] * c4 - a[0][3] * c3,
            a[3][1] * s5 - a[3][2] * s4 + a[3][3] * s3,
            -a[2][1] * s5 + a[2][2] * s4 - a[2][3] * s3,
        ],
        [
            -a[1][0] * c5 + a[1][2] * c2 - a[1][3] * c1,
            a[0][0] * c5 - a[0][2] * c2 + a[0][3] * c1,
            -a[3][0] * s5 + a[3][2] * s2 - a[3][3] * s1,
            a[2][0] * s5 - a[2][2] * s2 + a[2][3] * s1,
        ],
        [
            a[1][0] * c4 - a[1][1] * c2 + a[1][3] * c0,
            -a[0][0] * c4 + a[0][1] * c2 - a[0][3] * c0,
            a[3][0] * s4 - a[3][1] * s2 + a[3][3] * s0,
            -a[2][0] * s4 + a[2][1] * s2 - a[2][3] * s0,
        ],
        [
            -a[1][0] * c3 + a[1][1] * c1 - a[1][2] * c0,
            a[0][0] * c3 - a[0][1] * c1 + a[0][2] * c0,
            -a[3][0] * s3 + a[3][1] * s1 - a[3][2] * s0,
            a[2][0] * s3 - a[2][1] * s1 + a[2][2] * s0,
        ],
    ]
    return det, jnp.stack([jnp.stack(row, -1) for row in adj], -2)


def _small_det_inv(R: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Determinant and inverse of a batch of small matrices ``(..., r, r)``, in
    closed form for ``r`` = 1, 2 and 4 (the ranks of the backends), so that they
    fuse with the surrounding elementwise operations instead of calling LU
    factorisations."""
    r = R.shape[-1]
    if r == 1:
        return R[..., 0, 0], 1 / R
    if r == 2:
        a, b, c, d = R[..., 0, 0], R[..., 0, 1], R[..., 1, 0], R[..., 1, 1]
        det = a * d - b * c
        adj = jnp.stack([jnp.stack([d, -b], -1), jnp.stack([-c, a], -1)], -2)
        return det, adj / det[..., None, None]
    if r == 4:
        det, adj = _det_adj4(R)
        return det, adj / det[..., None, None]
    return jnp.linalg.det(R), jnp.linalg.inv(R)


def _small_matmul(a: jax.Array, b: jax.Array) -> jax.Array:
    """``a @ b`` for a small inner dimension, written as broadcasts so that it
    fuses with the surrounding elementwise operations instead of calling a GEMM."""
    out = a[..., :, 0, None] * b[..., None, 0, :]
    for q in range(1, a.shape[-1]):
        out = out + a[..., :, q, None] * b[..., None, q, :]
    return out


def _site_major(backend: Backend) -> tuple[np.ndarray, ...]:
    """Per block, the permutation of the rows that puts the rows of every site
    next to each other in the order of the sites (the order of the multipliers of
    ``backend.hs_logmult(..., site_major=True)``)."""
    return tuple(np.asarray(rows).reshape(-1) for rows in backend.rows)


#: Largest residual ``|1 - O X|_F``, over all chains, of the inverse ``X`` that the
#: sweep carries from one layer to the next, for which it keeps ``X`` instead of
#: factorising the overlap matrix ``O`` again (``refresh=None``). The residual
#: bounds the relative error of ``X`` left by the updates of the previous layer. A
#: kept ``X`` is corrected by Newton-Schulz steps ``X -> X + X (1 - O X)``, each of
#: which squares the residual: one step up to `RESIDUAL_ONE_STEP`, two steps
#: above, so that the corrected inverse has a residual of at most about 1e-8,
#: besides rounding errors.
RESIDUAL_CARRY = 1e-2
#: Largest residual of the carried inverse corrected by a single Newton-Schulz step.
RESIDUAL_ONE_STEP = 1e-4


def _sweep_basis(backend: Backend, shared: Shared) -> tuple[tuple, tuple, tuple]:
    """``(phi_in, props, props_T)`` of every block in the basis of the sweep: the
    rows in site-major order, so that the rows of a block of consecutive sites are a
    contiguous slice, with ``phi_in`` transposed to ``(nocc, dim)`` and the
    transposed propagators ``props_T``."""
    phi_in, props, props_T = [], [], []
    for p, phi, P in zip(_site_major(backend), shared.phi_in, shared.props):
        phi_in.append(phi[p].T)
        P = P[:, p][:, :, p]
        props.append(P)
        props_T.append(jnp.swapaxes(P, -1, -2))
    return tuple(phi_in), tuple(props), tuple(props_T)


def _propagate_t(backend, lam, s, phi_in_t, props_t):
    """`propagate` in the basis of the sweep, with the states transposed: one
    matrix ``phi^T`` of shape ``(b, nocc, dim)`` per block."""
    b = s.shape[0]
    F = tuple(jnp.broadcast_to(p, (b,) + p.shape) for p in phi_in_t)
    for l in range(lam.shape[0]):
        logm = backend.hs_logmult(lam[l], s[:, l], site_major=True)
        F = tuple(
            (Fb * jnp.exp(m)[:, None, :]) @ PT[l] for Fb, m, PT in zip(F, logm, props_t)
        )
    return F


def _flip_block(
    backend: Backend,
    Oinv: tuple[jax.Array, ...],
    F: tuple[jax.Array, ...],
    logm_l: tuple[jax.Array, ...],
    s_l: jax.Array,
    logu: jax.Array,
    E_l: tuple[jax.Array, ...],
    lam_l: jax.Array,
    start: jax.Array,
    k: int,
):
    r"""
    Metropolis flips of the fields of the ``k`` sites ``J = start, ..., start+k-1``
    of one layer, one site after the other, for a batch of chains, with a single
    update of the inverse overlap matrices at the end (a delayed update).

    In every block, the flip of site ``j`` changes the overlap matrix by
    :math:`O \to O + V_j \Delta_j U_j^T`, with the columns
    :math:`V_j = E_l[:, i_j]` and the rows :math:`U_j^T = (D_l R_l)[i_j, :]` of the
    rows :math:`i_j` of the site and :math:`\Delta_j = \mathrm{diag}(e^{c a_j} - 1)`.
    All of them are known before the first flip of the block, because the rows of
    site ``j`` change only when ``j`` itself is flipped. The flips are therefore
    decided on the small matrix :math:`\Gamma = U_J^T O^{-1} V_J`, which follows
    the Sherman-Morrison updates of :math:`O^{-1}` restricted to the sites of the
    block, and :math:`O^{-1}` is updated once at the end by the Woodbury formula

    .. math::

        O'^{-1} = O^{-1} - O^{-1} V_J (1 + \Delta U_J^T O^{-1} V_J)^{-1}
        \Delta U_J^T O^{-1},

    where :math:`\Delta` holds the :math:`\Delta_j` of the accepted flips and
    zeros elsewhere. This reads and writes :math:`O^{-1}` a few times per block
    instead of a few times per site.

    All matrices are in the basis of the sweep (see `_sweep_basis`), where the rows
    of the sites ``J`` are the contiguous slice ``start r, ..., (start + k) r - 1``.

    :param Oinv: Inverse overlap matrix of every block, ``(b, nocc, nocc)``.
    :param F: The transposed state ``R_l^T`` entering the layer, ``(b, nocc, dim)``.
        Only the rows of ``J`` of :math:`D_l R_l` are needed, which no earlier
        block of the layer has changed, so it is not updated during the layer.
    :param logm_l: The log-multipliers of the fields at the start of the layer,
        ``(b, dim)`` per block.
    :param s_l: The fields of the layer, ``(b, Nsites)``.
    :param logu: Log of the uniform random numbers of the layer, ``(b, Nsites)``.
    :param E_l: The environment of every block, ``(b, nocc, dim)``.
    :param lam_l: The couplings of the layer, ``(Nsites,)``.
    :param start: The first site of the block.
    :param k: The number of sites of the block.
    :return: The updated ``Oinv`` and ``s_l``, and the number of accepted flips
        per chain.
    """
    dtype = lam_l.dtype
    sJ = lax.dynamic_slice_in_dim(s_l, start, k, axis=1)
    lamJ = lax.dynamic_slice_in_dim(lam_l, start, k)
    logu = lax.dynamic_slice_in_dim(logu, start, k, axis=1)
    a = -2.0 * lamJ * sJ.astype(dtype)  # change of lam * s of every flip, (b, k)
    logp0 = backend.scal_coef * a

    A, B, G0, deltas = [], [], [], []
    for blk in range(backend.nblocks):
        r = backend.rows[blk].shape[1]
        mJ = jnp.exp(lax.dynamic_slice_in_dim(logm_l[blk], start * r, k * r, axis=1))
        Ut = lax.dynamic_slice_in_dim(F[blk], start * r, k * r, axis=2) * mJ[:, None, :]
        V = lax.dynamic_slice_in_dim(
            E_l[blk], start * r, k * r, axis=2
        )  # (b, nocc, k r)
        Ab = Oinv[blk] @ V
        A.append(Ab)
        B.append(jnp.einsum("bik,bij->bkj", Ut, Oinv[blk]))  # U^T O^-1, (b, k r, nocc)
        G0.append(jnp.einsum("bik,bil->bkl", Ut, Ab))  # U^T O^-1 V, (b, k r, k r)
        coef = jnp.asarray(backend.coef[blk], dtype)
        deltas.append(jnp.expm1(a[..., None] * coef))  # (b, k, r)

    # The sites of the block are unrolled: every step then works on static slices
    # of the small matrices and compiles to a few fused kernels without a loop.
    G = list(G0)
    accepts = []
    for m in range(k):
        logp = logp0[:, m]
        updates = []
        for Gb, delta in zip(G, deltas):
            r = delta.shape[-1]
            sl = slice(m * r, (m + 1) * r)
            d = delta[:, m].astype(Gb.dtype)  # (b, r)
            col = Gb[:, :, sl]  # (b, k r, r)
            row = d[:, :, None] * Gb[:, sl, :]  # D Gamma[sl, :], (b, r, k r)
            ratio, Rinv = _small_det_inv(jnp.eye(r, dtype=Gb.dtype) + row[:, :, sl])
            logp = logp + backend.power * jnp.log(jnp.abs(ratio))
            updates.append((col, _small_matmul(Rinv, row)))
        accept = logu[:, m] < logp
        accepts.append(accept)
        # Gamma -> Gamma - Gamma[:, sl] (1 + D Gamma[sl, sl])^-1 D Gamma[sl, :]
        # the mask is on the factor with R^-1, which is not finite when det R = 0
        for b, (col, row) in enumerate(updates):
            row = jnp.where(accept[:, None, None], row, 0)
            G[b] = G[b] - _small_matmul(col, row)
    accept = jnp.stack(accepts, axis=1)  # (b, k)

    new_Oinv = []
    for blk in range(backend.nblocks):
        d = jnp.where(accept[..., None], deltas[blk], 0.0)
        d = d.reshape(d.shape[0], -1).astype(Oinv[blk].dtype)  # (b, k r)
        M = jnp.eye(d.shape[1], dtype=d.dtype) + d[:, :, None] * G0[blk]
        _, _, Minv = slogdet_inv(M)
        # -X with X = M^-1 D B; the sign is on the small factor, so that the update
        # is a sum that can be fused into the GEMM
        Xneg = Minv @ (-d[:, :, None] * B[blk])
        new_Oinv.append(Oinv[blk] + A[blk] @ Xneg)
    s_l = lax.dynamic_update_slice_in_dim(
        s_l, jnp.where(accept, -sJ, sJ), start, axis=1
    )
    return tuple(new_Oinv), s_l, jnp.sum(accept, axis=1, dtype=jnp.int32)


def _sweep_side(
    backend: Backend,
    basis: tuple[tuple, tuple, tuple],
    lam: jax.Array,
    s: jax.Array,
    F_other: tuple[jax.Array, ...],
    keys: jax.Array,
    nacc: jax.Array,
    delay: int,
    refresh: int | None = None,
):
    r"""
    Propose a flip of every auxiliary field of one side, layer by layer from the
    reference state to the centre, with the state of the other side fixed.

    The overlap matrix of every block is factorised at layer ``l`` as
    :math:`O = E_l D_l R_l`, where :math:`R_l` is the state entering the layer,
    :math:`D_l` the diagonal factor of its fields and :math:`E_l` the rest of the
    chain contracted with the other side. A flip at site ``j`` rescales a few rows
    of :math:`D_l R_l`, which is a low-rank update of :math:`O`. The sites of a
    layer are visited in order, in blocks of ``delay`` sites that share one update
    of :math:`O^{-1}`, see `_flip_block`. The result doesn't depend on ``delay``
    up to rounding.

    The overlap matrix is the same at the end of a layer and at the start of the
    next one, :math:`E_l D_l' R_l = E_{l+1} D_{l+1} P_l D_l' R_l`, so
    :math:`O^{-1}` is factorised before the first layer, and then follows the
    Woodbury updates. With ``refresh=None``, the inverse ``X`` carried into every
    later layer is checked against the overlap matrix ``O`` of the layer: if the
    largest residual :math:`|1 - O X|_F` of all chains is below
    `RESIDUAL_CARRY`, ``X`` is kept and corrected by Newton-Schulz steps
    :math:`X \to X + X (1 - O X)`, each of which squares the residual (one step
    below `RESIDUAL_ONE_STEP`, two above); otherwise ``O`` is factorised again.
    The check and the correction are matrix products, much cheaper than the
    factorisation. An integer ``refresh`` factorises ``O`` every ``refresh``
    layers instead, without checks or corrections in between.

    All states are transposed and in the basis of the sweep (see `_sweep_basis`):
    ``R_l^T`` of shape ``(b, nocc, dim)``, so that the propagation by the shared
    one-body propagators is one matrix product with all chains stacked.

    :param basis: ``(phi_in_t, props, props_t)`` from `_sweep_basis`.
    :param F_other: The transposed state of the other side, ``(b, nocc, dim)``.
    :param refresh: Number of layers between two factorisations of the overlap
        matrices from scratch, or ``None`` to factorise them only when the
        residual of the carried inverse exceeds `RESIDUAL_CARRY`, and at every
        layer for the backends whose ``carry_inverse`` is false (bcs and hfb).
    :return: The new fields, the transposed fully propagated state of this side,
        the keys, the number of accepted flips per chain, the inverse overlap
        matrices at the end, and the residual of the carried inverse at the start
        of every layer, ``(L, b)``, the largest of all blocks (NaN at the first
        layer and with an integer ``refresh``).
    """
    phi_in_t, props, props_t = basis
    L, N = lam.shape
    if refresh is None and not backend.carry_inverse:
        refresh = 1
    b = s.shape[0]
    k = max(min(int(delay), N), 1)
    nfull, rem = divmod(N, k)

    logm = backend.hs_logmult(lam, s, site_major=True)  # per block (b, L, dim)
    logm_l = tuple(jnp.moveaxis(m, 1, 0) for m in logm)  # (L, b, dim)

    # environments E_l = phi_other^+ P_{L-1} D_{L-1} ... D_{l+1} P_l, from the
    # centre down, with D_L = 1
    def back(E, inp):
        ms, Ps = inp
        E = tuple((Eb * m[:, None, :]) @ P for Eb, m, P in zip(E, ms, Ps))
        return E, E

    ms = tuple(jnp.concatenate([jnp.exp(m[1:]), jnp.ones_like(m[:1])]) for m in logm_l)
    E_top = tuple(Fb.conj() for Fb in F_other)
    _, envs = lax.scan(back, E_top, (ms, props), reverse=True)

    def overlaps(E_l, F, logm):
        # O = E_l D_l R_l
        return tuple(
            jnp.einsum("bid,bjd->bij", E, Fb * jnp.exp(m)[:, None, :])
            for E, Fb, m in zip(E_l, F, logm)
        )

    def factorise(O, *_):
        return slogdet_inv_blocks(O)[2]

    def residual(O, Oinv):
        return tuple(
            jnp.eye(Ob.shape[-1], dtype=Ob.dtype) - Ob @ X for Ob, X in zip(O, Oinv)
        )

    def correct(O, Oinv, R):
        # Newton-Schulz: 1 - O X' = (1 - O X)^2 for X' = X + X (1 - O X)
        return tuple(X + X @ Rb for X, Rb in zip(Oinv, R))

    def correct_twice(O, Oinv, R):
        Oinv = correct(O, Oinv, R)
        return correct(O, Oinv, residual(O, Oinv))

    F0 = tuple(jnp.broadcast_to(p, (b,) + p.shape) for p in phi_in_t)
    # no inverse yet: the first layer always factorises
    Oinv0 = tuple(
        jnp.zeros((b, p.shape[0], p.shape[0]), jnp.result_type(E, p))
        for E, p in zip(envs, phi_in_t)
    )

    def layer(carry, inp):
        F, Oinv, keys, nacc = carry
        l, E_l, PT_l, lam_l, s_l, logm = inp
        nan = jnp.full((b,), jnp.nan, lam.dtype)
        if refresh is None:
            O = overlaps(E_l, F, logm)
            R = residual(O, Oinv)
            norms = [jnp.sqrt(jnp.sum(jnp.abs(Rb) ** 2, axis=(-1, -2))) for Rb in R]
            res = jnp.max(jnp.stack(norms), axis=0).astype(lam.dtype)
            worst = jnp.max(res)
            # a NaN residual factorises again
            branch = jnp.where(
                (l == 0) | ~(worst <= RESIDUAL_CARRY),
                2,
                jnp.where(worst <= RESIDUAL_ONE_STEP, 0, 1),
            )
            Oinv = lax.switch(branch, (correct, correct_twice, factorise), O, Oinv, R)
            res = jnp.where(l > 0, res, nan)
        elif refresh == 1:
            Oinv = factorise(overlaps(E_l, F, logm))
            res = nan
        else:
            Oinv = lax.cond(
                l % refresh == 0,
                lambda *a: factorise(overlaps(*a)),
                lambda *_: Oinv,
                E_l,
                F,
                logm,
            )
            res = nan
        split = jax.vmap(jr.split)(keys)
        keys = split[:, 0]
        uniform = lambda key: jr.uniform(key, (N,), lam_l.dtype)
        logu = jnp.log(jax.vmap(uniform)(split[:, 1]))

        def block(c, start, size):
            Oinv, s_l, nacc = c
            Oinv, s_l, acc = _flip_block(
                backend, Oinv, F, logm, s_l, logu, E_l, lam_l, start, size
            )
            return (Oinv, s_l, nacc + acc)

        c = (Oinv, s_l, nacc)
        if nfull > 0:
            starts = jnp.arange(nfull, dtype=jnp.int32) * k
            c, _ = lax.scan(lambda c, i: (block(c, i, k), None), c, starts)
        if rem > 0:
            c = block(c, jnp.int32(nfull * k), rem)
        Oinv, s_l, nacc = c
        # the field factor of the new fields of the layer, then the propagator
        logm_new = backend.hs_logmult(lam_l, s_l, site_major=True)
        F = tuple(
            (Fb * jnp.exp(m)[:, None, :]) @ PT for Fb, m, PT in zip(F, logm_new, PT_l)
        )
        return (F, Oinv, keys, nacc), (s_l, res)

    xs = (jnp.arange(L), envs, props_t, lam, jnp.moveaxis(s, 1, 0), logm_l)
    (F, Oinv, keys, nacc), (s_new, res) = lax.scan(layer, (F0, Oinv0, keys, nacc), xs)
    return jnp.moveaxis(s_new, 0, 1), F, keys, nacc, Oinv, res


def sweep_fields(
    backend: Backend,
    shared: Shared,
    x: jax.Array,
    keydata: jax.Array,
    nsweeps: jax.Array,
    delay: int = 1,
    refresh: int | None = None,
):
    """
    ``nsweeps`` Metropolis sweeps of a batch of independent chains. One sweep
    proposes a flip of every field of the ket and then of the bra. ``delay`` is
    the number of sites that share one update of the inverse overlap matrices, see
    `_flip_block`, and ``refresh`` the number of layers between two factorisations
    of the overlap matrices, see `_sweep_side`. They change the cost and the
    rounding errors, not the result.

    :return: The new fields, the new key data and the acceptance count per chain.
    """
    keys = jr.wrap_key_data(keydata)
    s_ket, s_bra = x[:, 0], x[:, 1]
    basis = _sweep_basis(backend, shared)
    lam = shared.lam
    F_bra = _propagate_t(backend, lam, s_bra, basis[0], basis[2])
    nacc = jnp.zeros(x.shape[0], jnp.int32)

    def body(_, carry):
        s_ket, s_bra, F_bra, keys, nacc = carry
        sweep = functools.partial(
            _sweep_side, backend, basis, lam, delay=delay, refresh=refresh
        )
        s_ket, F_ket, keys, nacc, *_ = sweep(s_ket, F_bra, keys, nacc)
        s_bra, F_bra, keys, nacc, *_ = sweep(s_bra, F_ket, keys, nacc)
        return s_ket, s_bra, F_bra, keys, nacc

    carry = (s_ket, s_bra, F_bra, keys, nacc)
    s_ket, s_bra, _, keys, nacc = lax.fori_loop(0, nsweeps, body, carry)
    return jnp.stack([s_ket, s_bra], axis=1), jr.key_data(keys), nacc


class AFSampler:
    r"""
    Metropolis sampler of the auxiliary fields with probability
    :math:`|W(\sigma', \sigma)|`, where
    :math:`W = \langle \phi(\sigma') | \phi(\sigma) \rangle`.

    Every sample comes from an independent Markov chain, and the chains are
    equally distributed over all devices. The fields are updated by single flips
    with low-rank updates of the overlap matrix, as in projector determinant QMC.
    The updates of the inverse overlap matrix are delayed over blocks of ``delay``
    sites, which turns most of the memory-bound rank-1 updates into matrix
    products without changing the Markov chains, and they continue from one layer
    to the next, with a factorisation of the overlap matrix from scratch only when
    the carried inverse has drifted too far (or every ``refresh`` layers).
    """

    def __init__(
        self,
        state: AFState,
        nsamples: int,
        thermal_sweeps: int = 20,
        sweep_steps: int = 1,
        initial_fields: ArrayLike | None = None,
        delay: int = 32,
        refresh: int | None = None,
    ):
        """
        :param state: The state defining the weight.
        :param nsamples:
            Number of samples, i.e. of Markov chains. It should be a multiple of
            the number of devices.
        :param thermal_sweeps: Number of sweeps for the initial thermalisation.
        :param sweep_steps: Number of sweeps between two samples.
        :param initial_fields: Initial fields of the chains, random by default.
        :param delay:
            Number of consecutive sites of a layer whose flips share one update of
            the inverse overlap matrices. 1 gives ordinary local updates. It is
            capped by the number of sites. On the 16x16 stripe benchmark, 24 to
            32 is the fastest for all backends on A100 and H200 GPUs, and 32 is
            within 5% of the best.
        :param refresh:
            Number of layers between two factorisations of the overlap matrices
            from scratch, which bound the rounding errors of the updates. ``None``
            factorises them at the first layer of every side, and later only when
            the residual of the inverse carried from the previous layer exceeds
            `quantax_extension.vafqmc.sampler.RESIDUAL_CARRY`; a kept inverse is
            corrected by one or two Newton-Schulz steps. The bcs and hfb backends
            factorise them at every layer (``carry_inverse`` is false): their carried
            inverses drift far above that threshold within one layer.
        """
        if nsamples % jax.device_count() != 0:
            raise ValueError(
                "`nsamples` should be a multiple of the number of devices, but got "
                f"{nsamples} samples and {jax.device_count()} devices."
            )
        self._state = state
        self._nsamples = nsamples
        self._thermal_sweeps = thermal_sweeps
        self._sweep_steps = sweep_steps
        if int(delay) < 1:
            raise ValueError(f"`delay` should be a positive integer, got {delay}.")
        self._delay = int(delay)
        if refresh is not None and int(refresh) < 1:
            raise ValueError(
                f"`refresh` should be None or a positive integer, got {refresh}."
            )
        self._refresh = None if refresh is None else int(refresh)
        self._acceptance = None
        self._sweep = eqx.filter_jit(self._sweep_fn)
        self.reset(initial_fields=initial_fields)

    @property
    def state(self) -> AFState:
        return self._state

    @property
    def nsamples(self) -> int:
        return self._nsamples

    @property
    def delay(self) -> int:
        """Number of sites sharing one update of the inverse overlap matrices."""
        return self._delay

    @property
    def refresh(self) -> int | None:
        """Number of layers between two factorisations of the overlap matrices."""
        return self._refresh

    @property
    def acceptance(self) -> float | None:
        """The acceptance rate of the flips in the last call of `sweep`."""
        return self._acceptance

    @property
    def fields(self) -> jax.Array:
        """The current fields of all chains."""
        return self._fields

    def _sweep_fn(self, model, x, key, nsweeps):
        nsamples = x.shape[0]
        keys = jax.vmap(jr.fold_in, in_axes=(None, 0))(key, jnp.arange(nsamples))
        delay, refresh = self._delay, self._refresh
        fn = lambda shared, x, kd, n: sweep_fields(
            model.backend, shared, x, kd, n, delay, refresh
        )
        fn = shmap(fn, in_axes=(None, 0, 0, None), out_axes=0)
        x, _, nacc = fn(model.prepare(), x, jr.key_data(keys), nsweeps)
        return x, jnp.sum(nacc)

    def reset(
        self, nsweeps: int | None = None, initial_fields: ArrayLike | None = None
    ) -> None:
        """
        Reset all Markov chains and thermalise them.

        :param nsweeps: Number of thermalisation sweeps, default to the value
            given at initialisation.
        :param initial_fields: Initial fields, random by default.
        """
        shape = (self._nsamples, *self._state.field_shape)
        if initial_fields is None:
            x = jr.randint(get_subkeys(), shape, 0, 2, jnp.int8) * 2 - 1
        else:
            x = jnp.asarray(initial_fields, jnp.int8)
            x = jnp.broadcast_to(x, shape)
        self._fields = to_distributed_array(x.astype(jnp.int8))
        if nsweeps is None:
            nsweeps = self._thermal_sweeps
        if nsweeps > 0:
            self.sweep(nsweeps)

    def sweep(self, nsweeps: int | None = None) -> AFSamples:
        """
        Generate new samples by ``nsweeps`` sweeps of all chains, default to the
        value given at initialisation. A sweep proposes a flip of every field.
        """
        if nsweeps is None:
            nsweeps = self._sweep_steps
        if nsweeps > 0:
            n = np.asarray(nsweeps, dtype=np.int32)
            x, nacc = self._sweep(self._state.model, self._fields, get_subkeys(), n)
            self._fields = x
            nprop = nsweeps * self._nsamples * int(np.prod(self._state.field_shape))
            self._acceptance = float(nacc) / nprop
        return AFSamples(self._fields)
