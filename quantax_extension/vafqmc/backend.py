r"""
Gaussian-state backends.

Every backend represents a fermionic Gaussian state by tall matrices
:math:`\Phi_b` of shape ``(dim_b, nocc_b)``, one per independent *block*, and
shares the same algebra:

- a one-body factor :math:`e^{-t H_\mathrm{MF}}` acts as
  :math:`\Phi_b \to e^{-t G_b} \Phi_b` with the Hermitian *generators* :math:`G_b`,
- the reference state is spanned by the ``nocc_b`` lowest eigenvectors of :math:`G_b`,
- an auxiliary-field factor rescales the rows of :math:`\Phi_b`,
- the weight is :math:`|W| \propto \prod_b |\det(\Phi_{L,b}^\dagger \Phi_{R,b})|^p`
  with the power :math:`p`, and all mixed contractions follow from
  :math:`\Phi_R (\Phi_L^\dagger \Phi_R)^{-1} \Phi_L^\dagger`.

==============  ==========================  ===============  ============  =====
backend         :math:`\Phi`                dim              nocc          p
==============  ==========================  ===============  ============  =====
`DetBackend`    occupied orbitals of each   Nsites, Nsites   Nup, Ndown    1
                spin (:math:`S_z` kept)
`DetBackend`    occupied spin-orbitals      2 Nsites         Ne            1
`NambuBackend`  orbitals of                 2 Nsites         Nsites        1
                :math:`(c_\uparrow,
                c_\downarrow^\dagger)`
`HFBBackend`    annihilator coefficients    4 Nsites         2 Nsites      1/2
==============  ==========================  ===============  ============  =====
"""

from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
import fermix
from ..fermion_mf.wick import contraction_matrix
from .hamiltonian import check_lattice
from .linalg import eigh, lowest_eigvecs
from .meanfield import MFHamiltonian


class Backend:
    """Base class of the Gaussian-state backends, see the module docstring."""

    name: str
    #: The power p of the weight |W| ~ |det O|^p.
    power: float
    #: Whether the sign of W is the sign of det O. Otherwise the backend provides it.
    sign_from_det: bool = True
    #: Whether the sweep may carry the inverse overlap matrices from one layer to
    #: the next (see `quantax_extension.vafqmc.sampler.RESIDUAL_CARRY`). Otherwise
    #: it factorises them at every layer.
    carry_inverse: bool = True

    def __init__(self, nsites: int, dims, noccs, rows, coef, shift):
        self.nsites = nsites
        self.nmodes = 2 * nsites
        #: Number of rows and columns of the matrix of every block.
        self.dims = tuple(int(d) for d in dims)
        self.noccs = tuple(int(n) for n in noccs)
        self.nblocks = len(self.dims)
        #: The particle number, or None for a backend that doesn't conserve it.
        self.nparticles: int | None = None
        #: Per block, the rows rescaled by the auxiliary field of each site, (Nsites, r).
        self.rows = tuple(np.asarray(r, dtype=np.int32) for r in rows)
        #: log-multiplier of row k of site j: coef[k] lam_j s_j + shift[k] log cosh lam_j
        self.coef = tuple(np.asarray(c, dtype=np.float64) for c in coef)
        self.shift = tuple(np.asarray(c, dtype=np.float64) for c in shift)
        #: log of the scalar factor per site: scal_coef lam_j s_j + scal_shift log cosh
        self.scal_coef = 0.0
        self.scal_shift = 0.0
        unperm = []
        for dim, r in zip(self.dims, self.rows):
            flat = r.reshape(-1)
            if not np.array_equal(np.sort(flat), np.arange(dim)):
                raise ValueError("`rows` must cover every row of a block exactly once.")
            unperm.append(np.argsort(flat))
        self._unperm = tuple(unperm)
        if any(n <= 0 or n >= d for n, d in zip(self.noccs, self.dims)):
            raise NotImplementedError(
                "Every block needs occupied and empty levels, got "
                f"{self.noccs} occupied levels in blocks of size {self.dims}."
            )

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other) -> bool:
        return self is other

    def __repr__(self) -> str:
        return f"{type(self).__name__}(dims={self.dims}, noccs={self.noccs})"

    # -------------------------------------------------------------- one-body part
    def generator(self, h: jax.Array, delta: jax.Array | None) -> tuple[jax.Array, ...]:
        """The Hermitian generator of every block, of shape (dim, dim)."""
        raise NotImplementedError

    def reference(self, G0: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        """The reference state, spanned by the lowest eigenvectors of the generators."""
        return tuple(lowest_eigvecs(G, n) for G, n in zip(G0, self.noccs))

    def reference_gap(self, G0: tuple[jax.Array, ...]) -> jax.Array:
        """The gap between the occupied and empty levels of the reference state."""
        gaps = []
        for G, n in zip(G0, self.noccs):
            w = eigh(G)[0]
            gaps.append(w[n] - w[n - 1])
        return jnp.min(jnp.stack(gaps))

    # -------------------------------------------------------- auxiliary-field part
    def hs_logmult(
        self, lam: jax.Array, s: jax.Array, site_major: bool = False
    ) -> tuple[jax.Array, ...]:
        r"""
        The logarithm of the row multipliers of the factor
        :math:`\prod_j e^{\lambda_j s_j (n_{j\uparrow} - n_{j\downarrow})} / (\cosh \lambda_j)^{n_j}`,
        which sums over :math:`s_j = \pm 1` to
        :math:`2 e^{-g_j n_{j\uparrow} n_{j\downarrow}}` with
        :math:`\cosh \lambda_j = e^{g_j / 2}`.

        :param lam: Couplings of shape ``(..., Nsites)``.
        :param s: Auxiliary fields of shape ``(..., Nsites)``.
        :param site_major: Whether to return the multipliers in the site-major order
            of the rows, ``rows[blk].reshape(-1)``, instead of the order of the
            rows of the block.
        :return: One array of shape ``(..., dim)`` per block.
        """
        ls = lam * s.astype(lam.dtype)
        lc = jnp.log(jnp.cosh(lam)) * jnp.ones_like(ls)
        out = []
        for coef, shift, unperm in zip(self.coef, self.shift, self._unperm):
            vals = coef * ls[..., None] + shift * lc[..., None]
            vals = vals.reshape(*vals.shape[:-2], unperm.size)
            out.append(vals if site_major else vals[..., unperm])
        return tuple(out)

    def hs_logscalar(self, lam: jax.Array, s: jax.Array) -> jax.Array:
        """The logarithm of the scalar factor going with `hs_logmult`."""
        ls = lam * s.astype(lam.dtype)
        lc = jnp.log(jnp.cosh(lam)) * jnp.ones_like(ls)
        return jnp.sum(self.scal_coef * ls + self.scal_shift * lc, axis=-1)

    # ---------------------------------------------------------------- contractions
    def contraction(self, phiL, phiR, Oinv) -> jax.Array:
        r"""
        The mixed contractions
        :math:`C_{ab} = \langle \phi_L | \Psi_a \Psi_b | \phi_R \rangle / \langle \phi_L | \phi_R \rangle`
        with :math:`\Psi = (c_1, ..., c_M, c_1^\dagger, ..., c_M^\dagger)`, as an
        array of shape ``(..., 2M, 2M)`` in the convention of
        `quantax_extension.fermion_mf.wick`. The arguments are tuples over the blocks.
        """
        raise NotImplementedError

    # ------------------------------------------- sign, when `sign_from_det` is False
    def choose_chart(self, W0: jax.Array) -> jax.Array:
        """The reference Fock configuration of the sign computation, as a row
        permutation. Only for backends whose `sign_from_det` is False."""
        raise NotImplementedError

    def weight_sign(self, shared, x: jax.Array) -> jax.Array:
        """The sign (phase) of the weight. Only for backends whose `sign_from_det`
        is False."""
        raise NotImplementedError


def _block_diag(A: jax.Array, B: jax.Array) -> jax.Array:
    """[[A, 0], [0, B]] for arrays with the same leading dimensions."""
    za = jnp.zeros(A.shape[:-1] + (B.shape[-1],), A.dtype)
    zb = jnp.zeros(B.shape[:-1] + (A.shape[-1],), B.dtype)
    top = jnp.concatenate([A, za], axis=-1)
    return jnp.concatenate([top, jnp.concatenate([zb, B], axis=-1)], axis=-2)


class DetBackend(Backend):
    """
    Slater determinants with a fixed particle number, without pairing.

    If the lattice conserves ``(Nup, Ndown)``, the two spins are independent
    blocks: the matrices are half as large as the general ones, which makes the
    propagation about 4 times and the local updates about 8 times cheaper. If only
    the total particle number is conserved, the state is one matrix of occupied
    spin-orbitals, and spin-flip terms are allowed.
    """

    name = "det"
    power = 1.0

    def __init__(self, reference: MFHamiltonian, projector: MFHamiltonian):
        sites = check_lattice()
        if reference.pairing or projector.pairing:
            raise ValueError("The determinant backend doesn't support pairing terms.")
        Nparticles = sites.Nparticles
        if Nparticles is None:
            raise ValueError(
                "The determinant backend needs a fixed particle number. Define the "
                "lattice with `Nparticles`, or use a paired backend."
            )
        N = sites.Nsites
        ar = np.arange(N)
        self.spin_blocks = isinstance(Nparticles, tuple)
        if self.spin_blocks:
            if reference.spin_mixing or projector.spin_mixing:
                raise ValueError(
                    "The lattice conserves (Nup, Ndown), but the mean-field "
                    "Hamiltonian mixes the spins. Define the lattice with the "
                    "total particle number instead."
                )
            rows = (ar[:, None], ar[:, None])
            super().__init__(N, (N, N), Nparticles, rows, ([1], [-1]), ([-1], [-1]))
        else:
            rows = np.stack([ar, ar + N], axis=1)
            super().__init__(
                N, (2 * N,), (Nparticles,), (rows,), ([1, -1],), ([-1, -1],)
            )
        self.nparticles = sum(self.noccs)

    def generator(self, h, delta):
        if not self.spin_blocks:
            return (h,)
        N = self.nsites
        return (h[:N, :N], h[N:, N:])

    def contraction(self, phiL, phiR, Oinv):
        # G_ba = <c_a^+ c_b>, the transpose of the density matrix rho
        G = [R @ X @ L.mT.conj() for L, R, X in zip(phiL, phiR, Oinv)]
        G = _block_diag(*G) if self.spin_blocks else G[0]
        return contraction_matrix(G, transposed=True)


class NambuBackend(Backend):
    r"""
    BCS states with conserved :math:`S_z`, written as determinants of
    ``Nsites`` particles in the Nambu modes
    :math:`(c_{i\uparrow}, d_i = c_{i\downarrow}^\dagger)`. Singlet-type pairing
    between opposite spins becomes a hopping in this basis, so it is allowed both
    in the reference state and in the projector. The particle number is not
    conserved (grand-canonical ensemble).
    """

    name = "bcs"
    power = 1.0
    # On the 16x16 stripe benchmark, the residual |1 - O X|_F of the carried inverse
    # after the updates of one layer is about 1 for the typical chain, far above
    # `quantax_extension.vafqmc.sampler.RESIDUAL_CARRY`, so carrying it only adds the
    # residual check.
    carry_inverse = False

    def __init__(self, reference: MFHamiltonian, projector: MFHamiltonian):
        sites = check_lattice()
        if reference.spin_mixing or projector.spin_mixing:
            raise ValueError(
                "The BCS backend requires conserved Sz: no spin-flip terms and no "
                "equal-spin pairing. Use the HFB backend instead."
            )
        if sites.Nparticles is not None:
            raise ValueError(
                "The BCS backend works in the grand-canonical ensemble. Define the "
                "lattice without `Nparticles` and set the density by the chemical "
                "potential `mu` of the model."
            )
        N = sites.Nsites
        rows = np.stack([np.arange(N), np.arange(N) + N], axis=1)
        super().__init__(N, (2 * N,), (N,), (rows,), ([1, 1],), ([-1, 1],))
        self.scal_coef = -1.0
        self.scal_shift = -1.0
        ar = np.arange(N)
        # physical (c_up, c_dn, c_up^+, c_dn^+) in terms of (a, a^+), a = (c_up, d)
        self._perm = np.concatenate([ar, 3 * N + ar, 2 * N + ar, N + ar])

    def generator(self, h, delta):
        N = self.nsites
        if delta is None:
            D = jnp.zeros((N, N), h.dtype)
        else:
            D = delta[:N, N:]
        return (jnp.block([[h[:N, :N], D], [D.mT.conj(), -h[N:, N:].mT]]),)

    def contraction(self, phiL, phiR, Oinv):
        # the contractions of the Nambu modes a, without pairing in this basis
        G = phiR[0] @ Oinv[0] @ phiL[0].mT.conj()
        C = contraction_matrix(G, transposed=True)
        return C[..., self._perm, :][..., :, self._perm]


class HFBBackend(Backend):
    r"""
    General Hartree-Fock-Bogoliubov states without any conserved charge but the
    fermion parity. The state is the matrix :math:`\mathcal{W} = (X; Y)` of the
    coefficients of the quasi-particle operators annihilating it,
    :math:`\beta = \mathcal{W}^T (c; c^\dagger)`, and the Thouless matrix
    :math:`Y X^{-1}` is never formed. The modulus of the weight is
    :math:`|\det(\mathcal{W}_L^\dagger \mathcal{W}_R)|^{1/2}`, and its sign is
    fixed separately by Pfaffians.
    """

    name = "hfb"
    power = 0.5
    sign_from_det = False
    carry_inverse = False  # as for bcs

    def __init__(self, reference: MFHamiltonian, projector: MFHamiltonian):
        sites = check_lattice()
        if sites.Nparticles is not None:
            raise ValueError(
                "The HFB backend works in the grand-canonical ensemble. Define the "
                "lattice without `Nparticles` and set the density by the chemical "
                "potential `mu` of the model."
            )
        N = sites.Nsites
        ar = np.arange(N)
        rows = np.stack([ar, ar + N, ar + 2 * N, ar + 3 * N], axis=1)
        coef, shift = [-1, 1, 1, -1], [1, 1, -1, -1]
        super().__init__(N, (4 * N,), (2 * N,), (rows,), (coef,), (shift,))

    def generator(self, h, delta):
        # G = -conj(H_BdG), H_BdG = [[h, Delta], [-Delta^*, -h^*]]
        if delta is None:
            delta = jnp.zeros_like(h)
        return (jnp.block([[-h.conj(), -delta.conj()], [delta, h]]),)

    def contraction(self, phiL, phiR, Oinv):
        M = self.nmodes
        P = phiR[0] @ Oinv[0] @ phiL[0].mT.conj()
        sx = jnp.roll(jnp.eye(2 * M, dtype=P.dtype), M, axis=0)
        return sx - jnp.roll(P, M, axis=-2)

    def choose_chart(self, W0: jax.Array) -> jax.Array:
        r"""
        Choose the Fock configuration :math:`|n\rangle` used as the reference of
        the sign computation, returned as a permutation of the rows of
        :math:`\mathcal{W}` that swaps the :math:`c_j` and :math:`c_j^\dagger` rows
        of the occupied modes of :math:`|n\rangle`.

        A state is normalised against :math:`|n\rangle` through the upper block
        :math:`X` of the permuted :math:`\mathcal{W}`, which must be well
        conditioned. One row of every pair :math:`(c_j, c_j^\dagger)` is selected
        greedily by a pivoted Gram-Schmidt process on the rows of ``W0``.

        The function can be compiled and mapped over a batch of states, e.g. the
        reference states of a batch of twists.
        """
        M = self.nmodes
        R0 = jnp.asarray(W0)

        def step(_, carry):
            R, perm, alive = carry
            norms = jnp.sum(jnp.abs(R) ** 2, axis=1) * jnp.tile(alive, 2)
            a = jnp.argmax(norms)
            j = a % M
            # the mode j is occupied in |n> if its c^+ row was selected
            swap = a >= M
            perm = perm.at[j].set(jnp.where(swap, j + M, j))
            perm = perm.at[j + M].set(jnp.where(swap, j, j + M))
            q = R[a] / jnp.sqrt(norms[a])
            R = R - jnp.outer(R @ q.conj(), q)
            return R, perm, alive.at[j].set(0)

        perm = jnp.arange(2 * M, dtype=jnp.int32)
        alive = jnp.ones(M, jnp.finfo(R0.dtype).dtype)
        return lax.fori_loop(0, M, step, (R0, perm, alive))[1]

    def weight_sign(self, shared, x: jax.Array) -> jax.Array:
        r"""
        The sign (phase) of the weight, which the determinant of
        :math:`\mathcal{W}_L^\dagger \mathcal{W}_R` only gives up to a factor
        :math:`\pm 1`.

        Every state is written as a scalar times the state
        :math:`\mathcal{T}(\mathcal{W})` normalised by
        :math:`\langle n | \mathcal{T} \rangle = 1` against the Fock configuration
        of ``shared.chart``. A positive Hermitian factor :math:`F` then contributes
        the scalar
        :math:`\langle n | F | \mathcal{T}(\mathcal{W}) \rangle = \langle n | F | n \rangle \langle \mathcal{T}(\mathcal{W}_F) | \mathcal{T}(\mathcal{W}) \rangle`,
        whose first factor is positive and whose second factor is a signed
        Pfaffian overlap. Auxiliary-field factors are diagonal in the Fock basis,
        so their scalars are positive and only the one-body factors need a
        Pfaffian.
        """
        M = self.nmodes
        perm = shared.chart
        dtype = shared.phi_in[0].dtype
        sM = (-1.0) ** (M * (M + 1) // 2)
        # annihilator matrix of |n>: (I; 0) in the permuted rows
        Wref = jnp.eye(2 * M, M, dtype=dtype)[jnp.argsort(perm)]

        def blocks(W):
            Wp = W[..., perm, :]
            return Wp[..., :M, :], Wp[..., M:, :]

        def overlap_sign(XL, YL, sL, W):
            # phase of <T(W_L)|T(W)> = sM Pf(N) / (det X conj(det X_L))
            X, Y = blocks(W)
            XLh = XL.mT.conj()
            parts = [X.mT @ Y, -X.mT @ XL.conj(), XLh @ X, -XLh @ YL.conj()]
            batch = jnp.broadcast_shapes(*(m.shape[:-2] for m in parts))
            a, b, c, d = (jnp.broadcast_to(m, batch + (M, M)) for m in parts)
            top = jnp.concatenate([a, b], axis=-1)
            bottom = jnp.concatenate([c, d], axis=-1)
            sp, _ = fermix.slogpf(jnp.concatenate([top, bottom], axis=-2))
            sx, _ = fermix.slogdet(X)
            return sM * sp * jnp.conj(sx) * sL

        nlayers = shared.lam.shape[-2]

        def side(s):
            W = shared.phi_in[0]
            sign = jnp.ones((), dtype)
            for l in range(nlayers):
                logm = self.hs_logmult(shared.lam[..., l, :], s[..., l, :])[0]
                W = jnp.exp(logm)[..., :, None] * W
                P = shared.props[0][..., l, :, :]
                XF, YF = blocks(P @ Wref)
                sF, _ = fermix.slogdet(XF)
                sign = sign * overlap_sign(XF, YF, sF, W)
                W = P @ W
            return sign, W

        sR, WR = side(x[..., 0, :, :])
        sL, WL = side(x[..., 1, :, :])
        XL, YL = blocks(WL)
        sXL, _ = fermix.slogdet(XL)
        return jnp.conj(sL) * sR * overlap_sign(XL, YL, sXL, WR)


def make_backend(
    name: str | None, reference: MFHamiltonian, projector: MFHamiltonian
) -> Backend:
    """
    Create a backend by its name ``"det"``, ``"bcs"`` or ``"hfb"``. With ``None``,
    the cheapest backend compatible with the lattice and the mean-field
    Hamiltonians is chosen.
    """
    sites = check_lattice()
    if name is None:
        pairing = reference.pairing or projector.pairing
        mixing = reference.spin_mixing or projector.spin_mixing
        if not pairing and sites.Nparticles is not None:
            name = "det"
        elif not mixing:
            name = "bcs"
        else:
            name = "hfb"
    backends = {"det": DetBackend, "bcs": NambuBackend, "hfb": HFBBackend}
    if name not in backends:
        raise ValueError(f"Unknown backend '{name}', expected one of {set(backends)}.")
    return backends[name](reference, projector)
