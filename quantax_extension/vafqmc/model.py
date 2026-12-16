from __future__ import annotations
from typing import NamedTuple, Sequence
import numpy as np
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike
import equinox as eqx
import fermix
from quantax.operator import Operator
from ..fermion_mf.wick import WickTerms, wick_expectation
from .backend import Backend, make_backend
from .hamiltonian import HubbardTerms, check_lattice, hubbard_wick_terms, parse_hubbard
from .linalg import expm_hermitian
from .meanfield import MFHamiltonian, MFTerm, mean_field
from .utils import Static, require_x64


class Shared(NamedTuple):
    """
    The quantities of the ansatz that don't depend on the auxiliary fields. They
    are computed once per parameter update by `VAFQMC.prepare` and shared by all
    samples. The layers are stored in the order they are applied to the reference
    state.
    """

    #: The state entering the first auxiliary-field layer: one matrix of shape
    #: ``(dim, nocc)`` per block of the backend.
    phi_in: tuple[jax.Array, ...]
    #: The one-body propagators applied after every auxiliary-field layer: one
    #: array of shape ``(nlayers, dim, dim)`` per block.
    props: tuple[jax.Array, ...]
    #: The couplings of the auxiliary fields, shape ``(nlayers, Nsites)``.
    lam: jax.Array
    #: Row permutation defining the reference of the sign of the HFB backend.
    chart: jax.Array | None = None


class VAFQMC(eqx.Module):
    r"""
    The variational auxiliary-field ansatz of
    `Sorella <https://arxiv.org/abs/2101.07045>`_,

    .. math::

        |\psi\rangle = \left[ \prod_{i=1}^n e^{-t_i H_\mathrm{MF}(\alpha)}
        e^{-h_i V} \right] e^{-t_{n+1} H_\mathrm{MF}(\alpha)} \,
        |\psi_\mathrm{MF}(\alpha_0)\rangle,

    where :math:`V` is the Hubbard interaction, :math:`\sum_i h_i = \tau / 2`, and
    :math:`|\psi_\mathrm{MF}\rangle` is the ground state of
    :math:`H_\mathrm{MF}(\alpha_0)`. The interaction factors are decoupled by
    Ising auxiliary fields,

    .. math::

        e^{-g n_\uparrow n_\downarrow} = \frac{1}{2} \sum_{s = \pm 1}
        \frac{e^{\lambda s (n_\uparrow - n_\downarrow)}}{(\cosh \lambda)^{n_\uparrow + n_\downarrow}},
        \qquad \cosh \lambda = e^{g / 2},

    so that :math:`|\psi\rangle = \sum_\sigma |\phi(\sigma)\rangle` is a sum of
    Gaussian states. A configuration ``x`` of shape ``(2, nlayers, Nsites)`` holds
    the fields of the ket ``x[0]`` and of the bra ``x[1]``, with the layers in the
    order they act on the reference state.

    With ``per_slice=True``, every one-body factor has its own parameters,
    :math:`e^{-t_i H_\mathrm{MF}(\alpha_i)}` for :math:`i = 1, ..., n + 1`.
    """

    #: Mean-field Hamiltonian whose ground state is the reference state.
    reference: MFHamiltonian
    #: Mean-field Hamiltonian of the projector. With ``per_slice``, its parameters
    #: have shape ``(nslices + 1, nparams)``, row ``i - 1`` holding
    #: :math:`\alpha_i` of the factor :math:`e^{-t_i H_\mathrm{MF}(\alpha_i)}`.
    projector: MFHamiltonian
    #: Parameters of the Trotter steps.
    trotter: jax.Array
    #: Reference configuration of the sign of the HFB backend, see
    #: `~quantax_extension.vafqmc.HFBBackend.choose_chart`. An integer array, not a
    #: parameter.
    chart: jax.Array | None
    tau: float = eqx.field(static=True)
    nslices: int = eqx.field(static=True)
    trotter_mode: str = eqx.field(static=True)
    per_slice: bool = eqx.field(static=True)
    backend: Backend = eqx.field(static=True)
    _terms: HubbardTerms = eqx.field(static=True)
    _energy: Static = eqx.field(static=True)

    def __init__(
        self,
        hamiltonian: Operator,
        tau: float,
        reference: MFHamiltonian | Sequence[MFTerm] | None = None,
        projector: MFHamiltonian | Sequence[MFTerm] | None = None,
        *,
        backend: str | None = None,
        nslices: int | None = None,
        trotter: str = "geometric",
        per_slice: bool = False,
        dtype: DTypeLike = jnp.float64,
    ):
        r"""
        :param hamiltonian:
            The Hubbard Hamiltonian, see `~quantax_extension.vafqmc.parse_hubbard`
            for the accepted form.
        :param tau:
            The total projection time :math:`\tau > 0`. The ansatz applies
            :math:`\tau / 2` to the ket and to the bra.
        :param reference:
            The mean-field Hamiltonian :math:`H_\mathrm{MF}(\alpha_0)` of the
            reference state, or its parametrised terms added to the kinetic part
            of ``hamiltonian``. The reference state must be gapped.
        :param projector:
            The mean-field Hamiltonian :math:`H_\mathrm{MF}(\alpha)` of the
            projector, or its parametrised terms. By default, the kinetic part of
            ``hamiltonian`` without parameters.
        :param backend:
            ``"det"``, ``"bcs"`` or ``"hfb"``, see
            `~quantax_extension.vafqmc.make_backend`. By default the cheapest compatible
            one.
        :param nslices:
            The number :math:`n` of interaction factors per side, default to
            :math:`\max([(\tau U / 0.4 - 1) / 5], 1)` as in the VAFQMC paper.
        :param trotter:
            The parametrisation of the steps :math:`h_i`: ``"geometric"`` for
            :math:`h_i \propto \gamma^{i-1}` with one parameter, ``"free"`` for
            independent steps, or ``"fixed"`` for equal steps without parameters.
            The one-body steps are :math:`t_i = (h_i + h_{i-1}) / 2`.
        :param per_slice:
            Whether every one-body factor
            :math:`e^{-t_i H_\mathrm{MF}(\alpha_i)}`, :math:`i = 1, ..., n + 1`,
            has its own parameters :math:`\alpha_i` instead of sharing one
            :math:`\alpha`. They all start from the initial values of
            ``projector``, unless it is a `MFHamiltonian` whose parameters already
            have shape ``(n + 1, nparams)``.
        :param dtype: The data type of the parameters.
        """
        require_x64(dtype)
        check_lattice()
        terms = parse_hubbard(hamiltonian)

        def to_mf(mf) -> MFHamiltonian:
            if isinstance(mf, MFHamiltonian):
                return mf
            return mean_field(terms.K, () if mf is None else mf, dtype)

        self.reference = to_mf(reference)
        self.projector = to_mf(projector)
        self.backend = make_backend(backend, self.reference, self.projector)

        tau = float(tau)
        if not tau > 0:
            raise ValueError("`tau` should be positive.")
        if nslices is None:
            nslices = max(int((tau * terms.U.max() / 0.4 - 1) / 5), 1)
        if nslices < 1:
            raise ValueError("`nslices` should be at least 1.")
        self.tau = tau
        self.nslices = int(nslices)

        if self.reference.alpha.ndim != 1:
            raise ValueError("The parameters of `reference` should be a 1D array.")
        self.per_slice = bool(per_slice)
        nfactors = self.nslices + 1
        alpha = self.projector.alpha
        if self.per_slice and alpha.ndim == 1:
            alpha = jnp.tile(alpha, (nfactors, 1))
            self.projector = eqx.tree_at(lambda mf: mf.alpha, self.projector, alpha)
        expected = (nfactors, alpha.shape[-1]) if self.per_slice else alpha.shape[-1:]
        if alpha.shape != expected:
            raise ValueError(
                f"The parameters of `projector` should have shape {expected} with "
                f"per_slice={self.per_slice}, got {alpha.shape}."
            )

        if trotter not in ("geometric", "free", "fixed"):
            raise ValueError("`trotter` should be 'geometric', 'free' or 'fixed'.")
        self.trotter_mode = trotter
        if trotter == "fixed" or self.nslices <= 1:
            self.trotter = jnp.zeros(0, dtype)
        elif trotter == "geometric":
            self.trotter = jnp.zeros(1, dtype)
        else:
            self.trotter = jnp.zeros(self.nslices, dtype)

        self._terms = terms
        self._energy = Static(hubbard_wick_terms(terms.K, terms.U))
        self.chart = None

        gap = float(self.reference_gap())
        if not gap > 1e-8:
            raise ValueError(
                "The reference state is not gapped (open shell), gap = "
                f"{gap:.2e}. Add a symmetry-breaking term to the reference "
                "Hamiltonian or change the particle number."
            )
        if not self.backend.sign_from_det:
            self.chart = self.new_chart()

    # ------------------------------------------------------------------ structure
    @property
    def nsites(self) -> int:
        return self.backend.nsites

    @property
    def nlayers(self) -> int:
        """Number of auxiliary-field layers per side."""
        return self.nslices

    @property
    def field_shape(self) -> tuple[int, int, int]:
        """Shape ``(2, nlayers, Nsites)`` of one auxiliary-field configuration."""
        return (2, self.nlayers, self.nsites)

    @property
    def hubbard(self) -> HubbardTerms:
        """The one-body matrix and interaction of the Hamiltonian."""
        return self._terms

    @property
    def energy_terms(self) -> tuple[WickTerms, ...]:
        """The Hamiltonian as Wick strings, without the constant shift."""
        return self._energy.value

    @property
    def dtype(self):
        return self.reference.alpha.dtype

    # --------------------------------------------------------------------- ansatz
    def steps(self) -> tuple[jax.Array, jax.Array]:
        r"""
        The Trotter steps :math:`h_1, ..., h_n` of the interaction factors and
        :math:`t_1, ..., t_{n+1}` of the one-body factors, with
        :math:`\sum_i h_i = \sum_i t_i = \tau / 2`.
        """
        n = self.nslices
        dtype = self.dtype
        if self.trotter.size == 0:
            logits = jnp.zeros(n, dtype)
        elif self.trotter_mode == "geometric":
            logits = self.trotter[0] * jnp.arange(n, dtype=dtype)
        else:
            logits = self.trotter
        h = self.tau / 2 * jax.nn.softmax(logits)
        hpad = jnp.concatenate([jnp.zeros(1, dtype), h])
        t = jnp.concatenate([(hpad[1:] + hpad[:-1]) / 2, h[-1:] / 2])
        return h, t

    def reference_gap(self) -> jax.Array:
        """The gap between occupied and empty levels of the reference state."""
        G0 = self.backend.generator(self.reference.h(), self.reference.delta())
        return self.backend.reference_gap(G0)

    def new_chart(self) -> jax.Array:
        """The reference configuration of the HFB sign for the current parameters."""
        G0 = self.backend.generator(self.reference.h(), self.reference.delta())
        phi0 = np.asarray(self.backend.reference(G0)[0])
        return jnp.asarray(self.backend.choose_chart(phi0))

    def prepare(self) -> Shared:
        """
        Compute the field-independent part of the ansatz, see `Shared`.

        With ``per_slice``, every leaf of `Shared` depends on the parameters of at
        most one one-body factor: ``phi_in`` on :math:`\\alpha_{n+1}` and
        ``props[..., l, :, :]`` on :math:`\\alpha_{n-l}`.
        `~quantax_extension.vafqmc.AFState.jacobian` relies on this.
        """
        backend = self.backend
        dtype = self.dtype
        G0 = backend.generator(self.reference.h(), self.reference.delta())
        phi0 = backend.reference(G0)

        h, t = self.steps()
        # in the order of application: t_{n+1}, h_n, t_n, ..., h_1, t_1
        proj = self.projector
        if self.per_slice:
            G = jax.vmap(backend.generator)(proj.h()[::-1], _flip(proj.delta()))
            expm = jax.vmap(lambda Gi, ti: expm_hermitian(Gi, ti[None])[0])
            props = tuple(expm(Gb, t[::-1]) for Gb in G)
        else:
            G = backend.generator(proj.h(), proj.delta())
            props = tuple(expm_hermitian(Gb, t[::-1]) for Gb in G)
        U = jnp.asarray(self._terms.U, dtype)
        lam = jnp.arccosh(jnp.exp(h[::-1, None] * U[None, :] / 2))
        phi_in = tuple(P[0] @ phi for P, phi in zip(props, phi0))
        return Shared(phi_in, tuple(P[1:] for P in props), lam, self.chart)


def _flip(a: jax.Array | None) -> jax.Array | None:
    return None if a is None else a[::-1]


# ------------------------------------------------------------- batched evaluation
# All functions below broadcast over leading batch dimensions of the fields, and
# optionally of ``shared``, which is how per-sample derivatives are taken.


def propagate(backend: Backend, shared: Shared, s: jax.Array) -> tuple[jax.Array, ...]:
    """
    The Gaussian state of one side for the auxiliary fields ``s`` of shape
    ``(..., nlayers, Nsites)``: one matrix of shape ``(..., dim, nocc)`` per block.
    """
    phis = shared.phi_in
    for l in range(shared.lam.shape[-2]):
        logms = backend.hs_logmult(shared.lam[..., l, :], s[..., l, :])
        phis = tuple(
            P[..., l, :, :] @ (jnp.exp(logm)[..., :, None] * phi)
            for P, logm, phi in zip(shared.props, logms, phis)
        )
    return phis


def log_scalar(backend: Backend, shared: Shared, x: jax.Array) -> jax.Array:
    """The logarithm of the scalar prefactor of the weight for the fields ``x``."""
    lam = shared.lam[..., None, :, :]
    return jnp.sum(backend.hs_logscalar(lam, x), axis=(-1, -2))


def slogdet_inv_blocks(
    Os: tuple[jax.Array, ...],
) -> tuple[jax.Array, jax.Array, tuple[jax.Array, ...]]:
    """``(sign, logabs, inverses)`` of the block-diagonal matrix with the blocks
    ``Os``. Blocks of equal shape are factorised in one batched call."""
    if len(Os) > 1 and all(O.shape == Os[0].shape for O in Os):
        sign, logabs, inv = fermix.slogdet(jnp.stack(Os, axis=0), return_inv=True)
        invs = tuple(inv[b] for b in range(len(Os)))
        return jnp.prod(sign, axis=0), jnp.sum(logabs, axis=0), invs
    signs, logabs, invs = zip(*(fermix.slogdet(O, return_inv=True) for O in Os))
    return jnp.prod(jnp.stack(signs), axis=0), jnp.sum(jnp.stack(logabs), axis=0), invs


def overlap(backend: Backend, shared: Shared, x: jax.Array):
    """``(phiL, phiR, sign, logabs, Oinv)`` of the overlap matrices
    ``O = phiL^+ phiR`` for the fields ``x`` of shape ``(..., 2, nlayers, Nsites)``.
    The states and the inverses are tuples over the blocks, while the sign and
    ``log|det O|`` are those of all blocks together."""
    phiR = propagate(backend, shared, x[..., 0, :, :])
    phiL = propagate(backend, shared, x[..., 1, :, :])
    Os = tuple(L.mT.conj() @ R for L, R in zip(phiL, phiR))
    sign, logabs, Oinv = slogdet_inv_blocks(Os)
    return phiL, phiR, sign, logabs, Oinv


def measure(
    backend: Backend,
    terms: tuple[WickTerms, ...],
    shared: Shared,
    x: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""
    Evaluate the weight and a local estimator for the fields ``x`` of shape
    ``(..., 2, nlayers, Nsites)``.

    :return:
        ``(sign, logabs, oloc)``: the phase and :math:`\log |W|` of the weight
        :math:`W = \langle \phi(\sigma') | \phi(\sigma) \rangle` up to a constant
        factor, and the local estimator
        :math:`\langle \phi(\sigma') | O | \phi(\sigma) \rangle / W` of the operator
        given by ``terms``.
    """
    phiL, phiR, sign, logabs, Oinv = overlap(backend, shared, x)
    logabs = backend.power * logabs + log_scalar(backend, shared, x)
    if not backend.sign_from_det:
        sign = backend.weight_sign(shared, x)
    C = backend.contraction(phiL, phiR, Oinv)
    return sign, logabs, wick_expectation(C, terms)
