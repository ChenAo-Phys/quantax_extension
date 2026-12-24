from __future__ import annotations
from typing import NamedTuple, Sequence
import numpy as np
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike, DTypeLike
import equinox as eqx
import fermix
from quantax.operator import Operator
from ..fermion_mf.wick import WickTerms, wick_expectation
from .backend import Backend, make_backend
from .hamiltonian import (
    HubbardTerms,
    check_lattice,
    hubbard_wick_terms,
    parse_hubbard,
    site_cells,
    twist_phases,
)
from .linalg import expm_hermitian
from .meanfield import MFHamiltonian, MFTerm, mean_field, split_by_names
from .utils import Frozen, Static, require_x64

#: Twist angles: one angle for all axes, one angle per axis, or one row of angles
#: per twist.
TwistLike = ArrayLike | Sequence[float] | Sequence[Sequence[float]]


class Shared(NamedTuple):
    """
    The quantities of the ansatz that don't depend on the auxiliary fields. They
    are computed once per parameter update by `VAFQMC.prepare` and shared by all
    samples. The layers are stored in the order they are applied to the reference
    state.

    For a model with a batch of twists, ``phi_in``, ``props`` and ``chart`` have a
    leading axis over the twists, and the samples are ordered by their twist. The
    sweep of the sampler takes them in this form. The functions of this module
    (`propagate`, `overlap`, `measure`, ...) take the quantities of one twist, as
    `VAFQMC.prepare` returns them for the index of a twist.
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

    The terms named in ``per_slice_params`` have their own parameters in every
    one-body factor, :math:`e^{-t_i H_\mathrm{MF}(\alpha_i)}` for
    :math:`i = 1, ..., n + 1`, and the other terms share theirs. The projector is
    then stored in two parts, `projector` and `projector_slices`, whose sum is
    :math:`H_\mathrm{MF}(\alpha_i)`.

    With a chemical potential ``mu``, the Hamiltonian is :math:`H - \mu N` and
    :math:`H_\mathrm{MF}` is replaced by :math:`H_\mathrm{MF} - \mu N` in the
    reference state and in the projector alike, see `hamiltonian_matrix` and
    `mf_matrices`. ``mu`` is an input of the compiled functions and not a
    variational parameter: `~quantax_extension.vafqmc.AFState.mu` changes it
    without a new compilation.

    With ``twist``, the boundary conditions are twisted by the angles
    :math:`\theta`: all one-body matrices are multiplied elementwise by the phases
    of `~quantax_extension.vafqmc.twist_phases`, the convention of the complex
    hoppings of `quantax.operator.Hubbard`, which makes them and the weights
    complex. A batch of twists of shape ``(ntwist, ndim)`` defines one ansatz per
    twist with the same parameters. The field configurations are then ordered by
    twist, with the same number of them for every twist, and the reference states
    and propagators are computed once per twist. Like ``mu``, the twist is an
    input, see `~quantax_extension.vafqmc.AFState.twist`.
    """

    #: Mean-field Hamiltonian whose ground state is the reference state.
    reference: MFHamiltonian
    #: Mean-field Hamiltonian of the projector: its fixed part and the terms
    #: shared by all one-body factors.
    projector: MFHamiltonian
    #: The terms of ``per_slice_params`` on a zero base, with parameters of shape
    #: ``(nslices + 1, nparams)``: row ``i - 1`` holds those of the factor
    #: :math:`e^{-t_i H_\mathrm{MF}(\alpha_i)}`. ``None`` without such terms.
    projector_slices: MFHamiltonian | None
    #: Parameters of the Trotter steps.
    trotter: jax.Array
    #: Reference configuration of the sign of the HFB backend, see
    #: `~quantax_extension.vafqmc.HFBBackend.choose_chart`. An integer array, not a
    #: parameter.
    chart: jax.Array | None
    #: The chemical potential :math:`\mu`, a scalar array, or ``None`` for a model
    #: without it. An input of the model, not a variational parameter.
    mu: jax.Array | None
    #: The twist angles of the boundary conditions, of shape ``(ndim,)`` for one
    #: twist or ``(ntwist, ndim)`` for a batch of them, or ``None`` without twist.
    #: An input of the model, not a variational parameter.
    twist: jax.Array | None
    tau: float = eqx.field(static=True)
    nslices: int = eqx.field(static=True)
    trotter_mode: str = eqx.field(static=True)
    #: The names of the projector terms with parameters per one-body factor, in
    #: the order of the terms of the projector.
    per_slice_params: tuple[str, ...] = eqx.field(static=True)
    backend: Backend = eqx.field(static=True)
    _terms: HubbardTerms = eqx.field(static=True)
    _energy: Static = eqx.field(static=True)
    #: ``(cells, extent, unsafe, is_open)`` of a model with a twist: the
    #: displacements of `site_cells`, the extent of the lattice, the axes along
    #: which the phase of a matrix element of the model is not defined, and the
    #: open axes.
    _geometry: Static | None = eqx.field(static=True)
    #: ``(names, shared, sliced)``: the names of all projector parameters in the
    #: order of the given terms, and the positions in this order of the parameters
    #: of `projector` and of `projector_slices`.
    _projector_layout: Static = eqx.field(static=True)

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
        per_slice_params: Sequence[str] = (),
        mu: ArrayLike | None = None,
        twist: TwistLike | None = None,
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
        :param per_slice_params:
            The names of the projector terms (as in ``projector.names``) whose
            parameters differ between the one-body factors
            :math:`e^{-t_i H_\mathrm{MF}(\alpha_i)}`, :math:`i = 1, ..., n + 1`.
            The other terms share one value in all factors. By default all terms
            are shared. The parameters of every factor start from the initial
            values of ``projector``; `with_projector_alpha` sets them otherwise.
        :param mu:
            The chemical potential :math:`\mu` of the grand-canonical ensemble,
            for the backends that don't conserve the particle number.
            ``hamiltonian`` is then given without it. :math:`\mu` is subtracted
            from the diagonal of the one-body matrix of the Hamiltonian and of the
            mean-field Hamiltonians of ``reference`` and ``projector``, so the
            energy is the one of :math:`H - \mu N`. It can be changed later by
            `~quantax_extension.vafqmc.AFState.mu` without a new compilation.
            Parametrised chemical potentials of the mean-field Hamiltonians
            (`~quantax_extension.vafqmc.chemical_potential`) add to it. With the
            default ``None``, the model has no such input.
        :param twist:
            The twist angles :math:`\theta` of the boundary conditions:
            one angle for all axes, one angle for each axis of the lattice, or an
            array of shape ``(ntwist, ndim)`` for a batch of twists. One angle
            twists the periodic axes; angles along open axes have to be 0.
            ``hamiltonian`` is given without twist on a periodic lattice. A
            spin-up fermion taken once around an axis picks up
            :math:`e^{i \theta}` and a spin-down fermion its conjugate, as for
            the complex hoppings of `quantax.operator.Hubbard`, which are not
            accepted in ``hamiltonian``. The same phases multiply the parametrised
            terms of ``reference`` and ``projector``, so these are given as
            without twist. Spin-flip terms and pairs of equal spins get no phase,
            see `~quantax_extension.vafqmc.twist_phases`: the ansatz with such
            terms is not the same for :math:`\theta` and
            :math:`\theta + 2 \pi`, although the Hamiltonians are equivalent.
            The matrices and the weights are complex with a twist, also for
            angles 0. With the default ``None``, the model has no such input.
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
        projector = to_mf(projector)
        if projector.alpha.ndim != 1:
            raise ValueError(
                "The parameters of `projector` should be a 1D array, the initial "
                "values of all one-body factors. Set different values per factor "
                "with `with_projector_alpha`."
            )
        self.backend = make_backend(backend, self.reference, projector)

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
        self.mu = None if mu is None else _real_scalar(mu, self.dtype)
        self._geometry = None
        self.twist = None
        if twist is not None:
            cells, ambiguous = site_cells()
            used = _phase_pairs(terms.K, self.reference, projector)
            unsafe = np.any(ambiguous & used[..., None], axis=(0, 1))
            lattice = check_lattice()
            extent = np.asarray(lattice.shape[1:])
            is_open = np.asarray(lattice.boundary) == 0
            self._geometry = Static((cells, extent, unsafe, is_open))
            self.twist = self.check_twist(twist)
        (
            self.projector,
            self.projector_slices,
            self.per_slice_params,
            self._projector_layout,
        ) = _split_projector(projector, per_slice_params, self.nslices + 1)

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

        gaps = np.atleast_1d(np.asarray(self.reference_gaps()))
        worst = int(np.argmin(np.where(np.isnan(gaps), -np.inf, gaps)))
        if not gaps[worst] > 1e-8:
            which = f" for the twist {worst}" if self.ntwist is not None else ""
            raise ValueError(
                f"The reference state is not gapped (open shell){which}, gap = "
                f"{gaps[worst]:.2e}. Add a symmetry-breaking term to the reference "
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
        """The one-body matrix and interaction of the Hamiltonian as it was given,
        without the chemical potential `mu` and the phases of `twist`, which
        `hamiltonian_matrix` adds."""
        return self._terms

    @property
    def energy_terms(self) -> tuple[WickTerms, ...]:
        """The Hamiltonian as Wick strings, without the constant shift, the
        chemical potential `mu` and the phases of `twist`: `local_energy` adds
        the chemical potential, and takes the twisted hoppings of `energy_coefs`."""
        return self._energy.value

    @property
    def dtype(self):
        return self.reference.alpha.dtype

    @property
    def projector_names(self) -> tuple[str, ...]:
        """The names of all parameters of the projector, those of `projector` and of
        `projector_slices` together, in the order of the terms it was built
        with: the order of `projector_alpha`."""
        return self._projector_layout.value[0]

    def projector_alpha(self) -> jax.Array:
        r"""The parameters :math:`\alpha_i` of every one-body factor, shape
        ``(nslices + 1, nparams)`` in the order of `projector_names`, row
        ``i - 1`` for the factor :math:`e^{-t_i H_\mathrm{MF}(\alpha_i)}`. The
        shared parameters are repeated in every row."""
        names, shared, sliced = self._projector_layout.value
        nf = self.nslices + 1
        alpha = jnp.zeros((nf, len(names)), self.projector.alpha.dtype)
        alpha = alpha.at[:, shared].set(
            jnp.broadcast_to(self.projector.alpha, (nf, shared.size))
        )
        if self.projector_slices is not None:
            alpha = alpha.at[:, sliced].set(self.projector_slices.alpha)
        return alpha

    def with_projector_alpha(self, alpha: ArrayLike) -> VAFQMC:
        """
        This model with other parameters of the projector, in the order of
        `projector_names`: of shape ``(nparams,)`` for the same values in every
        one-body factor, e.g. those of a model without per-slice terms, or of shape
        ``(nslices + 1, nparams)`` as from `projector_alpha`. The shared parameters
        must have the same value in every row. Not for traced arrays.
        """
        names, shared, sliced = self._projector_layout.value
        nf = self.nslices + 1
        alpha = np.asarray(alpha)
        if alpha.ndim == 1:
            alpha = np.broadcast_to(alpha, (nf, alpha.size))
        if alpha.shape != (nf, len(names)):
            raise ValueError(
                f"The projector parameters should have shape ({len(names)},) or "
                f"({nf}, {len(names)}), got {alpha.shape}."
            )
        common = alpha[:, shared]
        if not np.array_equal(common, np.broadcast_to(common[:1], common.shape)):
            raise ValueError(
                "The parameters of the shared terms differ between the one-body "
                "factors."
            )
        dtype = self.projector.alpha.dtype
        new = eqx.tree_at(
            lambda m: m.projector.alpha, self, jnp.asarray(common[0], dtype)
        )
        if self.projector_slices is not None:
            new = eqx.tree_at(
                lambda m: m.projector_slices.alpha,
                new,
                jnp.asarray(alpha[:, sliced], dtype),
            )
        return new

    @property
    def ntwist(self) -> int | None:
        """The number of twists of a model with a batch of twists, ``None`` for a
        model without twist or with a single one."""
        if self.twist is None or self.twist.ndim == 1:
            return None
        return self.twist.shape[0]

    # --------------------------------------------------------------------- inputs
    def check_mu(self, mu: ArrayLike) -> jax.Array:
        """The chemical potential as a scalar array. An error is raised unless the
        model was built with one and the value is a finite real number."""
        if self.mu is None:
            raise ValueError(
                "The model has no chemical potential. Build it with "
                "`VAFQMC(..., mu=...)` to set one."
            )
        return _real_scalar(mu, self.dtype)

    def check_twist(self, twist: TwistLike) -> jax.Array:
        """
        The twist angles as an array of shape ``(ndim,)`` or ``(ntwist, ndim)``, see
        `VAFQMC`. An error is raised unless the model was built with a twist and
        the phases of all its matrix elements are defined for these angles.
        """
        if self._geometry is None:
            raise ValueError(
                "The model has no twist. Build it with `VAFQMC(..., twist=...)`."
            )
        cells, _, unsafe, is_open = self._geometry.value
        ndim = cells.shape[-1]
        theta = np.asarray(twist)
        if np.iscomplexobj(theta):
            raise ValueError("`twist` should be real.")
        theta = theta.astype(np.float64)
        if theta.ndim == 0:
            theta = np.where(is_open, 0.0, theta)
        if theta.ndim not in (1, 2) or theta.shape[-1] != ndim or theta.size == 0:
            raise ValueError(
                f"`twist` should be an angle, {ndim} angles or an array of shape "
                f"(ntwist, {ndim}), got the shape {theta.shape}."
            )
        if not np.all(np.isfinite(theta)):
            raise ValueError("`twist` should be finite.")
        twisted = np.abs(np.exp(1j * theta.reshape(-1, ndim)) - 1) > 1e-12
        bad = np.flatnonzero(is_open & np.any(theta.reshape(-1, ndim) != 0, axis=0))
        if bad.size > 0:
            raise ValueError(
                f"The axes {bad.tolist()} are open: a twist along them is a change "
                "of gauge of the Hamiltonian, but not of mean-field terms that "
                "flip spins. Set these angles to 0."
            )
        bad = np.flatnonzero(unsafe & np.any(twisted, axis=0))
        if bad.size > 0:
            raise ValueError(
                f"The twist along the axes {bad.tolist()} is not defined: sites "
                "connected by the Hamiltonian or by the mean-field terms have "
                "several nearest periodic images along them. Use a larger system "
                "or no twist along these axes."
            )
        return jnp.asarray(theta, jnp.finfo(self.dtype).dtype)

    def _shift(self, h: jax.Array) -> jax.Array:
        """``h - mu`` for one-body matrices of shape ``(..., M, M)``."""
        if self.mu is None:
            return h
        return h - self.mu * jnp.eye(h.shape[-1], dtype=h.dtype)

    def _phases(self, twist: jax.Array | None) -> tuple[jax.Array, jax.Array] | None:
        """The phases of `twist_phases` for one twist, or ``None`` without twist."""
        if twist is None or self._geometry is None:
            return None
        cells, extent, *_ = self._geometry.value
        return twist_phases(cells, extent, twist)

    def _matrices(self, mf: MFHamiltonian, twist: jax.Array | None):
        """`mf_matrices` for one twist."""
        return self._twisted(mf.h(), mf.delta(), twist)

    def _twisted(self, h: jax.Array, delta: jax.Array | None, twist):
        """One-body matrices with `mu` subtracted and the phases of one twist."""
        h = self._shift(h)
        phases = self._phases(twist)
        if phases is not None:
            h = h * phases[0]
            delta = None if delta is None else delta * phases[1]
        return h, delta

    def _projector_matrices(self, twist: jax.Array | None):
        """`projector_matrices` for one twist."""
        h, delta = self.projector.h(), self.projector.delta()
        part = self.projector_slices
        if part is not None:
            h = h + part.h()
            dpart = part.delta()
            if dpart is not None:
                delta = dpart if delta is None else delta + dpart
            elif delta is not None:
                delta = jnp.broadcast_to(delta, h.shape)
        return self._twisted(h, delta, twist)

    def _over_twists(self, fn):
        """``fn(twist)`` for the twist of the model, mapped over a batch of them."""
        if self.ntwist is None:
            return fn(self.twist)
        return jax.vmap(fn)(self.twist)

    def hamiltonian_matrix(self) -> jax.Array:
        r"""
        The one-body matrix of the Hamiltonian as it enters the energy: the matrix
        :math:`K` of `hubbard` with the chemical potential `mu` subtracted from
        its diagonal and the phases of `twist`. The shape is
        ``(2 Nsites, 2 Nsites)``, after an axis over a batch of twists.
        """

        def one(twist):
            K = self._shift(jnp.asarray(self._terms.K, self.dtype))
            phases = self._phases(twist)
            return K if phases is None else K * phases[0]

        return self._over_twists(one)

    def mf_matrices(self, mf: MFHamiltonian) -> tuple[jax.Array, jax.Array | None]:
        r"""
        The matrices :math:`h` and :math:`\Delta` of a mean-field Hamiltonian as
        they enter the ansatz, for ``mf`` given by `reference`: with the chemical
        potential `mu` subtracted from the diagonal of :math:`h` and the phases of
        `twist`, which are the same as for the Hamiltonian (`hamiltonian_matrix`).
        A batch of twists adds a leading axis. Those of the projector come from
        `projector_matrices`.
        """
        return self._over_twists(lambda twist: self._matrices(mf, twist))

    def projector_matrices(self) -> tuple[jax.Array, jax.Array | None]:
        r"""
        The matrices :math:`h` and :math:`\Delta` of :math:`H_\mathrm{MF}(\alpha_i)`
        of the one-body factors as they enter the ansatz, as `mf_matrices`: of
        shape ``(M, M)`` when all factors share their parameters, and
        ``(nslices + 1, M, M)`` with per-slice terms, row ``i - 1`` for the factor
        :math:`e^{-t_i H_\mathrm{MF}(\alpha_i)}`. A batch of twists adds a
        leading axis.
        """
        return self._over_twists(self._projector_matrices)

    def energy_coefs(
        self, twist: jax.Array | None
    ) -> tuple[jax.Array | None, ...] | None:
        """
        The coefficients of `energy_terms` for one twist: one entry per group of
        strings, ``None`` for a group that keeps its coefficients. ``None`` if no
        group changes.
        """
        phases = self._phases(twist)
        if phases is None:
            return None
        hop, *others = self.energy_terms
        M = 2 * self.nsites
        coef = jnp.asarray(hop.coef) * phases[0][hop.idx[:, 0] - M, hop.idx[:, 1]]
        return (coef, *(None for _ in others))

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

    def couplings(self) -> jax.Array:
        r"""The couplings :math:`\lambda` of the auxiliary fields of every layer and
        site, ``lam`` of `Shared`: :math:`\cosh \lambda = e^{h U / 2}` for the step
        :math:`h` of the layer."""
        h, _ = self.steps()
        U = jnp.asarray(self._terms.U, self.dtype)
        return jnp.arccosh(jnp.exp(h[::-1, None] * U[None, :] / 2))

    def reference_gaps(self) -> jax.Array:
        """The gap between occupied and empty levels of the reference state, with
        one entry per twist for a batch of twists."""

        def one(twist):
            G0 = self.backend.generator(*self._matrices(self.reference, twist))
            return self.backend.reference_gap(G0)

        return self._over_twists(one)

    def reference_gap(self) -> jax.Array:
        """The gap between occupied and empty levels of the reference state, the
        smallest one of a batch of twists."""
        return jnp.min(self.reference_gaps())

    def new_chart(self) -> jax.Array:
        """The reference configuration of the HFB sign for the current parameters,
        with one row per twist for a batch of twists."""

        def one(twist):
            G0 = self.backend.generator(*self._matrices(self.reference, twist))
            return self.backend.choose_chart(self.backend.reference(G0)[0])

        return self._over_twists(one)

    def _reference_state(self, twist: jax.Array | None) -> tuple[jax.Array, ...]:
        """The reference state of one twist, one matrix ``(dim, nocc)`` per block.
        It depends on the parameters of `reference` only."""
        backend = self.backend
        G0 = backend.generator(*self._matrices(self.reference, twist))
        return backend.reference(G0)

    def _propagators(
        self, twist: jax.Array | None, t: jax.Array
    ) -> tuple[jax.Array, ...]:
        """The propagators of all one-body factors of one twist for the steps
        ``t``, in the order of application: one array ``(nslices + 1, dim, dim)``
        per block. They depend on the parameters of `projector`, of
        `projector_slices` and on the steps, not on the parameters of
        `reference`."""
        backend = self.backend
        # in the order of application: t_{n+1}, h_n, t_n, ..., h_1, t_1
        proj_h, proj_delta = self._projector_matrices(twist)
        if self.projector_slices is not None:
            G = jax.vmap(backend.generator)(proj_h[::-1], _flip(proj_delta))
            expm = jax.vmap(lambda Gi, ti: expm_hermitian(Gi, ti[None])[0])
            return tuple(expm(Gb, t[::-1]) for Gb in G)
        G = backend.generator(proj_h, proj_delta)
        return tuple(expm_hermitian(Gb, t[::-1]) for Gb in G)

    @staticmethod
    def _compose(phi0: tuple[jax.Array, ...], props: tuple[jax.Array, ...]):
        """``(phi_in, props)`` of `Shared` from the reference state and the
        propagators of all one-body factors: the factor applied first is absorbed
        in the state. The result is linear in either argument."""
        phi_in = tuple(P[0] @ phi for P, phi in zip(props, phi0))
        return phi_in, tuple(P[1:] for P in props)

    def _one_body(self, twist: jax.Array | None, t: jax.Array):
        """``(phi_in, props)`` of `Shared` for one twist and the steps ``t`` of the
        one-body factors: the two diagonalisations of a parameter update."""
        return self._compose(self._reference_state(twist), self._propagators(twist, t))

    def prepare(self, members: jax.Array | None = None) -> Shared:
        """
        Compute the field-independent part of the ansatz, see `Shared`.

        The reference state and the propagators are computed once for a model
        without twist or with a single one, and once per twist for a batch of
        twists, however many field configurations share a twist.
        `~quantax_extension.vafqmc.AFState.prepare` keeps the result until the
        parameters or the inputs change.

        Every leaf of `Shared` depends on the per-slice parameters
        (`projector_slices`) of at most one one-body factor: ``phi_in`` on those
        of :math:`\\alpha_{n+1}` and ``props[..., l, :, :]`` on those of
        :math:`\\alpha_{n-l}`.
        `~quantax_extension.vafqmc.AFState.jacobian` relies on this, and on the
        two parts that `Shared` is composed of: the reference state, which
        depends on the parameters of `reference` only, and the propagators, which
        don't depend on them.

        :param members:
            For a batch of twists, the index of one twist, or the indices of
            several, to compute `Shared` for. By default all twists of the model.
        """
        _, t = self.steps()
        twist, chart = self.twist, self.chart
        if members is not None:
            if self.ntwist is None or twist is None:
                raise ValueError("`members` needs a model with a batch of twists.")
            twist = twist[members]
            chart = None if chart is None else chart[members]
        one = lambda twist: self._one_body(twist, t)
        if twist is not None and twist.ndim == 2:
            phi_in, props = jax.vmap(one)(twist)
        else:
            phi_in, props = one(twist)
        return Shared(phi_in, props, self.couplings(), chart)


def _flip(a: jax.Array | None) -> jax.Array | None:
    return None if a is None else a[::-1]


def _split_projector(projector: MFHamiltonian, per_slice_params, nfactors: int):
    """``(projector, projector_slices, per_slice_params, layout)`` of `VAFQMC`: the
    shared part, the per-slice part with its parameters tiled over the
    ``nfactors`` one-body factors, the names of the per-slice terms in the order
    of the projector, and `VAFQMC._projector_layout`."""
    if isinstance(per_slice_params, str):
        per_slice_params = (per_slice_params,)
    wanted = set(per_slice_params)
    available = tuple(dict.fromkeys(projector.names))
    unknown = sorted(wanted.difference(available))
    if unknown:
        raise ValueError(
            f"`per_slice_params` names {unknown}, which are not terms of the "
            f"projector. Its terms are {list(available)}."
        )
    names = tuple(n for n in available if n in wanted)
    mask = np.array([n in wanted for n in projector.names], dtype=bool)
    layout = Static((projector.names, np.flatnonzero(~mask), np.flatnonzero(mask)))
    if not names:
        return projector, None, (), layout
    shared, sliced = split_by_names(projector, names)
    tiled = jnp.tile(sliced.alpha, (nfactors, 1))
    sliced = eqx.tree_at(lambda mf: mf.alpha, sliced, tiled)
    return shared, sliced, names, layout


def _real_scalar(mu: ArrayLike, dtype: DTypeLike) -> jax.Array:
    """A chemical potential as a scalar array of the real data type of ``dtype``."""
    value = np.asarray(mu)
    if np.iscomplexobj(value) or value.ndim != 0 or not np.isfinite(value):
        raise ValueError(f"`mu` should be a finite real scalar, got {mu}.")
    return jnp.asarray(value, jnp.finfo(dtype).dtype)


def _phase_pairs(
    K: np.ndarray, reference: MFHamiltonian, projector: MFHamiltonian
) -> np.ndarray:
    """The pairs of sites ``(i, j)`` with a matrix element that gets a phase from a
    twist, as a boolean array of shape ``(Nsites, Nsites)``: the hoppings between
    equal spins and the pairs of opposite spins of the Hamiltonian and of the two
    mean-field Hamiltonians, see `twist_phases`."""
    N = K.shape[0] // 2
    used = np.zeros((N, N), dtype=bool)

    def add(a, b, equal_spin):
        a, b = np.asarray(a), np.asarray(b)
        keep = ((a < N) == (b < N)) == equal_spin
        used[a[keep] % N, b[keep] % N] = True

    a, b = np.nonzero(K)
    add(a, b, True)
    for mf in (reference, projector):
        a, b = np.nonzero(mf._h0.value)
        add(a, b, True)
        add(mf._h_idx.value[:, 1], mf._h_idx.value[:, 2], True)
        add(mf._d_idx.value[:, 1], mf._d_idx.value[:, 2], False)
    return used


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


def weight_and_contraction(
    backend: Backend, shared: Shared, x: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    r"""
    Evaluate the weight and the mixed contractions for the fields ``x`` of shape
    ``(..., 2, nlayers, Nsites)``, with ``shared`` of one twist.

    :return:
        ``(sign, logabs, C)``: the phase and :math:`\log |W|` of the weight
        :math:`W = \langle \phi(\sigma') | \phi(\sigma) \rangle` up to a constant
        factor, and the contraction matrix of
        `~quantax_extension.vafqmc.Backend.contraction`.
    """
    phiL, phiR, sign, logabs, Oinv = overlap(backend, shared, x)
    logabs = backend.power * logabs + log_scalar(backend, shared, x)
    if not backend.sign_from_det:
        sign = backend.weight_sign(shared, x)
    return sign, logabs, backend.contraction(phiL, phiR, Oinv)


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
    sign, logabs, C = weight_and_contraction(backend, shared, x)
    return sign, logabs, wick_expectation(C, terms)


def particle_number(C: jax.Array) -> jax.Array:
    r"""
    The local estimator :math:`\sum_a \langle c_a^\dagger c_a \rangle` of the
    particle number from the contraction matrix ``C`` of shape ``(..., 2M, 2M)``.
    """
    M = C.shape[-1] // 2
    return jnp.trace(C[..., M:, :M], axis1=-2, axis2=-1)


def local_energy(
    C: jax.Array,
    terms: tuple[WickTerms, ...],
    mu: jax.Array | None = None,
    number: bool = False,
    coefs: tuple[jax.Array | None, ...] | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    r"""
    The local estimators of the energy and of the particle number from the
    contraction matrix ``C``.

    :param terms: The Hamiltonian :math:`H` without the chemical potential.
    :param mu: The chemical potential :math:`\mu`, or ``None`` without it.
    :param number: Whether to return the particle number also without ``mu``.
    :param coefs:
        Coefficients that replace those of ``terms``, e.g. the hoppings with the
        phases of a twist: one entry per group of strings, ``None`` for a group
        that keeps its coefficients.
    :return:
        ``(e, n)``: the local energy of :math:`H - \mu N` and the local particle
        number, which is ``None`` if it is neither needed nor asked for.
    """
    if coefs is not None:
        terms = tuple(
            t if c is None else WickTerms(c, t.idx) for t, c in zip(terms, coefs)
        )
    e = wick_expectation(C, terms)
    if mu is None and not number:
        return e, None
    n = particle_number(C)
    if mu is not None:
        e = e - mu * n
    return e, n


def measure_energy(
    backend: Backend,
    terms: tuple[WickTerms, ...],
    shared: Shared,
    mu: jax.Array | None,
    x: jax.Array,
    number: bool = False,
    coefs: tuple[jax.Array | None, ...] | None = None,
) -> tuple[jax.Array, ...]:
    r"""
    `measure` for the Hamiltonian :math:`H - \mu N`, with :math:`H` given by
    ``terms`` and the coefficients ``coefs`` of `local_energy`.

    :return:
        ``(sign, logabs, eloc)``, followed by the local particle number
        :math:`\langle \phi(\sigma') | N | \phi(\sigma) \rangle / W` with ``number``.
    """
    sign, logabs, C = weight_and_contraction(backend, shared, x)
    eloc, nloc = local_energy(C, terms, mu, number, coefs)
    if nloc is None or not number:
        return sign, logabs, eloc
    return sign, logabs, eloc, nloc
