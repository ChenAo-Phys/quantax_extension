r"""
Parametrised mean-field Hamiltonians.

Following Sorella's VAFQMC, the variational parameters are the couplings of a
quadratic Hamiltonian

.. math::

    H_\mathrm{MF}(\alpha) = \sum_{ab} h_{ab}(\alpha) c_a^\dagger c_b
    + \frac{1}{2} \sum_{ab} \left( \Delta_{ab}(\alpha) c_a^\dagger c_b^\dagger
    + \mathrm{h.c.} \right),

with :math:`h = h_0 + \sum_p \alpha_p T_p` and :math:`\Delta = \sum_p \alpha_p D_p`
linear in the parameters. The same class serves twice: the ground state of
:math:`H_\mathrm{MF}(\alpha_0)` is the reference state, and
:math:`e^{-t H_\mathrm{MF}(\alpha)}` is the one-body part of the projector.

The mode ``a = i`` is the spin-up mode of site ``i`` and ``a = i + Nsites`` the
spin-down one, as in quantax.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Sequence
import numpy as np
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike, DTypeLike
import equinox as eqx
from quantax.operator import Operator
from .hamiltonian import HubbardTerms, check_lattice, parse_hubbard
from .utils import Frozen

_Group = None | str | Sequence[int] | np.ndarray | Callable[[np.ndarray], int]


@dataclass
class MFTerm:
    """
    A group of parameters of a mean-field Hamiltonian and the matrix elements they
    multiply. Build it with the functions of this module, e.g. `chemical_potential`.
    """

    #: Name of the term, used to label and look up its parameters.
    name: str
    #: Initial values of the parameters, shape ``(nparams,)``.
    init: np.ndarray
    #: Entries of the normal part, rows ``(param, a, b)``: ``h[a, b] += alpha * coef``.
    h_idx: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))
    h_coef: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Entries of the pairing part, rows ``(param, a, b)``: ``Delta[a, b] += alpha * coef``.
    d_idx: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))
    d_coef: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def nparams(self) -> int:
        return self.init.size


def _site_groups(group: _Group) -> tuple[np.ndarray, int]:
    lattice = check_lattice()
    N = lattice.Nsites
    if group is None:
        labels = np.zeros(N, dtype=np.int64)
    elif isinstance(group, str):
        if group != "site":
            raise ValueError(f"Unknown group '{group}', expected 'site'.")
        labels = np.arange(N, dtype=np.int64)
    elif callable(group):
        labels = np.array([group(xyz) for xyz in lattice.xyz_from_index], np.int64)
    else:
        labels = np.asarray(group, dtype=np.int64)
        if labels.shape != (N,):
            raise ValueError(f"`group` should have shape ({N},), got {labels.shape}.")
    return labels, int(labels.max()) + 1


def _init_values(init, nparams: int) -> np.ndarray:
    init = np.asarray(init, dtype=np.float64)
    if init.ndim == 0:
        init = np.full(nparams, init.item())
    if init.shape != (nparams,):
        raise ValueError(f"`init` should be a scalar or have shape ({nparams},).")
    return init


def _stagger() -> np.ndarray:
    lattice = check_lattice()
    return (-1.0) ** np.sum(lattice.xyz_from_index, axis=1)


def _site_term(name, kind, init, group, sign) -> MFTerm:
    lattice = check_lattice()
    N = lattice.Nsites
    labels, ngroups = _site_groups(group)
    sign = np.ones(N) if sign is None else np.asarray(sign, dtype=np.float64)
    if sign.shape != (N,):
        raise ValueError(f"`sign` should have shape ({N},), got {sign.shape}.")
    idx, coef = [], []
    for i in range(N):
        up, dn = i, i + N
        if kind == "density":
            entries = [(up, up, 1.0), (dn, dn, 1.0)]
        elif kind == "sz":
            entries = [(up, up, 1.0), (dn, dn, -1.0)]
        elif kind == "sx":
            entries = [(up, dn, 1.0), (dn, up, 1.0)]
        else:
            raise ValueError(f"Unknown on-site term '{kind}'.")
        for a, b, c in entries:
            idx.append((labels[i], a, b))
            coef.append(c * sign[i])
    return MFTerm(name, _init_values(init, ngroups), np.array(idx), np.array(coef))


def chemical_potential(
    init: ArrayLike = 0.0, group: _Group = None, name: str = "mu"
) -> MFTerm:
    r"""
    :math:`-\sum_i \mu_{g(i)} n_i`.

    :param init: Initial values, a scalar or one value per group.
    :param group:
        The parameter shared by each site: ``None`` for one global parameter,
        ``"site"`` for one parameter per site, an integer label per site, or a
        function mapping the lattice coordinate ``[sublattice, x, y, ...]`` of a
        site to its label.
    """
    term = _site_term(name, "density", init, group, None)
    term.h_coef = -term.h_coef
    return term


def spin_field(
    init: ArrayLike = 0.0,
    group: _Group = None,
    axis: str = "z",
    staggered: bool = False,
    sign: np.ndarray | None = None,
    name: str | None = None,
) -> MFTerm:
    r"""
    A magnetic field :math:`\sum_i m_{g(i)} s_i (n_{i\uparrow} - n_{i\downarrow})`
    for ``axis="z"``, or
    :math:`\sum_i m_{g(i)} s_i (c_{i\uparrow}^\dagger c_{i\downarrow} + \mathrm{h.c.})`
    for ``axis="x"``, which breaks the conservation of :math:`S_z`.

    :param staggered:
        Whether the sign :math:`s_i` alternates between neighboring sites. It is
        multiplied by ``sign`` if both are given.
    :param sign: An additional sign (or any weight) per site.
    """
    if axis not in ("z", "x"):
        raise ValueError("`axis` should be 'z' or 'x'.")
    s = np.ones(check_lattice().Nsites)
    if staggered:
        s = s * _stagger()
    if sign is not None:
        s = s * np.asarray(sign, dtype=np.float64)
    if name is None:
        name = ("af_" if staggered else "m_") + axis
    return _site_term(name, "s" + axis, init, group, s)


def _bonds(n_neighbor: int):
    """Bonds ``(i, j, boundary sign, axis)`` with ``j`` displaced from ``i`` in the
    positive direction, and ``axis`` the lattice axis of the bond or -1."""
    lattice = check_lattice()
    pairs, signs = lattice.get_neighbor(n_neighbor, return_sign=True)
    extent = np.asarray(lattice.shape[1:])
    out = []
    for (i, j), s in zip(pairs, signs):
        d = lattice.xyz_from_index[j, 1:] - lattice.xyz_from_index[i, 1:]
        wrap = lattice.boundary != 0
        d = np.where(wrap, (d + extent // 2) % extent - extent // 2, d)
        nz = np.flatnonzero(d)
        same_cell = lattice.xyz_from_index[i, 0] == lattice.xyz_from_index[j, 0]
        axis = int(nz[0]) if (nz.size == 1 and same_cell) else -1
        if nz.size > 0 and d[nz[0]] < 0:
            i, j = j, i
        out.append((int(i), int(j), float(s), axis))
    return out


def hopping(
    init: ArrayLike = 0.0,
    n_neighbor: int = 1,
    axis: int | None = None,
    group: _Group = None,
    name: str | None = None,
) -> MFTerm:
    r"""
    :math:`-\sum_{\langle ij \rangle \sigma} t_{g(i)} (c_{i\sigma}^\dagger c_{j\sigma} + \mathrm{h.c.})`
    on the ``n_neighbor``'th neighbor bonds, including the boundary signs.

    :param axis:
        Only keep the bonds along this lattice axis. ``None`` keeps all bonds.
    :param group:
        The parameter of each bond, given by the label of its site ``i`` from which
        the bond points in the positive direction. See `chemical_potential`.
    """
    lattice = check_lattice()
    N = lattice.Nsites
    labels, ngroups = _site_groups(group)
    idx, coef = [], []
    for i, j, s, ax in _bonds(n_neighbor):
        if axis is not None and ax != axis:
            continue
        for a, b in ((i, j), (j, i), (i + N, j + N), (j + N, i + N)):
            idx.append((labels[i], a, b))
            coef.append(-s)
    if name is None:
        name = f"t{n_neighbor}" + ("" if axis is None else f"_{axis}")
    return MFTerm(name, _init_values(init, ngroups), np.array(idx), np.array(coef))


def hopping_anisotropy(
    init: ArrayLike = 0.0, group: _Group = None, name: str = "t_d"
) -> MFTerm:
    r"""
    The difference :math:`t_d = t_x - t_y` of the nearest-neighbor hoppings along
    the two axes of a 2D lattice, as a shift of the bare one:
    :math:`t_x \to t_x + t_d / 2` on the bonds along axis 0 and
    :math:`t_y \to t_y - t_d / 2` on those along axis 1, so that :math:`t_x + t_y`
    stays at its bare value.

    `stripe_terms` with ``hopping="fixed_t"`` uses it, with the zero-mean
    modulation of :math:`t_x + t_y`, to keep the uniform hopping at its bare value.

    :param init: Initial values, a scalar or one value per group.
    :param group:
        The parameter of each bond, given by the label of its site ``i`` from which
        the bond points in the positive direction. See `chemical_potential`.
    """
    if check_lattice().ndim != 2:
        raise ValueError("`hopping_anisotropy` needs a 2D lattice.")
    tx, ty = hopping(init, 1, 0, group), hopping(init, 1, 1, group)
    return MFTerm(
        name,
        tx.init,
        np.concatenate([tx.h_idx, ty.h_idx]),
        np.concatenate([0.5 * tx.h_coef, -0.5 * ty.h_coef]),
    )


_hopping = hopping  # `stripe_terms` has an argument of this name


def _zero_mean_modes(W: int) -> np.ndarray:
    r"""The ``W - 1`` real Fourier modes of period ``W`` with zero mean, as orthonormal
    columns of shape ``(W, W - 1)``: :math:`\cos(2 \pi k r / W)` and
    :math:`\sin(2 \pi k r / W)` for :math:`k = 1, \dots, \lfloor W/2 \rfloor`, without
    the sine that vanishes at :math:`k = W / 2`."""
    r = np.arange(W)
    cols = []
    for k in range(1, W // 2 + 1):
        cols.append(np.cos(2 * np.pi * k * r / W))
        if 2 * k != W:
            cols.append(np.sin(2 * np.pi * k * r / W))
    V = np.array(cols, dtype=np.float64).reshape(-1, W).T
    return V / np.linalg.norm(V, axis=0)


def _zero_mean(
    terms: Sequence[MFTerm], W: int, name: str, scale: float = 1.0
) -> MFTerm:
    r"""The terms with one parameter per group :math:`r = 0, \dots, W - 1`, all
    driven by one profile of zero mean,
    :math:`\alpha(r) = \sum_k \gamma_k v_k(r)` on the modes :math:`v_k` of
    `_zero_mean_modes`, times ``scale``: the ``W - 1`` parameters
    :math:`\gamma_k`. The uniform part of the profile is left out. The initial
    values are those of the first term with their mean removed,
    :math:`\gamma = V^T \alpha_0`."""
    V = _zero_mean_modes(W)
    idx, coef = [], []
    for term in terms:
        if term.nparams != W:
            raise ValueError(
                f"A term with {W} parameters is needed, got {term.nparams}."
            )
        for (r, a, b), c in zip(term.h_idx, term.h_coef):
            for k in np.flatnonzero(np.abs(V[r]) > 1e-12):
                idx.append((k, a, b))
                coef.append(scale * V[r, k] * c)
    init = V.T @ np.asarray(terms[0].init, dtype=np.float64)
    return MFTerm(name, init, np.array(idx).reshape(-1, 3), np.array(coef))


def singlet_pairing(
    init: ArrayLike = 0.0,
    n_neighbor: int = 1,
    form: str = "d",
    group: _Group = None,
    name: str | None = None,
) -> MFTerm:
    r"""
    Singlet pairing
    :math:`\sum_{\langle ij \rangle} \Delta_{g(i)} f_{ij} (c_{i\uparrow}^\dagger c_{j\downarrow}^\dagger - c_{i\downarrow}^\dagger c_{j\uparrow}^\dagger + \mathrm{h.c.})`
    on the ``n_neighbor``'th neighbor bonds, or the on-site pairing
    :math:`\sum_i \Delta_{g(i)} (c_{i\uparrow}^\dagger c_{i\downarrow}^\dagger + \mathrm{h.c.})`
    for ``n_neighbor=0``.

    :param form:
        The form factor :math:`f_{ij}`: ``"s"`` for 1 on all bonds, ``"d"`` for
        :math:`d_{x^2-y^2}`, i.e. 1 on the bonds along axis 0 and -1 along axis 1.
    """
    lattice = check_lattice()
    N = lattice.Nsites
    labels, ngroups = _site_groups(group)
    if form not in ("s", "d"):
        raise ValueError("`form` should be 's' or 'd'.")
    idx, coef = [], []

    def add(p, up, dn, c):
        # Delta is antisymmetric: (1/2) sum_ab Delta_ab c_a^+ c_b^+
        idx.extend([(p, up, dn), (p, dn, up)])
        coef.extend([c, -c])

    if n_neighbor == 0:
        for i in range(N):
            add(labels[i], i, i + N, 1.0)
    else:
        for i, j, s, ax in _bonds(n_neighbor):
            f = 1.0
            if form == "d":
                if ax not in (0, 1):
                    raise ValueError("The d-wave form needs bonds along axis 0 or 1.")
                f = 1.0 if ax == 0 else -1.0
            add(labels[i], i, j + N, s * f)
            add(labels[i], j, i + N, s * f)
    if name is None:
        name = "pair0" if n_neighbor == 0 else f"{form}wave{n_neighbor}"
    term = MFTerm(name, _init_values(init, ngroups))
    term.d_idx, term.d_coef = np.array(idx), np.array(coef)
    return term


def stripe_terms(
    W: int,
    af: ArrayLike = 0.0,
    mu: ArrayLike = 0.0,
    axis: int = 0,
    hopping: str | None = "xy",
    tprime: ArrayLike | None = 0.0,
) -> list[MFTerm]:
    r"""
    The stripe parametrisation of Eq. (19) of the VAFQMC paper, with the parameters
    depending on the coordinate :math:`r_x` along ``axis`` only, all with period
    ``W``: the nearest-neighbor hoppings :math:`t_x(r_x), t_y(r_x)` (as shifts of the
    bare ones), the antiferromagnetic field
    :math:`\Delta_\mathrm{AF}(r_x) (-1)^{r_x + r_y}` with
    :math:`\Delta_\mathrm{AF}(r_x + W) = -\Delta_\mathrm{AF}(r_x)`, and the chemical
    potential :math:`\mu(r_x)`.

    At fixed particle number (a lattice with ``Nparticles``), a uniform chemical
    potential only adds a constant to the reference Hamiltonian and a constant
    factor to the projector, so it is left out: :math:`\mu(r_x)` is then a profile
    on the ``W - 1`` orthonormal real Fourier modes of period ``W`` and zero mean,
    ``W - 1`` parameters named ``mu``. A grand-canonical lattice
    keeps the ``W`` values of :math:`\mu(r_x)`.

    ``hopping="fixed_t"`` keeps the uniform nearest-neighbor hopping :math:`t` at its
    bare value, for a state that should not vary it: in a projector, :math:`t` sets
    the ratio of the kinetic part to the interaction, so leave it out only on
    purpose. The ``2 W - 1`` hopping parameters are then

    - the differences :math:`t_d(r_x) = t_x(r_x) - t_y(r_x)` (`hopping_anisotropy`),
      ``W`` parameters named ``t_d``;
    - the sums :math:`t_x(r_x) + t_y(r_x) = 2 t + s(r_x)`, with
      :math:`s(r_x) = \sum_k \beta_k v_k(r_x)` on the ``W - 1`` orthonormal real
      Fourier modes :math:`v_k` of period ``W`` and zero mean, ``W - 1`` parameters
      :math:`\beta_k` named ``t_s``.

    By default ``W`` more parameters are added: the next-nearest-neighbor hopping
    :math:`t'(r_x)` (a shift of the bare one) on the bonds from :math:`r_x` to
    :math:`r_x + 1` along ``axis``. The mirror that fixes the stripe maps the two
    diagonal bonds between the same two columns onto each other, so they share
    one parameter.

    :param af, mu:
        Initial values, scalars or arrays of shape ``(W,)``. At fixed particle
        number, the mean of ``mu`` is dropped.
    :param hopping:
        The nearest-neighbor hopping parameters: ``"xy"`` for the shifts
        :math:`t_x(r_x), t_y(r_x)` of Eq. (19) (``2 W``, named ``t_0`` and ``t_1``),
        ``"fixed_t"`` for :math:`t_d(r_x)` and :math:`\beta_k` with the uniform
        :math:`t` fixed (``2 W - 1``, 2D lattices only), or ``None`` for none.
    :param tprime:
        Initial values of :math:`t'(r_x)`, a scalar or an array of shape ``(W,)``.
        ``None`` leaves the term out, as in Eq. (19).
    """
    lattice = check_lattice()
    if lattice.shape[axis + 1] % (2 * W) != 0 and lattice.boundary[axis] != 0:
        raise ValueError(
            f"A stripe of width {W} needs an extent that is a multiple of {2 * W} "
            f"along axis {axis}, got {lattice.shape[axis + 1]}."
        )
    group = lambda xyz: xyz[axis + 1] % W
    domain = (-1.0) ** (lattice.xyz_from_index[:, axis + 1] // W)
    terms = [spin_field(af, group, "z", staggered=True, sign=domain, name="af")]
    mu_term = chemical_potential(mu, group)
    if lattice.Nparticles is None:
        terms.append(mu_term)
    elif W > 1:  # at fixed particle number, only the modulation of mu acts
        terms.append(_zero_mean([mu_term], W, "mu"))
    if hopping == "xy":
        for ax in range(lattice.ndim):
            terms.append(_hopping(0.0, 1, ax, group, name=f"t_{ax}"))
    elif hopping == "fixed_t":
        terms.append(hopping_anisotropy(0.0, group))
        if W > 1:
            t_x, t_y = (_hopping(0.0, 1, ax, group) for ax in (0, 1))
            terms.append(_zero_mean([t_x, t_y], W, "t_s", scale=0.5))
    elif hopping is not None:
        raise ValueError("`hopping` should be 'xy', 'fixed_t' or None.")
    if tprime is not None:
        terms.append(_stripe_hopping(tprime, 2, W, axis, "tprime"))
    return terms


def _stripe_hopping(init, n_neighbor: int, W: int, axis: int, name: str) -> MFTerm:
    """`hopping` with the parameter of a bond given by the coordinate along ``axis``
    (mod ``W``) of its end from which it points in the positive direction of
    ``axis``. `hopping` labels a bond by its end ``i`` from `_bonds`, which points
    in the positive direction of the first axis it moves along, so the diagonals of
    a stripe along axis 1 would get different labels."""
    lattice = check_lattice()
    N = lattice.Nsites
    r = lattice.xyz_from_index[:, axis + 1]
    extent = lattice.shape[axis + 1]
    idx, coef = [], []
    for i, j, s, _ in _bonds(n_neighbor):
        d = r[j] - r[i]
        if lattice.boundary[axis] != 0:
            d = (d + extent // 2) % extent - extent // 2
        p = r[i] % W if d >= 0 else r[j] % W
        for a, b in ((i, j), (j, i), (i + N, j + N), (j + N, i + N)):
            idx.append((p, a, b))
            coef.append(-s)
    return MFTerm(name, _init_values(init, W), np.array(idx), np.array(coef))


def uniform_terms(
    mu: float | None = 0.0,
    tprime: float | None = None,
    dwave: float | None = None,
    af: float | None = None,
    af_axis: str = "z",
) -> list[MFTerm]:
    r"""
    The translation-invariant parametrisation of Eq. (21) of the VAFQMC paper: a
    chemical potential, a next-nearest-neighbor hopping, a
    :math:`d_{x^2-y^2}` pairing on the nearest-neighbor bonds and a commensurate
    antiferromagnetic field. A term is left out if its initial value is ``None``.

    There is no nearest-neighbor hopping parameter: it sets the energy scale of a
    reference Hamiltonian. A projector gets it from ``hopping(0.0, 1, name="t")``,
    where it sets the ratio of the kinetic part to the interaction. At fixed
    particle number (a lattice with ``Nparticles``), the chemical potential has no
    effect and is left out.
    """
    terms = []
    if mu is not None and check_lattice().Nparticles is None:
        terms.append(chemical_potential(mu))
    if tprime is not None:
        terms.append(hopping(tprime, 2, name="tprime"))
    if dwave is not None:
        terms.append(singlet_pairing(dwave, 1, "d", name="dwave"))
    if af is not None:
        terms.append(spin_field(af, None, af_axis, staggered=True, name="af"))
    return terms


def site_field_terms(density: ArrayLike = 0.0, sz: ArrayLike = 0.0) -> list[MFTerm]:
    r"""
    Site-dependent charge and spin fields
    :math:`\sum_i \rho_i n_i + \sum_i m_i (n_{i\uparrow} - n_{i\downarrow})`, with
    two parameters per site.

    :param density, sz: Initial values, scalars or arrays of shape ``(Nsites,)``.
    """
    rho = _site_term("rho", "density", density, "site", None)
    return [rho, spin_field(sz, "site", "z", name="m")]


class MFHamiltonian(eqx.Module):
    """
    A mean-field Hamiltonian that is linear in its parameters. Build it with
    `mean_field`.

    The parameters may carry leading batch dimensions, ``alpha`` of shape
    ``(..., nparams)``, for a batch of Hamiltonians of the same form, e.g. the
    per-slice terms of the one-body factors of a `~quantax_extension.vafqmc.VAFQMC`
    (``per_slice_params``). The matrices then have the same leading dimensions.
    """

    #: The variational parameters, shape ``(..., nparams)``.
    alpha: jax.Array
    #: The name of the term of every parameter.
    names: tuple[str, ...] = eqx.field(static=True)
    #: Whether the Hamiltonian contains pairing terms.
    pairing: bool = eqx.field(static=True)
    #: Whether the Hamiltonian mixes the spin sectors, i.e. breaks the conservation
    #: of :math:`S_z` by spin-flip hoppings or equal-spin pairing.
    spin_mixing: bool = eqx.field(static=True)
    _h0: Frozen = eqx.field(static=True)
    _h_idx: Frozen = eqx.field(static=True)
    _h_coef: Frozen = eqx.field(static=True)
    _d_idx: Frozen = eqx.field(static=True)
    _d_coef: Frozen = eqx.field(static=True)

    @property
    def nmodes(self) -> int:
        """Number of fermionic modes."""
        return self._h0.shape[0]

    @property
    def nparams(self) -> int:
        """Number of parameters of one Hamiltonian, without batch dimensions."""
        return self.alpha.shape[-1]

    def get(self, name: str) -> jax.Array:
        """The parameters of the term ``name``, shape ``(..., nterm)``."""
        mask = np.array([n == name for n in self.names])
        if not mask.any():
            raise KeyError(f"No term named '{name}', available: {set(self.names)}.")
        return self.alpha[..., np.flatnonzero(mask)]

    def h(self) -> jax.Array:
        """The normal part :math:`h(\\alpha)`, a Hermitian matrix."""
        alpha = self.alpha
        h0 = self._h0.array(alpha.dtype)
        h = jnp.broadcast_to(h0, alpha.shape[:-1] + h0.shape)
        idx = self._h_idx.value
        if idx.shape[0] > 0:
            vals = alpha[..., idx[:, 0]] * self._h_coef.array(alpha.dtype)
            h = h.at[..., idx[:, 1], idx[:, 2]].add(vals)
        return h

    def delta(self) -> jax.Array | None:
        """The pairing part :math:`\\Delta(\\alpha)`, antisymmetric, or ``None``."""
        if not self.pairing:
            return None
        alpha = self.alpha
        M = self.nmodes
        idx = self._d_idx.value
        vals = alpha[..., idx[:, 0]] * self._d_coef.array(alpha.dtype)
        delta = jnp.zeros(alpha.shape[:-1] + (M, M), alpha.dtype)
        return delta.at[..., idx[:, 1], idx[:, 2]].add(vals)


def mean_field(
    base: np.ndarray | HubbardTerms | Operator,
    terms: Sequence[MFTerm] = (),
    dtype: DTypeLike = jnp.float64,
) -> MFHamiltonian:
    r"""
    Build :math:`H_\mathrm{MF}(\alpha) = h_0 + \sum_p \alpha_p T_p`.

    :param base:
        The fixed one-body part :math:`h_0`: a matrix of shape
        ``(2 Nsites, 2 Nsites)``, or a Hubbard Hamiltonian whose one-body part is
        used, so that :math:`H_\mathrm{MF}(\alpha = 0)` is the kinetic term.
    :param terms:
        The parametrised terms, e.g. from `stripe_terms` or `uniform_terms`.
    :param dtype: The data type of the parameters.
    """
    lattice = check_lattice()
    M = 2 * lattice.Nsites
    if isinstance(base, Operator):
        base = parse_hubbard(base)
    if isinstance(base, HubbardTerms):
        base = base.K
    h0 = np.array(base, dtype=np.float64)
    if h0.shape != (M, M):
        raise ValueError(f"The base matrix should have shape ({M}, {M}).")
    if not np.allclose(h0, h0.T):
        raise ValueError("The base matrix is not symmetric.")

    init, names = [], []
    h_idx, h_coef, d_idx, d_coef = [], [], [], []
    offset = 0
    for term in terms:
        init.append(term.init)
        names += [term.name] * term.nparams
        for idx, coef, idx_all, coef_all in (
            (term.h_idx, term.h_coef, h_idx, h_coef),
            (term.d_idx, term.d_coef, d_idx, d_coef),
        ):
            if len(idx) > 0:
                idx = np.array(idx, dtype=np.int64)
                idx[:, 0] += offset
                idx_all.append(idx)
                coef_all.append(np.asarray(coef, dtype=np.float64))
        offset += term.nparams

    cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)
    h_idx = cat(h_idx, (0, 3)).astype(np.int64)
    d_idx = cat(d_idx, (0, 3)).astype(np.int64)
    h_coef, d_coef = cat(h_coef, 0), cat(d_coef, 0)
    alpha = cat(init, 0)

    return _assemble(
        jnp.asarray(alpha, dtype=dtype), tuple(names), h0, h_idx, h_coef, d_idx, d_coef
    )


def _assemble(alpha, names, h0, h_idx, h_coef, d_idx, d_coef) -> MFHamiltonian:
    N = h0.shape[0] // 2
    up = lambda a: a < N
    mixing = bool(np.any(h0[:N, N:] != 0))
    mixing |= bool(np.any(up(h_idx[:, 1]) != up(h_idx[:, 2])))
    mixing |= bool(np.any(up(d_idx[:, 1]) == up(d_idx[:, 2])))
    return MFHamiltonian(
        alpha,
        names,
        d_idx.shape[0] > 0,
        mixing,
        Frozen(h0),
        Frozen(h_idx),
        Frozen(h_coef),
        Frozen(d_idx),
        Frozen(d_coef),
    )


def split_by_names(
    mf: MFHamiltonian, names: Sequence[str]
) -> tuple[MFHamiltonian, MFHamiltonian]:
    r"""
    Split :math:`H_\mathrm{MF}(\alpha) = h_0 + \sum_p \alpha_p T_p` into the sum of
    two mean-field Hamiltonians: the first with :math:`h_0` and the terms whose
    names are not in ``names``, the second with the terms in ``names`` on a zero
    base. The parameters keep their order within each part.
    """
    if mf.alpha.ndim != 1:
        raise ValueError("Only a mean-field Hamiltonian with 1D parameters is split.")
    mask = np.array([n in names for n in mf.names], dtype=bool)
    return _subset(mf, ~mask, True), _subset(mf, mask, False)


def _subset(mf: MFHamiltonian, keep: np.ndarray, base: bool) -> MFHamiltonian:
    """The parameters ``keep`` of ``mf`` with their terms, and its base ``h0`` if
    ``base``, else a zero base."""
    new_index = np.full(keep.size, -1, dtype=np.int64)
    new_index[keep] = np.arange(int(keep.sum()))

    def rows(idx, coef):
        idx, coef = idx.value, coef.value
        sel = keep[idx[:, 0]]
        out = idx[sel].copy()
        out[:, 0] = new_index[out[:, 0]]
        return out, coef[sel].copy()

    h_idx, h_coef = rows(mf._h_idx, mf._h_coef)
    d_idx, d_coef = rows(mf._d_idx, mf._d_coef)
    h0 = np.array(mf._h0.value) if base else np.zeros(mf._h0.shape)
    names = tuple(n for n, k in zip(mf.names, keep) if k)
    alpha = mf.alpha[np.flatnonzero(keep)]
    return _assemble(alpha, names, h0, h_idx, h_coef, d_idx, d_coef)
