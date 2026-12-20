from __future__ import annotations
from dataclasses import dataclass
import itertools
import numpy as np
import jax
import jax.numpy as jnp
from quantax.global_defs import PARTICLE_TYPE, get_sites
from quantax.operator import Operator
from quantax.sites import Lattice
from ..fermion_mf.wick import WickTerms


def check_lattice() -> Lattice:
    """
    Return the lattice of the current program, and raise an error unless it is a
    lattice of spinful fermions with double occupancy.
    """
    sites = get_sites()
    if not isinstance(sites, Lattice):
        raise ValueError("VAFQMC requires a `quantax.sites.Lattice`.")
    if sites.particle_type != PARTICLE_TYPE.spinful_fermion:
        raise ValueError(
            "VAFQMC is only implemented for spinful fermions, got particle type "
            f"{sites.particle_type.name}."
        )
    if not sites.double_occ:
        raise ValueError("VAFQMC requires a lattice that allows double occupancy.")
    return sites


@dataclass(frozen=True, eq=False)
class HubbardTerms:
    r"""
    The Hubbard Hamiltonian
    :math:`H = \sum_{ab} K_{ab} c_a^\dagger c_b + \sum_i U_i n_{i\uparrow} n_{i\downarrow} + \mathrm{const}`
    split into its one-body matrix and on-site repulsion. The mode ``a = i`` is the
    spin-up mode of site ``i`` and ``a = i + Nsites`` the spin-down one.
    """

    #: The one-body matrix of shape ``(2 Nsites, 2 Nsites)``, real symmetric.
    K: np.ndarray
    #: The on-site repulsion of every site, shape ``(Nsites,)``.
    U: np.ndarray
    #: The constant energy shift.
    const: float


def _real(J: complex, what: str) -> float:
    J = complex(J)
    if abs(J.imag) > 1e-12 * max(1.0, abs(J.real)):
        hint = ""
        if what == "hopping":
            # how quantax writes twisted boundary conditions
            hint = (
                " For twisted boundary conditions, give the Hamiltonian without "
                "twist and pass the angles as `twist` of `VAFQMC`."
            )
        raise NotImplementedError(f"Complex {what} is not supported, got {J}.{hint}")
    return J.real


def parse_hubbard(hamiltonian: Operator) -> HubbardTerms:
    """
    Decompose a Hubbard Hamiltonian given as a `quantax.operator.Operator`, e.g.
    by `quantax.operator.Hubbard`, into its one-body matrix and on-site repulsion.

    The one-body part may contain arbitrary real hoppings and potentials. The
    interaction has to be the repulsive on-site Hubbard term
    :math:`U n_{i\\uparrow} n_{i\\downarrow}` with :math:`U > 0` on every site.
    Everything else raises an error.
    """
    sites = check_lattice()
    if not isinstance(hamiltonian, Operator):
        raise TypeError("The Hamiltonian must be a `quantax.operator.Operator`.")

    N = sites.Nsites
    M = 2 * N
    K = np.zeros((M, M), dtype=np.float64)
    U = np.zeros(N, dtype=np.float64)
    const = 0.0

    for term in hamiltonian.op_list:
        opstr = term.opstr
        for J, inds in zip(term.strength, term.indices):
            inds = [int(i) for i in inds]
            if opstr == "+-":
                K[inds[0], inds[1]] += _real(J, "hopping")
            elif opstr == "-+":
                # c_a c_b^+ = delta_ab - c_b^+ c_a
                K[inds[1], inds[0]] -= _real(J, "hopping")
                if inds[0] == inds[1]:
                    const += _real(J, "hopping")
            elif opstr == "n":
                K[inds[0], inds[0]] += _real(J, "potential")
            elif opstr == "nn":
                a, b = sorted(inds)
                if a == b:
                    K[a, a] += _real(J, "potential")  # n^2 = n
                elif b == a + N:
                    U[a] += _real(J, "interaction")
                else:
                    raise NotImplementedError(
                        "Only the on-site Hubbard interaction n_up n_down is "
                        f"supported, got a density-density term on modes {inds}."
                    )
            elif opstr == "" or set(opstr) == {"I"}:
                const += _real(J, "constant")
            else:
                raise NotImplementedError(
                    f"Operator string '{opstr}' is not part of a Hubbard Hamiltonian. "
                    "VAFQMC only supports hoppings, potentials and the on-site "
                    "interaction."
                )

    if not np.allclose(K, K.T, atol=1e-12):
        raise ValueError("The one-body part of the Hamiltonian is not Hermitian.")
    K = (K + K.T) / 2
    if np.any(U <= 0):
        raise NotImplementedError(
            "VAFQMC requires the repulsive Hubbard interaction U > 0 on every site, "
            f"got U in [{U.min()}, {U.max()}]."
        )
    return HubbardTerms(K, U, const)


def site_cells() -> tuple[np.ndarray, np.ndarray]:
    r"""
    The displacements between the sites of the lattice that define the phases of
    twisted boundary conditions, see `twist_phases`.

    :return:
        cells
            For every pair of sites ``(i, j)``, the displacement from ``i`` to the
            nearest periodic image of ``j`` in units of the basis vectors, an
            integer array of shape ``(Nsites, Nsites, ndim)`` with
            ``cells[j, i] = -cells[i, j]``. Open axes have no images.

        ambiguous
            Whether a pair has several nearest images that differ along an axis, a
            boolean array of the same shape. The phase of a twist along that axis
            is then not defined for the pair, e.g. for neighbors along an axis of
            two cells.
    """
    lattice = check_lattice()
    extent = np.asarray(lattice.shape[1:])
    periodic = np.asarray(lattice.boundary) != 0
    supercell = extent[:, None] * lattice.basis_vectors
    xyz = lattice.xyz_from_index[:, 1:]
    cells0 = xyz[None, :, :] - xyz[:, None, :]
    disp = lattice.coord[None, :, :] - lattice.coord[:, None, :]

    # A box of shifts n that contains the nearest image w = disp + n @ supercell of
    # every pair: in supercell coordinates c = w @ inv, |c_i| <= |w| |inv[:, i]|,
    # and |w| is at most the length of the image with rounded coordinates.
    inv = np.linalg.inv(supercell)
    c0 = disp @ inv
    rounded = (c0 - np.where(periodic, np.round(c0), 0)) @ supercell
    length = np.linalg.norm(rounded, axis=-1, keepdims=True)
    nmax = np.abs(c0) + length * np.linalg.norm(inv, axis=0)
    nmax = nmax.reshape(-1, lattice.ndim).max(axis=0)
    nmax = np.where(periodic, np.floor(nmax + 1e-6), 0).astype(np.int64)
    shifts = np.array(list(itertools.product(*[range(-n, n + 1) for n in nmax])))

    dist = np.stack([np.linalg.norm(disp + n @ supercell, axis=-1) for n in shifts])
    nearest = dist <= np.min(dist, axis=0) * (1 + 1e-6) + 1e-12  # (nshifts, N, N)
    first = np.argmax(nearest, axis=0)
    cells = cells0 + (shifts * extent)[first]
    # shifts of the other nearest images against the first one, per axis
    differs = shifts[:, None, None, :] != shifts[first][None]
    ambiguous = np.any(nearest[..., None] & differs, axis=0)
    # the same image for (i, j) and (j, i), also for the ambiguous pairs
    i, j = np.triu_indices(lattice.Nsites, 1)
    cells[j, i] = -cells[i, j]
    return cells.astype(np.int64), ambiguous


def twist_phases(
    cells: np.ndarray, extent: np.ndarray, twist: jax.Array
) -> tuple[jax.Array, jax.Array]:
    r"""
    The phases that twisted boundary conditions multiply onto the one-body
    matrices, in the convention of the complex hoppings of
    `quantax.operator.Hubbard`: the lattice stays periodic and the twist is spread
    over the bonds, so that the translations remain symmetries. A spin-up fermion
    taken once around the axis :math:`a` picks up :math:`e^{i \theta_a}`, and a
    spin-down fermion its conjugate.

    With :math:`p_{ij} = e^{i \sum_a \theta_a d_{ij,a} / L_a}` for the displacement
    :math:`d_{ij}` of ``cells`` and the extent :math:`L`, an operator of charge
    :math:`q` under the twist gets the phase :math:`p_{ij}^q`: the hoppings
    :math:`c_{i\uparrow}^\dagger c_{j\uparrow}` and the opposite-spin pairs
    :math:`c_{i\uparrow}^\dagger c_{j\downarrow}^\dagger` get :math:`p_{ij}`, the
    hoppings :math:`c_{i\downarrow}^\dagger c_{j\downarrow}` and the pairs
    :math:`c_{i\downarrow}^\dagger c_{j\uparrow}^\dagger` get :math:`p_{ij}^*`, and
    the spin-flip hoppings and equal-spin pairs get none. A term that only
    depends on the displacement in the periodic lattice therefore still does.

    :param cells: The displacements of `site_cells`, shape ``(Nsites, Nsites, ndim)``.
    :param extent: The number of cells along every axis.
    :param twist: The twist angles :math:`\theta`, shape ``(ndim,)``.
    :return:
        ``(P_h, P_delta)`` of shape ``(2 Nsites, 2 Nsites)``, to be multiplied
        elementwise onto the normal part :math:`h` and the pairing part
        :math:`\Delta` of a quadratic Hamiltonian.
    """
    k = twist / jnp.asarray(extent, twist.dtype)
    p = jnp.exp(1j * (jnp.asarray(cells, twist.dtype) @ k))
    one = jnp.ones_like(p)
    Ph = jnp.block([[p, one], [one, p.conj()]])
    Pd = jnp.block([[one, p], [p.conj(), one]])
    return Ph, Pd


def hubbard_wick_terms(K: np.ndarray, U: np.ndarray) -> tuple[WickTerms, ...]:
    r"""
    The Wick strings of
    :math:`\sum_{ab} K_{ab} c_a^\dagger c_b + \sum_i U_i n_{i\uparrow} n_{i\downarrow}`,
    to be contracted by `~quantax_extension.fermion_mf.wick_expectation`.
    """
    M = K.shape[0]
    N = M // 2
    a, b = np.nonzero(K)
    hop = WickTerms(K[a, b], np.stack([M + a, b], axis=1).astype(np.int32))
    i = np.arange(N)
    idx = np.stack([M + i, i, M + N + i, N + i], axis=1).astype(np.int32)
    return (hop, WickTerms(np.asarray(U, dtype=np.float64), idx))
