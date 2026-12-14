from __future__ import annotations
from dataclasses import dataclass
import numpy as np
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
        raise NotImplementedError(f"Complex {what} is not supported, got {J}.")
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
