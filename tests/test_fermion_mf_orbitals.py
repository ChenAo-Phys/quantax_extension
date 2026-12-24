"""
Tests of ``quantax_extension.fermion_mf.orbitals``: the plane-wave orbitals of a
lattice, the Fermi sea built from them and the default models of the determinant
states, which start from it.
"""

import numpy as np
import jax.numpy as jnp
import pytest
from quantax.sites import Sites, Lattice, Grid, Chain
from quantax.global_defs import PARTICLE_TYPE
from quantax_extension import fermion_mf as fmf


def _hopping(L):
    """Nearest-neighbour hopping matrix of a periodic chain, h_ij = -1."""
    h = np.zeros((L, L))
    i = np.arange(L)
    h[i, (i + 1) % L] = h[(i + 1) % L, i] = -1.0
    return h


def _orbital_energy(U, h):
    """Hopping energy tr(h rho) of the Slater determinant of the columns of U."""
    U = np.asarray(U)
    rho = U @ np.linalg.inv(U.conj().T @ U) @ U.conj().T
    return np.trace(h @ rho).real


# --------------------------------------------------------------------------- #
# lattice orbitals
# --------------------------------------------------------------------------- #
def _assert_sorted_eigenbasis(orbs, H):
    # an orthonormal basis of eigenvectors of H, in ascending energy
    N = H.shape[0]
    assert orbs.shape == (N, N)
    assert np.allclose(orbs.conj().T @ orbs, np.eye(N))
    E = orbs.conj().T @ H @ orbs
    assert np.allclose(E, np.diag(np.diag(E)))
    assert np.all(np.diff(np.real(np.diag(E))) > -1e-9)


def _signed_hopping(lattice):
    """Nearest-neighbor hopping -1, times -1 across an anti-periodic boundary."""
    N = lattice.Nsites
    H = np.zeros((N, N))
    neighbor, sign = lattice.get_neighbor(1, return_sign=True)
    i, j = neighbor.T
    H[i, j] = H[j, i] = -sign
    return H


# extent and boundary of grids of spinless fermions
_GRIDS = {
    "3x3": ([3, 3], 1),
    "4x4": ([4, 4], 1),
    "4x3": ([4, 3], 1),
    "5": ([5], 1),
    "4x4-apbc": ([4, 4], -1),
    "3x5-mixed": ([3, 5], (-1, 1)),
    "5-apbc": ([5], -1),
    "6-apbc": ([6], -1),
}


def _grid(case):
    extent, boundary = _GRIDS[case]
    return Grid(extent, boundary, PARTICLE_TYPE.spinless_fermion)


@pytest.mark.parametrize("use_real", [False, True])
@pytest.mark.parametrize("case", _GRIDS)
def test_orbitals_are_sorted_tight_binding_eigenstates(case, use_real):
    # nearest-neighbor tight-binding eigenstates in ascending energy, so the first
    # N orbitals are the free-fermion ground state; the momenta along an
    # anti-periodic axis are shifted by pi / L, also for real orbitals
    lattice = _grid(case)
    orbs = fmf.lattice_orbitals(use_real=use_real)
    if use_real:
        assert not np.iscomplexobj(orbs)
    _assert_sorted_eigenbasis(orbs, _signed_hopping(lattice))


def _momenta(orbs, lattice):
    """The momentum k.a of every plane wave along every axis, from its first site."""
    assert np.allclose(np.abs(orbs), 1 / np.sqrt(lattice.Nsites))
    step = [
        lattice.index_from_xyz[(0, *np.eye(lattice.ndim, dtype=int)[a])]
        for a in range(lattice.ndim)
    ]
    return np.angle(orbs[step] / orbs[0]).T


def _blocks(orbs, lattice):
    """
    The columns of every pair k, -k and of every k = -k, checked to be in the order
    of `lattice_orbitals`: pairs adjacent, k = -k last in its shell.
    """
    k = _momenta(orbs, lattice)
    E = np.real(np.diag(orbs.conj().T @ _signed_hopping(lattice) @ orbs))
    blocks, c = [], 0
    while c < len(k):
        if np.allclose(np.exp(2j * k[c]), 1):
            blocks.append([c])
            c += 1
        else:
            assert np.allclose(np.exp(1j * (k[c] + k[c + 1])), 1)
            # a pair after a k = -k of the same shell
            if blocks and len(blocks[-1]) == 1:
                assert not np.isclose(E[c], E[blocks[-1][0]])
            blocks.append([c, c + 1])
            c += 2
    return blocks


@pytest.mark.parametrize("case", _GRIDS)
def test_orbitals_pair_the_momenta(case):
    # Pairs k, -k are adjacent and the k = -k come last in their shell, so every
    # prefix that ends on a pair has zero total momentum. The real orbitals span the
    # same spaces.
    lattice = _grid(case)
    orbs = fmf.lattice_orbitals()
    real = fmf.lattice_orbitals(use_real=True)
    k = _momenta(orbs, lattice)
    for block in _blocks(orbs, lattice):
        P = orbs[:, block] @ orbs[:, block].conj().T
        assert np.allclose(real[:, block] @ real[:, block].T, P)
        if len(block) == 2:
            assert np.allclose(np.exp(1j * k[block].sum(0)), 1)


def test_orbitals_order_within_a_shell():
    # the order is fixed: the shell E = 0 of the 4x4 grid (columns 5 to 10) holds
    # the pairs of (pi/2, -pi/2) and (pi/2, pi/2), then (0, pi) and (pi, 0)
    lattice = _grid("4x4")
    k = _momenta(fmf.lattice_orbitals(), lattice)[5:11]
    expected = (
        np.pi / 4 * np.array([[2, -2], [-2, 2], [2, 2], [-2, -2], [0, 4], [4, 0]])
    )
    assert np.allclose(np.exp(1j * k), np.exp(1j * expected))


@pytest.mark.parametrize("use_real", [False, True])
def test_orbitals_block_diagonal_in_sublattice(use_real):
    # With two sites per cell, each orbital is a plane wave on one sublattice. The
    # sites are sublattice-major, so the orbitals are two equal diagonal blocks,
    # each the sorted tight-binding basis of the 4 x 3 periodic grid of cells.
    lattice = Lattice([4, 3], np.eye(2), [[0, 0], [0.5, 0.5]])
    n = lattice.ncells
    assert np.all(lattice.xyz_from_index[:n, 0] == 0)
    orbs = fmf.lattice_orbitals(use_real=use_real)
    assert orbs.shape == (2 * n, 2 * n)
    assert np.allclose(orbs[:n, n:], 0) and np.allclose(orbs[n:, :n], 0)
    assert np.allclose(orbs[n:, n:], orbs[:n, :n])
    cells = lattice.xyz_from_index[:n, 1:]
    d = (cells[:, None] - cells[None]) % lattice.shape[1:]
    d = np.minimum(d, lattice.shape[1:] - d)
    H = -(d.sum(-1) == 1).astype(float)  # hopping between neighboring cells
    _assert_sorted_eigenbasis(orbs[:n, :n], H)


def test_orbitals_need_a_lattice():
    Sites(4)
    with pytest.raises(RuntimeError):
        fmf.lattice_orbitals()


# --------------------------------------------------------------------------- #
# Fermi sea
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "Nparticles, Nup, Ndn",
    [((2, 1), 2, 1), (4, 2, 2), (3, 1, 2)],
    ids=["tuple", "int-even", "int-odd"],
)
def test_fermi_sea_spinful_shape_and_block_diagonal(Nparticles, Nup, Ndn):
    # For spinful systems the orbital matrix is block-diagonal in spin: the spin-up
    # rows carry no weight on the spin-down columns and vice versa. The int case
    # splits Ntotal as (Ntotal // 2, Ntotal - Ntotal // 2).
    # on a non-lattice Sites the spinless orbitals are random instead of a Fermi sea
    sites = Sites(4, particle_type=PARTICLE_TYPE.spinful_fermion, Nparticles=Nparticles)
    L = sites.Nsites
    U = np.asarray(fmf.fermi_sea(jnp.float32))
    assert U.dtype == np.float32
    assert U.shape == (sites.Nfmodes, sites.Ntotal) == (8, Nup + Ndn)
    # up rows (0:L) must be zero on the down columns (Nup:)
    assert np.abs(U[:L, Nup:]).max() == 0.0
    # down rows (L:) must be zero on the up columns (:Nup)
    assert np.abs(U[L:, :Nup]).max() == 0.0
    assert np.abs(U[:L, :Nup]).min() > 0 and np.abs(U[L:, Nup:]).min() > 0


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
def test_fermi_sea_takes_the_first_orbitals_of_each_spin(dtype):
    # spin up: the first Nup orbitals; spin down: the first Ndown orbitals with the
    # opposite momenta, so that a lone spin-up k meets the spin-down -k
    lattice = Grid([4, 4], 1, PARTICLE_TYPE.spinful_fermion, (6, 7))
    L = lattice.Nsites
    use_real = dtype == jnp.float64
    U = np.asarray(fmf.fermi_sea(dtype))
    assert np.allclose(U[:L, :6], fmf.lattice_orbitals(use_real)[:, :6])
    assert np.allclose(U[L:, 6:], fmf.lattice_orbitals(use_real).conj()[:, :7])


def test_fermi_sea_needs_fixed_particle_number():
    Chain(4, particle_type=PARTICLE_TYPE.spinless_fermion)
    with pytest.raises(ValueError, match="fixed amount of particles"):
        fmf.fermi_sea()


# spinful Nparticles or the number of spinless fermions
_FERMI_SEA_CASES = {"spinless": 3, "spinful": (3, 1)}


@pytest.mark.parametrize("default_state", [False, True], ids=["fermi_sea", "state"])
@pytest.mark.parametrize("case", _FERMI_SEA_CASES)
def test_fermi_sea_fills_the_lowest_orbitals(case, default_state):
    # `fermi_sea` holds the lowest tight-binding orbitals, and the default model of
    # GeneralDetState adds 10% noise to them, so the hopping energy is (close to)
    # the one of the exact Fermi sea. The 6-site chain is closed shell for 3 and 1
    # fermions (levels -2 | -1, -1 | 1, 1, 2): a wrong orbital choice costs >= 1
    # (>= 2 for 3 fermions), while the noise costs < 0.14 (60 seeds).
    Nparticles = _FERMI_SEA_CASES[case]
    L = 6
    h = _hopping(L)
    E0 = np.cumsum(np.linalg.eigvalsh(h))  # E0[n - 1]: Fermi sea of n fermions
    if isinstance(Nparticles, int):
        Chain(L, 1, PARTICLE_TYPE.spinless_fermion, Nparticles)
        hopping, E_sea = h, E0[2]
    else:
        # unequal populations tell the spin-up and spin-down orbitals apart
        Chain(L, 1, PARTICLE_TYPE.spinful_fermion, Nparticles)
        hopping, E_sea = np.kron(np.eye(2), h), E0[2] + E0[0]

    if default_state:
        model = fmf.GeneralDetState().model
        assert isinstance(model, fmf.GeneralDet)
        U = np.asarray(model.U_full)
        # the noise makes the orbitals generic
        assert np.abs(U).min() > 0
        margin = 0.5
    else:
        U = np.asarray(fmf.fermi_sea())
        margin = 1e-6
    assert U.dtype == np.float64
    # the lower bound is variational, up to the rounding of the orbitals
    assert E_sea - 1e-6 < _orbital_energy(U, hopping) < E_sea + margin


@pytest.mark.parametrize(
    "StateCls, Nparticles",
    [(fmf.RestrictedDetState, (3, 3)), (fmf.UnrestrictedDetState, (3, 1))],
    ids=["restricted", "unrestricted"],
)
def test_spin_resolved_states_start_from_the_fermi_sea(StateCls, Nparticles):
    # As above for the default models of the spin-resolved determinant states, whose
    # orbitals of each spin are the lowest ones with 10% noise.
    L = 6
    h = _hopping(L)
    E0 = np.cumsum(np.linalg.eigvalsh(h))  # E0[n - 1]: Fermi sea of n fermions
    Chain(L, 1, PARTICLE_TYPE.spinful_fermion, Nparticles)

    U = StateCls().model.U_full
    if StateCls is fmf.RestrictedDetState:
        blocks = [(U, E0[2])]
    else:
        # unequal populations tell the spin-up and spin-down orbitals apart
        blocks = [(U[0], E0[2]), (U[1], E0[0])]
    for orbitals, E_sea in blocks:
        assert orbitals.dtype == jnp.float64
        assert E_sea - 1e-6 < _orbital_energy(orbitals, h) < E_sea + 0.5


def test_spin_resolved_states_reject_unsupported_systems():
    # the default models are checked as explicit ones: RestrictedDet needs equal
    # populations
    Chain(4, 1, PARTICLE_TYPE.spinful_fermion, (2, 1))
    with pytest.raises(ValueError, match="equal number of spin-up and spin-down"):
        fmf.RestrictedDetState()
