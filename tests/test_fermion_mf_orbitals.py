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


@pytest.mark.parametrize("use_real", [False, True])
@pytest.mark.parametrize("extent", [[3, 3], [4, 4], [4, 3], [5]])
def test_orbitals_are_sorted_tight_binding_eigenstates(extent, use_real):
    # nearest-neighbor tight-binding eigenstates in ascending energy, so the first
    # N orbitals are the free-fermion ground state
    lattice = Grid(extent)
    N = lattice.Nsites
    orbs = fmf.lattice_orbitals(use_real=use_real)
    if use_real:
        assert not np.iscomplexobj(orbs)
    H = np.zeros((N, N))
    i, j = lattice.get_neighbor(1).T
    H[i, j] = H[j, i] = -1.0
    _assert_sorted_eigenbasis(orbs, H)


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
