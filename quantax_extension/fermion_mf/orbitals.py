"""
Plane-wave orbitals of a lattice and the Fermi sea built from them, migrated from
quantax (``Lattice.orbitals`` and the default orbitals of the mean-field models).

The models of quantax start from random parameters. The determinant states of this
package start from the Fermi sea instead, which is a better starting point for
Hartree-Fock; `fermi_sea` also provides it to the models of quantax, e.g.
``GeneralDet(U=fermi_sea())``. The paired states start from on-site singlets, see
``state.py``.
"""

from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.typing import DTypeLike
from quantax.global_defs import get_sites, get_lattice, get_subkeys, get_default_dtype
from quantax.sites import Lattice


def lattice_orbitals(
    use_real: bool = False,
) -> NDArray[np.floating | np.complexfloating]:
    r"""
    Get the single-particle orbitals of the lattice in momentum space, sorted by the
    tight-binding energy :math:`-2 \sum_a \cos(k \cdot a)` of the basis vectors
    :math:`a`.

    The momenta are :math:`k \cdot a = \pi m_a / L_a` with the extent :math:`L_a`
    of the axis, where :math:`m_a` is even, or odd along an axis with anti-periodic
    boundary conditions (a shift of :math:`\pi / L_a`). An axis with open boundary
    conditions takes the momenta of a periodic one.

    The order is deterministic. Within a shell of degenerate energies, the momenta
    :math:`k` and :math:`-k` of a pair are adjacent, :math:`k` first, with the pairs
    in the lexicographic order of :math:`m \in (-L, L]` of their :math:`k`, the one
    whose first component not equal to 0 or :math:`L_a` is positive. The momenta
    with :math:`k \equiv -k`, e.g. :math:`k = 0` or :math:`\pi`, come last in their
    shell. Filling a shell pair by pair thus gives zero total momentum.

    :param use_real:
        Whether to return real-valued orbitals: :math:`\cos(k \cdot r)` and
        :math:`\sin(k \cdot r)` in place of the pair :math:`k, -k`, and
        :math:`\cos(k \cdot r)` for :math:`k \equiv -k`.

    :return:
        Orbital :math:`\phi_{i\alpha}` of shape (Nsites, Nsites), where i represents
        different sites and :math:`\alpha` represents different k-orbitals. For
        lattices with multiple sites per unit cell, the orbitals are block-diagonal
        in the sublattice, i.e. each k-orbital is a plane wave localized on one
        sublattice.
    """
    lattice = get_lattice()
    L = np.asarray(lattice.shape[1:])
    ncells = lattice.ncells

    # the cell grid; the first ``ncells`` sites are sublattice 0 and run over all cells
    x = lattice.xyz_from_index[:ncells, 1:]
    # momenta pi m / L, with m in (-L, L]
    m = 2 * x + (lattice.boundary == -1)
    m = np.where(m > L, m - 2 * L, m)
    self_paired = np.all((m == 0) | (m == L), axis=1)
    # keep one k of each pair, the one whose first component not in {0, L} is positive
    nontrivial = (m != 0) & (m != L)
    first = np.argmax(nontrivial, axis=1)
    positive = m[np.arange(ncells), first] > 0
    m = m[self_paired | positive]
    self_paired = self_paired[self_paired | positive]

    # shells of the tight-binding energy, up to rounding
    E0 = -2 * np.sum(np.cos(np.pi * m / L), axis=1)
    order = np.argsort(E0, kind="stable")
    shell = np.empty_like(order)
    shell[order] = np.cumsum(np.diff(E0[order], prepend=E0[order[0]]) > 1e-10)
    # lexsort sorts by the last key first
    keys = [m[:, a] for a in reversed(range(m.shape[1]))] + [self_paired, shell]
    order = np.lexsort(keys)
    m, self_paired = m[order], self_paired[order]

    # phases k.r on the cell grid, reduced exactly before the division
    kr = np.pi * np.sum((m[:, None] * x[None]) % (2 * L) / L, axis=-1).T
    columns = []
    for c, sp in enumerate(self_paired):
        if sp:
            # a real plane wave of +-1
            columns.append(np.cos(kr[:, c]) / np.sqrt(ncells))
        elif use_real:
            columns.append(np.cos(kr[:, c]) * np.sqrt(2 / ncells))
            columns.append(np.sin(kr[:, c]) * np.sqrt(2 / ncells))
        else:
            columns.append(np.exp(1j * kr[:, c]) / np.sqrt(ncells))
            columns.append(np.exp(-1j * kr[:, c]) / np.sqrt(ncells))
    orbs = np.stack(columns, axis=1)
    if not use_real:
        # complex also when every k is self-paired
        orbs = orbs.astype(np.complex128)

    # tile block-diagonally over the sublattices; a no-op when there is one site
    return np.kron(np.eye(lattice.shape[0]), orbs)


def _spinless_orbitals(out_dtype: DTypeLike) -> jax.Array:
    """
    The orbitals of one spin, of shape (Nsites, Nsites): `lattice_orbitals` on a
    lattice, real unless ``out_dtype`` is complex, and random orbitals otherwise.
    """
    sites = get_sites()
    if isinstance(sites, Lattice):
        use_real = not jnp.issubdtype(out_dtype, jnp.complexfloating)
        return jnp.asarray(lattice_orbitals(use_real), dtype=out_dtype)
    N = sites.Nsites
    return jr.normal(get_subkeys(), (N, N), out_dtype) / jnp.sqrt(N)


def _spin_numbers() -> tuple[int, int]:
    """
    The numbers (Nup, Ndown) of spin-up and spin-down fermions of a system with a
    fixed number of particles, see `fermi_sea`.
    """
    Nparticles = get_sites().Nparticles
    assert Nparticles is not None
    if isinstance(Nparticles, int):
        Nup = Nparticles // 2
        return Nup, Nparticles - Nup
    Nup, Ndn = Nparticles
    return Nup, Ndn


def fermi_sea(out_dtype: DTypeLike | None = None) -> jax.Array:
    """
    The orbital matrix U of the Fermi sea, of shape (Nfmodes, Ntotal) as in
    `~quantax.model.GeneralDet`: the lowest `lattice_orbitals`. For spinful systems
    the orbitals are block-diagonal in spin: the first Nup columns hold the lowest
    orbitals of the spin-up fermions, and the next Ndown columns their complex
    conjugates for the spin-down fermions. The momenta of the two spins are thus
    opposite, so that a lone spin-up k meets the spin-down -k. A total particle
    number N is split into N // 2 spin-up and N - N // 2 spin-down fermions.

    :param out_dtype:
        The data type of the orbitals, by default the default dtype of quantax. The
        orbitals are plane waves if it is complex, and cosines and sines otherwise.
    """
    if out_dtype is None:
        out_dtype = get_default_dtype()
    sites = get_sites()
    if sites.Ntotal is None:
        raise ValueError("Determinant should have a fixed amount of particles.")
    if not sites.is_spinful:
        return _spinless_orbitals(out_dtype)[:, : sites.Ntotal]

    Nup, Ndn = _spin_numbers()
    U = _spinless_orbitals(out_dtype)
    Uup = U[:, :Nup]
    Udn = U.conj()[:, :Ndn]
    zeros_up = jnp.zeros((Uup.shape[0], Udn.shape[1]), dtype=Uup.dtype)
    zeros_dn = jnp.zeros((Udn.shape[0], Uup.shape[1]), dtype=Uup.dtype)
    return jnp.block([[Uup, zeros_up], [zeros_dn, Udn]])
