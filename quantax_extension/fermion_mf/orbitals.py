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
    :math:`a`. The momenta are those of a periodic lattice, whatever its boundary
    conditions.

    :param use_real:
        Whether to return real-valued orbitals.

    :return:
        Orbital :math:`\phi_{i\alpha}` of shape (Nsites, Nsites), where i represents
        different sites and :math:`\alpha` represents different k-orbitals. For
        lattices with multiple sites per unit cell, the orbitals are block-diagonal
        in the sublattice, i.e. each k-orbital is a plane wave localized on one
        sublattice.
    """
    lattice = get_lattice()
    shape = np.asarray(lattice.shape[1:])
    ncells = lattice.ncells

    # k-points in the first Brillouin zone, one per unit cell. The first ``ncells``
    # sites are sublattice 0 and run over all cells, so their xyz are the cell grid.
    kpts = lattice.xyz_from_index[:ncells, 1:]
    k = (kpts / shape[None]) @ lattice.reciprocal_vectors
    if use_real:
        # Keep one k of each {k, -k} pair (the smaller flat index); self-paired
        # points are kept once. Works for even and odd extents alike.
        flat = np.ravel_multi_index(kpts.T, shape)
        neg_flat = np.ravel_multi_index(((-kpts) % shape).T, shape)
        k = k[flat <= neg_flat]

    ka = np.einsum("ni,mi->nm", k, lattice.basis_vectors)
    E0 = -2 * np.sum(np.cos(ka), axis=1)  # tight-binding energy
    k = k[np.argsort(E0)]

    # plane waves on a single sublattice (the first ``ncells`` sites)
    kr = np.einsum("ki,ni->nk", k, lattice.coord[:ncells])
    if use_real:
        orbs1 = np.cos(kr) * np.sqrt(2 / ncells)
        orbs2 = np.sin(kr) * np.sqrt(2 / ncells)
        orbs = np.stack([orbs1, orbs2], axis=2).reshape(ncells, -1)
        all_zero = np.all(np.isclose(orbs, 0.0), axis=0)
        orbs[:, np.flatnonzero(all_zero) - 1] /= np.sqrt(2)
        orbs = orbs[:, ~all_zero]
    else:
        orbs = np.exp(1j * kr) / np.sqrt(ncells)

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
    return jr.normal(get_subkeys(), (sites.Nsites, sites.Nsites), out_dtype)


def _spin_fermi_sea(out_dtype: DTypeLike) -> tuple[jax.Array, jax.Array]:
    """
    The lowest orbitals of the spin-up and spin-down fermions of a spinful system, of
    shapes (Nsites, Nup) and (Nsites, Ndown). A total particle number N is split into
    N // 2 spin-up and N - N // 2 spin-down particles.
    """
    Nparticles = get_sites().Nparticles
    if Nparticles is None:
        raise ValueError("Determinant should have a fixed amount of particles.")
    if isinstance(Nparticles, int):
        Nup = Nparticles // 2
        Ndn = Nparticles - Nup
    else:
        Nup, Ndn = Nparticles
    U = _spinless_orbitals(out_dtype)
    return U[:, :Nup], U[:, :Ndn]


def fermi_sea(out_dtype: DTypeLike | None = None) -> jax.Array:
    """
    The orbital matrix U of the Fermi sea, of shape (Nfmodes, Ntotal) as in
    `~quantax.model.GeneralDet`: the lowest `lattice_orbitals`. For spinful systems
    the orbitals are block-diagonal in spin, with the spin-up columns followed by the
    spin-down ones; a total particle number N is split into N // 2 spin-up and
    N - N // 2 spin-down particles.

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

    Uup, Udn = _spin_fermi_sea(out_dtype)
    zeros_up = jnp.zeros((Uup.shape[0], Udn.shape[1]), dtype=Uup.dtype)
    zeros_dn = jnp.zeros((Udn.shape[0], Uup.shape[1]), dtype=Uup.dtype)
    return jnp.block([[Uup, zeros_up], [zeros_dn, Udn]])
