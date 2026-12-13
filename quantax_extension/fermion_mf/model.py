"""
Spin-resolved determinant models, migrated from ``quantax.model.fermion_mf``.

The general determinant and the paired models stay in quantax:
`~quantax.model.GeneralDet`, `~quantax.model.GeneralPf` and
`~quantax.model.SingletPair`.
"""

from __future__ import annotations
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.typing import DTypeLike
import equinox as eqx
import fermix
from quantax.global_defs import get_sites, get_subkeys
from quantax.nn import fermion_idx, fermion_inverse_sign
from quantax.utils import LogArray
from quantax.model.fermion_mf import _check_dtype, _init_spinless_orbs, _to_comp_mat


class RestrictedDet(eqx.Module):
    r"""
    Restricted determinant wavefunction
    :math:`\psi(n) = \mathrm{det}(n_\uparrow \star U) \mathrm{det}(n_\downarrow \star U)`.
    Only works for spinful systems with equal number of spin-up and spin-down particles.
    """

    U: jax.Array
    dtype: DTypeLike
    out_dtype: DTypeLike
    holomorphic: bool

    def __init__(
        self,
        U: jax.Array | None = None,
        dtype: DTypeLike | None = None,
        out_dtype: DTypeLike | None = None,
    ):
        """
        Initialize the RestrictedDet model.

        :param U:
            The orbital matrix. If None, it will be initialized as a Fermi sea.

        :param dtype:
            The data type for orbital parameters.

        :param out_dtype:
            The data type for computations and outputs. When dtype is real and out_dtype is complex,
            U stores the real and imaginary parts using real numbers.
        """
        sites = get_sites()
        if not sites.is_spinful:
            raise ValueError("RestrictedDet only works for spinful systems.")

        Nparticles = sites.Nparticles
        if (not isinstance(Nparticles, tuple)) or Nparticles[0] != Nparticles[1]:
            raise ValueError(
                "RestrictedDet only works for equal number of spin-up and spin-down "
                f"particles. Got Nparticles={Nparticles}."
            )
        Nup = Nparticles[0]

        self.dtype, self.out_dtype, self.holomorphic, real_to_cpl = _check_dtype(
            U, dtype, out_dtype
        )

        if U is None:
            U = _init_spinless_orbs(self.out_dtype)[:, :Nup]
            U += jr.normal(get_subkeys(), U.shape, U.dtype) * jnp.std(U) * 0.1
        else:
            shape = (sites.Nsites, Nup)
            if U.shape != shape:
                raise ValueError(f"Expected U to have shape {shape}, but got {U.shape}")

        if real_to_cpl:
            U = jnp.stack([jnp.real(U), jnp.imag(U)], axis=0)
        self.U = U.astype(self.dtype)

    @property
    def U_full(self) -> jax.Array:
        """
        Returns the full orbital matrix U.
        """
        return _to_comp_mat(self.U, self.out_dtype)

    def __call__(self, s: jax.Array) -> LogArray:
        """
        Evaluate the wavefunction on given input configurations.
        """
        idx_up, idx_dn = fermion_idx(s, separate_spins=True)
        U_full = self.U_full
        sign_up, logabs_up = fermix.slogdet(U_full[idx_up, :])
        sign_dn, logabs_dn = fermix.slogdet(U_full[idx_dn, :])
        psi = LogArray(sign_up, logabs_up) * LogArray(sign_dn, logabs_dn)
        return psi * fermion_inverse_sign(s)


class UnrestrictedDet(eqx.Module):
    r"""
    Unrestricted determinant wavefunction
    :math:`\psi(n) = \mathrm{det}(n_\uparrow \star U_\uparrow)
    \mathrm{det}(n_\downarrow \star U_\downarrow)`.
    Only works for spinful systems with specified number of spin-up and spin-down particles
    """

    U: tuple[jax.Array, jax.Array]
    dtype: DTypeLike
    out_dtype: DTypeLike
    holomorphic: bool

    def __init__(
        self,
        U: tuple[jax.Array, jax.Array] | None = None,
        dtype: DTypeLike | None = None,
        out_dtype: DTypeLike | None = None,
    ):
        """
        Initialize the UnrestrictedDet model.

        :param U:
            A tuple ``(Uup, Udn)`` of the spin-up and spin-down orbital matrices.
            If None, both are initialized as a Fermi sea.

        :param dtype:
            The data type for orbital parameters. By default the one of ``Uup``.

        :param out_dtype:
            The data type for computations and outputs. When dtype is real and out_dtype is complex,
            U stores the real and imaginary parts using real numbers.
        """
        sites = get_sites()
        if not sites.is_spinful:
            raise ValueError("UnrestrictedDet only works for spinful systems.")

        if not isinstance(sites.Nparticles, tuple):
            raise ValueError(
                "UnrestrictedDet requires specified spin-up and spin-down particle numbers."
            )
        Nup, Ndn = sites.Nparticles

        self.dtype, self.out_dtype, self.holomorphic, real_to_cpl = _check_dtype(
            None if U is None else U[0], dtype, out_dtype
        )

        shape_up = (sites.Nsites, Nup)
        shape_dn = (sites.Nsites, Ndn)
        if U is None:
            U0 = _init_spinless_orbs(self.out_dtype)
            Uup = U0[:, :Nup]
            Udn = U0[:, :Ndn]
            Uup += jr.normal(get_subkeys(), Uup.shape, Uup.dtype) * jnp.std(Uup) * 0.1
            Udn += jr.normal(get_subkeys(), Udn.shape, Udn.dtype) * jnp.std(Udn) * 0.1
        else:
            Uup, Udn = U
            if Uup.shape != shape_up:
                raise ValueError(f"Expected Uup shape {shape_up}, but got {Uup.shape}")
            if Udn.shape != shape_dn:
                raise ValueError(f"Expected Udn shape {shape_dn}, but got {Udn.shape}")

        if real_to_cpl:
            Uup = jnp.stack([jnp.real(Uup), jnp.imag(Uup)], axis=0)
            Udn = jnp.stack([jnp.real(Udn), jnp.imag(Udn)], axis=0)
        Uup = Uup.astype(self.dtype)
        Udn = Udn.astype(self.dtype)
        self.U = (Uup, Udn)

    @property
    def U_full(self) -> tuple[jax.Array, jax.Array]:
        """
        Returns the full orbital matrices ``(Uup, Udn)``.
        """
        Uup = _to_comp_mat(self.U[0], self.out_dtype)
        Udn = _to_comp_mat(self.U[1], self.out_dtype)
        return Uup, Udn

    def __call__(self, s: jax.Array) -> LogArray:
        """
        Evaluate the wavefunction on given input configurations.
        """
        idx_up, idx_dn = fermion_idx(s, separate_spins=True)
        Uup, Udn = self.U_full
        sign_up, logabs_up = fermix.slogdet(Uup[idx_up, :])
        sign_dn, logabs_dn = fermix.slogdet(Udn[idx_dn, :])
        psi = LogArray(sign_up, logabs_up) * LogArray(sign_dn, logabs_dn)
        return psi * fermion_inverse_sign(s)
