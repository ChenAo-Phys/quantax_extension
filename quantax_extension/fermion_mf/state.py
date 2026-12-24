r"""
Fermionic mean-field states, migrated from ``quantax.state.fermion_mf``.

The energy of a mean-field state is computed exactly by Wick's theorem from its
one-body density matrices, so the states are optimized by exact gradients
(Hartree-Fock for determinants, Hartree-Fock-Bogoliubov for paired states) instead of
Monte Carlo sampling. They are also `~quantax.state.Variational` states of their
models, and can serve as the starting point of a variational Monte Carlo run.
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Any, BinaryIO, Callable
from jax.typing import ArrayLike
from pathlib import Path
import jax
import jax.numpy as jnp
import jax.flatten_util as jfu
import jax.random as jr
import equinox as eqx
from quantax.global_defs import get_sites, get_subkeys, get_default_dtype
from quantax.state import Variational
from quantax.model import (
    GeneralDet,
    RestrictedDet,
    UnrestrictedDet,
    GeneralPf,
    BCS,
)
from .orbitals import fermi_sea, _spin_numbers
from .wick import WickTerms, contraction_matrix, wick_expectation, wick_terms

if TYPE_CHECKING:
    from quantax.operator import Operator


def _add_noise(x: jax.Array) -> jax.Array:
    """Adds 10% noise to the default parameters, to break their symmetries."""
    return x + jr.normal(get_subkeys(), x.shape, x.dtype) * jnp.std(x) * 0.1


class MeanFieldFermionState(Variational):
    """Base class for fermionic mean-field states"""

    def __init__(
        self,
        model: Any = None,
        param_file: str | Path | BinaryIO | None = None,
        max_parallel: int | tuple[int, int] | None = None,
        use_ref: bool = True,
    ):
        model = self._check_model(model)
        super().__init__(model, param_file, max_parallel=max_parallel, use_ref=use_ref)
        self._energy = None

        def loss_model(model, terms):
            return self._expectation_from_model(model, terms).real

        self._val_grad_model = eqx.filter_jit(eqx.filter_value_and_grad(loss_model))

    def _check_model(self, model: Any) -> eqx.Module:
        """Check the input model and initialize if None"""
        if model is None:
            raise NotImplementedError
        return model

    @classmethod
    def is_paired(cls) -> bool:
        """Whether the state is a paired state (pfaffian) or not (determinant), default to False"""
        return False

    @property
    def energy(self) -> ArrayLike | None:
        """The energy in the previous optimization step."""
        return self._energy

    @classmethod
    @eqx.filter_jit
    def rho_from_model(cls, model: Any) -> jax.Array | tuple[jax.Array, jax.Array]:
        r"""
        Get the one-body density matrix $\rho_{ij} = \left< c_i^\dagger c_j \right>$
        from the mean-field parameters. If the state is paired, return a tuple of
        $\rho = \left< c_i^\dagger c_j \right>$ and $\kappa = \left< c_i^\dagger c_j^\dagger \right>$.

        :param model:
            The mean-field model.

        :return:
            One-body density matrix.
        """
        raise NotImplementedError

    def mf_expectation(self, operator: Operator) -> jax.Array:
        """
        Compute the expectation value of an operator.

        :param operator:
            The operator to compute the expectation value of. It should be an instance of
            `~quantax.operator.Operator`.
        """
        return self._expectation_from_model(self.model, wick_terms(operator))

    def get_loss_fn(self, hamiltonian: Operator) -> Callable:
        """
        Get the loss function for optimization.

        :param hamiltonian:
            The Hamiltonian to compute the gradient of.
        """
        terms = wick_terms(hamiltonian)
        params, static = eqx.partition(self.model, eqx.is_inexact_array)

        def loss_fn(params, *args):
            model = eqx.combine(params, static)
            return self._expectation_from_model(model, terms).real

        return jax.jit(loss_fn)

    @classmethod
    def _expectation_from_model(
        cls, model: Any, terms: tuple[WickTerms, ...]
    ) -> jax.Array:
        """
        Compute the expectation value of an operator, given as the strings of
        `~quantax_extension.fermion_mf.wick_terms`, from the mean-field model.
        """
        rho = cls.rho_from_model(model)
        return cls._expectation_from_rho(rho, terms)

    @classmethod
    @eqx.filter_jit
    def _expectation_from_rho(
        cls,
        rho: jax.Array | tuple[jax.Array, jax.Array],
        terms: tuple[WickTerms, ...],
    ) -> jax.Array:
        """
        Compute the expectation value of an operator from the one-body density matrix.
        The arrays of ``terms`` are traced, so operators with the same numbers of
        strings share one compiled function.
        """
        if isinstance(rho, tuple):
            C = contraction_matrix(*rho)
        else:
            C = contraction_matrix(rho)
        return wick_expectation(C, terms)

    def get_step(self, hamiltonian: Operator) -> jax.Array:
        """Get the gradient of the energy with respect to the mean-field parameters.

        :param hamiltonian:
            The Hamiltonian to compute the gradient of.
        """
        terms = wick_terms(hamiltonian)
        self._energy, g = self._val_grad_model(self.model, terms)
        g, _ = jfu.ravel_pytree(g)
        return g.conj()


class GeneralDetState(MeanFieldFermionState):
    """Determinant mean-field state, a wrapper of `~quantax.model.GeneralDet`.
    Without a model it starts from the Fermi sea with 10% noise, instead of the
    random orbitals of `~quantax.model.GeneralDet`."""

    def _check_model(self, model) -> GeneralDet:
        if model is None:
            model = GeneralDet(U=_add_noise(fermi_sea()))
        elif not isinstance(model, GeneralDet):
            raise ValueError("Input model must be an instance of GeneralDet.")
        return model

    @classmethod
    @eqx.filter_jit
    def rho_from_model(cls, model: GeneralDet) -> jax.Array:
        r"""
        Get the one-body density matrix $\rho_{ij} = \left< c_i^\dagger c_j \right>$
        from the mean-field parameters.

        :param model:
            The mean-field model.

        :return:
            One-body density matrix.
        """
        U = model.U_full
        inv = jnp.linalg.inv(U.conj().T @ U)
        # U (U^+ U)^-1 U^+ is <c_j^+ c_i>
        return (U @ inv @ U.conj().T).T


class RestrictedDetState(MeanFieldFermionState):
    """Restricted determinant mean-field state, a wrapper of
    `~quantax.model.RestrictedDet`. Without a model it starts from the Fermi sea
    with 10% noise, as `GeneralDetState`."""

    def _check_model(self, model):
        if model is None:
            # the spin-up block of the Fermi sea; the model checks Nup = Ndown
            U = fermi_sea()
            Nup, _ = _spin_numbers()
            model = RestrictedDet(U=_add_noise(U[: get_sites().Nsites, :Nup]))
        elif not isinstance(model, RestrictedDet):
            raise ValueError("Input model must be an instance of RestrictedDet.")
        return model

    @classmethod
    @eqx.filter_jit
    def rho_from_model(cls, model: RestrictedDet) -> jax.Array:
        r"""
        Get the one-body density matrix $\left< c_i^\dagger c_j \right>$ from the
        mean-field orbitals.

        :param model:
            The mean-field model.
        """
        U = model.U_full
        inv = jnp.linalg.inv(U.conj().T @ U)
        rho0 = (U @ inv @ U.conj().T).T
        zeros = jnp.zeros_like(rho0)
        rho = jnp.block([[rho0, zeros], [zeros, rho0]])
        return rho


class UnrestrictedDetState(MeanFieldFermionState):
    """Unrestricted determinant mean-field state, a wrapper of
    `~quantax.model.UnrestrictedDet`. Without a model it starts from the Fermi sea
    with 10% noise, as `GeneralDetState`."""

    def _check_model(self, model):
        if model is None:
            # the spin blocks of the Fermi sea
            U, L = fermi_sea(), get_sites().Nsites
            Nup, _ = _spin_numbers()
            Uup, Udn = U[:L, :Nup], U[L:, Nup:]
            model = UnrestrictedDet(U=(_add_noise(Uup), _add_noise(Udn)))
        elif not isinstance(model, UnrestrictedDet):
            raise ValueError("Input model must be an instance of UnrestrictedDet.")
        return model

    @classmethod
    @eqx.filter_jit
    def rho_from_model(cls, model: UnrestrictedDet) -> jax.Array:
        r"""
        Get the one-body density matrix $\left< c_i^\dagger c_j \right>$ from the
        mean-field orbitals.

        :param model:
            The mean-field model.
        """
        Uup, Udn = model.U_full
        inv_up = jnp.linalg.inv(Uup.conj().T @ Uup)
        rho_up = (Uup @ inv_up @ Uup.conj().T).T
        inv_dn = jnp.linalg.inv(Udn.conj().T @ Udn)
        rho_dn = (Udn @ inv_dn @ Udn.conj().T).T
        zeros_up = jnp.zeros((rho_up.shape[0], rho_dn.shape[1]), dtype=rho_up.dtype)
        zeros_dn = jnp.zeros((rho_dn.shape[0], rho_up.shape[1]), dtype=rho_dn.dtype)
        rho = jnp.block([[rho_up, zeros_up], [zeros_dn, rho_dn]])
        return rho


class GeneralPfState(MeanFieldFermionState):
    """Mean-field pfaffian state, a wrapper of `~quantax.model.GeneralPf`. Without a
    model, a spinful system starts from on-site singlets with 10% noise, as
    `BCS_State`, and a spinless one from the random pairing of
    `~quantax.model.GeneralPf`."""

    def _check_model(self, model):
        if model is None:
            sites = get_sites()
            if sites.is_spinful:
                I = jnp.eye(sites.Nsites, dtype=get_default_dtype())
                O = jnp.zeros_like(I)
                F = _add_noise(jnp.block([[O, I], [-I, O]]))
                model = GeneralPf(F=(F - F.T) / 2)
            else:
                model = GeneralPf()
        elif not isinstance(model, GeneralPf):
            raise ValueError("Input model must be an instance of GeneralPf.")
        return model

    @classmethod
    def is_paired(cls) -> bool:
        """Whether the state is a paired state (pfaffian) or not (determinant)"""
        return True

    @classmethod
    @eqx.filter_jit
    def rho_from_model(cls, model: GeneralPf) -> tuple[jax.Array, jax.Array]:
        r"""
        Get a tuple of
        $\rho = \left< c_i^\dagger c_j \right>$ and
        $\kappa = \left< c_i^\dagger c_j^\dagger \right>$.

        :param model:
            The mean-field model.
        """
        F = model.F_full
        I = jnp.eye(F.shape[0])
        # rho_ij = <c_j c_i^+>
        rho_ = jnp.linalg.inv(I + F.conj().T @ F)
        rho = I - rho_
        kappa = rho_ @ F.conj()
        return rho, kappa


class BCS_State(MeanFieldFermionState):
    """BCS mean-field state of singlet pairs, a wrapper of `~quantax.model.BCS`.
    Without a model it starts from on-site singlets, i.e. the identity as pairing
    matrix, with 10% noise. The scale of the pairing matrix sets the density of a
    mean-field state, here half filling, so the random pairing of
    `~quantax.model.BCS` is a poor starting point: its scale is chosen for a
    wavefunction of order 1 at a fixed particle number, not for the density."""

    def _check_model(self, model):
        if model is None:
            F = jnp.eye(get_sites().Nsites, dtype=get_default_dtype())
            model = BCS(F=_add_noise(F))
        elif not isinstance(model, BCS):
            raise ValueError("Input model must be an instance of BCS.")
        return model

    @classmethod
    def is_paired(cls) -> bool:
        """Whether the state is a paired state (pfaffian) or not (determinant)"""
        return True

    @classmethod
    @eqx.filter_jit
    def rho_from_model(cls, model: BCS) -> tuple[jax.Array, jax.Array]:
        r"""
        Get a tuple of
        $\rho = \left< c_i^\dagger c_j \right>$ and
        $\kappa = \left< c_i^\dagger c_j^\dagger \right>$.

        :param model:
            The mean-field model.
        """
        F = model.F_full
        I = jnp.eye(F.shape[0], dtype=F.dtype)
        O = jnp.zeros_like(I)
        rho_1 = jnp.linalg.inv(I + F.conj() @ F.T)
        rho_2 = jnp.linalg.inv(I + F.conj().T @ F)

        rho1 = I - rho_1
        rho2 = I - rho_2
        rho = jnp.block([[rho1, O], [O, rho2]])
        kappa1 = rho_1 @ F.conj()
        kappa2 = -rho_2 @ F.conj().T
        kappa = jnp.block([[O, kappa1], [kappa2, O]])
        return rho, kappa
