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
from quantax.utils import filter_tree_map, to_replicated_array
from quantax.model import (
    GeneralDet,
    RestrictedDet,
    UnrestrictedDet,
    GeneralPf,
    BCS,
)
from .density import det_projector, pair_projector, _hc
from .minimize import MinimizeResult, minimize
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
        """The energy in the previous optimization step, i.e. before the last `get_step`
        or after the last `minimize`."""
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

    @classmethod
    def _matrices(cls, model: Any) -> tuple[jax.Array, ...]:
        """The matrices of the model that define the state, linear in the parameters:
        the orbitals of a determinant, one matrix per block, or the pairing matrix."""
        raise NotImplementedError

    @classmethod
    def _rho_from_projectors(
        cls, *projectors: jax.Array
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        """
        The density matrices as in `rho_from_model`, from the projectors on the occupied
        orbitals of every matrix of `_matrices`. The projector of a paired state is the
        one of `pair_projector`, as a single matrix.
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

    def minimize(
        self, hamiltonian: Operator, maxiter: int = 1000, tol: float = 1e-10
    ) -> MinimizeResult:
        """
        Minimise the energy from the current parameters by a preconditioned L-BFGS, and
        update the state. This needs far fewer steps than gradient descent with
        `get_step`: the energy differences between the empty and the occupied orbitals
        give the initial inverse Hessian.

        The result is a local minimum, which depends on the starting point if the energy
        has several of them. A start with a symmetry keeps it, so break the symmetries of
        the starting model by some noise, as the default models do.

        Without pairing at the minimum, the pairing matrix ``F`` of a paired state is
        infinite. It ends with large but finite entries then.

        :param hamiltonian:
            The Hamiltonian, a Hermitian operator.

        :param maxiter:
            The maximum number of steps. A warning tells when it is reached.

        :param tol:
            The minimisation stops when the estimated distance of the energy to the
            minimum is below ``tol``, or when the energy only changes by rounding errors.
            Very soft modes, e.g. the sliding of a stripe along the lattice, are missed
            by the estimate and can leave an error of a few 1e-9 of the energy. Use
            ``tol=0`` to continue to the rounding errors, in 2-3 times as many steps.

        :return:
            The energies of all steps, the number of steps and whether the minimisation
            converged.
        """
        terms = wick_terms(hamiltonian)
        model, result = minimize(type(self), self.model, terms, maxiter, tol)
        self._model = filter_tree_map(to_replicated_array, model)
        self._energy = jnp.asarray(result.energies[-1])
        return result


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
        return cls._rho_from_projectors(det_projector(model.U_full))

    @classmethod
    def _matrices(cls, model: GeneralDet) -> tuple[jax.Array, ...]:
        return (model.U_full,)

    @classmethod
    def _rho_from_projectors(cls, *projectors: jax.Array) -> jax.Array:
        (P,) = projectors
        # P is <c_j^+ c_i>
        return P.T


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
        return cls._rho_from_projectors(det_projector(model.U_full))

    @classmethod
    def _matrices(cls, model: RestrictedDet) -> tuple[jax.Array, ...]:
        return (model.U_full,)

    @classmethod
    def _rho_from_projectors(cls, *projectors: jax.Array) -> jax.Array:
        (P,) = projectors
        return jax.scipy.linalg.block_diag(P.T, P.T)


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
        return cls._rho_from_projectors(det_projector(Uup), det_projector(Udn))

    @classmethod
    def _matrices(cls, model: UnrestrictedDet) -> tuple[jax.Array, ...]:
        return tuple(model.U_full)

    @classmethod
    def _rho_from_projectors(cls, *projectors: jax.Array) -> jax.Array:
        Pup, Pdn = projectors
        return jax.scipy.linalg.block_diag(Pup.T, Pdn.T)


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
        _, K, R = pair_projector(model.F_full)
        # R_ij = <c_j c_i^+>
        return jnp.eye(R.shape[0], dtype=R.dtype) - R, -_hc(K)

    @classmethod
    def _matrices(cls, model: GeneralPf) -> tuple[jax.Array, ...]:
        return (model.F_full,)

    @classmethod
    def _rho_from_projectors(
        cls, *projectors: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        (P,) = projectors
        # Q^T = 1 - R and K = -K^T for an antisymmetric F. The average of both makes the
        # derivative in P respect the particle-hole symmetry.
        M = P.shape[0] // 2
        Q, K, R = P[:M, :M], P[:M, M:], P[M:, M:]
        rho = (Q.T + jnp.eye(M, dtype=P.dtype) - R) / 2
        kappa = (K.conj() - _hc(K)) / 2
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
        return cls._rho_from_blocks(*pair_projector(model.F_full))

    @classmethod
    def _matrices(cls, model: BCS) -> tuple[jax.Array, ...]:
        return (model.F_full,)

    @classmethod
    def _rho_from_projectors(
        cls, *projectors: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        (P,) = projectors
        N = P.shape[0] // 2
        return cls._rho_from_blocks(P[:N, :N], P[:N, N:], P[N:, N:])

    @classmethod
    def _rho_from_blocks(
        cls, Q: jax.Array, K: jax.Array, R: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """The density matrices from the blocks of `pair_projector`."""
        I, O = jnp.eye(Q.shape[0], dtype=Q.dtype), jnp.zeros_like(Q)
        rho = jax.scipy.linalg.block_diag(Q.T, I - R)
        kappa = jnp.block([[O, K.conj()], [-_hc(K), O]])
        return rho, kappa
