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
import copy
import jax
import jax.numpy as jnp
import jax.flatten_util as jfu
import equinox as eqx
from quantax.state import Variational
from quantax.model import GeneralDet, GeneralPf, SingletPair
from quantax.global_defs import get_sites
from .model import RestrictedDet, UnrestrictedDet

if TYPE_CHECKING:
    from quantax.operator import Operator, OpTermJAX


@eqx.filter_jit
def _reformat_fermion_op(
    jax_op_list: list[tuple[dict[str, Any], tuple[OpTermJAX, ...]]],
) -> list[tuple[dict[str, Any], tuple[OpTermJAX, ...]]]:
    jax_op_list = copy.deepcopy(jax_op_list)

    for update_mode, op_terms in jax_op_list:
        for op_term in op_terms:
            new_opstr = ""
            new_indices = []
            for op, idx in zip(op_term.opstr, op_term.indices.T):
                if op == "I":
                    continue
                elif op == "n":
                    new_opstr += "+-"
                    new_indices.append(idx)
                    new_indices.append(idx)
                elif op == "z":
                    # z = n - 1/2 isn't a single string; odd length would read it as 0
                    raise NotImplementedError(
                        "Mean-field expectation of the fermion operator 'z' is not "
                        "implemented, use 'n' and an identity term 'I' instead."
                    )
                else:
                    new_opstr += op
                    new_indices.append(idx)
            op_term.opstr = new_opstr
            # an identity-only term keeps empty (nterms, 0) indices
            if new_indices:
                op_term.indices = jnp.stack(new_indices, axis=1)
            else:
                op_term.indices = op_term.indices[:, :0]

    return jax_op_list


@eqx.filter_jit
def _reformat_spin_op(
    jax_op_list: list[tuple[dict[str, Any], tuple[OpTermJAX, ...]]],
) -> list[tuple[dict[str, Any], tuple[OpTermJAX, ...]]]:
    jax_op_list = copy.deepcopy(jax_op_list)
    N = get_sites().Nsites

    for update_mode, op_terms in jax_op_list:
        for op_term in op_terms:
            new_opstr = ""
            new_J = op_term.strength
            new_indices = []
            for op, idx in zip(op_term.opstr, op_term.indices.T):
                if op == "I":
                    continue
                elif op == "+":
                    new_opstr += "+-"
                    new_indices.append(idx)
                    new_indices.append(idx + N)
                elif op == "-":
                    new_opstr += "+-"
                    new_indices.append(idx + N)
                    new_indices.append(idx)
                elif op == "z":
                    new_opstr += "+-"
                    new_J = jnp.concatenate([new_J / 2, -new_J / 2])
                    idx = idx[:, None]
                    new_indices.append(jnp.block([[idx, idx], [idx + N, idx + N]]))
                elif op == "x":
                    new_opstr += "+-"
                    new_J = jnp.concatenate([new_J / 2, new_J / 2])
                    idx = idx[:, None]
                    new_indices.append(jnp.block([[idx, idx + N], [idx + N, idx]]))
                elif op == "y":
                    new_opstr += "+-"
                    new_J = jnp.concatenate([-1j * new_J / 2, 1j * new_J / 2])
                    idx = idx[:, None]
                    new_indices.append(jnp.block([[idx, idx + N], [idx + N, idx]]))
                else:
                    raise NotImplementedError(
                        f"Mean-field expectation of the spin operator '{op}' is not "
                        "implemented."
                    )

            n_terms = op_term.indices.shape[0]
            expanded_idx = jnp.empty((n_terms, 0), dtype=op_term.indices.dtype)
            for idx in new_indices:
                reps = expanded_idx.shape[0] // n_terms
                if idx.ndim == 1:
                    idx = jnp.tile(idx[:, None], (reps, 1))
                else:
                    expanded_idx = jnp.tile(expanded_idx, (2, 1))
                    idx = jnp.tile(idx.reshape(2, -1, 2), (1, reps, 1)).reshape(-1, 2)
                expanded_idx = jnp.concatenate([expanded_idx, idx], axis=1)

            op_term.opstr = new_opstr
            op_term.strength = new_J
            op_term.indices = expanded_idx

    return jax_op_list


def _get_op_list(operator: Operator | list) -> list:
    if isinstance(operator, list):
        return operator

    if get_sites().is_fermion:
        return _reformat_fermion_op(operator.jax_op_list)
    else:
        return _reformat_spin_op(operator.jax_op_list)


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

        loss_model = lambda model, op: self._expectation_from_model(model, op).real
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

        jax_op_list = _get_op_list(operator)
        return self._expectation_from_model(self.model, jax_op_list)

    def get_loss_fn(self, hamiltonian: Operator) -> Callable:
        """
        Get the loss function for optimization.

        :param hamiltonian:
            The Hamiltonian to compute the gradient of.
        """
        jax_op_list = _get_op_list(hamiltonian)
        params, static = eqx.partition(self.model, eqx.is_inexact_array)

        def loss_fn(params, *args):
            model = eqx.combine(params, static)
            return self._expectation_from_model(model, jax_op_list).real

        return jax.jit(loss_fn)

    @classmethod
    def _expectation_from_model(
        cls, model: Any, jax_op_list: list[tuple[dict[str, Any], tuple[OpTermJAX, ...]]]
    ) -> jax.Array:
        """
        Compute the expectation value of an operator from the mean-field model.
        """
        rho = cls.rho_from_model(model)
        return cls._expectation_from_rho(rho, jax_op_list)

    @classmethod
    @eqx.filter_jit
    def _expectation_from_rho(
        cls,
        rho0: jax.Array | tuple[jax.Array, jax.Array],
        jax_op_list: list[tuple[dict[str, Any], tuple[OpTermJAX, ...]]],
    ) -> jax.Array:
        """
        Compute the expectation value of an operator from the one-body density matrix.
        """
        is_paired = isinstance(rho0, tuple)
        if is_paired:
            rho, kappa = rho0
            kappa_ = -kappa.conj()
        else:
            rho = rho0
        I = jnp.eye(get_sites().Nfmodes, dtype=rho.dtype)
        rho_ = I - rho.T

        def get_contract(opstr, index_array):
            if len(opstr) % 2 == 1:
                return 0.0

            if len(opstr) == 2:
                idx0 = index_array[:, 0]
                idx1 = index_array[:, 1]
                if opstr == "+-":
                    return rho[idx0, idx1]
                elif opstr == "-+":
                    return rho_[idx0, idx1]
                elif opstr == "++":
                    return kappa[idx0, idx1] if is_paired else 0.0  # type: ignore
                elif opstr == "--":
                    return kappa_[idx0, idx1] if is_paired else 0.0  # type: ignore
                else:
                    raise NotImplementedError

            output = 0.0
            for i, c in enumerate(opstr[1:]):
                i += 1
                current_op = opstr[0] + c
                current_idx = index_array[:, [0, i]]
                current_contract = get_contract(current_op, current_idx)

                remain_op = opstr[1:i] + opstr[i + 1 :]
                idx = list(range(1, i)) + list(range(i + 1, len(opstr)))
                remain_idx = index_array[:, idx]
                remain_contract = get_contract(remain_op, remain_idx)
                sign = 1 if i % 2 == 1 else -1
                output += sign * current_contract * remain_contract

            return output

        output = jnp.array(0.0, rho.dtype)
        for update_mode, op_terms in jax_op_list:
            for op_term in op_terms:
                if op_term.opstr == "":
                    # identity-only term, <I> = 1 in the normalized state
                    output += jnp.sum(op_term.strength)
                    continue
                output += jnp.sum(
                    op_term.strength * get_contract(op_term.opstr, op_term.indices)
                )

        return output

    def get_step(self, hamiltonian: Operator) -> jax.Array:
        """Get the gradient of the energy with respect to the mean-field parameters.

        :param hamiltonian:
            The Hamiltonian to compute the gradient of.
        """
        jax_op_list = _get_op_list(hamiltonian)
        self._energy, g = self._val_grad_model(self.model, jax_op_list)
        g, _ = jfu.ravel_pytree(g)
        return g.conj()


class GeneralDetState(MeanFieldFermionState):
    """Determinant mean-field state, a wrapper of `~quantax.model.GeneralDet`."""

    def _check_model(self, model) -> GeneralDet:
        if model is None:
            model = GeneralDet()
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
    `~quantax_extension.fermion_mf.RestrictedDet`."""

    def _check_model(self, model):
        if model is None:
            model = RestrictedDet()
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
    `~quantax_extension.fermion_mf.UnrestrictedDet`."""

    def _check_model(self, model):
        if model is None:
            model = UnrestrictedDet()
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
    """Mean-field pfaffian state, a wrapper of `~quantax.model.GeneralPf`."""

    def _check_model(self, model):
        if model is None:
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


class SingletPairState(MeanFieldFermionState):
    """Singlet-paired mean-field state, a wrapper of `~quantax.model.SingletPair`."""

    def _check_model(self, model):
        if model is None:
            model = SingletPair()
        elif not isinstance(model, SingletPair):
            raise ValueError("Input model must be an instance of SingletPair.")
        return model

    @classmethod
    def is_paired(cls) -> bool:
        """Whether the state is a paired state (pfaffian) or not (determinant)"""
        return True

    @classmethod
    @eqx.filter_jit
    def rho_from_model(cls, model: SingletPair) -> tuple[jax.Array, jax.Array]:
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
