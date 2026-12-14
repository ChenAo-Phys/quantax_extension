from __future__ import annotations
from operator import add
from collections.abc import Iterable
from typing import BinaryIO
from pathlib import Path
from functools import partial, reduce
from warnings import warn
import jax
import jax.numpy as jnp
import jax.flatten_util as jfu
import equinox as eqx
from quantax.operator import Operator
from quantax.utils import (
    chunk_map,
    filter_tree_map,
    to_distributed_array,
    to_replicated_array,
)
from ..fermion_mf.wick import wick_expectation, wick_terms
from .model import VAFQMC, Shared, measure, overlap, log_scalar
from .utils import Static


def _add(terms: Iterable[jax.Array]) -> jax.Array:
    return reduce(add, terms)


def _replicate(tree):
    return filter_tree_map(to_replicated_array, tree)


class AFState:
    r"""
    The variational state of a `~quantax_extension.vafqmc.VAFQMC` ansatz in the space
    of auxiliary fields. It owns the parameters of the model and provides the
    batched evaluations used by the sampler and the optimizers. Batches of fields are
    distributed along their first axis over all devices, while the parameters are
    replicated.

    .. note::
        The methods are not jittable, as the parameters are stored in the class.
    """

    def __init__(
        self,
        model: VAFQMC,
        max_parallel: int | tuple[int, int] | None = None,
        param_file: str | Path | BinaryIO | None = None,
    ):
        """
        :param model: The VAFQMC ansatz.
        :param max_parallel:
            The maximum number of field configurations evaluated at a time on
            each device: ``None`` for no limit, an int for all evaluations, or a
            tuple ``(forward chunk, backward chunk)``.
        :param param_file:
            A file saved by `AFState.save` to load the parameters from.
        """
        if param_file is not None:
            model = eqx.tree_deserialise_leaves(param_file, model)
            if model.chart is not None:
                model = eqx.tree_at(lambda m: m.chart, model, model.new_chart())
        self._model = _replicate(model)
        params, _ = self.partition()
        flat, _ = jfu.ravel_pytree(params)
        self._nparams = flat.size
        self._dtype = flat.dtype
        if jnp.issubdtype(self._dtype, jnp.complexfloating):
            raise NotImplementedError("Complex parameters are not supported yet.")

        if max_parallel is None or isinstance(max_parallel, int):
            self._forward_chunk = self._backward_chunk = max_parallel
        else:
            self._forward_chunk, self._backward_chunk = max_parallel

        self._measure = eqx.filter_jit(self._measure_fn)
        self._jacobian = eqx.filter_jit(self._jacobian_fn)
        self._flat = eqx.filter_jit(lambda m: self._ravel(m)[0])
        self._gap = eqx.filter_jit(lambda m: m.reference_gap())
        self._set_flat = eqx.filter_jit(
            lambda m, flat: self._ravel(m)[1](flat.astype(self._dtype))
        )
        self._terms_cache: dict[int, tuple[Operator, Static]] = {}

    # ------------------------------------------------------------------ properties
    @property
    def model(self) -> VAFQMC:
        """The current VAFQMC ansatz."""
        return self._model

    @property
    def nparams(self) -> int:
        """Number of variational parameters."""
        return self._nparams

    @property
    def dtype(self):
        """Data type of the parameters."""
        return self._dtype

    @property
    def forward_chunk(self) -> int | None:
        return self._forward_chunk

    @property
    def backward_chunk(self) -> int | None:
        return self._backward_chunk

    @property
    def field_shape(self) -> tuple[int, int, int]:
        """Shape ``(2, nlayers, Nsites)`` of one field configuration."""
        return self._model.field_shape

    # ------------------------------------------------------------------ parameters
    def partition(self, model: VAFQMC | None = None):
        """Split the model into its parameters and everything else."""
        if model is None:
            model = self._model
        return eqx.partition(model, eqx.is_inexact_array)

    @staticmethod
    def _ravel(model):
        params, static = eqx.partition(model, eqx.is_inexact_array)
        flat, unravel = jfu.ravel_pytree(params)
        return flat, lambda flat: eqx.combine(unravel(flat), static)

    def get_params_flatten(self) -> jax.Array:
        """A 1D array of all parameters."""
        return self._flat(self._model)

    def set_params_flatten(self, params: jax.Array) -> None:
        """Set all parameters from a 1D array ordered as `get_params_flatten`."""
        params = to_replicated_array(params)
        self._model = _replicate(self._set_flat(self._model, params))
        # the reference configuration of the HFB sign follows the reference state
        self.refresh_chart()

    def update(self, step: jax.Array) -> None:
        r"""
        Update the parameters as :math:`\theta' = \theta - \delta\theta`.

        :param step: The update step :math:`\delta\theta`.
        """
        if not jnp.all(jnp.isfinite(step)):
            warn("Got invalid update step. The update is interrupted.")
            return
        new = self.get_params_flatten() - jnp.asarray(step).real.astype(self._dtype)
        self.set_params_flatten(new)

    def reference_gap(self) -> float:
        """The gap of the reference state for the current parameters."""
        return float(self._gap(self._model))

    def refresh_chart(self) -> None:
        """
        Choose the reference configuration of the HFB sign again for the current
        parameters, see `~quantax_extension.vafqmc.HFBBackend.choose_chart`. No effect
        on the other backends.
        """
        if self._model.chart is not None:
            chart = to_replicated_array(self._model.new_chart())
            self._model = eqx.tree_at(lambda m: m.chart, self._model, chart)

    def save(self, file: str | Path | BinaryIO) -> None:
        """Save the parameters, to be loaded by ``AFState(model, param_file=file)``."""
        if jax.process_index() == 0:
            eqx.tree_serialise_leaves(file, self._model)

    # ----------------------------------------------------------------- evaluations
    def _to_fields(self, x) -> jax.Array:
        x = jnp.asarray(x, dtype=jnp.int8).reshape(-1, *self.field_shape)
        if x.shape[0] % jax.device_count() != 0:
            raise ValueError(
                "The number of field configurations should be a multiple of the "
                f"number of devices, got {x.shape[0]} and {jax.device_count()}."
            )
        return to_distributed_array(x)

    def _measure_fn(self, model: VAFQMC, x: jax.Array, terms: Static):
        fn = partial(measure, model.backend, terms.value)
        fn = chunk_map(
            fn,
            in_axes=(None, 0),
            out_axes=0,
            chunk_size=self._forward_chunk,
            use_scan=True,
            shard_batch=True,
        )
        return fn(model.prepare(), x)

    def measure(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        r"""
        Evaluate the weight :math:`W(x)` and the local energy for a batch of field
        configurations of shape ``(nsamples, 2, nlayers, Nsites)``.

        :return:
            ``(sign, logabs, eloc)``: the phase :math:`W / |W|`, the logarithm of
            :math:`|W|` up to a constant, and the local energy
            :math:`e(x) = \langle \phi(\sigma') | H | \phi(\sigma) \rangle / W(x)`.
        """
        x = self._to_fields(x)
        sign, logabs, eloc = self._measure(self._model, x, self._model._energy)
        return sign, logabs, eloc + self._model.hubbard.const

    def local_operator(self, operator: Operator, x: jax.Array) -> jax.Array:
        r"""
        The local estimator
        :math:`\langle \phi(\sigma') | O | \phi(\sigma) \rangle / W(x)` of an
        operator for a batch of field configurations.
        """
        cached = self._terms_cache.get(id(operator))
        if cached is None or cached[0] is not operator:
            cached = (operator, Static(wick_terms(operator)))
            self._terms_cache[id(operator)] = cached
        return self._measure(self._model, self._to_fields(x), cached[1])[2]

    def _jacobian_fn(self, model: VAFQMC, x: jax.Array):
        backend = model.backend
        terms = model.energy_terms
        params, static = self.partition(model)
        if model.per_slice:
            # The parameters alpha_i of the one-body factors are split from the
            # others. Every leaf of `Shared` depends on one alpha_i at most (see
            # `VAFQMC.prepare`), so shifting all of them by the same c gives the
            # derivatives with respect to every alpha_i in one Jacobian (a
            # colouring of the block-diagonal Jacobian).
            spec = jax.tree.map(lambda _: False, params)
            spec = eqx.tree_at(lambda m: m.projector.alpha, spec, True)
            sliced, params = eqx.partition(params, spec)
            c0 = jnp.zeros(model.projector.nparams, self._dtype)
        else:
            sliced, c0 = None, jnp.zeros(0, self._dtype)
        flat, unravel = jfu.ravel_pytree(params)

        def prepare(flat: jax.Array, c: jax.Array) -> Shared:
            trees = [unravel(flat), static]
            if sliced is not None:
                trees.append(jax.tree.map(lambda a: a + c, sliced))
            return eqx.combine(*trees).prepare()._replace(chart=None)

        shared = prepare(flat, c0)
        # derivative of the field-independent part, shared by all samples
        J = jax.jacfwd(prepare)(flat, c0)
        Jc = jax.jacfwd(prepare, argnums=1)(flat, c0) if sliced is not None else None

        def assemble(d_other: jax.Array, d_sliced: jax.Array | None) -> jax.Array:
            if d_sliced is None:
                return d_other
            tree = jax.vmap(unravel)(d_other)
            tree_s = eqx.tree_at(lambda m: m.projector.alpha, sliced, d_sliced)
            # in the order of `get_params_flatten`
            return jax.vmap(lambda t: jfu.ravel_pytree(t)[0])(eqx.combine(tree, tree_s))

        def fn(shared: Shared, J: Shared, Jc: Shared | None, xb: jax.Array):
            b = xb.shape[0]
            # one copy of `shared` per sample, so that a single reverse pass
            # gives the derivative of every sample
            copies = jax.tree.map(lambda a: jnp.broadcast_to(a, (b,) + a.shape), shared)

            def f(sh: Shared):
                phiL, phiR, _, logabs, Oinv = overlap(backend, sh, xb)
                logw = backend.power * logabs + log_scalar(backend, sh, xb)
                C = backend.contraction(phiL, phiR, Oinv)
                return logw, wick_expectation(C, terms)

            (logw, eloc), pullback = jax.vjp(f, copies)
            one, zero = jnp.ones_like(logw), jnp.zeros_like(logw)

            def flat_product(c: jax.Array, j: jax.Array) -> jax.Array:
                return jnp.tensordot(c, j, axes=j.ndim - 1)

            def contract_slices(cot: Shared, Jc: Shared) -> jax.Array:
                # the factor applied first enters only phi_in, the next ones props
                first = _add(map(flat_product, cot.phi_in, Jc.phi_in))
                rest = _add(
                    jnp.einsum("bl...,l...p->blp", c, j)
                    for c, j in zip(cot.props, Jc.props)
                )
                # from the order of application to alpha_1, ..., alpha_{n+1}
                return jnp.concatenate([first[:, None], rest], axis=1)[:, ::-1]

            def contract(cot: Shared) -> jax.Array:
                out = _add(map(flat_product, jax.tree.leaves(cot), jax.tree.leaves(J)))
                return assemble(out, None if Jc is None else contract_slices(cot, Jc))

            dlogw = contract(pullback((one, zero.astype(eloc.dtype)))[0])
            deloc = contract(pullback((zero, jnp.ones_like(eloc)))[0])
            return dlogw, deloc

        fn = chunk_map(
            fn,
            in_axes=(None, None, None, 0),
            out_axes=0,
            chunk_size=self._backward_chunk,
            use_scan=True,
            shard_batch=True,
        )
        return fn(shared, J, Jc, x)

    def jacobian(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        r"""
        The derivatives of :math:`\log |W(x)|` and of the local energy
        :math:`e(x)` with respect to all parameters, for a batch of field
        configurations.

        :return:
            Two arrays of shape ``(nsamples, nparams)``, with the parameters
            ordered as in `get_params_flatten`.
        """
        if self._nparams == 0:
            raise RuntimeError("The model has no variational parameter.")
        return self._jacobian(self._model, self._to_fields(x))
