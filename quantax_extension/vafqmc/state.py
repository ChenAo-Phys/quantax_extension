from __future__ import annotations
from operator import add
from collections.abc import Iterable, Sequence
from typing import BinaryIO
from pathlib import Path
from functools import partial, reduce
from warnings import warn
import jax
import jax.numpy as jnp
import jax.flatten_util as jfu
from jax import lax
from jax.typing import ArrayLike
import equinox as eqx
from quantax.operator import Operator
from quantax.utils import (
    filter_tree_map,
    shmap,
    to_distributed_array,
    to_replicated_array,
)
from ..fermion_mf.wick import hubbard_square, wick_expectation, wick_terms
from .model import (
    VAFQMC,
    Shared,
    TwistLike,
    local_energy,
    log_scalar,
    measure,
    measure_energy,
    overlap,
    weight_and_contraction,
)
from .utils import Static


def _add(terms: Iterable[jax.Array]) -> jax.Array:
    return reduce(add, terms)


def _replicate(tree):
    return filter_tree_map(to_replicated_array, tree)


def _load(model: VAFQMC, file: str | Path | BinaryIO) -> VAFQMC:
    """The model with the leaves of a file written by `AFState.save`. The leaves
    are stored one after the other without names, so the file has to come from a
    model built in the same way: an error is raised if it holds too few arrays, or
    more than the model has."""
    if isinstance(file, (str, Path)):
        with open(file, "rb") as f:
            return _load(model, f)
    hint = (
        "The file has to be saved from a model built in the same way, with the "
        "same inputs (`mu`, `twist`)."
    )
    try:
        model = eqx.tree_deserialise_leaves(file, model)
    except Exception as err:
        raise ValueError(f"The parameter file doesn't fit the model. {hint}") from err
    if file.read(1):
        raise ValueError(f"The parameter file holds more than the model. {hint}")
    return model


def _param_spec(model: VAFQMC):
    """The filter specification of the variational parameters: the inexact arrays
    of the model, except its inputs (`VAFQMC.mu` and `VAFQMC.twist`)."""
    spec = jax.tree.map(eqx.is_inexact_array, model)
    for where in (lambda m: m.mu, lambda m: m.twist):
        if where(model) is not None:
            spec = eqx.tree_at(where, spec, False)
    return spec


def _chunked(fn, chunk: int | None, args: tuple, zero_pad: tuple[bool, ...]):
    """
    ``fn(*args)`` in chunks of ``chunk`` samples along the first axis of the arrays
    ``args``. ``fn`` returns ``(per_sample, summed)``: arrays with one entry per
    sample, and sums over the samples. The last chunk is filled up with copies of
    the last sample, or with zeros for the arguments marked in ``zero_pad``: the
    weights, which must make the added samples drop out of the sums.
    """
    b = args[0].shape[0]
    if chunk is None or b <= chunk:
        return fn(*args)
    nchunks = -(-b // chunk)
    pad = nchunks * chunk - b

    def split(a, zero):
        if pad > 0:
            fill = jnp.zeros_like(a[:1]) if zero else a[-1:]
            a = jnp.concatenate([a, jnp.broadcast_to(fill, (pad,) + a.shape[1:])])
        return a.reshape(nchunks, chunk, *a.shape[1:])

    xs = tuple(split(a, zero) for a, zero in zip(args, zero_pad))
    _, (per, summed) = lax.scan(lambda _, a: (None, fn(*a)), None, xs)
    per = jax.tree.map(lambda a: a.reshape(nchunks * chunk, *a.shape[2:])[:b], per)
    return per, jax.tree.map(lambda a: jnp.sum(a, axis=0), summed)


def _divisor(n: int, limit: int) -> int:
    """The largest divisor of ``n`` that is not above ``limit``, at least 1."""
    return max(d for d in range(1, min(n, max(limit, 1)) + 1) if n % d == 0)


def _evaluate(
    model: VAFQMC,
    context,
    kernel,
    chunk: int | None,
    x,
    weights=(),
    shared: Shared | None = None,
):
    """
    Evaluate ``kernel`` on all samples, each device working on its own samples.

    A model without a batch of twists has one set of field-independent quantities
    and loops over chunks of the samples. With a batch of twists, the samples are
    ordered by twist and every device holds whole twists: the field-independent
    quantities of a twist serve all samples of the twist, and as many twists are
    handled at a time as fit in a chunk (a divisor of the twists of a device, so
    that the kernel is traced once).

    :param context:
        ``context(model, member, shared)``: the field-independent quantities that
        the kernel needs, for the model (``member`` is ``None``) or for the twist
        ``member`` of a batch of twists, from `Shared` of the model or of this
        twist.
    :param kernel:
        ``kernel(model, ctx, xb, *weights_b) -> (per_sample, summed)`` for a chunk
        of samples: arrays with one entry per sample, and sums over the samples.
    :param chunk: The largest number of samples per call of ``kernel``.
    :param x: The fields, distributed along the first axis.
    :param weights: Arrays with one entry per sample, distributed like ``x``.
    :param shared:
        `Shared` of `AFState.prepare`, whose leaves with an axis over the twists
        are distributed like the twists. ``None`` if the context computes its own.
    :return: ``(per_sample, summed)`` for all samples.
    """
    ntwist = model.ntwist
    zero_pad = (False,) + (True,) * len(weights)
    lam = None if shared is None else shared.lam
    parts = None if shared is None else (shared.phi_in, shared.props, shared.chart)

    def device(model, lam, members, parts, x, *weights):
        args = (x, *weights)

        def ctx(member, parts):
            if parts is None:
                return context(model, member, None)
            return context(model, member, Shared(parts[0], parts[1], lam, parts[2]))

        if members is None:
            fn = partial(kernel, model, ctx(None, parts))
            per, summed = _chunked(fn, chunk, args, zero_pad)
        else:
            nmem = members.shape[0]
            nper = x.shape[0] // nmem

            def one(inp):
                member, parts, *margs = inp
                fn = partial(kernel, model, ctx(member, parts))
                return _chunked(fn, chunk, tuple(margs), zero_pad)

            grouped = tuple(a.reshape(nmem, nper, *a.shape[1:]) for a in args)
            batch = nmem if chunk is None else _divisor(nmem, chunk // nper)
            xs = (members, parts, *grouped)
            per, summed = lax.map(one, xs, batch_size=batch)
            per = jax.tree.map(lambda a: a.reshape(nmem * nper, *a.shape[2:]), per)
            summed = jax.tree.map(lambda a: jnp.sum(a, axis=0), summed)
        # one entry per device, to be added up
        return per, jax.tree.map(lambda a: a[None], summed)

    members = None if ntwist is None else jnp.arange(ntwist)
    by_twist = None if ntwist is None else 0
    in_axes = (None, None, by_twist, by_twist, 0) + (0,) * len(weights)
    fn = shmap(device, in_axes=in_axes, out_axes=0)
    per, summed = fn(model, lam, members, parts, x, *weights)
    return per, jax.tree.map(lambda a: jnp.sum(a, axis=0), summed)


def _energy_context(model: VAFQMC, member, shared: Shared | None):
    twist = (
        model.twist if member is None or model.twist is None else model.twist[member]
    )
    return shared, model.energy_coefs(twist)


def _hubbard_matrices(model: VAFQMC, terms, coefs):
    """The dense one-body matrix of :math:`H - \\mu N` with the phases of the twist
    of ``coefs``, and the on-site repulsion, from the Wick strings of the energy."""
    hop, interaction = terms
    coef = hop.coef if coefs is None or coefs[0] is None else coefs[0]
    M = 2 * model.nsites
    K = jnp.zeros((M, M), jnp.result_type(jnp.asarray(coef).dtype, model.dtype))
    K = K.at[hop.idx[:, 0] - M, hop.idx[:, 1]].add(coef)
    if model.mu is not None:
        K = K - model.mu * jnp.eye(M, dtype=K.dtype)
    return K, interaction.coef


class AFState:
    r"""
    The variational state of a `~quantax_extension.vafqmc.VAFQMC` ansatz in the space
    of auxiliary fields. It owns the parameters and the inputs (`mu`, `twist`) of the
    model and provides the batched evaluations used by the sampler and the
    optimizers. Batches of fields are distributed along their first axis over all
    devices, while the parameters and the inputs are replicated.

    For a model with a batch of twists, a batch of fields holds the same number of
    configurations for every twist, ordered by twist, and the number of twists is a
    multiple of the number of devices, so that every device holds whole twists.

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
            tuple ``(forward chunk, backward chunk)``. The forward chunk also
            bounds the Markov chains that `AFSampler` sweeps at a time.
        :param param_file:
            A file saved by `AFState.save` to load the parameters from, and the
            inputs `mu` and `twist` if the model has them. The model has to be
            built like the one that was saved, with the same inputs.
        """
        if param_file is not None:
            model = _load(model, param_file)
            if model.chart is not None:
                model = eqx.tree_at(lambda m: m.chart, model, model.new_chart())
        self._model: VAFQMC = _replicate(model)
        self._shared: Shared | None = None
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
        self._measure_energy = eqx.filter_jit(self._measure_energy_fn)
        self._gaps = eqx.filter_jit(lambda m: m.reference_gaps())
        self._prepare = eqx.filter_jit(self._prepare_fn)
        self._chart = eqx.filter_jit(lambda m: m.new_chart())
        self._jacobian = eqx.filter_jit(self._jacobian_fn)
        self._flat = eqx.filter_jit(lambda m: self._ravel(m)[0])
        self._gap = eqx.filter_jit(lambda m: m.reference_gap())
        self._set_flat = eqx.filter_jit(
            lambda m, flat: self._ravel(m)[1](flat.astype(self._dtype))
        )
        self._terms_cache: dict[int, tuple[Operator, Static]] = {}
        self._operators_cache: dict[
            tuple[int, ...], tuple[tuple[Operator, ...], Static]
        ] = {}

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
        """The largest number of field configurations per device in a forward
        evaluation (measurements, and the sweeps of `AFSampler`)."""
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
        """Split the model into its parameters and everything else. The inputs of
        the model (`mu`) are not parameters."""
        model = self._model if model is None else model
        return eqx.partition(model, _param_spec(model))

    @staticmethod
    def _ravel(model):
        params, static = eqx.partition(model, _param_spec(model))
        flat, unravel = jfu.ravel_pytree(params)
        return flat, lambda flat: eqx.combine(unravel(flat), static)

    def _set_model(self, model: VAFQMC) -> None:
        """Replace the model. Its field-independent part is computed again when
        it is needed."""
        self._model = model
        self._shared = None

    def get_params_flatten(self) -> jax.Array:
        """A 1D array of all parameters."""
        return self._flat(self._model)

    def set_params_flatten(self, params: jax.Array) -> None:
        """Set all parameters from a 1D array ordered as `get_params_flatten`."""
        params = to_replicated_array(params)
        self._set_model(_replicate(self._set_flat(self._model, params)))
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

    @property
    def mu(self) -> float | None:
        r"""
        The chemical potential :math:`\mu` of the model, or ``None`` if the model
        was built without it. Setting it changes the Hamiltonian, the reference
        state and the projector together, see `~quantax_extension.vafqmc.VAFQMC`.
        The compiled functions take it as an input, so a new value needs no new
        compilation. The variational parameters keep their values. A warning is
        given if the new value closes the gap of the reference state.
        """
        mu = self._model.mu
        return None if mu is None else float(mu)

    @mu.setter
    def mu(self, mu: ArrayLike) -> None:
        new = to_replicated_array(self._model.check_mu(mu))
        self._set_model(eqx.tree_at(lambda m: m.mu, self._model, new))
        self._after_input()

    def _after_input(self) -> None:
        """Follow a new input: the model is built for a gapped reference state,
        which a new chemical potential or twist can close."""
        gap = self.reference_gap()
        if not gap > 1e-8:
            warn(
                "The reference state is not gapped (open shell) for the new input, "
                f"gap = {gap:.2e}."
            )
        # the reference configuration of the HFB sign follows the reference state
        self.refresh_chart()

    @property
    def twist(self) -> jax.Array | None:
        r"""
        The twist angles of the model, of shape ``(ndim,)`` or ``(ntwist, ndim)``,
        or ``None`` if the model was built without twist. Setting them, e.g. to draw
        new random twists, changes the Hamiltonian, the reference state and the
        projector together, see `~quantax_extension.vafqmc.VAFQMC`. The compiled
        functions take the twist as an input, so new angles of the same shape need
        no new compilation. The variational parameters keep their values.
        """
        return self._model.twist

    @twist.setter
    def twist(self, twist: TwistLike) -> None:
        new = self._model.check_twist(twist)
        old = self._model.twist
        if old is None or new.shape != old.shape:
            raise ValueError(
                f"The twist should keep its shape {None if old is None else old.shape}"
                f", got {new.shape}. Build a new model for another number of twists."
            )
        new = to_replicated_array(new)
        self._set_model(eqx.tree_at(lambda m: m.twist, self._model, new))
        self._after_input()

    @property
    def ntwist(self) -> int | None:
        """The number of twists of a model with a batch of twists, else ``None``."""
        return self._model.ntwist

    def check_batch(self, nsamples: int) -> None:
        """Raise an error unless ``nsamples`` field configurations can be evaluated:
        a multiple of the number of devices and, for a batch of twists, the same
        number for every twist with whole twists on every device."""
        ndev = jax.device_count()
        if nsamples % ndev != 0:
            raise ValueError(
                "The number of field configurations should be a multiple of the "
                f"number of devices, got {nsamples} and {ndev}."
            )
        ntwist = self._model.ntwist
        if ntwist is None:
            return
        if nsamples % ntwist != 0:
            raise ValueError(
                "The number of field configurations should be a multiple of the "
                f"number of twists, got {nsamples} and {ntwist}."
            )
        if ntwist % ndev != 0:
            raise ValueError(
                "The number of twists should be a multiple of the number of "
                f"devices, got {ntwist} and {ndev}. Repeat the twists to fill "
                "the devices."
            )

    def reference_gap(self) -> float:
        """The gap of the reference state for the current parameters, the smallest
        one of a batch of twists."""
        return float(self._gap(self._model))

    def reference_gaps(self) -> jax.Array:
        """The gap of the reference state of every twist of a batch of twists."""
        return self._gaps(self._model)

    def refresh_chart(self) -> None:
        """
        Choose the reference configuration of the HFB sign again for the current
        parameters, see `~quantax_extension.vafqmc.HFBBackend.choose_chart`. No effect
        on the other backends.
        """
        if self._model.chart is not None:
            chart = to_replicated_array(self._chart(self._model))
            self._set_model(eqx.tree_at(lambda m: m.chart, self._model, chart))

    def save(self, file: str | Path | BinaryIO) -> None:
        """Save the parameters and the inputs `mu` and `twist`, to be loaded by
        ``AFState(model, param_file=file)``."""
        if jax.process_index() == 0:
            eqx.tree_serialise_leaves(file, self._model)

    # ----------------------------------------------------------------- evaluations
    def _to_fields(self, x) -> jax.Array:
        x = jnp.asarray(x, dtype=jnp.int8).reshape(-1, *self.field_shape)
        self.check_batch(x.shape[0])
        return to_distributed_array(x)

    def _prepare_fn(self, model: VAFQMC) -> Shared:
        if model.ntwist is None:
            return model.prepare()

        # every device prepares the twists of its own samples
        def device(model, members):
            shared = model.prepare(members)
            return shared.phi_in, shared.props, shared.chart

        fn = shmap(device, in_axes=(None, 0), out_axes=0)
        phi_in, props, chart = fn(model, jnp.arange(model.ntwist))
        return Shared(phi_in, props, model.couplings(), chart)

    def prepare(self) -> Shared:
        """
        The field-independent part of the ansatz for the current parameters and
        inputs, see `~quantax_extension.vafqmc.VAFQMC.prepare`. It is computed
        once after every change of the parameters or inputs and kept for all
        sweeps and measurements until the next change, so the reference state and
        the propagators of a twist are diagonalised once, by the device that
        holds the samples of the twist. Only `jacobian` computes them again, with
        their derivatives.
        """
        if self._shared is None:
            self._shared = self._prepare(self._model)
        return self._shared

    def _to_weights(self, w, x: jax.Array) -> jax.Array:
        # in the precision of the model, which the kernels differentiate in
        real = jnp.finfo(self._dtype).dtype
        w = jnp.asarray(w)
        complex_dtype = jnp.result_type(real, jnp.complex64)
        w = w.astype(complex_dtype if jnp.iscomplexobj(w) else real)
        if w.shape != x.shape[:1]:
            raise ValueError(
                f"The weights should have one entry per sample, shape {x.shape[:1]}"
                f", got {w.shape}."
            )
        return to_distributed_array(w)

    def _measure_fn(self, model: VAFQMC, shared: Shared, x, terms: Static):
        backend, strings = model.backend, terms.value

        def kernel(model, ctx, xb):
            return measure(backend, strings, ctx[0], xb), ()

        chunk = self._forward_chunk
        return _evaluate(model, _energy_context, kernel, chunk, x, (), shared)[0]

    def _measure_energy_fn(
        self,
        model: VAFQMC,
        shared: Shared,
        x: jax.Array,
        operators: Static | None = None,
        squared: bool = False,
    ):
        backend, terms = model.backend, model.energy_terms
        # One function for all calls without extras: the particle number comes
        # with the energy for the backends that don't conserve it.
        number = backend.nparticles is None

        def kernel(model, ctx, xb):
            shared, coefs = ctx
            if operators is None and not squared:
                out = measure_energy(
                    backend, terms, shared, model.mu, xb, number, coefs
                )
                return out, ()
            # one contraction matrix for the energy and everything else
            sign, logabs, C = weight_and_contraction(backend, shared, xb)
            eloc, nloc = local_energy(C, terms, model.mu, number, coefs)
            extras = {}
            if number:
                extras["n"] = nloc
            if squared:
                K, U = _hubbard_matrices(model, terms, coefs)
                normal = backend.nparticles is not None  # determinants
                extras["e2"] = hubbard_square(C, K, U, normal_only=normal)
            if operators is not None:
                extras["o"] = jnp.stack(
                    [wick_expectation(C, t) for t in operators.value], -1
                )
            return (sign, logabs, eloc, extras), ()

        chunk = self._forward_chunk
        return _evaluate(model, _energy_context, kernel, chunk, x, (), shared)[0]

    def _operator_terms(self, operators: tuple[Operator, ...]) -> Static:
        """The Wick strings of the operators, one `Static` per tuple of operators,
        so that the same operators reuse one compiled function."""
        key = tuple(id(op) for op in operators)
        cached = self._operators_cache.get(key)
        if cached is None or any(a is not b for a, b in zip(cached[0], operators)):
            cached = (operators, Static(tuple(wick_terms(op) for op in operators)))
            self._operators_cache[key] = cached
        return cached[1]

    def measure(
        self,
        x: jax.Array,
        return_number: bool = False,
        operators: Sequence[Operator] = (),
        return_energy_squared: bool = False,
    ) -> tuple:
        r"""
        Evaluate the weight :math:`W(x)` and the local energy for a batch of field
        configurations of shape ``(nsamples, 2, nlayers, Nsites)``.

        :param return_number:
            Whether to return the local particle number as well. It is the fixed
            number of particles for a backend that conserves it.
        :param operators:
            Operators whose local estimators are returned as well. They come from
            the contraction matrix of the energy, so the samples are propagated
            once for all of them, unlike separate calls of `local_operator`. The
            operators are the same for all twists of a model with twists.
        :param return_energy_squared:
            Whether to return the local estimator of :math:`H^2` as well, from the
            same contraction matrix (`~quantax_extension.fermion_mf.wick.hubbard_square`).
            The variance of the energy is
            :math:`\langle\langle h_2 \rangle\rangle - \langle\langle e \rangle\rangle^2`
            in the reweighted averages over the samples.
        :return:
            ``(sign, logabs, eloc)``: the phase :math:`W / |W|`, the logarithm of
            :math:`|W|` up to a constant, and the local energy
            :math:`e(x) = \langle \phi(\sigma') | H | \phi(\sigma) \rangle / W(x)`,
            with :math:`H - \mu N` in the place of :math:`H` for a model with a
            chemical potential `mu`. They are followed, in this order and only when
            asked for, by the local particle number
            :math:`n(x) = \langle \phi(\sigma') | N | \phi(\sigma) \rangle / W(x)`,
            the local estimator
            :math:`h_2(x) = \langle \phi(\sigma') | H^2 | \phi(\sigma) \rangle / W(x)`
            (again with :math:`H - \mu N`), and the local estimators
            :math:`\langle \phi(\sigma') | O_k | \phi(\sigma) \rangle / W(x)` of the
            operators, shape ``(nsamples, len(operators))``. The phase and the local
            estimators are complex for a model with a twist.
        """
        x = self._to_fields(x)
        model = self._model
        operators = tuple(operators)
        const = model.hubbard.const
        if operators or return_energy_squared:
            terms = self._operator_terms(operators) if operators else None
            out = self._measure_energy(
                model, self.prepare(), x, terms, return_energy_squared
            )
            sign, logabs, eloc, extras = out
            nloc = [extras["n"]] if "n" in extras else []
        else:
            sign, logabs, eloc, *nloc = self._measure_energy(model, self.prepare(), x)
            extras = {}
        out = (sign, logabs, eloc + const)
        if return_number:
            if model.backend.nparticles is not None:
                nloc = [jnp.full(logabs.shape, model.backend.nparticles, logabs.dtype)]
            out += (nloc[0],)
        if return_energy_squared:
            out += (extras["e2"] + 2 * const * eloc + const**2,)
        if operators:
            out += (extras["o"],)
        return out

    def local_operator(self, operator: Operator, x: jax.Array) -> jax.Array:
        r"""
        The local estimator
        :math:`\langle \phi(\sigma') | O | \phi(\sigma) \rangle / W(x)` of an
        operator for a batch of field configurations. The operator is the same for
        all twists of a model with twists. Every call propagates the samples again:
        measure several operators with ``measure(x, operators=...)``.
        """
        cached = self._terms_cache.get(id(operator))
        if cached is None or cached[0] is not operator:
            cached = (operator, Static(wick_terms(operator)))
            self._terms_cache[id(operator)] = cached
        x = self._to_fields(x)
        return self._measure(self._model, self.prepare(), x, cached[1])[2]

    def _jacobian_context(self, model: VAFQMC, member, shared: Shared | None):
        """The field-independent part of the ansatz with its derivatives, for the
        model or for one twist of a batch of twists. It doesn't take `Shared` of
        `prepare`: the reference state and its derivative have to come from the
        same diagonalisation, which fixes the basis of degenerate levels.

        `Shared` is composed of two parts that are differentiated on their own.
        The reference state depends on the parameters of the reference only, and
        the propagators, by far the larger part, don't depend on them: their
        derivative with respect to all parameters at once would be half zeros,
        computed and contracted like the rest."""
        twist = model.twist
        if member is not None and twist is not None:
            twist = twist[member]
        params, static = self.partition(model)
        none = jax.tree.map(lambda _: False, params)
        # the parameters this function knows the place of
        places = [
            lambda m: m.reference.alpha,
            lambda m: m.projector.alpha,
            lambda m: m.trotter,
        ]
        if model.projector_slices is not None:
            places.append(lambda m: m.projector_slices.alpha)
        known = lambda m: tuple(where(m) for where in places)
        mark = eqx.tree_at(known, none, (True,) * len(places))
        others = eqx.filter(params, mark, inverse=True)
        if jax.tree.leaves(others):
            raise NotImplementedError(
                "The model has parameters besides those of the reference, of the "
                "projector and of the Trotter steps."
            )
        spec = eqx.tree_at(lambda m: m.reference.alpha, none, True)
        ref_params, params = eqx.partition(params, spec)
        if model.projector_slices is not None:
            # The per-slice parameters alpha_i of the one-body factors are split
            # from the others, the shared ones of the projector included. Every
            # leaf of `Shared` depends on one alpha_i at most (see
            # `VAFQMC.prepare`), so shifting all of them by the same c gives the
            # derivatives with respect to every alpha_i in one Jacobian (a
            # colouring of the block-diagonal Jacobian).
            spec = eqx.tree_at(lambda m: m.projector_slices.alpha, none, True)
            sliced, params = eqx.partition(params, spec)
            c0 = jnp.zeros(model.projector_slices.nparams, self._dtype)
        else:
            sliced, c0 = None, jnp.zeros(0, self._dtype)
        flat_ref, unravel_ref = jfu.ravel_pytree(ref_params)
        flat, unravel = jfu.ravel_pytree(params)
        nflat = flat.size
        # the parameters outside the reference and the slices, then the shift
        z0 = jnp.concatenate([flat, c0])
        compose = model._compose

        def rebuild(zr: jax.Array, z: jax.Array) -> VAFQMC:
            trees = [unravel_ref(zr), unravel(z[:nflat]), static]
            if sliced is not None:
                trees.append(jax.tree.map(lambda a: a + z[nflat:], sliced))
            return eqx.combine(*trees)

        def reference(zr: jax.Array):
            phi0 = rebuild(zr, z0)._reference_state(twist)
            return phi0, phi0

        # the reference state with its derivative, from one diagonalisation
        dphi0 = None
        if flat_ref.size > 0:
            dphi0, phi0 = jax.jacfwd(reference, has_aux=True)(flat_ref)
        else:
            phi0 = reference(flat_ref)[0]

        def projector(z: jax.Array):
            # composed with the reference state above, which doesn't depend on z
            new = rebuild(flat_ref, z)
            props = new._propagators(twist, new.steps()[1])
            out = Shared(*compose(phi0, props), new.couplings())
            return out, (out, props)

        J = Jc = None
        if z0.size > 0:
            Jz, (shared, props) = jax.jacfwd(projector, has_aux=True)(z0)
            if nflat > 0:
                J = jax.tree.map(lambda j: j[..., :nflat], Jz)
            if sliced is not None:
                Jc = jax.tree.map(lambda j: j[..., nflat:], Jz)
        else:
            shared, props = projector(z0)[1]

        Jref = None
        if dphi0 is not None:
            # `compose` is linear in the reference state: it maps its derivative,
            # with the parameters along the last axis, to that of `phi_in`
            to_phi_in = lambda d: compose(d, props)[0]
            Jref = jax.vmap(to_phi_in, in_axes=-1, out_axes=-1)(dphi0)

        def assemble(d_ref, d_other, d_sliced) -> jax.Array:
            def one(dr, do, ds):
                trees = [unravel_ref(dr), unravel(do)]
                if ds is not None:
                    where = lambda m: m.projector_slices.alpha
                    trees.append(eqx.tree_at(where, sliced, ds))
                # in the order of `get_params_flatten`
                return jfu.ravel_pytree(eqx.combine(*trees))[0]

            return jax.vmap(one)(d_ref, d_other, d_sliced)

        def flat_product(c: jax.Array, j: jax.Array) -> jax.Array:
            # The derivative of a real function with respect to real parameters
            # through complex intermediates is the real part of this product of
            # the cotangent with the derivative of the intermediates.
            return jnp.real(jnp.tensordot(c, j, axes=j.ndim - 1))

        def contract_slices(cot: Shared, Jc: Shared) -> jax.Array:
            # the factor applied first enters only phi_in, the next ones props
            first = _add(map(flat_product, cot.phi_in, Jc.phi_in))
            rest = _add(
                jnp.real(jnp.einsum("bl...,l...p->blp", c, j))
                for c, j in zip(cot.props, Jc.props)
            )
            # from the order of application to alpha_1, ..., alpha_{n+1}
            return jnp.concatenate([first[:, None], rest], axis=1)[:, ::-1]

        def contract(cot: Shared) -> jax.Array:
            """The derivatives with respect to all parameters from the cotangents
            of `Shared` of a batch of samples."""
            nb = cot.lam.shape[0]
            d_ref = d_other = jnp.zeros((nb, 0), self._dtype)
            if Jref is not None:
                d_ref = _add(map(flat_product, cot.phi_in, Jref))
            if J is not None:
                leaves = zip(jax.tree.leaves(cot), jax.tree.leaves(J))
                d_other = _add(flat_product(c, j) for c, j in leaves)
            d_sliced = None if Jc is None else contract_slices(cot, Jc)
            return assemble(d_ref, d_other, d_sliced)

        return shared, model.energy_coefs(twist), contract

    def _jacobian_fn(self, model: VAFQMC, x: jax.Array, a: jax.Array, p):
        backend = model.backend
        terms = model.energy_terms

        def kernel(model, ctx, xb, ab, pb=None):
            shared, coefs, contract = ctx
            b = xb.shape[0]
            # one copy of `shared` per sample, so that a single reverse pass
            # gives the derivative of every sample
            copies = jax.tree.map(lambda a: jnp.broadcast_to(a, (b,) + a.shape), shared)

            def f(sh: Shared):
                phiL, phiR, sdet, logabs, Oinv = overlap(backend, sh, xb)
                logw = backend.power * logabs + log_scalar(backend, sh, xb)
                C = backend.contraction(phiL, phiR, Oinv)
                eloc = local_energy(C, terms, model.mu, coefs=coefs)[0]
                g = jnp.real(ab * eloc)
                if pb is not None:
                    # the phase of the weight changes like the one of det(O)^power
                    g = g + pb * (backend.power * jnp.angle(sdet))
                return logw, g

            (logw, _), pullback = jax.vjp(f, copies)
            one, zero = jnp.ones_like(logw), jnp.zeros_like(logw)
            dlogw = contract(pullback((one, zero))[0])
            # only the sum over the samples of the second derivative is needed
            cot = pullback((zero, one))[0]
            cot = jax.tree.map(lambda a: jnp.sum(a, axis=0, keepdims=True), cot)
            return (dlogw,), (contract(cot)[0],)

        weights = (a,) if p is None else (a, p)
        chunk = self._backward_chunk
        (dlogw,), (explicit,) = _evaluate(
            model, self._jacobian_context, kernel, chunk, x, weights
        )
        return dlogw, explicit

    def jacobian(
        self,
        x: jax.Array,
        weights: ArrayLike,
        phase_weights: ArrayLike | None = None,
    ) -> tuple[jax.Array, jax.Array]:
        r"""
        The derivatives with respect to all parameters that make up the energy
        gradient, for a batch of field configurations with the weights
        :math:`W(x) = |W(x)| e^{i \varphi(x)}` and the local energies :math:`e(x)`
        of `measure`.

        :param weights:
            The weight :math:`a_x` of the local energy of every sample, real or
            complex.
        :param phase_weights:
            The real weight :math:`p_x` of the phase of every sample. They are
            needed for the complex weights of a model with a twist: the phase of a
            real weight has no derivative.
        :return:
            The derivative of :math:`\log |W(x)|` for every sample, of shape
            ``(nsamples, nparams)``, and the sum
            :math:`\sum_x \mathrm{Re}[a_x \partial e(x)] + p_x \partial \varphi(x)`
            of shape ``(nparams,)``, with the parameters ordered as in
            `get_params_flatten`. The gradient only needs this sum, which costs
            one reverse pass for all samples of a chunk.
        """
        if self._nparams == 0:
            raise RuntimeError("The model has no variational parameter.")
        x = self._to_fields(x)
        a = self._to_weights(weights, x)
        p = None if phase_weights is None else self._to_weights(phase_weights, x)
        if p is None and self._model.twist is not None:
            raise ValueError("A model with a twist needs `phase_weights`.")
        return self._jacobian(self._model, x, a, p)
