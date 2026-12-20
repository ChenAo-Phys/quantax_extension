from __future__ import annotations
from functools import partial
from typing import Callable, NamedTuple
import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve
from quantax.optimizer import auto_shift_eig
from quantax.utils import to_replicated_array
from .sampler import AFSamples
from .state import AFState


class Estimate(NamedTuple):
    """A sign-reweighted Monte Carlo estimate."""

    #: The mean :math:`\langle S O \rangle / \langle S \rangle`. For a batch of
    #: twists, the average over the twists of the ratios of the twists, or the
    #: ratio of the averages over the twists with a common sign.
    mean: jax.Array
    #: The statistical error of the mean, assuming independent samples.
    error: jax.Array
    #: The average sign :math:`\langle S \rangle`, averaged over the twists.
    sign: jax.Array


def _by_twist(a: jax.Array, ntwist: int | None) -> jax.Array:
    """An array with one entry per sample, ordered by twist, as one row per twist.
    Without a batch of twists all samples are one row."""
    return a.reshape(1 if ntwist is None else ntwist, -1, *a.shape[1:])


def _ratios(
    sign: jax.Array, oloc: jax.Array, ntwist: int | None, common_sign: bool = False
):
    """``(S, Sbar, means)`` by twist: the real part of the signs, their average and
    the ratio estimate of every twist. With ``common_sign``, the average sign of
    all samples stands for the one of every twist, and ``means`` holds the ratio
    of all samples for every twist. The numerator of one twist over the common
    sign is not used as the estimate of the twist: it is not constant for constant
    ``oloc``, which the gradient relies on.
    """
    S = _by_twist(jnp.real(sign), ntwist)
    Sbar = jnp.mean(S, axis=1)
    num = jnp.mean(_by_twist(jnp.real(sign * oloc), ntwist), axis=1)
    if common_sign:
        Sbar = jnp.broadcast_to(jnp.mean(Sbar), Sbar.shape)
        num = jnp.broadcast_to(jnp.mean(num), num.shape)
    return S, Sbar, num / Sbar


@partial(jax.jit, static_argnames=("ntwist", "common_sign"))
def reweighted_mean(
    sign: jax.Array,
    oloc: jax.Array,
    ntwist: int | None = None,
    common_sign: bool = False,
) -> Estimate:
    r"""
    The ratio estimator
    :math:`\langle\langle \mathrm{Re}(S o) \rangle\rangle / \langle\langle \mathrm{Re}\, S \rangle\rangle`
    of Eq. (14) of the VAFQMC paper for samples drawn from :math:`|W|`, with the
    error from the linearised variance of the ratio.

    :param ntwist:
        The number of twists of a model with a batch of twists. The ratio is then
        taken for every twist, and the result is the average over the twists:
        every twist has its own normalisation, so one ratio of all samples would
        weight the twists by their average signs. The samples have to be ordered
        by twist, with the same number for each, like the fields of a sampler.
        To combine several sweeps, join the samples of every twist, e.g. stack the
        sweeps along a second axis and flatten, not one sweep after the other.
        The ratio of a twist has a bias of the order of the inverse number of its
        samples, which the average over the twists doesn't reduce.
    :param common_sign:
        Whether the twists share one average sign, the one of all samples, as the
        optimizers assume. The result is then the ratio of the averages over the
        twists, :math:`\sum_t D_t E_t / \sum_t D_t` with the average signs
        :math:`D_t` and the energies :math:`E_t` of the twists. Its bias and its
        error decrease with the number of all samples, so a few samples per twist
        are enough, but it weights the twists by their average signs: it differs
        from the average over the twists by the covariance of :math:`D_t` and
        :math:`E_t` over the twists, divided by the average sign. Keep the default
        for measurements. It makes no difference without a batch of twists.
    """
    S, Sbar, means = _ratios(sign, oloc, ntwist, common_sign)
    resid = _by_twist(jnp.real(sign * oloc), ntwist) - means[:, None] * S
    if common_sign:
        # The residuals of a twist don't add up to zero: the twists differ in
        # their means, which is not a statistical error.
        resid = resid - jnp.mean(resid, axis=1, keepdims=True)
    # the residuals are taken around the mean of the same samples
    nper = S.shape[1]
    variances = jnp.sum(resid**2, axis=1) / (nper * max(nper - 1, 1) * Sbar**2)
    error = jnp.sqrt(jnp.sum(variances)) / S.shape[0]
    return Estimate(jnp.mean(means), error, jnp.mean(Sbar))


class _Gradient(NamedTuple):
    """The energy gradient ``grad = explicit + obar.T @ ebar`` and its pieces."""

    estimate: Estimate
    #: The full gradient, shape ``(nparams,)``.
    grad: jax.Array
    #: Derivatives of log|W|, centred for every twist and divided by
    #: sqrt(nsamples), ``(nsamples, nparams)``, times the factor of
    #: `_energy_gradient` that makes the covariances unbiased.
    obar: jax.Array
    #: Centred, sign-weighted local energies divided by sqrt(nsamples), times the
    #: same factor.
    ebar: jax.Array
    #: The part of the gradient from the derivatives of the local energy and of
    #: the phase of the weight.
    explicit: jax.Array


@partial(jax.jit, static_argnames="ntwist")
def _cotangents(sign: jax.Array, eloc: jax.Array, ntwist: int | None):
    """The weights ``(a, p)`` of the derivatives of the local energies and of the
    phases of the weights in the energy gradient, see `_energy_gradient` and
    `~quantax_extension.vafqmc.AFState.jacobian`."""
    _, Sbar, means = _ratios(sign, eloc, ntwist, common_sign=True)
    norm = sign.size * Sbar[:, None]
    S, e = _by_twist(sign, ntwist), _by_twist(eloc, ntwist)
    a = S / norm
    p = -jnp.imag(S * (e - means[:, None])) / norm
    return a.reshape(-1), p.reshape(-1)


@partial(jax.jit, static_argnames="ntwist")
def _energy_gradient(sign, eloc, dlogw, explicit, ntwist=None) -> _Gradient:
    r"""
    Energy and its gradient, Eq. (16) of the VAFQMC paper for weights
    :math:`W = |W| S` with the phase :math:`S = e^{i \varphi}`,

    .. math::

        \partial E = \frac{\langle\langle \mathrm{Re}\, S [\partial e
        + (e - E) (\partial \log |W| + i \partial \varphi)] \rangle\rangle}
        {\langle\langle \mathrm{Re}\, S \rangle\rangle}.

    The term with :math:`\partial \log |W|` is written as
    :math:`\bar O^T \bar\epsilon`, where :math:`F = \bar O^T \bar O` is the Fisher
    matrix of the sampling distribution. The other terms are the sum ``explicit``
    of `~quantax_extension.vafqmc.AFState.jacobian` with the weights of
    `_cotangents`; the phase of a real weight has no derivative.

    With a batch of twists, the twists share one average sign, the one of all
    samples (``common_sign`` of `reweighted_mean`). The few samples of one twist
    give a poor estimate of its own average sign, which is a denominator and can
    even vanish, and the average sign is assumed to depend little on the twist.
    The energy is then the ratio of the averages over the twists,
    :math:`\sum_t D_t E_t / \sum_t D_t` with the average signs :math:`D_t` and the
    energies :math:`E_t` of the twists, and the formula above is its gradient
    with the averages taken over all samples: :math:`E` is this energy for every
    twist, so the gradient still vanishes for constant local energies. Only
    :math:`\partial \log |W|` is centred for every twist, as every twist has its
    own sampling distribution.

    The covariance of :math:`n` samples centred by their own mean is
    :math:`1 - 1/n` times the true one. This matters for a batch of twists, where
    :math:`n` is the number of samples of one twist and more twists don't reduce
    the bias, so :math:`\bar O` and :math:`\bar\epsilon` carry the factor
    :math:`\sqrt{n / (n - 1)}`, which corrects both the gradient and :math:`F`.
    """
    est = reweighted_mean(sign, eloc, ntwist, common_sign=True)
    S, Sbar, means = _ratios(sign, eloc, ntwist, common_sign=True)
    nsamples, nper = sign.size, S.shape[1]
    scale = jnp.sqrt(nper / (max(nper - 1, 1) * nsamples))
    resid = jnp.real(
        _by_twist(sign, ntwist) * (_by_twist(eloc, ntwist) - means[:, None])
    )
    ebar = (scale * resid / Sbar[:, None]).reshape(-1)
    O = _by_twist(dlogw, ntwist)
    obar = scale * (O - jnp.mean(O, axis=1, keepdims=True))
    obar = obar.reshape(dlogw.shape)
    return _Gradient(est, explicit + ebar @ obar, obar, ebar, explicit)


@jax.jit
def _sr_solve(obar, grad, rshift, ashift):
    # Fisher matrix of the sampling distribution |W|, Eq. (18)
    F = obar.T @ obar
    F = F + jnp.diag(rshift * jnp.diagonal(F) + ashift)
    return solve(F, grad, assume_a="pos")


class _Optimizer:
    def __init__(self, state: AFState):
        self._state = state
        self._estimate = None
        self._number = None

    @property
    def state(self) -> AFState:
        return self._state

    @property
    def energy(self) -> float | None:
        r"""Energy of the last step, the one of :math:`H - \mu N` for a model with
        a chemical potential. With a batch of twists, the estimate with the common
        sign of `reweighted_mean`, which weights the twists by their average
        signs: measure the average over the twists with the default of
        `reweighted_mean`, on more samples per twist."""
        return None if self._estimate is None else float(self._estimate.mean)

    @property
    def energy_error(self) -> float | None:
        """Statistical error of the energy of the last step."""
        return None if self._estimate is None else float(self._estimate.error)

    @property
    def sign(self) -> float | None:
        """Average sign of the last step, averaged over the twists."""
        return None if self._estimate is None else float(self._estimate.sign)

    @property
    def particle_number(self) -> float | None:
        """Particle number of the last step: the fixed number of a backend that
        conserves it, and the estimate from the samples otherwise, with the same
        common sign of the twists as the energy."""
        fixed = self._state.model.backend.nparticles
        if fixed is not None:
            return float(fixed)
        return None if self._number is None else float(self._number.mean)

    @property
    def particle_number_error(self) -> float | None:
        """Statistical error of the particle number of the last step."""
        if self._state.model.backend.nparticles is not None:
            return 0.0
        return None if self._number is None else float(self._number.error)

    def _gradient(self, samples: AFSamples | jax.Array) -> _Gradient:
        if not isinstance(samples, AFSamples):
            samples = AFSamples(samples)
        state = self._state
        ntwist = state.ntwist
        if ntwist is not None and samples.nsamples < 2 * ntwist:
            raise ValueError(
                "The gradient needs at least 2 samples for every twist, got "
                f"{samples.nsamples} samples for {ntwist} twists."
            )
        if state.model.backend.nparticles is None:
            # the particle number comes from the contractions of the local energy
            sign, _, eloc, nloc = state.measure(samples.fields, return_number=True)
            samples.nloc = nloc
            self._number = reweighted_mean(sign, nloc, ntwist, common_sign=True)
        else:
            sign, _, eloc = state.measure(samples.fields)
        samples.sign, samples.eloc = sign, eloc
        a, p = _cotangents(sign, eloc, ntwist)
        # the weights are complex with a twist, and their phases have derivatives
        p = p if state.twist is not None else None
        dlogw, explicit = state.jacobian(samples.fields, a, p)
        out = _energy_gradient(sign, eloc, dlogw, explicit, ntwist)
        self._estimate = out.estimate
        return out

    def get_gradient(self, samples: AFSamples | jax.Array) -> jax.Array:
        """The energy gradient with respect to all parameters."""
        return self._gradient(samples).grad


class SR(_Optimizer):
    r"""
    Stochastic reconfiguration for VAFQMC: the step
    :math:`\delta\theta = F^{-1} \partial E / \partial \theta` with the Fisher
    matrix :math:`F = \bar O^T \bar O` of the sampling distribution :math:`|W|`,
    Eqs. (16-18) of the VAFQMC paper.

    With more samples than parameters, :math:`F` is formed and inverted with the
    regularisation of the paper. With more parameters than independent rows of
    :math:`\bar O` (the samples minus one per twist), :math:`F` is singular, and
    the step is computed by a least-squares solver of quantax in the space of the
    samples (MinSR).
    """

    def __init__(
        self,
        state: AFState,
        rshift: float = 0.01,
        ashift: float = 1e-8,
        solver: Callable[..., jax.Array] | None = None,
    ):
        r"""
        :param state: The state to be optimized.
        :param rshift:
            The relative shift :math:`\epsilon` of the regularisation
            :math:`F_{ii} \to (1 + \epsilon) F_{ii}`, 0.01 in the VAFQMC paper.
        :param ashift: An absolute shift added to the diagonal of :math:`F`.
        :param solver:
            A solver of quantax for :math:`\bar O x = b`, e.g.
            `quantax.optimizer.auto_shift_eig`, which chooses between SR and
            MinSR by the shape of :math:`\bar O`. By default, the direct solution
            with ``rshift`` and ``ashift`` if :math:`\bar O` has at least as many
            independent rows as parameters, and ``auto_shift_eig()`` otherwise. A
            given solver is used in both cases, with its own regularisation.

            The part of the gradient from the derivative of the local energy,
            :math:`g_1`, is not of the form :math:`\bar O^T b`. The solver first
            finds :math:`b_1` with :math:`\bar O^T b_1 \approx g_1`, which drops
            the component of :math:`g_1` on which :math:`F` vanishes.
        """
        super().__init__(state)
        self._rshift = rshift
        self._ashift = ashift
        self._solver = solver
        self._minsr = None

    def get_step(self, samples: AFSamples | jax.Array) -> jax.Array:
        r"""
        The step :math:`\delta\theta` for the given samples, to be scaled by the
        learning rate and applied by `~quantax_extension.vafqmc.AFState.update`.
        """
        g = self._gradient(samples)
        nsamples, nparams = g.obar.shape
        solver = self._solver
        # the rows of obar of every twist add up to zero
        rank = nsamples - (self._state.ntwist or 1)
        if solver is None and nparams > rank:
            if self._minsr is None:
                self._minsr = auto_shift_eig()
            solver = self._minsr
        if solver is None:
            step = _sr_solve(g.obar, g.grad, self._rshift, self._ashift)
        else:
            b1 = solver(g.obar.T, g.explicit)
            step = solver(g.obar, g.ebar + b1)
        return to_replicated_array(step)
