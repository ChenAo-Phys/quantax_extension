from __future__ import annotations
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

    #: The mean :math:`\langle S O \rangle / \langle S \rangle`.
    mean: jax.Array
    #: The statistical error of the mean, assuming independent samples.
    error: jax.Array
    #: The average sign :math:`\langle S \rangle`.
    sign: jax.Array


@jax.jit
def reweighted_mean(sign: jax.Array, oloc: jax.Array) -> Estimate:
    r"""
    The ratio estimator
    :math:`\langle\langle \mathrm{Re}(S o) \rangle\rangle / \langle\langle \mathrm{Re}\, S \rangle\rangle`
    of Eq. (14) of the VAFQMC paper for samples drawn from :math:`|W|`, with the
    error from the linearised variance of the ratio.
    """
    S = jnp.real(sign)
    num = jnp.real(sign * oloc)
    Sbar = jnp.mean(S)
    mean = jnp.mean(num) / Sbar
    resid = num - mean * S
    error = jnp.sqrt(jnp.mean(resid**2) / resid.size) / jnp.abs(Sbar)
    return Estimate(mean, error, Sbar)


class _Gradient(NamedTuple):
    """The energy gradient ``grad = explicit + obar.T @ ebar`` and its pieces."""

    estimate: Estimate
    #: The full gradient, shape ``(nparams,)``.
    grad: jax.Array
    #: Centred derivatives of log|W| divided by sqrt(nsamples), ``(nsamples, nparams)``.
    obar: jax.Array
    #: Centred, sign-weighted local energies divided by sqrt(nsamples).
    ebar: jax.Array
    #: The part of the gradient from the derivative of the local energy.
    explicit: jax.Array


@jax.jit
def _energy_gradient(sign, eloc, dlogw, deloc) -> _Gradient:
    r"""
    Energy and its gradient, Eq. (16) of the VAFQMC paper with real weights,

    .. math::

        \partial E = \frac{\langle\langle S [\partial e + (e - E) \partial \log |W|] \rangle\rangle}
        {\langle\langle S \rangle\rangle}.

    The second term is written as :math:`\bar O^T \bar\epsilon`, where
    :math:`F = \bar O^T \bar O` is the Fisher matrix of the sampling distribution.
    """
    est = reweighted_mean(sign, eloc)
    S = jnp.real(sign)
    nsamples = S.size
    resid = S * (jnp.real(eloc) - est.mean)
    explicit = S @ deloc / (nsamples * est.sign)
    obar = (dlogw - jnp.mean(dlogw, axis=0, keepdims=True)) / jnp.sqrt(nsamples)
    ebar = resid / (jnp.sqrt(nsamples) * est.sign)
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

    @property
    def state(self) -> AFState:
        return self._state

    @property
    def energy(self) -> float | None:
        """Energy of the last step."""
        return None if self._estimate is None else float(self._estimate.mean)

    @property
    def energy_error(self) -> float | None:
        """Statistical error of the energy of the last step."""
        return None if self._estimate is None else float(self._estimate.error)

    @property
    def sign(self) -> float | None:
        """Average sign of the last step."""
        return None if self._estimate is None else float(self._estimate.sign)

    def _gradient(self, samples: AFSamples | jax.Array) -> _Gradient:
        if not isinstance(samples, AFSamples):
            samples = AFSamples(samples)
        sign, _, eloc = self._state.measure(samples.fields)
        samples.sign, samples.eloc = sign, eloc
        dlogw, deloc = self._state.jacobian(samples.fields)
        out = _energy_gradient(sign, eloc, dlogw, deloc)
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
    regularisation of the paper. With more parameters than samples, :math:`F` is
    singular, and the step is computed by a least-squares solver of quantax in the
    space of the samples (MinSR).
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
            with ``rshift`` and ``ashift`` if there are at least as many samples
            as parameters, and ``auto_shift_eig()`` otherwise. A given solver is
            used in both cases, with its own regularisation.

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
        if solver is None and nparams > nsamples:
            if self._minsr is None:
                self._minsr = auto_shift_eig()
            solver = self._minsr
        if solver is None:
            step = _sr_solve(g.obar, g.grad, self._rshift, self._ashift)
        else:
            b1 = solver(g.obar.T, g.explicit)
            step = solver(g.obar, g.ebar + b1)
        return to_replicated_array(step)


class Adam(_Optimizer):
    """Adam on the plain energy gradient."""

    def __init__(
        self, state: AFState, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8
    ):
        super().__init__(state)
        self._b1, self._b2, self._eps = b1, b2, eps
        self._m = jnp.zeros(state.nparams, state.dtype)
        self._v = jnp.zeros(state.nparams, state.dtype)
        self._t = 0

    def get_step(self, samples: AFSamples | jax.Array) -> jax.Array:
        r"""
        The step :math:`\delta\theta` for the given samples, to be scaled by the
        learning rate and applied by `~quantax_extension.vafqmc.AFState.update`.
        """
        grad = jnp.asarray(self._gradient(samples).grad)
        self._t += 1
        self._m = self._b1 * self._m + (1 - self._b1) * grad
        self._v = self._b2 * self._v + (1 - self._b2) * grad**2
        m_hat = self._m / (1 - self._b1**self._t)
        v_hat = self._v / (1 - self._b2**self._t)
        return to_replicated_array(m_hat / (jnp.sqrt(v_hat) + self._eps))
