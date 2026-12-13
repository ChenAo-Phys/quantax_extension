import numpy as np
import pytest
import jax.numpy as jnp
from quantax_extension import vafqmc as vaq
from _cases import build, exact, exact_energy


@pytest.mark.parametrize("per_slice", [False, True])
@pytest.mark.parametrize("case", ["det", "det_mixing", "bcs", "hfb"])
def test_energy_gradient_matches_finite_differences(case, per_slice):
    """Eq. (16) of the VAFQMC paper, evaluated with exact weights over all field
    configurations, is the derivative of the exact energy of the ansatz. With
    ``per_slice``, this checks the coloured Jacobian of `AFState.jacobian`."""
    tau = 0.8 if case in ("bcs", "hfb") else None
    state = vaq.AFState(build(case, tau, per_slice))
    theta = np.asarray(state.get_params_flatten())
    _, x, W, e = exact(state.model)

    sign, logabs, eloc = (np.asarray(v) for v in state.measure(x))
    dlogw, deloc = (np.asarray(v) for v in state.jacobian(x))
    assert dlogw.shape == deloc.shape == (len(x), state.nparams)
    w = np.exp(logabs - logabs.max())
    norm = np.sum(w * sign)
    E = np.sum(w * sign * eloc) / norm
    grad = (w * sign) @ deloc + (w * sign * (eloc - E)) @ dlogw
    grad /= norm

    eps = 1e-5
    fd = np.zeros_like(theta)
    for p in range(theta.size):
        d = np.zeros_like(theta)
        d[p] = eps
        state.set_params_flatten(jnp.asarray(theta + d))
        Ep = exact_energy(state.model)
        state.set_params_flatten(jnp.asarray(theta - d))
        fd[p] = (Ep - exact_energy(state.model)) / (2 * eps)
    assert np.allclose(grad, fd, atol=1e-6, rtol=1e-5)
    assert np.abs(fd).max() > 1e-3  # the test is not vacuous
