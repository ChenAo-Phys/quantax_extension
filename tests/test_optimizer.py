import numpy as np
import pytest
import scipy.optimize
import jax.numpy as jnp
from quantax_extension import vafqmc as vaq
from _cases import build, exact, exact_energy, jacobian


def test_reweighted_mean():
    sign = jnp.array([1.0, 1.0, -1.0, 1.0])
    oloc = jnp.array([1.0, 2.0, 3.0, 4.0])
    est = vaq.reweighted_mean(sign, oloc)
    assert np.isclose(est.mean, (1 + 2 - 3 + 4) / 2)
    assert np.isclose(est.sign, 0.5) and est.error > 0


@pytest.mark.parametrize("per_slice", [False, True])
def test_chunked_evaluation_matches(per_slice):
    state = vaq.AFState(build("det_mixing", per_slice=per_slice))
    chunked = vaq.AFState(state.model, max_parallel=(8, 4))
    _, x, _, _ = exact(state.model)
    x = x[:64]
    for a, b in zip(state.measure(x), chunked.measure(x)):
        assert np.allclose(a, b)
    for a, b in zip(jacobian(state, x), jacobian(chunked, x)):
        assert np.allclose(a, b)


def _exact_energy_fn(state):
    def f(theta):
        state.set_params_flatten(jnp.asarray(theta))
        return exact_energy(state.model)

    return f


def test_sr_reaches_exact_optimum():
    state = vaq.AFState(build("det"))
    f = _exact_energy_fn(state)
    theta0 = np.asarray(state.get_params_flatten())
    E0 = f(theta0)
    best = scipy.optimize.minimize(f, theta0, method="BFGS", options=dict(gtol=1e-4))
    assert best.fun < E0 - 1e-3  # there is something to optimize

    state.set_params_flatten(jnp.asarray(theta0))
    sampler = vaq.AFSampler(state, 2048, thermal_sweeps=20)
    optimizer = vaq.SR(state)
    for _ in range(60):
        step = optimizer.get_step(sampler.sweep())
        state.update(0.1 * step)
    E1 = f(np.asarray(state.get_params_flatten()))
    assert E1 < E0 - 0.8 * (E0 - best.fun)
    E, dE, sign = optimizer.energy, optimizer.energy_error, optimizer.sign
    assert E is not None and dE is not None and sign is not None
    assert abs(E - E1) < 6 * dE + 1e-3
    assert 0 < sign <= 1


def test_adam_lowers_energy():
    state = vaq.AFState(build("det"))
    f = _exact_energy_fn(state)
    theta0 = np.asarray(state.get_params_flatten())
    E0 = f(theta0)
    state.set_params_flatten(jnp.asarray(theta0))
    sampler = vaq.AFSampler(state, 2048, thermal_sweeps=20)
    optimizer = vaq.Adam(state)
    for _ in range(40):
        state.update(0.02 * optimizer.get_step(sampler.sweep()))
    assert f(np.asarray(state.get_params_flatten())) < E0 - 1e-3


def test_save_and_load(tmp_path):
    state = vaq.AFState(build("det"))
    state.update(0.1 * jnp.ones(state.nparams))
    file = tmp_path / "params.eqx"
    state.save(file)
    loaded = vaq.AFState(state.model, param_file=file)
    assert np.allclose(loaded.get_params_flatten(), state.get_params_flatten())


def test_sr_with_quantax_solver_matches_direct_solution():
    """With many samples and a well-conditioned Fisher matrix, the least-squares
    solver of quantax gives the same step as the direct solution."""
    from quantax.optimizer import auto_shift_eig

    state = vaq.AFState(build("det"))
    sampler = vaq.AFSampler(state, 1024, thermal_sweeps=10)
    samples = sampler.sweep()
    direct = vaq.SR(state, rshift=0.0, ashift=1e-10).get_step(samples)
    solver = auto_shift_eig(rshift=0.0, ashift=1e-10)
    lstsq = vaq.SR(state, solver=solver).get_step(samples)
    assert np.allclose(direct, lstsq, rtol=1e-4, atol=1e-6)


def test_sr_with_more_parameters_than_samples():
    import quantax as qtx
    from quantax.operator import Hubbard

    qtx.sites.Chain(4, boundary=-1, particle_type="spinful_fermion", Nparticles=(2, 2))
    proj = vaq.site_field_terms(0.05, 0.1) + [vaq.hopping(0.1, group="site")]
    model = vaq.VAFQMC(Hubbard(4.0), 0.6, None, proj, nslices=1)
    state = vaq.AFState(model)
    nsamples = 8
    assert state.nparams == 12 > nsamples
    sampler = vaq.AFSampler(state, nsamples, thermal_sweeps=10)
    optimizer = vaq.SR(state)
    samples = sampler.sweep()
    step = np.asarray(optimizer.get_step(samples))
    assert np.all(np.isfinite(step))

    g = optimizer._gradient(samples)
    obar, grad = np.asarray(g.obar), np.asarray(g.grad)
    # MinSR: the step lies in the space spanned by the samples
    coef = np.linalg.lstsq(obar.T, step, rcond=None)[0]
    assert np.allclose(obar.T @ coef, step, atol=1e-8 * np.abs(step).max())
    # and it is a descent direction
    assert grad @ step > 0
