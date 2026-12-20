"""A batch of twists: ``VAFQMC(..., twist=array of shape (ntwist, ndim))``. The
samples are ordered by twist, and every twist is diagonalised once."""

import logging
import numpy as np
import pytest
import jax
import jax.numpy as jnp
import jax.random as jr
import quantax as qtx
from quantax.operator import Hubbard, number_u, number_d, create_u, annihilate_u
from quantax.sites import Sites
from quantax_extension import vafqmc as vaq
from quantax_extension.vafqmc.optimizer import _cotangents, _energy_gradient
from quantax_extension.vafqmc.sampler import sweep_fields
from _cases import SQUARE_SHELLS, build_twisted, chart_is_valid, exact, exact_energy
from _cases import hopping_matrix, twisted_hubbard

CASES = ["det", "det_mixing", "bcs", "hfb"]
#: 4 twists, a multiple of the number of emulated devices
TWISTS = np.array([[0.0], [0.9], [-1.7], [2.6]])
#: 8 twists: two for each of 4 devices
TWISTS8 = np.concatenate([TWISTS, TWISTS + 0.37])
NPER = 8


def _fields(state, nper=NPER, seed=0):
    ntwist = len(TWISTS) if state.ntwist is None else state.ntwist
    shape = (ntwist * nper, *state.field_shape)
    x = np.random.default_rng(seed).choice([-1, 1], size=shape)
    return jnp.asarray(x, jnp.int8)


def _number(value: float | None) -> float:
    assert value is not None
    return value


def _weights(n, seed=1):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n) + 1j * rng.standard_normal(n), rng.standard_normal(n)


def _evaluate(state, x, a, p):
    """Everything a state computes for the fields x, as numpy arrays: the outputs
    of measure, a local operator, and the two outputs of jacobian."""
    hop = create_u(0) @ annihilate_u(1) + create_u(1) @ annihilate_u(0)
    op = number_u(0) + number_d(1) + 0.5 * hop
    out = state.measure(x, return_number=True)
    out += (state.local_operator(op, x),)
    out += state.jacobian(x, a, p)
    return [np.asarray(v) for v in out]


def _single_twists(case, x, a, p, twists=TWISTS, **kwargs):
    """`_evaluate` for one model per twist, on the samples of the twist: the
    per-sample outputs joined, and the sums added."""
    nper = len(x) // len(twists)
    parts, states = [], []
    for t, theta in enumerate(twists):
        sl = slice(t * nper, (t + 1) * nper)
        state = vaq.AFState(build_twisted(case, float(theta[0]), **kwargs))
        parts.append(_evaluate(state, x[sl], a[sl], p[sl]))
        states.append(state)
    *per, explicit = zip(*parts)
    return [np.concatenate(v) for v in per] + [np.sum(explicit, axis=0)], states


@pytest.mark.parametrize("per_slice", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_batch_of_twists_matches_single_twists(case, per_slice):
    model = build_twisted(case, TWISTS, per_slice=per_slice)
    state = vaq.AFState(model)
    assert state.ntwist == model.ntwist == len(TWISTS)
    assert state.twist is not None and state.twist.shape == TWISTS.shape
    x = _fields(state)
    a, p = _weights(len(x))
    out = _evaluate(state, x, a, p)
    ref, singles = _single_twists(case, x, a, p, per_slice=per_slice)
    assert len(out) == len(ref) == 7
    for u, v in zip(out, ref):
        assert u.shape == v.shape
        assert np.allclose(u, v, rtol=1e-8, atol=1e-8)

    # the field-independent part has one entry per twist, computed once
    shared = model.prepare()
    gaps = np.asarray(state.reference_gaps())
    assert gaps.shape == (len(TWISTS),) and state.reference_gap() == gaps.min()
    for t, single in enumerate(singles):
        one = single.model.prepare()
        for u, v in zip(shared.props, one.props):
            assert np.allclose(u[t], v, atol=1e-12)
        for u, v in zip(shared.phi_in, one.phi_in):
            u, v = np.asarray(u[t]), np.asarray(v)
            assert np.allclose(u @ np.linalg.pinv(u), v @ np.linalg.pinv(v), atol=1e-10)
        assert np.isclose(gaps[t], single.reference_gap())
        if model.chart is not None:
            assert single.model.chart is not None
            assert chart_is_valid(single.model, model.chart[t])
    assert np.allclose(shared.lam, singles[0].model.prepare().lam)
    assert state.nparams == singles[0].nparams
    assert np.allclose(state.get_params_flatten(), singles[0].get_params_flatten())


def _grid_model(twist, backend):
    """A model of every backend on a 4x3 grid, with next-nearest hoppings."""
    Sites._SITES = None
    if backend == "det":
        qtx.sites.Grid([4, 3], particle_type="spinful_fermion", Nparticles=(5, 5))
        ref = [vaq.spin_field(0.4, staggered=True)]
        proj = [vaq.hopping(0.1, axis=0), vaq.hopping(0.05, 2)]
        mu = None
    else:
        qtx.sites.Grid([4, 3], particle_type="spinful_fermion")
        ref = [vaq.singlet_pairing(0.4, 1, "d"), vaq.chemical_potential(0.3)]
        proj = [vaq.hopping(0.1, axis=0), vaq.singlet_pairing(0.2, 0)]
        if backend == "hfb":
            ref.append(vaq.spin_field(0.3, axis="x", staggered=True))
        mu = 1.0
    H = Hubbard(4.0, [1.0, 0.3], [1, 2])
    model = vaq.VAFQMC(H, 0.8, ref, proj, twist=twist, nslices=1, mu=mu)
    assert model.backend.name == backend
    return model


@pytest.mark.parametrize("backend", ["det", "bcs", "hfb"])
def test_twists_with_two_angles_on_a_grid(backend):
    """Twists along both axes of a two-dimensional lattice: the batch against the
    single twists, and the Hamiltonian of every twist against quantax."""
    twists = np.random.default_rng(5).uniform(-np.pi, np.pi, (len(TWISTS), 2))
    model = _grid_model(twists, backend)
    state = vaq.AFState(model)
    x = _fields(state)
    a, p = _weights(len(x))
    out = [np.asarray(v) for v in state.measure(x, return_number=True)]
    out += [np.asarray(v) for v in state.jacobian(x, a, p)]
    assert np.mean(np.abs(np.imag(out[0]))) > 0.02
    kd = jr.key_data(jr.split(jr.key(3), len(x)))
    n = jnp.int32(2)
    swept, _, _ = sweep_fields(model.backend, model.prepare(), x, kd, n, 4, 1)
    K = np.asarray(model.hamiltonian_matrix())
    mu = 0.0 if model.mu is None else float(model.mu)

    explicit = 0
    for t, twist in enumerate(twists):
        sl = slice(t * NPER, (t + 1) * NPER)
        single = _grid_model(twist, backend)
        one = vaq.AFState(single)
        ref = one.measure(x[sl], return_number=True) + one.jacobian(x[sl], a[sl], p[sl])
        for u, v in zip(out[:5], ref[:5]):
            assert np.allclose(u[sl], v, rtol=1e-8, atol=1e-8)
        explicit = explicit + np.asarray(ref[5])
        chains, _, _ = sweep_fields(
            single.backend, single.prepare(), x[sl], kd[sl], n, 4, 1
        )
        assert np.array_equal(swept[sl], chains)
        # on the lattice of `single`, which is the one of all twists
        H = twisted_hubbard(4.0, [1.0, 0.3], SQUARE_SHELLS, twist)
        Kq = hopping_matrix(H, K.shape[-1]) - mu * np.eye(K.shape[-1])
        assert np.allclose(K[t], Kq, atol=1e-13)
    assert np.allclose(out[5], explicit, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("chunks", [(4, 4), (5, 3), (16, 16), (24, 24), (8, 8)])
def test_chunked_evaluation_of_twists(chunks):
    """Chunks smaller than the samples of a twist, with a rest, of several twists,
    and of several twists with a rest of twists."""
    model = build_twisted("bcs", TWISTS, per_slice=True)
    state = vaq.AFState(model)
    x = _fields(state)
    a, p = _weights(len(x))
    ref = _evaluate(state, x, a, p)
    chunked = vaq.AFState(model, max_parallel=chunks)
    for u, v in zip(_evaluate(chunked, x, a, p), ref):
        assert np.allclose(u, v, rtol=1e-8, atol=1e-8)


def test_batch_arguments():
    ndev = jax.device_count()
    state = vaq.AFState(build_twisted("bcs", TWISTS))
    x = _fields(state)
    # 12 samples fill 1, 2 or 4 devices, but not 8 twists
    eight = vaq.AFState(build_twisted("bcs", np.concatenate([TWISTS, TWISTS + 0.1])))
    with pytest.raises(ValueError, match="multiple of the number of twists"):
        eight.measure(x[:12])
    with pytest.raises(ValueError, match="multiple of the number of twists"):
        vaq.AFSampler(eight, 12)
    a, p = _weights(len(x))
    with pytest.raises(ValueError, match="phase_weights"):
        state.jacobian(x, a)
    with pytest.raises(ValueError, match="one entry per sample"):
        state.jacobian(x, a[:-1], p)
    optimizer = vaq.SR(state)
    with pytest.raises(ValueError, match="at least 2 samples"):
        optimizer.get_step(x[::NPER])
    if ndev > 1:
        three = vaq.AFState(build_twisted("bcs", TWISTS[:3]))
        with pytest.raises(ValueError, match="multiple of the number of devices"):
            three.measure(_fields(three)[: 3 * ndev])
    # an open shell is reported with its twist
    with pytest.raises(ValueError, match="for the twist 1"):
        qtx.sites.Sites._SITES = None
        qtx.sites.Chain(4, particle_type="spinful_fermion", Nparticles=(2, 2))
        H = qtx.operator.Hubbard(4.0)
        vaq.VAFQMC(H, 0.5, twist=[[0.7], [0.0]])


@pytest.mark.parametrize("case", ["det", "bcs", "hfb"])
def test_sweep_of_twists_matches_single_twists(case):
    """The chains of every twist are those of a model with this twist alone, and
    they don't depend on the delay."""
    model = build_twisted(case, TWISTS)
    backend = model.backend
    x = _fields(vaq.AFState(model))
    kd = jr.key_data(jr.split(jr.key(3), len(x)))
    n = jnp.int32(2)
    shared = model.prepare()
    # refresh=1: the inverses of a chain don't depend on the other chains
    out, _, nacc = sweep_fields(backend, shared, x, kd, n, 2, 1)
    assert not np.array_equal(out, x)
    for t, theta in enumerate(TWISTS):
        sl = slice(t * NPER, (t + 1) * NPER)
        single = build_twisted(case, float(theta[0]))
        one, _, nacc1 = sweep_fields(
            single.backend, single.prepare(), x[sl], kd[sl], n, 2, 1
        )
        assert np.array_equal(out[sl], one) and np.array_equal(nacc[sl], nacc1)
    for delay, refresh in ((1, 1), (3, None), (1, None)):
        other, _, _ = sweep_fields(backend, shared, x, kd, n, delay, refresh)
        assert np.array_equal(other, out)


@pytest.mark.parametrize("case", ["det", "bcs", "hfb"])
def test_gradient_is_the_average_over_twists(case):
    """Energy, particle number and gradient of a batch of twists are the averages
    of those of the twists, each with its own ratio estimate."""
    state = vaq.AFState(build_twisted(case, TWISTS))
    optimizer = vaq.SR(state)
    nper = 32
    x = _fields(state, nper)
    samples = vaq.AFSamples(x)
    g = optimizer._gradient(samples)
    T = len(TWISTS)

    energies, errors, signs, numbers, grads = [], [], [], [], []
    for t, theta in enumerate(TWISTS):
        single = vaq.AFState(build_twisted(case, float(theta[0])))
        opt = vaq.SR(single)
        grads.append(np.asarray(opt._gradient(x[t * nper : (t + 1) * nper]).grad))
        energies.append(_number(opt.energy))
        errors.append(_number(opt.energy_error))
        signs.append(_number(opt.sign))
        numbers.append(_number(opt.particle_number))
    energy = _number(optimizer.energy)
    assert np.isclose(energy, np.mean(energies))
    error = _number(optimizer.energy_error)
    assert np.isclose(error, np.sqrt(np.sum(np.square(errors))) / T)
    assert np.isclose(_number(optimizer.sign), np.mean(signs))
    assert np.isclose(_number(optimizer.particle_number), np.mean(numbers))
    assert np.allclose(g.grad, np.mean(grads, axis=0), rtol=1e-7, atol=1e-9)
    assert np.abs(g.grad).max() > 1e-2

    # the derivatives of log|W| are centred for every twist
    obar = np.asarray(g.obar).reshape(T, nper, -1)
    assert np.allclose(obar.sum(axis=1), 0, atol=1e-10)
    assert samples.sign is not None and samples.eloc is not None
    est = vaq.reweighted_mean(samples.sign, samples.eloc, T)
    assert np.isclose(est.mean, energy)
    # one ratio of all samples weights the twists by their signs
    pooled = vaq.reweighted_mean(samples.sign, samples.eloc)
    assert abs(float(pooled.mean) - energy) > 1e-6
    step = np.asarray(optimizer.get_step(samples))
    assert np.all(np.isfinite(step)) and np.asarray(g.grad) @ step > 0


@pytest.mark.parametrize("case", ["det", "bcs", "hfb"])
def test_sampled_twist_average_matches_exact(case):
    """The chains of every twist follow |W| of their twist: the energy of every
    twist and the twist average against the exact energies of the ansatz."""
    model = build_twisted(case, TWISTS, tau=0.6)
    state = vaq.AFState(model)
    T, nper = len(TWISTS), 2048
    exact_E = []
    for theta in TWISTS:
        exact_E.append(exact_energy(build_twisted(case, float(theta[0]), tau=0.6)))
    assert np.ptp(exact_E) > 0.02  # the twists differ

    qtx.set_random_seed(1)
    sampler = vaq.AFSampler(state, T * nper, thermal_sweeps=30)
    sign, _, eloc = state.measure(sampler.sweep().fields)
    est = vaq.reweighted_mean(sign, eloc, T)
    assert abs(float(est.mean) - np.mean(exact_E)) < 5 * float(est.error)
    sign, eloc = np.asarray(sign).reshape(T, nper), np.asarray(eloc).reshape(T, nper)
    for t in range(T):
        one = vaq.reweighted_mean(sign[t], eloc[t])
        assert abs(float(one.mean) - exact_E[t]) < 5 * float(one.error), t
        assert float(one.error) < 0.1


@pytest.mark.parametrize("ntwist", [None, 4])
@pytest.mark.parametrize("twisted", [False, True])
def test_energy_gradient_is_the_stated_formula(ntwist, twisted):
    """`_cotangents` and `_energy_gradient` against the gradient written out for
    every twist: with D = <Re S> and E = <Re S e> / D over the n samples of a twist,
    dE = <Re{S [de + (e - E) i dphi]}> / D + n / (n - 1) <Re{S (e - E)} dl_c> / D,
    where dl_c is dlog|W| centred over the twist and n / (n - 1) makes the
    covariance of the centred samples unbiased."""
    rng = np.random.default_rng(3)
    T, n, P = ntwist or 1, 16, 5
    N = T * n
    if twisted:
        S = np.exp(1j * rng.uniform(-1.2, 1.2, N))
        e = rng.standard_normal(N) + 1j * rng.standard_normal(N)
        de = rng.standard_normal((N, P)) + 1j * rng.standard_normal((N, P))
        dphi = rng.standard_normal((N, P))
    else:
        S = rng.choice([1.0, 1.0, 1.0, -1.0], N) + 0j
        e = rng.standard_normal(N) + 0j
        de = rng.standard_normal((N, P)) + 0j
        dphi = np.zeros((N, P))
    dl = rng.standard_normal((N, P))
    if not twisted:
        S, e, de = np.real(S), np.real(e), np.real(de)

    a, p = (np.asarray(v) for v in _cotangents(jnp.asarray(S), jnp.asarray(e), ntwist))
    # the sum that `AFState.jacobian` returns for these weights
    explicit = np.real(a[:, None] * de).sum(0) + (p[:, None] * dphi).sum(0)
    g = _energy_gradient(S, e, dl, explicit, ntwist)

    energies, grads = [], []
    for t in range(T):
        sl = slice(t * n, (t + 1) * n)
        D = np.mean(np.real(S[sl]))
        E = np.mean(np.real(S[sl] * e[sl])) / D
        w = (S[sl] * (e[sl] - E))[:, None]
        first = np.mean(np.real(S[sl, None] * de[sl] + 1j * w * dphi[sl]), axis=0)
        centred = dl[sl] - dl[sl].mean(axis=0)
        second = n / (n - 1) * np.mean(np.real(w) * centred, axis=0)
        energies.append(E)
        grads.append((first + second) / D)
    assert np.isclose(g.estimate.mean, np.mean(energies))
    assert np.allclose(g.grad, np.mean(grads, axis=0), rtol=1e-12, atol=1e-12)
    # the same normalisation in the matrix of the stochastic reconfiguration
    F = np.zeros((P, P))
    for t in range(T):
        centred = dl[t * n : (t + 1) * n] - dl[t * n : (t + 1) * n].mean(axis=0)
        F += centred.T @ centred / (n - 1) / T
    assert np.allclose(np.asarray(g.obar).T @ np.asarray(g.obar), F)


def test_sampled_gradient_matches_finite_differences():
    """The gradient of the optimizers for a batch of twists, from samples, against
    finite differences of the exact twist-averaged energy."""
    tau, eps = 0.6, 1e-5
    state = vaq.AFState(build_twisted("bcs", TWISTS, tau=tau))
    theta = np.asarray(state.get_params_flatten())
    fd = np.zeros_like(theta)
    for twist in TWISTS:
        single = vaq.AFState(build_twisted("bcs", float(twist[0]), tau=tau))
        for k in range(theta.size):
            d = np.zeros_like(theta)
            d[k] = eps
            single.set_params_flatten(jnp.asarray(theta + d))
            Ep = exact_energy(single.model)
            single.set_params_flatten(jnp.asarray(theta - d))
            fd[k] += (Ep - exact_energy(single.model)) / (2 * eps) / len(TWISTS)

    optimizer = vaq.Adam(state)
    grads = []
    for seed in range(6):
        qtx.set_random_seed(seed)
        sampler = vaq.AFSampler(state, len(TWISTS) * 2048, thermal_sweeps=30)
        grads.append(np.asarray(optimizer.get_gradient(sampler.sweep())))
    mean = np.mean(grads, axis=0)
    error = np.std(grads, axis=0, ddof=1) / np.sqrt(len(grads))
    assert np.abs(fd).max() > 0.1
    assert np.all(np.abs(mean - fd) < 5 * error + 2e-3), (mean, fd, error)
    assert np.max(error) < 0.05 * np.abs(fd).max()


def test_sampler_with_two_twists_per_device():
    """8 twists, so that 4 devices hold 2 twists each: measure, jacobian and the
    compiled sweep of the sampler against models of the single twists."""
    case = "bcs"
    model = build_twisted(case, TWISTS8, per_slice=True)
    state = vaq.AFState(model, max_parallel=(16, 16))
    assert state.ntwist == 8
    x = _fields(state)
    a, p = _weights(len(x))
    out = _evaluate(state, x, a, p)
    ref, _ = _single_twists(case, x, a, p, TWISTS8, per_slice=True)
    for u, v in zip(out, ref):
        assert np.allclose(u, v, rtol=1e-8, atol=1e-8)

    # The chains of the sampler: its keys are those of the chains in the batch.
    sampler = vaq.AFSampler(state, len(x), thermal_sweeps=0, delay=2, refresh=1)
    key, n = jr.key(7), np.int32(2)
    xd = state._to_fields(x)
    swept, _ = sampler._sweep(state.model, state.prepare(), xd, key, n)
    keys = jax.vmap(jr.fold_in, in_axes=(None, 0))(key, jnp.arange(len(x)))
    kd = jr.key_data(keys)
    for t, theta in enumerate(TWISTS8):
        sl = slice(t * NPER, (t + 1) * NPER)
        single = build_twisted(case, float(theta[0]), per_slice=True)
        chains, _, _ = sweep_fields(
            single.backend, single.prepare(), x[sl], kd[sl], jnp.int32(2), 2, 1
        )
        assert np.array_equal(swept[sl], chains), t


def test_prepare_is_computed_once_per_update():
    """The reference states and propagators of the twists are computed when the
    parameters or the inputs change, not by every sweep and measurement."""
    state = vaq.AFState(build_twisted("hfb", TWISTS))
    calls = []
    compiled = state._prepare
    state._prepare = lambda model: (calls.append(1), compiled(model))[1]

    sampler = vaq.AFSampler(state, len(TWISTS) * NPER, thermal_sweeps=3)
    x = sampler.sweep().fields
    state.measure(x)
    state.local_operator(number_u(0) + number_d(0), x)
    sampler.sweep(2)
    assert len(calls) == 1
    shared = state.prepare()
    assert state.prepare() is shared and len(calls) == 1
    assert shared.phi_in[0].shape[0] == shared.props[0].shape[0] == len(TWISTS)
    assert shared.lam.ndim == 2

    for change in ("params", "mu", "twist"):
        if change == "params":
            state.update(0.01 * jnp.ones(state.nparams))
        elif change == "mu":
            state.mu = 1.8
        else:
            state.twist = TWISTS + 0.1
        sampler.sweep()
        state.measure(sampler.fields)
        sampler.sweep()
    assert len(calls) == 4


class _CompileLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.compiled = []

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("Finished XLA compilation of "):
            self.compiled.append(message.split()[4])


@pytest.mark.parametrize("case", ["bcs", "hfb"])
def test_changing_twists_does_not_recompile(case):
    """New twists of the same shape, e.g. random twists drawn at every step, and
    a new chemical potential use the compiled functions."""
    kernels = [
        "jit(_jacobian_fn)",
        "jit(_measure_energy_fn)",
        "jit(_prepare_fn)",
        "jit(_sweep_fn)",
    ]
    rng = np.random.default_rng(0)
    log = _CompileLog()
    logger = logging.getLogger("jax")
    logger.addHandler(log)
    compiled = lambda: sorted(name for name in log.compiled if name in kernels)
    try:
        with jax.log_compiles():
            state = vaq.AFState(build_twisted(case, TWISTS, tau=0.6))
            sampler = vaq.AFSampler(state, len(TWISTS) * 16, thermal_sweeps=2)
            optimizer = vaq.Adam(state)

            def step(new_inputs=True):
                if new_inputs:
                    state.twist = rng.uniform(-np.pi, np.pi, TWISTS.shape)
                    state.mu = 2.0 + rng.uniform(-0.5, 0.5)
                state.update(0.01 * optimizer.get_step(sampler.sweep()))
                return _number(optimizer.energy)

            # compiled once, with the inputs of the constructor
            energies = [step(new_inputs=False)]
            assert compiled() == kernels
            energies += [step() for _ in range(4)]
            assert compiled() == kernels, log.compiled
    finally:
        logger.removeHandler(log)
    assert np.all(np.isfinite(energies)) and np.ptp(energies) > 1e-3


@pytest.mark.parametrize("case", ["det", "hfb"])
def test_setting_twists_equals_a_new_model(case):
    """Functions compiled for one batch of twists give, for new twists, the
    results of a model built with them, the sweep of the sampler included."""
    key = jr.key(5)
    nsweeps = np.int32(2)

    def everything(state, sampler, x, a, p):
        fields, _ = sampler._sweep(state.model, state.prepare(), x, key, nsweeps)
        return _evaluate(state, x, a, p) + [np.asarray(fields)]

    state = vaq.AFState(build_twisted(case, TWISTS))
    x = state._to_fields(_fields(state))
    a, p = _weights(len(x))
    sampler = vaq.AFSampler(state, len(x), thermal_sweeps=0)
    before = everything(state, sampler, x, a, p)  # compiles every function
    twists = TWISTS[::-1] * 0.7 + 0.2
    state.twist = twists
    after = everything(state, sampler, x, a, p)
    fresh = vaq.AFState(build_twisted(case, twists))
    ref = everything(fresh, vaq.AFSampler(fresh, len(x), thermal_sweeps=0), x, a, p)
    for u, v in zip(after, ref):
        assert np.allclose(u, v, rtol=1e-9, atol=1e-9)
    assert np.array_equal(after[-1], ref[-1])  # the same chains
    assert not np.allclose(after[2], before[2], atol=1e-3)
    assert not np.array_equal(after[-1], before[-1])
    if state.model.chart is not None:
        assert chart_is_valid(state.model) and chart_is_valid(fresh.model)
        assert chart_is_valid(fresh.model, state.model.chart)


def test_save_and_load_restore_twists(tmp_path):
    state = vaq.AFState(build_twisted("hfb", TWISTS))
    state.update(0.1 * jnp.ones(state.nparams))
    twists = TWISTS[::-1] + 0.1
    state.twist = twists
    file = tmp_path / "params.eqx"
    state.save(file)
    loaded = vaq.AFState(build_twisted("hfb", TWISTS), param_file=file)
    assert loaded.twist is not None and np.allclose(loaded.twist, twists)
    assert np.allclose(loaded.get_params_flatten(), state.get_params_flatten())
    chart, chart_loaded = state.model.chart, loaded.model.chart
    assert chart is not None and chart_loaded is not None
    assert chart.shape == chart_loaded.shape == (len(TWISTS), 4 * state.model.nsites)
    assert chart_is_valid(loaded.model) and chart_is_valid(state.model, chart_loaded)
    x = _fields(state)
    for u, v in zip(loaded.measure(x), state.measure(x)):
        assert np.allclose(u, v, rtol=1e-9, atol=1e-9)
