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
def test_gradient_of_a_batch_of_twists(case):
    """The optimizers give all twists one average sign: energy and particle number
    are the ratios of the averages over the twists, which weight the estimates of
    the single twists by their signs, and the gradient is the one of this energy,
    here from the derivatives of the models of the single twists."""
    state = vaq.AFState(build_twisted(case, TWISTS))
    optimizer = vaq.SR(state)
    nper = 32
    x = _fields(state, nper)
    samples = vaq.AFSamples(x)
    g = optimizer._gradient(samples)
    T = len(TWISTS)
    assert samples.sign is not None and samples.eloc is not None
    S, e = np.asarray(samples.sign), np.asarray(samples.eloc)
    a, p = _cotangents(samples.sign, samples.eloc, T)

    energies, signs, numbers, dlogw, explicit = [], [], [], [], 0.0
    for t, theta in enumerate(TWISTS):
        sl = slice(t * nper, (t + 1) * nper)
        single = vaq.AFState(build_twisted(case, float(theta[0])))
        opt = vaq.SR(single)
        opt._gradient(x[sl])
        energies.append(_number(opt.energy))
        signs.append(_number(opt.sign))
        numbers.append(_number(opt.particle_number))
        dl, part = single.jacobian(x[sl], a[sl], p[sl])
        dlogw.append(np.asarray(dl) - np.mean(dl, axis=0))
        explicit = explicit + np.asarray(part)
    signs = np.array(signs)
    energy = _number(optimizer.energy)
    assert np.isclose(energy, signs @ energies / signs.sum())
    # not the average of the twists, whose signs differ
    assert abs(energy - np.mean(energies)) > 1e-6
    assert np.isclose(_number(optimizer.sign), signs.mean())
    assert np.isclose(_number(optimizer.particle_number), signs @ numbers / signs.sum())

    est = vaq.reweighted_mean(samples.sign, samples.eloc, T, common_sign=True)
    assert np.isclose(est.mean, energy)
    assert np.isclose(est.error, _number(optimizer.energy_error))
    # the same mean as one ratio of all samples
    assert np.isclose(vaq.reweighted_mean(samples.sign, samples.eloc).mean, energy)

    # the derivatives of log|W| are centred for every twist
    centred = np.concatenate(dlogw)
    scale = np.sqrt(nper / ((nper - 1) * len(x)))
    assert np.allclose(g.obar, scale * centred, rtol=1e-7, atol=1e-9)
    weights = np.real(S * (e - energy)) / signs.mean()
    grad = explicit + nper / (nper - 1) * np.mean(weights[:, None] * centred, axis=0)
    assert np.allclose(g.grad, grad, rtol=1e-7, atol=1e-9)
    assert np.abs(g.grad).max() > 1e-2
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
    """`_cotangents` and `_energy_gradient` against the gradient written out: with
    D = <Re S> and E = <Re S e> / D over all samples, whatever their twists,
    dE = <Re{S [de + (e - E) i dphi]}> / D + n / (n - 1) <Re{S (e - E)} dl_c> / D,
    where dl_c is dlog|W| centred over the n samples of its twist and n / (n - 1)
    makes the covariance of the centred samples unbiased."""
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
    # the twists differ in energy
    e = e + np.repeat(2.0 * np.arange(T), n)
    dl = rng.standard_normal((N, P))
    if not twisted:
        S, e, de = np.real(S), np.real(e), np.real(de)

    a, p = (np.asarray(v) for v in _cotangents(jnp.asarray(S), jnp.asarray(e), ntwist))
    # the sum that `AFState.jacobian` returns for these weights
    explicit = np.real(a[:, None] * de).sum(0) + (p[:, None] * dphi).sum(0)
    g = _energy_gradient(S, e, dl, explicit, ntwist)

    D = np.mean(np.real(S))
    E = np.mean(np.real(S * e)) / D
    w = (S * (e - E))[:, None]
    first = np.mean(np.real(S[:, None] * de + 1j * w * dphi), axis=0)
    by_twist = dl.reshape(T, n, P)
    centred = (by_twist - by_twist.mean(axis=1, keepdims=True)).reshape(N, P)
    second = n / (n - 1) * np.mean(np.real(w) * centred, axis=0)
    assert np.isclose(g.estimate.mean, E) and np.isclose(g.estimate.sign, D)
    assert np.allclose(g.grad, (first + second) / D, rtol=1e-12, atol=1e-12)
    # the same normalisation in the matrix of the stochastic reconfiguration
    F = centred.T @ centred / ((n - 1) * T)
    assert np.allclose(np.asarray(g.obar).T @ np.asarray(g.obar), F)

    # Constant local energies have no gradient, whatever the signs of the twists.
    const = np.full(N, -7.0) + (0j if twisted else 0.0)
    a, p = (np.asarray(v) for v in _cotangents(jnp.asarray(S), const, ntwist))
    assert np.allclose(p, 0, atol=1e-14)
    g = _energy_gradient(S, const, dl, np.zeros(P), ntwist)
    assert np.isclose(g.estimate.mean, -7.0) and g.estimate.error < 1e-12
    assert np.allclose(g.grad, 0, atol=1e-12)


def test_reweighted_mean_with_a_common_sign():
    """One average sign for all twists: the ratio of the averages over the twists,
    which weights the twists by their signs, with the error of independent samples
    of every twist."""
    rng = np.random.default_rng(5)
    T, n = 6, 8
    S = np.exp(1j * rng.uniform(-1.3, 1.3, (T, n)))
    o = rng.standard_normal((T, n)) + 1j * rng.standard_normal((T, n))
    o = o + 3.0 * np.arange(T)[:, None]
    est = vaq.reweighted_mean(S.ravel(), o.ravel(), T, common_sign=True)
    D = np.real(S).mean(axis=1)
    E = (S * o).real.mean(axis=1) / D
    mean = D @ E / D.sum()
    assert np.isclose(est.mean, mean) and np.isclose(est.sign, D.mean())
    # the default is the average of the ratios of the twists
    default = vaq.reweighted_mean(S.ravel(), o.ravel(), T)
    assert np.isclose(default.mean, E.mean()) and np.isclose(default.sign, D.mean())
    assert abs(E.mean() - mean) > 1e-2

    # every twist adds the variance of the mean of its residuals
    resid = (S * o).real - mean * np.real(S)
    variances = resid.var(axis=1, ddof=1) / n
    assert np.isclose(est.error, np.sqrt(variances.sum()) / (T * D.mean()))
    # One ratio of all samples has the same mean, and takes the differences between
    # the twists for a statistical error.
    pooled = vaq.reweighted_mean(S.ravel(), o.ravel())
    assert np.isclose(pooled.mean, mean) and pooled.error > 1.5 * est.error

    # no difference without a batch of twists
    one = vaq.reweighted_mean(S[0], o[0], common_sign=True)
    ref = vaq.reweighted_mean(S[0], o[0])
    assert np.allclose(np.asarray(one), np.asarray(ref), rtol=1e-12)

    # The signs of one twist cancel: its own ratio is not defined.
    S[0] = np.tile([1.0, -1.0], n // 2)
    assert not np.isfinite(vaq.reweighted_mean(S.ravel(), o.ravel(), T).mean)
    est = vaq.reweighted_mean(S.ravel(), o.ravel(), T, common_sign=True)
    assert np.isclose(est.mean, (S * o).real.mean() / np.real(S).mean())
    assert np.isfinite(est.error)


def test_common_sign_with_two_samples_per_twist():
    """Energy, error and gradient of the optimizers for 2 samples per twist, the
    case the common sign is made for: samples of a distribution with known
    moments, whose signs and energies depend on the twist. Averages over many
    twists give the ratio of the averages and its gradient, where the ratios of
    the single twists are not defined."""
    rng = np.random.default_rng(11)
    T, n, K = 4096, 2, 64
    b, h, k = 0.5, 0.7, 0.5
    # The energies of the twists are large, and correlated with their signs.
    c = rng.uniform(-1, 1, T)
    E_t = -20.0 + c
    D_t = 0.5 + 0.2 * c + rng.uniform(-0.1, 0.1, T)
    D = D_t.mean()
    E = D_t @ E_t / D_t.sum()
    assert abs(E - E_t.mean()) > 0.1
    # S = +-1 with average D_t, O = z + b S, e = E_t + h z + k z':
    # Cov(S, O) = b (1 - D_t^2) and Cov(S e, O) = E_t b (1 - D_t^2) + h D_t
    exact_grad = h + b * np.mean((E_t - E) * (1 - D_t**2)) / D
    assert abs(exact_grad - h) > 0.02

    energies, errors, grads = [], [], []
    for _ in range(K):
        S = np.where(rng.random((T, n)) < (1 + D_t[:, None]) / 2, 1.0, -1.0)
        z, z2 = rng.standard_normal((2, T, n))
        O = (z + b * S).reshape(-1, 1)
        e = E_t[:, None] + h * z + k * z2
        g = _energy_gradient(S.ravel(), e.ravel(), O, np.zeros(1), T)
        energies.append(float(g.estimate.mean))
        errors.append(float(g.estimate.error))
        grads.append(float(g.grad[0]))
        # the signs of both samples cancel for many twists
        assert not np.isfinite(vaq.reweighted_mean(S.ravel(), e.ravel(), T).mean)

    def stats(values):
        return np.mean(values), np.std(values, ddof=1) / np.sqrt(K)

    mean, error = stats(energies)
    assert abs(mean - E) < 5 * error and error < 5e-3, (mean, E)
    # the estimated error is the spread of the estimates
    spread = np.std(energies, ddof=1)
    assert abs(np.sqrt(np.mean(np.square(errors))) / spread - 1) < 0.3
    mean, error = stats(grads)
    assert abs(mean - exact_grad) < 5 * error and error < 0.02, (mean, exact_grad)


@pytest.mark.parametrize("case, tau", [("bcs", 0.6), ("det", 2.0)])
def test_sampled_gradient_matches_finite_differences(case, tau):
    """The gradient of the optimizers for a batch of twists, from samples, against
    finite differences of the exact energy with a common sign of the twists: the
    ratio of the averages over the twists of <Re S e> and of <Re S>."""
    eps = 1e-5
    state = vaq.AFState(build_twisted(case, TWISTS, tau=tau))
    theta = np.asarray(state.get_params_flatten())
    singles = [
        vaq.AFState(build_twisted(case, float(twist[0]), tau=tau)) for twist in TWISTS
    ]

    def averages(params):
        """<Re S e> and <Re S> of every twist, exactly."""
        num, den = [], []
        for single in singles:
            single.set_params_flatten(jnp.asarray(params))
            _, _, W, e = exact(single.model)
            num.append(np.sum(W * e).real / np.sum(np.abs(W)))
            den.append(np.sum(W).real / np.sum(np.abs(W)))
        return np.array(num), np.array(den)

    fd, fd_twists = np.zeros_like(theta), np.zeros_like(theta)
    for k in range(theta.size):
        d = np.zeros_like(theta)
        d[k] = eps
        (Np, Dp), (Nm, Dm) = averages(theta + d), averages(theta - d)
        fd[k] = (Np.sum() / Dp.sum() - Nm.sum() / Dm.sum()) / (2 * eps)
        # the gradient of the average of the energies of the twists
        fd_twists[k] = np.mean(Np / Dp - Nm / Dm) / (2 * eps)

    optimizer = vaq.SR(state)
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
    if case == "det":
        # The average signs of these twists go from 1 to 0.74, so the average of
        # the energies of the twists has another gradient.
        k = np.argmax(np.abs(fd - fd_twists))
        assert abs(fd[k] - fd_twists[k]) > 0.05
        assert abs(mean[k] - fd_twists[k]) > 10 * error[k], (mean, fd_twists, error)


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


@pytest.mark.parametrize("case", ["det", "bcs"])
def test_sampler_sweeps_the_forward_chunk(case):
    """The sampler sweeps the forward chunk of `max_parallel` at a time: the chains
    of a twist in chunks (5), groups of one twist (12) or two twists (16, on one
    device; the two twists of a device at once on 4 devices). The chains don't
    change."""
    model = build_twisted(case, TWISTS8)
    key, n = jr.key(8), np.int32(2)

    def swept(max_parallel):
        state = vaq.AFState(model, max_parallel=max_parallel)
        sampler = vaq.AFSampler(state, 8 * NPER, thermal_sweeps=0, delay=2)
        xd = state._to_fields(_fields(state))
        return sampler._sweep(state.model, state.prepare(), xd, key, n)

    ref = swept(None)
    for chunk in (5, 12, 16):
        out = swept((chunk, 4))
        assert np.array_equal(out[0], ref[0]) and int(out[1]) == int(ref[1]), chunk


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
            optimizer = vaq.SR(state)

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
