"""The chemical potential as an input of the model: ``VAFQMC(..., mu=...)`` and
`AFState.mu`."""

import logging
import numpy as np
import pytest
import jax
import jax.numpy as jnp
import jax.random as jr
from jax.core import Tracer
import quantax as qtx
from quantax.operator import Hubbard
from quantax_extension import vafqmc as vaq
from quantax_extension.vafqmc.model import overlap
from _cases import MU, build, chart_is_valid, exact, exact_energy, jacobian
from _cases import reference_vector

CASES = ["det", "det_mixing", "bcs", "hfb"]


def _fields(state, nsamples=64, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.choice([-1, 1], size=(nsamples, *state.field_shape))
    return jnp.asarray(x, jnp.int8)


@pytest.mark.parametrize("per_slice", [False, True, "mixed"])
@pytest.mark.parametrize("case", CASES)
def test_mu_enters_the_three_one_body_matrices(case, per_slice):
    """The same mu is subtracted from the diagonal of the one-body matrix of the
    Hamiltonian, of the reference state and of the projector."""
    model = build(case, per_slice=per_slice, mu_input=True)
    mu, M = MU[case], 2 * model.nsites
    assert model.mu is not None and model.mu.shape == () and float(model.mu) == mu
    shift = mu * np.eye(M)
    assert np.array_equal(model.hamiltonian_matrix(), model.hubbard.K - shift)
    for mf in (model.reference, model.projector):
        h, delta = model.mf_matrices(mf)
        assert h.shape == mf.h().shape
        assert np.array_equal(h, np.asarray(mf.h()) - shift)
        delta0 = mf.delta()
        if delta0 is None:
            assert delta is None and not mf.pairing
        else:
            assert delta is not None and np.array_equal(delta, delta0)
    # the projector: its shared and per-slice parts, mu subtracted once
    h, delta = model.projector_matrices()
    h0, delta0 = np.asarray(model.projector.h()), model.projector.delta()
    part = model.projector_slices
    if part is not None:
        h0 = h0 + np.asarray(part.h())
        part_delta = part.delta()
        if part_delta is not None:
            delta0 = part_delta if delta0 is None else delta0 + part_delta
    assert h.shape == h0.shape  # with the axis of the factors of per-slice terms
    assert np.allclose(h, h0 - shift, atol=1e-14)
    if delta0 is None:
        assert delta is None
    else:
        assert delta is not None
        assert np.allclose(delta, np.broadcast_to(delta0, delta.shape), atol=1e-14)


def _condition(state, x):
    """The condition number of the overlap matrix of every sample. It amplifies
    the rounding errors of the local estimators, and its square those of the
    derivatives of the local energy."""
    phiL, phiR, *_ = overlap(state.model.backend, state.model.prepare(), x)
    conds = [np.linalg.cond(L.mT.conj() @ R) for L, R in zip(phiL, phiR)]
    return np.max(conds, axis=0)


@pytest.mark.parametrize("per_slice", [False, True])
@pytest.mark.parametrize("case", ["bcs", "hfb"])
def test_mu_input_matches_mu_in_the_operator(case, per_slice):
    """A model with the input mu is the model of the operator H - mu N, in which
    the chemical potential goes through `parse_hubbard`."""
    in_operator = vaq.AFState(build(case, per_slice=per_slice))
    assert in_operator.mu is None
    x = _fields(in_operator)
    # rounding errors are amplified by the condition number of the overlap
    # matrices, and by its square in the derivatives of the local energy, which
    # are therefore summed over the best conditioned samples only
    cond = _condition(in_operator, x)
    assert np.median(cond) < 1e7
    weights = np.random.default_rng(1).standard_normal(len(x))
    weights = weights * (cond <= np.sort(cond)[15])
    ref = in_operator.measure(x, return_number=True)
    ref += in_operator.jacobian(x, weights)
    theta = in_operator.get_params_flatten()
    shared_ref = in_operator.model.prepare()

    state = vaq.AFState(build(case, per_slice=per_slice, mu_input=True))
    assert state.mu == MU[case]
    assert np.array_equal(state.get_params_flatten(), theta)
    # the reference state has the chemical potential: its gap and, for hfb, the
    # reference configuration of the sign
    assert np.isclose(state.reference_gap(), in_operator.reference_gap(), rtol=1e-12)
    chart, chart0 = state.model.chart, in_operator.model.chart
    assert (chart is None) == (chart0 is None) == (case == "bcs")
    if chart is not None and chart0 is not None:
        # either chart suits the reference state of the other model
        assert chart_is_valid(state.model) and chart_is_valid(state.model, chart0)
    # The one-body matrices of the two models differ by rounding: the diagonal is
    # summed in another order. The propagators agree to rounding, and so do the
    # subspaces of the reference states.
    shared = state.model.prepare()
    for a, b in zip(shared.props, shared_ref.props):
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)
    for a, b in zip(shared.phi_in, shared_ref.phi_in):
        a, b = np.asarray(a), np.asarray(b)
        assert np.allclose(a @ np.linalg.pinv(a), b @ np.linalg.pinv(b), atol=1e-12)

    out = state.measure(x, return_number=True) + state.jacobian(x, weights)
    sign, logabs, eloc, nloc, dlogw, explicit = (np.asarray(v) for v in out)
    sign0, logabs0, eloc0, nloc0, dlogw0, explicit0 = (np.asarray(v) for v in ref)
    assert np.array_equal(sign, sign0)
    first = 1e-13 * cond
    second = np.sum(3e-15 * cond**2 * np.abs(weights))

    def close(a, b, tol):
        return np.all(np.abs(a - b) <= tol * (1 + np.abs(b)))

    assert close(logabs, logabs0, first)
    assert close(eloc, eloc0, first) and close(nloc, nloc0, first)
    assert close(dlogw, dlogw0, first[:, None])
    assert close(explicit, explicit0, second)
    # the default call returns the same weights and energies without the number
    for a, b in zip(state.measure(x), out[:3]):
        assert close(np.asarray(a), np.asarray(b), first)

    # these tolerances tell a chemical potential shifted by 1e-3 apart
    state.mu = MU[case] + 1e-3
    out = state.measure(x, return_number=True) + state.jacobian(x, weights)
    _, logabs, eloc, nloc, dlogw, explicit = (np.asarray(v) for v in out)
    assert not close(logabs, logabs0, first) and not close(eloc, eloc0, first)
    assert not close(nloc, nloc0, first)
    assert not close(dlogw, dlogw0, first[:, None])
    assert not close(explicit, explicit0, second)


@pytest.mark.parametrize("per_slice", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_mu_matches_fock_space(case, per_slice):
    """Weights, local energies and local particle numbers against the Fock space,
    where the reference state is the ground state of H_MF - mu N, the projector
    is made of exp(-t (H_MF - mu N)) and the Hamiltonian is H - mu N."""
    model = build(case, per_slice=per_slice, mu_input=True)
    state = vaq.AFState(model)
    fock, x, W, e = exact(model)
    assert np.allclose(np.imag(W), 0, atol=1e-12)
    W, e = np.real(W), np.real(e)
    out = state.measure(x, return_number=True)
    sign, logabs, eloc, nloc = (np.asarray(v) for v in out)

    offset = logabs - np.log(np.abs(W))
    assert np.std(offset) < 1e-8
    assert np.array_equal(sign, np.sign(W))
    scale = np.abs(W) / np.abs(W).max()
    assert np.max(np.abs(eloc - e) * scale) < 1e-7

    kets, _ = fock.kets(model, reference_vector(model, fock))
    Ntot = fock.Nup + fock.Ndn
    n = np.real((kets.conj() @ Ntot @ kets.T).ravel()) / W
    assert np.max(np.abs(nloc - n) * scale) < 1e-7

    # full enumeration: energy and particle number of the ansatz
    psi = kets.sum(0)
    norm = np.real(psi.conj() @ psi)
    w = np.exp(logabs - logabs.max()) * sign
    E = np.real(psi.conj() @ fock.H @ psi) / norm
    N = np.real(psi.conj() @ Ntot @ psi) / norm
    assert np.isclose(np.sum(w * eloc) / np.sum(w), E, atol=1e-9)
    assert np.isclose(np.sum(w * nloc) / np.sum(w), N, atol=1e-9)
    if model.backend.nparticles is None:
        assert np.std(nloc) > 1e-2  # the particle number is not conserved
    else:
        assert np.allclose(nloc, model.backend.nparticles, atol=1e-7 / scale.min())


def test_mu_shifts_the_canonical_energy():
    """With a fixed particle number N, mu changes the local energies by -mu N and
    every one-body factor exp(-t (H_MF - mu N)) by exp(t mu N): the weights get
    the factor exp(tau mu N) from the projectors of the ket and of the bra."""
    plain = vaq.AFState(build("det"))
    x = _fields(plain)
    sign0, logabs0, eloc0 = (np.asarray(v) for v in plain.measure(x))
    state = vaq.AFState(build("det", mu_input=True))
    out = state.measure(x, return_number=True)
    sign, logabs, eloc, nloc = (np.asarray(v) for v in out)
    N, tau = 4, state.model.tau
    assert plain.model.backend.nparticles == N and np.all(nloc == N)
    assert np.array_equal(sign, sign0)
    assert np.allclose(logabs - logabs0, tau * MU["det"] * N, rtol=0, atol=1e-10)
    assert np.allclose(eloc, eloc0 - N * MU["det"], rtol=1e-9, atol=1e-9)


def test_mu_is_not_a_parameter():
    in_operator = vaq.AFState(build("bcs"))
    theta = np.asarray(in_operator.get_params_flatten())
    state = vaq.AFState(build("bcs", mu_input=True))
    assert state.nparams == in_operator.nparams == theta.size
    params, static = state.partition()
    assert params.mu is None and float(static.mu) == MU["bcs"]

    state.update(0.1 * jnp.ones(state.nparams))
    assert state.mu == MU["bcs"]
    assert np.allclose(state.get_params_flatten(), theta - 0.1)
    state.mu = 1.25
    leaf = state.model.mu
    assert state.mu == 1.25 and leaf is not None and leaf.shape == ()
    assert np.allclose(state.get_params_flatten(), theta - 0.1)
    state.set_params_flatten(jnp.asarray(theta))
    assert state.mu == 1.25

    with pytest.raises(ValueError, match="no chemical potential"):
        in_operator.mu = 1.0
    bad_values = (np.nan, np.inf, np.array([1.0, 2.0]), 1.0 + 2.0j, np.complex128(1))
    for bad in bad_values:
        with pytest.raises(ValueError, match="finite real scalar"):
            state.mu = bad
        with pytest.raises(ValueError, match="finite real scalar"):
            vaq.VAFQMC(Hubbard(6.0), 1.0, mu=bad)
    assert state.mu == 1.25
    state.mu = jnp.float32(0.5)  # other real scalars keep the data type of the leaf
    leaf = state.model.mu
    assert state.mu == 0.5 and leaf is not None and leaf.dtype == jnp.float64


def test_mu_closing_the_gap_warns():
    """The constructor rejects an open shell; a new chemical potential that closes
    the gap of the reference state is accepted with a warning."""
    qtx.sites.Chain(4, particle_type="spinful_fermion")
    H = Hubbard(4.0)
    state = vaq.AFState(vaq.VAFQMC(H, 1.0, mu=0.5))
    assert state.model.backend.name == "bcs"
    assert np.isclose(state.reference_gap(), 1.0)
    # the levels of the hopping are -2, 0, 0, 2: mu = 2 sits on one of them
    with pytest.raises(ValueError, match="not gapped"):
        vaq.VAFQMC(H, 1.0, mu=2.0)
    with pytest.warns(UserWarning, match="not gapped"):
        state.mu = 2.0
    assert state.mu == 2.0 and state.reference_gap() < 1e-8


@pytest.mark.parametrize("case", ["bcs", "hfb"])
def test_setting_mu_equals_a_new_model(case):
    """Functions compiled for one chemical potential give, after `AFState.mu` is
    set, the results of a model built with the new value: no value is left in the
    compiled functions, and the reference configuration of the HFB sign follows
    the new reference state."""
    x = None
    key = jr.key(5)
    weights = np.random.default_rng(1).standard_normal(64)

    def everything(state, sampler):
        out = state.measure(x, return_number=True) + state.jacobian(x, weights)
        fields, _ = sampler._sweep(state.model, state.prepare(), x, key, np.int32(2))
        gap = state.reference_gap()
        return [np.asarray(v) for v in out] + [np.asarray(fields), gap]

    state = vaq.AFState(build(case, mu_input=True))
    x = state._to_fields(_fields(state))
    sampler = vaq.AFSampler(state, 64, thermal_sweeps=0)
    before = everything(state, sampler)  # compiles every function at MU[case]
    state.mu = -1.0
    after = everything(state, sampler)

    fresh = vaq.AFState(build(case, mu_input=-1.0))
    ref = everything(fresh, vaq.AFSampler(fresh, 64, thermal_sweeps=0))
    assert len(after) == len(ref) == 8
    for a, b in zip(after, ref):
        assert np.allclose(a, b, rtol=1e-9, atol=1e-9)
    assert np.array_equal(after[6], ref[6])  # the same chains
    # and they differ from those of the first value
    for k in (1, 2, 3, 4, 5, 7):
        assert not np.allclose(after[k], before[k], rtol=1e-3, atol=1e-3), k
    assert not np.array_equal(after[6], before[6])
    if state.model.chart is None:
        assert case == "bcs" and fresh.model.chart is None
    else:
        # the chart follows the new reference state
        assert chart_is_valid(state.model) and chart_is_valid(fresh.model)
        assert chart_is_valid(fresh.model, state.model.chart)


@pytest.mark.parametrize("case", ["det_mixing", "bcs"])
def test_chunked_evaluation_with_mu(case):
    """The chemical potential reaches every chunk of the fields."""
    state = vaq.AFState(build(case, per_slice=True, mu_input=True))
    chunked = vaq.AFState(state.model, max_parallel=(8, 4))
    x = _fields(state)
    for mu in (MU[case], -0.4):
        state.mu = chunked.mu = mu
        full = state.measure(x, return_number=True) + jacobian(state, x)
        parts = chunked.measure(x, return_number=True) + jacobian(chunked, x)
        for a, b in zip(full, parts):
            assert np.allclose(a, b, rtol=1e-8, atol=1e-8)
        for a, b in zip(chunked.measure(x), parts[:3]):
            assert np.allclose(a, b, rtol=1e-8, atol=1e-8)


class _CompileLog(logging.Handler):
    """Collects the names of the functions that JAX compiles."""

    def __init__(self):
        super().__init__()
        self.compiled = []

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("Finished XLA compilation of "):
            self.compiled.append(message.split()[4])


#: the compiled functions of a state and of its sampler
KERNELS = [
    "jit(_jacobian_fn)",
    "jit(_measure_energy_fn)",
    "jit(_prepare_fn)",
    "jit(_sweep_fn)",
]


@pytest.mark.parametrize("case", ["bcs", "hfb"])
def test_changing_mu_does_not_recompile(case, monkeypatch):
    """An optimization with a new chemical potential at every step, as when the
    density is tuned, traces and compiles its functions once: with the leaf of the
    constructor, before `AFState.mu` is set for the first time."""
    # the propagators are computed in the trace of `AFState.prepare`, which the
    # sweeps and the measurements take, and in the one of the Jacobian
    traced = []
    propagators = vaq.VAFQMC._propagators

    def counting_propagators(self, *args):
        traced.append(isinstance(self.mu, Tracer))
        return propagators(self, *args)

    monkeypatch.setattr(vaq.VAFQMC, "_propagators", counting_propagators)
    log = _CompileLog()
    logger = logging.getLogger("jax")
    logger.addHandler(log)
    kernels = lambda: sorted(name for name in log.compiled if name in KERNELS)
    try:
        with jax.log_compiles():
            state = vaq.AFState(build(case, 0.6, mu_input=True))
            sampler = vaq.AFSampler(state, 64, thermal_sweeps=2)
            optimizer = vaq.SR(state)

            def step(mu=None):
                if mu is not None:
                    state.mu = mu
                state.update(0.01 * optimizer.get_step(sampler.sweep()))
                return optimizer.energy, optimizer.particle_number, state.mu

            results = [step()]
            assert kernels() == KERNELS  # each of them once
            ntraces = len(traced)
            assert ntraces >= 2  # `prepare` and the Jacobian
            results += [step(mu) for mu in (1.5, 2.5, 0.5, 2.0)]
            assert kernels() == KERNELS, log.compiled
            assert len(traced) == ntraces
    finally:
        logger.removeHandler(log)
    # the chemical potential is an argument of the traced functions, not a value
    assert all(traced)
    energy, number, mu = np.array(results).T
    assert np.all(np.isfinite(energy)) and np.all(np.isfinite(number))
    assert np.array_equal(mu, [MU[case], 1.5, 2.5, 0.5, 2.0])
    # `test_setting_mu_equals_a_new_model` checks that the functions compiled
    # here follow the new values


def test_save_and_load_restore_mu(tmp_path):
    state = vaq.AFState(build("hfb", mu_input=True))
    state.update(0.1 * jnp.ones(state.nparams))
    state.mu = 1.3
    file = tmp_path / "params.eqx"
    state.save(file)
    loaded = vaq.AFState(build("hfb", mu_input=True), param_file=file)
    assert loaded.mu == 1.3
    assert np.allclose(loaded.get_params_flatten(), state.get_params_flatten())
    assert state.model.chart is not None and loaded.model.chart is not None
    assert chart_is_valid(loaded.model)
    assert chart_is_valid(state.model, loaded.model.chart)
    x = _fields(state)
    for a, b in zip(loaded.measure(x), state.measure(x)):
        assert np.allclose(a, b, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("case", ["det", "bcs", "hfb"])
@pytest.mark.parametrize("mu_input", [False, True])
def test_optimizer_particle_number(case, mu_input):
    """The optimizers report the particle number of their samples: estimated for
    the backends that don't conserve it, with or without the input mu."""
    state = vaq.AFState(build(case, mu_input=mu_input))
    optimizer = vaq.SR(state)
    assert optimizer.energy is None
    samples = vaq.AFSamples(_fields(state))
    step = optimizer.get_step(samples)
    assert np.all(np.isfinite(step))
    assert samples.eloc is not None and samples.sign is not None
    number, error = optimizer.particle_number, optimizer.particle_number_error
    assert number is not None and error is not None
    sign, _, eloc, nloc = state.measure(samples.fields, return_number=True)
    assert np.allclose(samples.eloc, eloc)
    if case == "det":
        assert samples.nloc is None and np.all(np.asarray(nloc) == 4)
        assert number == 4 and error == 0
        return
    assert samples.nloc is not None
    assert np.allclose(samples.nloc, nloc)
    est = vaq.reweighted_mean(sign, nloc)
    assert number == float(est.mean) and error == float(est.error) > 0
    assert 0 < number < 2 * state.model.nsites


def test_sampled_energy_and_number_with_mu():
    """The sampler of a model with the input mu: energy and particle number of
    the samples against those of the ansatz."""
    model = build("bcs", 0.6, mu_input=True)
    state = vaq.AFState(model)
    fock, x, W, e = exact(model)
    kets, _ = fock.kets(model, reference_vector(model, fock))
    psi = kets.sum(0)
    N = np.real(psi.conj() @ (fock.Nup + fock.Ndn) @ psi) / np.real(psi.conj() @ psi)
    E = exact_energy(model)

    qtx.set_random_seed(3)
    sampler = vaq.AFSampler(state, 8192, thermal_sweeps=30)
    out = state.measure(sampler.sweep().fields, return_number=True)
    sign, _, eloc, nloc = out
    energy, number = vaq.reweighted_mean(sign, eloc), vaq.reweighted_mean(sign, nloc)
    assert abs(float(energy.mean) - E) < 5 * float(energy.error) < 0.5
    assert abs(float(number.mean) - N) < 5 * float(number.error) < 0.2


def test_parameter_files_need_the_same_inputs(tmp_path):
    """The arrays of a file have no names: a file of a model with mu is not read
    into a model without it, nor the other way round."""
    with_mu = vaq.AFState(build("bcs", mu_input=True))
    without = vaq.AFState(build("bcs"))
    with_mu.save(tmp_path / "with_mu.eqx")
    without.save(tmp_path / "without.eqx")
    with pytest.raises(ValueError, match="more than the model"):
        vaq.AFState(build("bcs"), param_file=tmp_path / "with_mu.eqx")
    with pytest.raises(ValueError, match="doesn't fit the model"):
        vaq.AFState(build("bcs", mu_input=True), param_file=tmp_path / "without.eqx")
    with open(tmp_path / "with_mu.eqx", "rb") as file:
        loaded = vaq.AFState(build("bcs", mu_input=0.0), param_file=file)
    assert loaded.mu == MU["bcs"]
