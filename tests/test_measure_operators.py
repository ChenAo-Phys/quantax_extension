"""`AFState.measure(x, operators=...)`: the local estimators of several operators
from the contraction matrix of the energy, in one pass over the samples."""

import numpy as np
import pytest
import jax.numpy as jnp
from quantax.operator import create_u, create_d, annihilate_u, annihilate_d
from quantax.operator import number_u, number_d
from quantax_extension import vafqmc as vaq
from _cases import build, build_twisted

CASES = ["det", "det_doped", "det_mixing", "bcs", "hfb"]
TWISTS = np.array([[0.0], [0.9], [-1.7], [2.6]])


def _operators():
    hop = create_u(0) @ annihilate_u(1) + create_u(1) @ annihilate_u(0)
    return [
        number_u(0) + number_d(1),
        number_u(0) @ number_d(0) + number_u(1) @ number_d(1),
        (number_u(0) - number_d(0)) @ (number_u(1) - number_d(1)),
        create_u(0) @ create_d(1) + annihilate_d(1) @ annihilate_u(0),
        create_u(0) @ annihilate_d(1) + create_d(1) @ annihilate_u(0),
        0.5 * hop,
    ]


def _fields(state, n, seed=0):
    x = np.random.default_rng(seed).choice([-1, 1], size=(n, *state.field_shape))
    return jnp.asarray(x, jnp.int8)


def _check(state, x, ops):
    ref = [np.asarray(v) for v in state.measure(x, return_number=True)]
    ref_ops = np.stack([np.asarray(state.local_operator(op, x)) for op in ops], -1)
    got = [np.asarray(v) for v in state.measure(x, return_number=True, operators=ops)]
    assert len(got) == 5 and got[4].shape == (x.shape[0], len(ops))
    for g, r in zip(got[:4], ref):
        np.testing.assert_allclose(g, r, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(got[4], ref_ops, rtol=1e-12, atol=1e-12)
    # without return_number the estimators follow the energy
    short = state.measure(x, operators=ops)
    assert len(short) == 4
    np.testing.assert_allclose(np.asarray(short[3]), got[4], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_operators_match_local_operator(case):
    state = vaq.AFState(build(case))
    _check(state, _fields(state, 24), _operators())


@pytest.mark.parametrize("case", ["det", "bcs"])
def test_operators_with_twists_and_chunks(case):
    """A batch of twists, with chunks smaller than the samples of a twist."""
    state = vaq.AFState(build_twisted(case, TWISTS), max_parallel=4)
    _check(state, _fields(state, 8 * len(TWISTS)), _operators())


def test_operators_reuse_the_compiled_function(monkeypatch):
    """The same operators trace the kernel once; without operators, `measure`
    keeps the function of the energy, shared with the optimizers."""
    import quantax_extension.vafqmc.state as st

    traced = []

    def counting(name, fn):
        def wrapped(*args, **kwargs):
            traced.append(name)
            return fn(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(
        st, "weight_and_contraction", counting("operators", st.weight_and_contraction)
    )
    monkeypatch.setattr(st, "measure_energy", counting("energy", st.measure_energy))
    state = vaq.AFState(build("bcs"))
    x = _fields(state, 8)
    ops = _operators()
    state.measure(x, operators=ops)
    state.measure(x, operators=list(ops))
    state.measure(x, return_number=True, operators=tuple(ops))
    state.measure(x)
    state.measure(x, return_number=True)
    assert traced == ["operators", "energy"]


def _hamiltonian(K, U):
    """sum_ab K_ab c_a^+ c_b + sum_i U_i n_iu n_id as a quantax operator."""
    N = len(U)
    cr = lambda a: create_u(a) if a < N else create_d(a - N)
    an = lambda a: annihilate_u(a) if a < N else annihilate_d(a - N)
    H = float(U[0]) * (number_u(0) @ number_d(0))
    for i in range(1, N):
        H = H + float(U[i]) * (number_u(i) @ number_d(i))
    for a, b in zip(*np.nonzero(np.abs(K) > 1e-14)):
        k = complex(K[a, b])
        H = H + (k.real if k.imag == 0 else k) * (cr(int(a)) @ an(int(b)))
    return H


def _check_squared(state, x):
    model = state.model
    K = np.asarray(model.hamiltonian_matrix())
    H = _hamiltonian(K, np.asarray(model.hubbard.U))
    c = model.hubbard.const
    sign, logabs, eloc, nloc, e2 = (
        np.asarray(v)
        for v in state.measure(x, return_number=True, return_energy_squared=True)
    )
    ref_e = np.asarray(state.local_operator(H, x)) + c
    ref_e2 = np.asarray(state.local_operator(H @ H, x)) + 2 * c * (ref_e - c) + c**2
    scale = np.max(np.abs(ref_e2))
    np.testing.assert_allclose(
        eloc, ref_e, rtol=1e-10, atol=1e-10 * np.max(np.abs(ref_e))
    )
    np.testing.assert_allclose(e2, ref_e2, rtol=1e-10, atol=1e-10 * scale)
    # the other outputs are those of measure
    for g, r in zip((sign, logabs, eloc, nloc), state.measure(x, return_number=True)):
        np.testing.assert_allclose(g, np.asarray(r), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_energy_squared_matches_operator(case):
    state = vaq.AFState(build(case))
    _check_squared(state, _fields(state, 16))


@pytest.mark.parametrize("case", ["det", "det_mixing", "bcs", "hfb"])
def test_energy_squared_with_a_twist(case):
    state = vaq.AFState(build_twisted(case, 0.9))
    _check_squared(state, _fields(state, 16))


def test_energy_squared_of_a_batch_of_twists():
    """A batch of twists gives on the samples of every twist what one model with
    that twist gives, also next to operators and in chunks."""
    state = vaq.AFState(build_twisted("bcs", TWISTS), max_parallel=4)
    ops = _operators()
    nper = 8
    x = _fields(state, nper * len(TWISTS))
    *_, e2, oloc = state.measure(x, return_energy_squared=True, operators=ops)
    for t, theta in enumerate(TWISTS):
        sl = slice(t * nper, (t + 1) * nper)
        single = vaq.AFState(build_twisted("bcs", float(theta[0])))
        *_, e2_t, o_t = single.measure(x[sl], return_energy_squared=True, operators=ops)
        np.testing.assert_allclose(np.asarray(e2)[sl], np.asarray(e2_t), rtol=1e-10)
        np.testing.assert_allclose(
            np.asarray(oloc)[sl], np.asarray(o_t), rtol=1e-10, atol=1e-12
        )
