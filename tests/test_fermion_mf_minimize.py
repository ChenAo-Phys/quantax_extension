"""
Tests for the optimization of the mean-field states: the hand-written derivatives of
``fermion_mf/density.py`` and `MeanFieldFermionState.minimize`.

The references are the automatic derivatives of the plain formulas, and the exact
diagonalisation of one-body Hamiltonians, for which every mean-field state is exact.
"""

import numpy as np
import jax
import jax.flatten_util as jfu
import jax.numpy as jnp
import equinox as eqx
import pytest
import quantax as qtx
from quantax.operator import Operator, OpTerm, Hubbard
from quantax.sites import Grid
from quantax_extension import fermion_mf as fmf
from quantax_extension.fermion_mf import minimize as minimize_module
from quantax_extension.fermion_mf.density import det_projector, pair_projector


def _random(rng, shape, cplx):
    x = rng.standard_normal(shape)
    return x + 1j * rng.standard_normal(shape) if cplx else x


def _op_term(opstr, matrix, a, b):
    """The sum of ``matrix`` over the pairs of operators at the indices a and b."""
    return OpTerm(opstr, matrix.ravel().tolist(), [list(i) for i in zip(a, b)])


def _spinful(shape, Nparticles, boundary=1):
    return Grid(
        shape,
        boundary=boundary,
        particle_type=qtx.PARTICLE_TYPE.spinful_fermion,
        Nparticles=Nparticles,
    )


# --------------------------------------------------------------------------- #
# hand-written derivatives
# --------------------------------------------------------------------------- #
def _plain_det(U):
    return U @ jnp.linalg.inv(U.conj().T @ U) @ U.conj().T


def _plain_pair(F):
    R = jnp.linalg.inv(jnp.eye(F.shape[1]) + F.conj().T @ F)
    return F @ R @ F.conj().T, F @ R, R


@pytest.mark.parametrize("cplx", [False, True], ids=["real", "cplx"])
@pytest.mark.parametrize("paired", [False, True], ids=["det", "pair"])
def test_projector_derivatives(paired, cplx):
    # forward mode, reverse mode and the derivative of the gradient, with random
    # weights without any symmetry on every block
    rng = np.random.default_rng(0)
    f, plain = (pair_projector, _plain_pair) if paired else (det_projector, _plain_det)
    x, dx = (jnp.asarray(_random(rng, (5, 5 if paired else 3), cplx)) for _ in "ab")
    weights = jax.tree.map(lambda y: jnp.asarray(_random(rng, y.shape, cplx)), plain(x))

    def loss(f):
        def value(x):
            terms = jax.tree.map(lambda w, y: jnp.sum(w * y + y**2), weights, f(x))
            return sum(jax.tree.leaves(terms)).real

        return value

    def derivatives(f):
        grad = jax.grad(loss(f))
        return jax.jvp(f, (x,), (dx,)), grad(x), jax.jvp(grad, (x,), (dx,))[1]

    for a, b in zip(
        jax.tree.leaves(derivatives(f)), jax.tree.leaves(derivatives(plain))
    ):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12 * max(1, np.abs(b).max()))


def test_pair_projector_is_the_nambu_projector():
    rng = np.random.default_rng(1)
    F = jnp.asarray(_random(rng, (4, 4), True))
    Q, K, R = pair_projector(F)
    P = det_projector(jnp.concatenate([F, jnp.eye(4)]))
    np.testing.assert_allclose(jnp.block([[Q, K], [K.conj().T, R]]), P, atol=1e-13)


def test_pair_projector_of_large_pairing_matrix():
    # half of the modes almost full, the others almost empty
    rng = np.random.default_rng(2)
    u, v = (np.linalg.qr(_random(rng, (8, 8), True))[0] for _ in "ab")
    s = np.array([1e6, 3e5, 1e5, 1e4, 1e-2, 1e-3, 1e-5, 1e-6])
    blocks = pair_projector(jnp.asarray((u * s) @ v.conj().T))
    exact = [
        (u * (s**2 / (1 + s**2))) @ u.conj().T,
        (u * (s / (1 + s**2))) @ v.conj().T,
        (v / (1 + s**2)) @ v.conj().T,
    ]
    for a, b in zip(blocks, exact):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


# --------------------------------------------------------------------------- #
# one-body Hamiltonians: the exact ground state and the exact Hessian
# --------------------------------------------------------------------------- #
#: state, sublattice, boundary; the Hamiltonian is invariant under translations by two
#: sites along x, up to the sign of the boundary
_CASES = {
    "general": (fmf.GeneralDetState, None, 1),
    "general-sublattice": (fmf.GeneralDetState, (2, 2), (1, -1)),
    "restricted": (fmf.RestrictedDetState, None, 1),
    "unrestricted": (fmf.UnrestrictedDetState, None, 1),
    "unrestricted-sublattice": (fmf.UnrestrictedDetState, (2, 2), (1, -1)),
    "bcs": (fmf.BCS_State, None, 1),
    "bcs-sublattice": (fmf.BCS_State, (2, 2), (1, -1)),
    "pf": (fmf.GeneralPfState, None, 1),
    "pf-sublattice": (fmf.GeneralPfState, (2, 2), (1, -1)),
}
#: The numbers of fermions of a determinant are fixed, also in every momentum sector of a
#: sublattice, and the ones of exp(F c^+ c^+) are even there and equal for both spins of
#: a Hamiltonian that conserves the spin. The random Hamiltonians of this seed have such a
#: ground state. For others the minimum is higher by the energy of an excitation.
_SEED = 0
_MODELS = {
    fmf.GeneralDetState: fmf.GeneralDet,
    fmf.UnrestrictedDetState: fmf.UnrestrictedDet,
    fmf.BCS_State: fmf.BCS,
    fmf.GeneralPfState: fmf.GeneralPf,
}


def _quadratic(rng, StateCls, sublattice, boundary, cplx):
    r"""
    A random one-body Hamiltonian that ``StateCls`` solves exactly, on a 4x2 lattice:
    :math:`\sum h_{ab} c_a^\dagger c_b + (\sum D_{ab} c_a^\dagger c_b^\dagger + h.c.) / 2`.
    Returns the operator and its exact ground-state energy.
    """
    N = 8
    x = np.arange(N) // 2
    # translations by two sites along x, with the signs of the boundary
    shift = np.array([((i // 2 + 2) % 4) * 2 + i % 2 for i in range(N)])
    sign = np.where(x >= 2, np.broadcast_to(boundary, 2)[0], 1)
    T = np.zeros((N, N))
    T[shift, np.arange(N)] = sign

    def invariant(A):
        return (A + T @ A @ T.T) / 2 if sublattice is not None else A

    def hermitian(A):
        return (A + A.conj().T) / 2

    up, dn = (hermitian(invariant(_random(rng, (N, N), cplx))) for _ in "ab")
    O = np.zeros((N, N))
    h, D = np.block([[up, O], [O, dn]]), np.zeros((2 * N, 2 * N))
    if StateCls is fmf.RestrictedDetState:
        h = np.block([[up, O], [O, up]])
    elif StateCls in (fmf.GeneralDetState, fmf.GeneralPfState):
        mix = invariant(_random(rng, (N, N), cplx))
        h = np.block([[up, mix], [mix.conj().T, dn]])
    if StateCls.is_paired():
        # close to a singlet pairing of time-reversed orbitals, see `_SEED`
        h = 0.2 * h + np.block([[up, O], [O, up.conj()]])
        pairing, noise = (invariant(_random(rng, (N, N), cplx)) for _ in "ab")
        pairing = hermitian(pairing) + 0.2 * noise
        D = np.block([[O, pairing], [-pairing.T, O]])

    a, b = (i.ravel().tolist() for i in np.indices(h.shape))
    # (sum D c^+_a c^+_b)^+ = sum D^* c_b c_a
    terms = [_op_term("+-", h, a, b)]
    if StateCls.is_paired():
        terms.append(_op_term("++", D / 2, a, b))
        terms.append(_op_term("--", D.conj() / 2, b, a))
        E = np.linalg.eigvalsh(np.block([[h, D], [D.conj().T, -h.T]]))
        exact = (np.trace(h).real - E[E > 0].sum()) / 2
    elif StateCls is fmf.GeneralDetState:
        exact = np.linalg.eigvalsh(h)[:N].sum()
    else:
        exact = sum(
            np.linalg.eigvalsh(m)[: N // 2].sum() for m in (h[:N, :N], h[N:, N:])
        )
    return Operator(terms), exact


def _problem(state, H):
    """The energy function of the L-BFGS, and the parameters of the state."""
    params, static = eqx.partition(state.model, eqx.is_inexact_array)
    x, unravel = jfu.ravel_pytree(params)
    cls = type(state)
    return minimize_module._Problem(cls, unravel, static, fmf.wick_terms(H)), x


def _quadratic_state(case, cplx, real_params=False):
    StateCls, sublattice, boundary = _CASES[case]
    qtx.set_default_dtype(jnp.complex128 if cplx else jnp.float64)
    _spinful((4, 2), (4, 4), boundary)
    H, exact = _quadratic(
        np.random.default_rng(_SEED), StateCls, sublattice, boundary, cplx
    )
    model = None
    if sublattice is not None or real_params:
        dtype = (jnp.float64, jnp.complex128) if real_params else (None, None)
        model = _MODELS[StateCls](None, sublattice, *dtype)
    return StateCls(model), H, exact


@pytest.mark.parametrize("cplx", [False, True], ids=["real", "cplx"])
@pytest.mark.parametrize("case", _CASES)
def test_minimize_one_body_hamiltonian(case, cplx):
    # the exact ground state, and the initial inverse Hessian is the exact one there
    state, H, exact = _quadratic_state(case, cplx)
    result = state.minimize(H, tol=1e-14)
    assert result.converged
    np.testing.assert_allclose(result.energies[-1], exact, rtol=0, atol=1e-10)
    np.testing.assert_allclose(state.mf_expectation(H), exact, rtol=0, atol=1e-10)
    assert result.nsteps < 80 and result.energies.shape == (result.nsteps + 1,)
    assert np.all(np.diff(result.energies) < 1e-12)
    _check_inverse_hessian(state, H)


@pytest.mark.parametrize("case", ["general-sublattice", "pf-sublattice"])
def test_real_parameters_of_complex_orbitals(case):
    # the real and imaginary parts of the orbitals are the parameters
    state, H, exact = _quadratic_state(case, True, real_params=True)
    assert state.dtype == jnp.float64
    result = state.minimize(H, tol=1e-14)
    np.testing.assert_allclose(result.energies[-1], exact, rtol=0, atol=1e-10)
    _check_inverse_hessian(state, H)


@pytest.mark.parametrize("cplx", [False, True], ids=["real", "cplx"])
@pytest.mark.parametrize("case", _CASES)
def test_coordinates(case, cplx):
    # the coordinates y = 0 of the L-BFGS are the initial state, and the energy at y is
    # the one of the parameters at y
    state, H, _ = _quadratic_state(case, cplx)
    problem, x0 = _problem(state, H)
    chart = minimize_module._reference(problem, x0)

    def model(y):
        x = minimize_module._parameters(problem, chart, y, x0)
        return eqx.combine(problem.unravel(x), problem.static)

    y = jnp.zeros_like(x0)
    rhos = (state.rho_from_model(m) for m in (state.model, model(y)))
    for a, b in zip(*map(jax.tree.leaves, rhos)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-13)

    y = jnp.asarray(_random(np.random.default_rng(5), x0.shape, cplx)) / 2
    E, _ = problem.value_and_grad(chart, y)
    new_state = type(state)(model(y))
    np.testing.assert_allclose(new_state.mf_expectation(H), E, atol=1e-10)

    # the orbitals of the reference are orthonormal
    for W in chart.base:
        if type(state).is_paired():
            assert chart.frame is not None
            W = jnp.concatenate([W, chart.frame], axis=1)
        eye = np.eye(W.shape[1])
        np.testing.assert_allclose(W.conj().T @ W, eye, rtol=0, atol=1e-13)


def _check_inverse_hessian(state, H):
    """At the minimum of a one-body Hamiltonian, the initial inverse Hessian B of the
    L-BFGS and the exact Hessian A fulfil A B A = A, and B is symmetric. A is singular:
    a change of the orbitals within the occupied space doesn't change the state."""
    problem, x = _problem(state, H)
    chart, y = minimize_module._reference(problem, x), jnp.zeros_like(x)
    B = jax.jit(minimize_module._initial_inverse_hessian(problem, chart, y)[0])
    grad = lambda y: problem.value_and_grad(chart, y)[1]
    A = jax.jit(lambda v: jax.jvp(grad, (y,), (v,))[1])

    rng = np.random.default_rng(4)
    u, v = (jnp.asarray(_random(rng, x.shape, jnp.iscomplexobj(x))) for _ in "ab")
    Av = A(v)
    atol = 1e-6 * np.abs(Av).max()
    np.testing.assert_allclose(A(B(Av)), Av, rtol=0, atol=atol)
    np.testing.assert_allclose(jnp.vdot(u, B(v)).real, jnp.vdot(B(u), v).real)


# --------------------------------------------------------------------------- #
# interacting Hamiltonians
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "StateCls, U",
    [
        (fmf.GeneralDetState, 4.0),
        (fmf.RestrictedDetState, 4.0),
        (fmf.UnrestrictedDetState, 4.0),
        (fmf.BCS_State, -4.0),
        (fmf.GeneralPfState, -4.0),
    ],
    ids=["general", "restricted", "unrestricted", "bcs", "pf"],
)
def test_minimize_hubbard(StateCls, U):
    # The minimum is a stationary state, below the energy of many steps of gradient
    # descent from the same start.
    _spinful((4, 2), (3, 3))
    H = Hubbard(U=U)
    state = StateCls()
    descent = StateCls(state.model)
    result = state.minimize(H)
    assert result.converged and result.nsteps < 150
    assert result.energies[-1] == state.energy
    np.testing.assert_allclose(state.mf_expectation(H), state.energy, atol=1e-10)
    assert np.abs(state.get_step(H)).max() < 1e-4

    for _ in range(200):
        descent.update(0.1 * descent.get_step(H))
    E = float(descent.mf_expectation(H).real)
    assert result.energies[0] > E > result.energies[-1] - 1e-9


@pytest.mark.parametrize("tol", [1e-10, 0.0])
@pytest.mark.parametrize("StateCls", [fmf.BCS_State, fmf.GeneralPfState])
def test_minimize_without_pairing(StateCls, tol):
    # The repulsive Hubbard model has no pairing. The minimum is then the determinant of
    # the Hartree-Fock state, for which F is infinite: the fully occupied orbitals are
    # no singular point of the coordinates, and the state gets a large but finite F.
    _spinful((4, 2), (4, 4))
    U, mu = 4.0, 2.0
    det = fmf.UnrestrictedDetState()
    E_det = det.minimize(Hubbard(U=U)).energies[-1] - 8 * mu
    N = Operator([OpTerm("n", [1.0] * 16, [[i] for i in range(16)])])
    H = Hubbard(U=U) - mu * N

    state = StateCls()
    result = state.minimize(H, tol=tol)
    assert result.converged
    np.testing.assert_allclose(result.energies[-1], E_det, atol=1e-8)
    np.testing.assert_allclose(state.mf_expectation(H), result.energies[-1], atol=1e-9)
    np.testing.assert_allclose(state.mf_expectation(N), 8, atol=1e-6)
    assert 1e3 < jnp.abs(state.model.F_full).max() < 1e10


def test_minimize_in_single_precision():
    qtx.set_default_dtype(jnp.float32)
    _spinful((4, 2), (4, 4))
    N = Operator([OpTerm("n", [1.0] * 16, [[i] for i in range(16)])])
    H = Hubbard(U=4.0) - 2.0 * N
    det, pair = fmf.UnrestrictedDetState(), fmf.GeneralPfState()
    E_det, E_pair = (state.minimize(H).energies[-1] for state in (det, pair))
    assert E_pair.dtype == np.float32
    np.testing.assert_allclose(E_pair, E_det, rtol=1e-5)
    np.testing.assert_allclose(pair.mf_expectation(H), E_pair, rtol=1e-5)
    np.testing.assert_allclose(pair.mf_expectation(N), 8, atol=1e-3)


def test_minimize_from_symmetric_state():
    # All quasi-particle energies of the state F = 1 are equal without interactions, and
    # F = 0 is the vacuum with the energy 0.
    _spinful((4, 2), (4, 4))
    N = Operator([OpTerm("n", [1.0] * 16, [[i] for i in range(16)])])
    H = Hubbard(U=0.0) - 0.5 * N
    for F, exact in ((jnp.eye(8), -16.0), (jnp.zeros((8, 8)), 0.0)):
        for tol in (1e-10, 0.0):
            state = fmf.BCS_State(fmf.BCS(F=F))
            result = state.minimize(H, tol=tol)
            assert result.converged
            np.testing.assert_allclose(result.energies[-1], exact, atol=1e-8)
            np.testing.assert_allclose(state.mf_expectation(H), exact, atol=1e-8)


def test_minimize_is_self_consistent():
    # At the minimum the density matrix commutes with the Hartree-Fock Hamiltonian
    # built from it, and the lowest orbitals of this Hamiltonian give it back.
    _spinful((4, 2), (3, 3))
    U, N = 4.0, 8
    state = fmf.GeneralDetState()
    state.minimize(Hubbard(U=U), tol=1e-13)
    assert isinstance(state.model, fmf.GeneralDet)
    rho = np.asarray(state.rho_from_model(state.model))
    hopping = np.zeros((2 * N, 2 * N))
    for term in Hubbard(U=0.0).op_list:
        if term.opstr == "+-":
            np.add.at(hopping, tuple(np.transpose(term.indices)), term.strength)
    n = np.diagonal(rho)
    spin_flip = -U * np.diagonal(rho[:N, N:])
    h = hopping + U * np.diag(np.roll(n, N))
    h += np.diag(spin_flip, N) + np.diag(spin_flip, -N)
    e, v = np.linalg.eigh(h)
    assert e[6] - e[5] > 0.1
    np.testing.assert_allclose(v[:, :6] @ v[:, :6].T, rho, atol=1e-5)


def test_minimize_from_far_away():
    # The orbitals of a random start are rotated by large angles, which would make them
    # almost linearly dependent without a new reference on the way.
    state, H, exact = _quadratic_state("general", False)
    for _ in range(5):
        U = jax.random.normal(qtx.get_subkeys(), (16, 8))
        state = fmf.GeneralDetState(fmf.GeneralDet(U=U))
        result = state.minimize(H, tol=0.0)
        assert result.converged
        np.testing.assert_allclose(result.energies[-1], exact, rtol=0, atol=1e-11)
        assert isinstance(state.model, fmf.GeneralDet)
        assert jnp.linalg.cond(state.model.U_full) < 10


def test_minimize_compiles_once(monkeypatch):
    # The parameters, the energy scale and a new state of the same class are arguments
    # of the compiled steps.
    _spinful((4, 2), (2, 2))
    traces = []
    original = minimize_module._initial_inverse_hessian

    def counting(*args):
        traces.append(args[0])
        return original(*args)

    monkeypatch.setattr(minimize_module, "_initial_inverse_hessian", counting)
    fmf.UnrestrictedDetState().minimize(Hubbard(U=2.0))
    # none if another test has compiled these shapes before
    ntraces = len(traces)
    assert ntraces <= 1
    fmf.UnrestrictedDetState().minimize(Hubbard(U=3.0), maxiter=300, tol=1e-6)
    assert len(traces) == ntraces


def test_minimize_stops():
    _spinful((4, 2), (3, 3))
    H = Hubbard(U=4.0)
    state = fmf.GeneralDetState()
    with pytest.warns(UserWarning, match="did not converge in 7 steps"):
        result = state.minimize(H, maxiter=7)
    assert result.nsteps == 7 and not result.converged
    assert result.energies.shape == (8,)
    np.testing.assert_allclose(state.mf_expectation(H), result.energies[-1])

    # a tolerance below the rounding errors, and a start at the minimum
    result = state.minimize(H, tol=0.0)
    assert result.converged
    model = state.model
    assert isinstance(model, fmf.GeneralDet)
    result = state.minimize(H)
    assert result.converged and result.nsteps <= 2
    np.testing.assert_allclose(result.energies[-1], result.energies[0])

    # dependent orbitals don't define a state, and it is left unchanged
    U = jnp.ones_like(model.U)
    state = fmf.GeneralDetState(fmf.GeneralDet(U=jnp.zeros_like(U)))
    with pytest.raises(ValueError, match="not finite"):
        state.minimize(H)


def test_loss_fn_can_be_linearized():
    # optimistix differentiates by jax.linearize and the transpose of the linear map
    _spinful((4, 2), (3, 3))
    H = Hubbard(U=4.0)
    for StateCls in (fmf.GeneralDetState, fmf.BCS_State):
        state = StateCls()
        params, _ = state.partition()
        _, linear = jax.linearize(state.get_loss_fn(H), params)
        (grad,) = jax.linear_transpose(linear, params)(1.0)
        flat = jfu.ravel_pytree(grad)[0]
        np.testing.assert_allclose(flat, state.get_step(H), atol=1e-12)
