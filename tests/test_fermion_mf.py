"""
Tests for the fermionic mean-field states in ``quantax_extension.fermion_mf``.

``mf_expectation`` evaluates :math:`\\left< O \\right>` by Wick contraction of the
mean-field one-body density matrices. It is checked against the exact expectation
of the wavefunction the model represents, for random operators with 2-, 4- and
6-operator strings and constants (strings of identities only):

* determinant states have a fixed particle number, so the mean-field value is the
  exact one in the dense particle-number sector;
* Pfaffian states are evaluated over the full Fock space (``Nparticles=None``),
  where the anomalous terms connect the sectors;
* ``BCS`` is pinned to the equivalent ``GeneralPf``, and spin operators to
  the explicit Abrikosov-fermion bilinears.

The exact references are :math:`\\left< \\psi|O|\\psi \\right>` of the dense
wavefunction, which the VMC estimator ``Operator.Oloc`` reproduces as well (see
`test_mf_expectation_matches_vmc_estimator`).
"""

from functools import reduce
from operator import add
import numpy as np
import jax
import jax.flatten_util
import jax.numpy as jnp
import equinox as eqx
import pytest
import quantax as qtx
from quantax.sites import Chain
from quantax.operator import Operator, OpTerm, tV, Hubbard
from quantax.symmetry import Identity
from quantax.utils import ints_to_array, to_distributed_array
from quantax_extension import fermion_mf as fmf


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _spinless_chain(L=6, N=3):
    return Chain(
        L, boundary=1, particle_type=qtx.PARTICLE_TYPE.spinless_fermion, Nparticles=N
    )


def _spinful_chain(L, Nparticles):
    return Chain(
        L,
        boundary=1,
        particle_type=qtx.PARTICLE_TYPE.spinful_fermion,
        Nparticles=Nparticles,
    )


def _random(rng, shape, cplx):
    x = rng.standard_normal(shape)
    return x + 1j * rng.standard_normal(shape) if cplx else x


def _antisym(rng, L, cplx):
    A = _random(rng, (L, L), cplx)
    return A - A.T


def pfaffian(A):
    """Pfaffian by expansion along the first row (small matrices only)."""
    n = A.shape[0]
    if n % 2 == 1:
        return 0.0
    out = 1.0 if n == 0 else 0.0
    for j in range(1, n):
        rest = [k for k in range(1, n) if k != j]
        out += (-1) ** (j - 1) * A[0, j] * pfaffian(A[np.ix_(rest, rest)])
    return out


def _random_op(rng, nmodes, opstrs, n_terms=4, cplx=True, pairs=None):
    """
    ``sum_t J_t O_t`` with ``n_terms`` random index tuples per operator string. The
    creation (annihilation) operators of a term act on distinct modes, so that the
    terms don't vanish by the Pauli principle. ``pairs`` optionally restricts each
    consecutive index pair to one of the given blocks of modes (e.g. one spin
    sector), so that the term conserves them.
    """
    op_terms = []
    for opstr in opstrs:
        strength = list(_random(rng, n_terms, cplx))
        if pairs is None:
            indices = rng.integers(0, nmodes, size=(n_terms, len(opstr)))
            for c in "+-":
                pos = [k for k, o in enumerate(opstr) if o == c]
                for row in indices:
                    row[pos] = rng.choice(nmodes, len(pos), replace=False)
        else:
            block = rng.integers(0, len(pairs), size=(n_terms, len(opstr) // 2))
            block = np.repeat(block, 2, axis=1)
            sizes = np.array([len(p) for p in pairs])[block]
            pos = (rng.random((n_terms, len(opstr))) * sizes).astype(int)
            indices = np.array(
                [[pairs[b][p] for b, p in zip(br, pr)] for br, pr in zip(block, pos)]
            )
        op_terms.append(OpTerm(opstr, strength, indices.tolist()))
    return Operator(op_terms)


def _basis_spins():
    symm = Identity()
    symm.basis_make()
    return ints_to_array(symm.basis.states)


def _dense_psi(model):
    """The model's amplitudes on the basis of ``Operator.todense``."""
    spins = jnp.asarray(_basis_spins())
    return np.asarray(jax.jit(jax.vmap(lambda s: model(s).value()))(spins))


def _exact_expectation(psi, op):
    r"""
    :math:`\left< \psi|O|\psi \right> / \left< \psi|\psi \right>` of the dense
    amplitudes. Complex coefficients and anomalous terms tell it apart from
    :math:`\left< \psi|O^T|\psi \right>`.
    """
    M = np.asarray(op.todense())
    return (psi.conj() @ (M @ psi)) / (psi.conj() @ psi)


def _assert_close(x, y, atol=1e-9):
    assert np.isclose(complex(x), complex(y), atol=atol, rtol=0), (x, y)


# number-conserving strings: hopping, density and 2-body terms; "I" is padding, and
# "II" a constant, which the reformatting turns into an empty string with <> = 1
_NUMBER_CONSERVING = ["+-", "n", "I+-", "+-+-", "++--", "-+n", "II"]
# strings with anomalous terms; the pairings of "+-+-" contract to "+-", "++", "--"
# and "-+", and "+++-" has two anomalous pairs; "I" is a constant
_PAIRING = ["+-", "++", "--", "+-+-", "+++-", "I"]


# --------------------------------------------------------------------------- #
# determinant states vs the exact dense expectation
# --------------------------------------------------------------------------- #
def test_det_state_matches_exact_dense():
    qtx.set_default_dtype(jnp.complex128)
    L, N = 6, 3
    _spinless_chain(L, N)
    rng = np.random.default_rng(0)
    model = fmf.GeneralDet(U=jnp.asarray(_random(rng, (L, N), True)))
    state = fmf.GeneralDetState(model)
    assert not state.is_paired()

    # 3-body terms run the Wick recursion one level deeper
    op = tV(V=2.0, t=1.0) + _random_op(rng, L, _NUMBER_CONSERVING + ["+-+-+-"])
    exact = _exact_expectation(_dense_psi(model), op)
    _assert_close(state.mf_expectation(op), exact)


def test_mf_expectation_matches_vmc_estimator():
    # Mean field and VMC evaluate the same <psi|O|psi>. A complex Hermitian current
    # and non-Hermitian strings tell it from <psi|O^T|psi>, which both of them
    # returned in a former convention.
    qtx.set_default_dtype(jnp.complex128)
    L, N = 4, 2
    _spinless_chain(L, N)
    rng = np.random.default_rng(2)
    U = jnp.asarray(_random(rng, (L, N), True))
    state = fmf.GeneralDetState(fmf.GeneralDet(U=U))
    current = Operator([OpTerm("+-", [1j, -1j], [[0, 1], [1, 0]])])
    op = current + _random_op(rng, L, ["+-", "+-+-"])
    exact = _exact_expectation(_dense_psi(state.model), op)

    spins = np.tile(_basis_spins(), (jax.device_count(), 1))
    spins = to_distributed_array(jnp.asarray(spins))
    Oloc = np.asarray(op.Oloc(state, spins))  # through the ref forward path
    w = np.abs(np.asarray(jnp.asarray(state(spins)))) ** 2
    _assert_close(np.sum(w * Oloc) / np.sum(w), exact)
    _assert_close(state.mf_expectation(op), exact)


@pytest.mark.parametrize(
    "restricted, Nparticles",
    [(True, (2, 2)), (False, (2, 1))],
    ids=["restricteddet", "unrestricteddet"],
)
def test_spin_resolved_det_states_match_exact_dense(restricted, Nparticles):
    # Spin-dependent terms distinguish the spin blocks of rho, to which the
    # spin-symmetric Hubbard model is blind, and unequal populations tell the
    # spin-up and spin-down orbitals of UnrestrictedDet apart.
    qtx.set_default_dtype(jnp.complex128)
    L = 4
    _spinful_chain(L, Nparticles)
    rng = np.random.default_rng(1)
    up, dn = list(range(L)), list(range(L, 2 * L))
    opstrs = ["+-", "+-+-", "II"]
    op = Hubbard(U=4.0, t=1.0) + _random_op(rng, 2 * L, opstrs, pairs=[up, dn])
    if restricted:
        U = jnp.asarray(_random(rng, (L, Nparticles[0]), True))
        state = fmf.RestrictedDetState(fmf.RestrictedDet(U=U))
    else:
        Uup, Udn = (jnp.asarray(_random(rng, (L, n), True)) for n in Nparticles)
        state = fmf.UnrestrictedDetState(fmf.UnrestrictedDet(U=(Uup, Udn)))
    assert not state.is_paired()
    exact = _exact_expectation(_dense_psi(state.model), op)
    _assert_close(state.mf_expectation(op), exact)


# --------------------------------------------------------------------------- #
# Pfaffian states vs the exact Fock-space expectation
# --------------------------------------------------------------------------- #
def _fock_space_psi(F):
    """
    Amplitudes of pf(F[n, n]) on the full Fock space (``Nparticles=None``), with the
    QuSpin reordering sign (-1)^{N(N-1)/2} of the models: the relative sign between
    the particle-number sectors fixes the anomalous expectations. quantax pins
    ``GeneralPf.__call__`` to this formula; it can't be jitted here, as the particle
    number differs between configurations.
    """
    psi = []
    for s in _basis_spins():
        idx = np.flatnonzero(s > 0)
        sign = (-1) ** (idx.size * (idx.size - 1) // 2)
        psi.append(sign * pfaffian(F[np.ix_(idx, idx)]))
    return np.asarray(psi)


@pytest.mark.parametrize("cplx", [False, True], ids=["real", "cplx"])
def test_pf_state_matches_fock_space(cplx):
    qtx.set_default_dtype(jnp.complex128 if cplx else jnp.float64)
    L = 4
    Chain(L, boundary=1, particle_type=qtx.PARTICLE_TYPE.spinless_fermion)
    rng = np.random.default_rng(40)
    model = fmf.GeneralPf(F=jnp.asarray(_antisym(rng, L, cplx)))
    state = fmf.GeneralPfState(model)
    assert state.is_paired()

    # odd strings vanish by parity
    op = _random_op(rng, L, _PAIRING + ["+--"], cplx=cplx)
    exact = _exact_expectation(_fock_space_psi(np.asarray(model.F_full)), op)
    _assert_close(state.mf_expectation(op), exact)


def test_bcs_matches_equivalent_generalpf():
    """BCS has its own rho_from_model; it must agree with the equivalent
    GeneralPf, F_pf = [[0, F], [-F^T, 0]], including anomalous and spin-flip terms."""
    qtx.set_default_dtype(jnp.complex128)
    L = 4
    _spinful_chain(L, (2, 2))
    rng = np.random.default_rng(41)
    F = _random(rng, (L, L), True)
    Fpf = np.block([[np.zeros((L, L)), F], [-F.T, np.zeros((L, L))]])
    bcs_state = fmf.BCS_State(fmf.BCS(F=jnp.asarray(F)))
    pf_state = fmf.GeneralPfState(fmf.GeneralPf(F=jnp.asarray(Fpf)))
    assert bcs_state.is_paired()

    op = _random_op(rng, 2 * L, _PAIRING)
    _assert_close(bcs_state.mf_expectation(op), pf_state.mf_expectation(op))


# --------------------------------------------------------------------------- #
# spin systems go through the Abrikosov-fermion reformatting path
# --------------------------------------------------------------------------- #
# S^a = sum_{st} c^+_s M^a_st c_t in the (up, down) basis, with up at site i and
# down at mode i + L; quantax's "x", "y", "z" are the spin-1/2 operators S^a
_SPIN_MATS = {
    "+": np.array([[0, 1], [0, 0]]),
    "-": np.array([[0, 0], [1, 0]]),
    "x": np.array([[0, 0.5], [0.5, 0]]),
    "y": np.array([[0, -0.5j], [0.5j, 0]]),
    "z": np.array([[0.5, 0], [0, -0.5]]),
}


def _abrikosov_wick(rho, L, op_terms):
    """<sum J S^a_i S^b_j + const> from Wick's theorem on the Abrikosov bilinears."""
    I = np.eye(2 * L)
    out = 0.0
    for op_term in op_terms:
        for J, sites in zip(op_term.strength, op_term.indices):
            ops = [(o, i) for o, i in zip(op_term.opstr, sites) if o != "I"]
            if not ops:
                out += J
                continue
            (a, i), (b, j) = ops
            A, B = _SPIN_MATS[a], _SPIN_MATS[b]
            for s, t, u, v in np.ndindex(2, 2, 2, 2):
                w, x, y, z = i + s * L, i + t * L, j + u * L, j + v * L
                # <c^+_w c_x c^+_y c_z> = rho_wx rho_yz + rho_wz (delta_xy - rho_yx)
                four = rho[w, x] * rho[y, z] + rho[w, z] * (I[x, y] - rho[y, x])
                out += J * A[s, t] * B[u, v] * four
    return out


def test_spin_operators_map_to_abrikosov_fermions():
    qtx.set_default_dtype(jnp.complex128)
    L = 3
    Chain(L, boundary=1)  # spin-1/2 chain
    rng = np.random.default_rng(30)
    U = jnp.asarray(_random(rng, (2 * L, L), True))  # 2L Abrikosov modes, half filling
    model = fmf.GeneralDet(U=U)
    state = fmf.GeneralDetState(model)
    rho = np.asarray(fmf.GeneralDetState.rho_from_model(model))

    # two-spin terms, including same-site products and the "I" padding, and constants
    opstrs = ["+-", "-+", "zz", "xx", "yy", "xy", "zx", "+z", "y-", "Ixz", "I", "II"]
    op = _random_op(rng, L, opstrs, n_terms=3)
    _assert_close(state.mf_expectation(op), _abrikosov_wick(rho, L, op.op_list))


# --------------------------------------------------------------------------- #
# optimization path: get_step is the gradient of the mean-field energy
# --------------------------------------------------------------------------- #
# (state factory, complex, spinful Nparticles or the number of spinless fermions on
# 6 sites); complex parameters pin the conjugation of the JAX gradient
_GET_STEP_CASES = {
    "generaldet-real": (
        lambda rng: fmf.GeneralDetState(
            fmf.GeneralDet(U=jnp.asarray(_random(rng, (6, 3), False)))
        ),
        False,
        3,
    ),
    "generaldet-cplx": (
        lambda rng: fmf.GeneralDetState(
            fmf.GeneralDet(U=jnp.asarray(_random(rng, (6, 3), True)))
        ),
        True,
        3,
    ),
    "unrestricteddet-real": (
        lambda rng: fmf.UnrestrictedDetState(
            fmf.UnrestrictedDet(
                U=(
                    jnp.asarray(_random(rng, (6, 2), False)),
                    jnp.asarray(_random(rng, (6, 1), False)),
                )
            )
        ),
        False,
        (2, 1),
    ),
    "generalpf-real": (
        lambda rng: fmf.GeneralPfState(
            fmf.GeneralPf(F=jnp.asarray(_antisym(rng, 6, False)))
        ),
        False,
        3,
    ),
    "bcs-cplx": (
        lambda rng: fmf.BCS_State(fmf.BCS(F=jnp.asarray(_random(rng, (6, 6), True)))),
        True,
        (3, 3),
    ),
    # parameters shared over a sublattice: the step has one entry per parameter
    "bcs-sublattice": (
        lambda rng: fmf.BCS_State(
            fmf.BCS(F=jnp.asarray(_random(rng, (6, 6), False)), sublattice=(2,))
        ),
        False,
        (3, 3),
    ),
    "generalpf-sublattice": (
        lambda rng: fmf.GeneralPfState(
            fmf.GeneralPf(F=jnp.asarray(_antisym(rng, 12, False)), sublattice=(2,))
        ),
        False,
        (3, 3),
    ),
}


@pytest.mark.parametrize("case", _GET_STEP_CASES)
def test_get_step_is_the_energy_gradient(case):
    # update(step) moves the parameters to theta - step, so get_step must be the
    # ascent direction: the energy changes by eps |g| along g / |g|. For complex
    # parameters this pins the conjugation of the JAX gradient. get_step is shared by
    # all mean-field states, but each state differentiates its own expectation.
    make, cplx, Nparticles = _GET_STEP_CASES[case]
    qtx.set_default_dtype(jnp.complex128 if cplx else jnp.float64)
    if isinstance(Nparticles, int):
        sites = _spinless_chain(6, Nparticles)
    else:
        sites = _spinful_chain(6, Nparticles)
    rng = np.random.default_rng(50)
    state = make(rng)
    # random hopping, plus pairing for Pfaffians: a quadratic operator keeps the
    # compilation of the gradient cheap
    opstrs = ["+-", "++"] if state.is_paired() else ["+-"]
    H = _random_op(rng, sites.Nfmodes, opstrs, n_terms=8, cplx=cplx)
    g = state.get_step(H)
    assert g.shape == (state.nparams,)
    assert np.iscomplexobj(g) == cplx

    loss_fn = state.get_loss_fn(H)
    params = eqx.filter(state.model, eqx.is_inexact_array)
    _assert_close(loss_fn(params), complex(state.energy).real)

    flat, unravel = jax.flatten_util.ravel_pytree(params)
    eps = 1e-5
    v = g / jnp.linalg.norm(g)
    slope = (loss_fn(unravel(flat + eps * v)) - loss_fn(unravel(flat - eps * v))) / (
        2 * eps
    )
    np.testing.assert_allclose(slope, float(jnp.linalg.norm(g)), rtol=1e-5)

    # a constant, i.e. a term of identities only, shifts the energy but not the step
    E = complex(state.energy).real
    const = Operator([OpTerm("II", [2.0, -0.5], [[0, 1], [3, 3]])])
    g_const = state.get_step(H + const)
    _assert_close(state.energy, E + 1.5)
    atol = 1e-12 * float(jnp.linalg.norm(g))
    np.testing.assert_allclose(g_const, g, rtol=0, atol=atol)


def test_hartree_fock_descent_lowers_the_energy():
    # The tutorial's loop: plain gradient descent with update(step * lr) on the
    # interacting Hubbard model lowers the exact mean-field energy, and the state
    # stays normalised (the particle number is that of the lattice).
    L, Nparticles = 4, (2, 1)
    _spinful_chain(L, Nparticles)
    H = Hubbard(U=4.0)
    nop = reduce(
        add, (qtx.operator.number_u(i) + qtx.operator.number_d(i) for i in range(L))
    )
    state = fmf.UnrestrictedDetState()
    energies = []
    for _ in range(20):
        step = state.get_step(H)
        state.update(step * 0.1)
        energies.append(float(np.real(np.asarray(state.energy))))
    assert energies[-1] < energies[0] - 1e-3
    assert np.all(np.diff(energies) < 1e-12)
    _assert_close(state.mf_expectation(nop), sum(Nparticles))


@pytest.mark.parametrize("fermion", [True, False], ids=["fermion-z", "spin-n"])
def test_unsupported_site_operators_raise(fermion):
    # The Wick contraction can't take a fermion "z" = n - 1/2, which has even parity
    # but odd length and was read as 0; "n" isn't a spin operator and was dropped,
    # i.e. read as an identity.
    if fermion:
        _spinless_chain(4, 2)
        U = jnp.eye(4)[:, :2]
        opstr = "z"
    else:
        Chain(4, boundary=1)
        U = jnp.eye(8)[:, :4]
        opstr = "n"
    state = fmf.GeneralDetState(fmf.GeneralDet(U=U))
    with pytest.raises(NotImplementedError, match=f"'{opstr}'"):
        state.mf_expectation(Operator([OpTerm(opstr, [1.0], [[0]])]))


# --------------------------------------------------------------------------- #
# input validation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "StateCls, wrong_model",
    [
        (fmf.GeneralDetState, lambda: fmf.GeneralPf(F=jnp.zeros((6, 6)))),
        (fmf.RestrictedDetState, lambda: fmf.GeneralDet(U=jnp.zeros((6, 3)))),
        (fmf.UnrestrictedDetState, lambda: fmf.GeneralDet(U=jnp.zeros((6, 3)))),
        (fmf.GeneralPfState, lambda: fmf.GeneralDet(U=jnp.zeros((6, 3)))),
        (fmf.BCS_State, lambda: fmf.GeneralPf(F=jnp.zeros((6, 6)))),
    ],
    ids=["generaldet", "restricteddet", "unrestricteddet", "generalpf", "bcs"],
)
def test_check_model_rejects_wrong_type(StateCls, wrong_model):
    _spinless_chain(6, 3)
    with pytest.raises(ValueError, match="must be an instance of"):
        StateCls(wrong_model())


@pytest.mark.parametrize("spinful", [False, True], ids=["spinless", "spinful"])
def test_default_model(spinful):
    # Without a model the states build the default one of their family. The orbitals
    # of the determinants are checked in test_fermion_mf_orbitals.py, and the pairing
    # below.
    if spinful:
        _spinful_chain(4, (2, 2))
        pairs = [
            (fmf.RestrictedDetState, fmf.RestrictedDet),
            (fmf.UnrestrictedDetState, fmf.UnrestrictedDet),
            (fmf.BCS_State, fmf.BCS),
        ]
    else:
        _spinless_chain(6, 3)
        pairs = [
            (fmf.GeneralDetState, fmf.GeneralDet),
            (fmf.GeneralPfState, fmf.GeneralPf),
        ]
    for StateCls, ModelCls in pairs:
        assert type(StateCls().model) is ModelCls


def test_default_pairing_is_onsite_singlets():
    # The paired states start from on-site singlets, F = 1 between the two spins,
    # with 10% noise: the scale of F sets the density, here half filling, whereas the
    # random default of the quantax models isn't scaled for it. The noise has the
    # standard deviation 0.1 std(F0), divided by sqrt(2) by the antisymmetrization of
    # the Pfaffian, so the 80 entries stay within 6 sigma with a probability of
    # 1 - 2e-7.
    # To first order it changes the particle number by its trace on the paired
    # entries, of a standard deviation below 0.09: 0.5 is more than 5 sigma.
    L = 4
    _spinful_chain(L, (2, 2))
    I, O = np.eye(L), np.zeros((L, L))
    opN = sum(qtx.operator.number_u(i) + qtx.operator.number_d(i) for i in range(L))
    for StateCls, F0 in [
        (fmf.BCS_State, I),
        (fmf.GeneralPfState, np.block([[O, I], [-I, O]])),
    ]:
        state = StateCls()
        F = np.asarray(state.model.F_full)
        assert 0 < np.abs(F - F0).max() < 0.6 * np.std(F0)
        assert abs(state.mf_expectation(opN).real - L) < 0.5
