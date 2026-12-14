"""
Tests of the Wick contractions in ``quantax_extension.fermion_mf.wick``, which the
mean-field states and VAFQMC share.

The expectation values in physical states are compared with exact references in
``test_fermion_mf.py`` (mean-field states) and ``test_backends.py`` (mixed
estimators of VAFQMC). The tests here check the two steps on their own: the
translation of an operator to strings of Nambu indices, and the contraction of the
strings with a contraction matrix.
"""

import numpy as np
import jax
import jax.numpy as jnp
import pytest
import fermix
import quantax as qtx
from quantax.sites import Chain
from quantax.operator import Operator, OpTerm
from quantax_extension import fermion_mf as fmf
from quantax_extension.fermion_mf.wick import (
    WickTerms,
    contraction_matrix,
    wick_expectation,
    wick_terms,
)


def _random(rng, shape, cplx):
    x = rng.standard_normal(shape)
    return x + 1j * rng.standard_normal(shape) if cplx else x


def _pfaffian_reference(C, terms):
    """
    Wick's theorem in its closed form: the expectation value of a string is the
    Pfaffian of the antisymmetric matrix A with the contractions
    A_mn = <Psi_m Psi_n> of its operators m < n above the diagonal.
    """
    out = 0.0
    for coef, idx in terms:
        if idx.shape[1] == 0:
            out = out + np.sum(coef)
            continue
        A = np.triu(C[..., idx[:, :, None], idx[:, None, :]], 1)
        A = A - np.swapaxes(A, -1, -2)
        out = out + np.sum(coef * np.asarray(fermix.pf(jnp.asarray(A))), axis=-1)
    return out


# --------------------------------------------------------------------------- #
# operator -> strings of Nambu indices
# --------------------------------------------------------------------------- #
def test_fermion_operator_strings():
    L = 4  # M = 4 modes: c_i has the index i and c_i^+ the index 4 + i
    Chain(L, boundary=1, particle_type=qtx.PARTICLE_TYPE.spinless_fermion)
    op = Operator(
        [
            OpTerm("+-", [1.0, 2.0], [[0, 1], [2, 3]]),
            OpTerm("nI-+", [3.0], [[1, 0, 2, 3]]),  # n = c^+ c, I is dropped
            OpTerm("-+", [1j], [[3, 0]]),
            OpTerm("+--", [5.0], [[0, 1, 2]]),  # odd: no expectation value
            OpTerm("II", [0.5, 0.25], [[0, 1], [2, 2]]),  # constants
        ]
    )
    const, two, four = wick_terms(op)  # grouped by length

    assert const.idx.shape == (2, 0)
    assert np.array_equal(const.coef, [0.5, 0.25])
    assert np.array_equal(two.idx, [[4, 1], [6, 3], [3, 4]])
    assert np.array_equal(two.coef, [1.0, 2.0, 1j])
    assert np.array_equal(four.idx, [[5, 1, 2, 7]])
    assert np.array_equal(four.coef, [3.0])
    # only the group with a complex coefficient is complex
    assert const.coef.dtype == four.coef.dtype == np.float64
    assert two.coef.dtype == np.complex128
    assert all(t.idx.dtype == np.int32 for t in (const, two, four))


def test_spin_operator_strings():
    # Abrikosov fermions on N = 3 sites: the modes i (up) and 3 + i (down), M = 6
    Chain(3, boundary=1)
    op = Operator(
        [
            OpTerm("+z", [2.0], [[0, 1]]),  # c^+_0u c_0d (n_1u - n_1d) / 2
            OpTerm("y", [1.0], [[2]]),  # (-i c^+_2u c_2d + i c^+_2d c_2u) / 2
        ]
    )
    two, four = wick_terms(op)
    assert np.array_equal(two.idx, [[8, 5], [11, 2]])
    assert np.array_equal(two.coef, [-0.5j, 0.5j])
    assert np.array_equal(four.idx, [[6, 3, 7, 1], [6, 3, 10, 4]])
    assert np.array_equal(four.coef, [1.0, -1.0])


# --------------------------------------------------------------------------- #
# strings -> expectation value
# --------------------------------------------------------------------------- #
def test_contraction_matrix_blocks():
    # C_ab = <Psi_a Psi_b> with Psi = (c, c^+), for a batch of density matrices
    rng = np.random.default_rng(0)
    M = 3
    rho = jnp.asarray(_random(rng, (2, M, M), True))
    kappa = _random(rng, (2, M, M), True)
    kappa = jnp.asarray(kappa - np.swapaxes(kappa, -1, -2))
    eye = np.eye(M)

    C = np.asarray(contraction_matrix(rho, kappa))
    assert C.shape == (2, 2 * M, 2 * M)
    assert np.array_equal(C[:, M:, :M], rho)  # <c^+ c>
    assert np.array_equal(C[:, :M, M:], eye - np.swapaxes(rho, -1, -2))  # <c c^+>
    assert np.array_equal(C[:, M:, M:], kappa)  # <c^+ c^+>
    assert np.array_equal(C[:, :M, :M], -np.conj(kappa))  # <c c>

    C0 = np.asarray(contraction_matrix(rho))
    assert np.array_equal(C0[:, M:, :M], C[:, M:, :M])
    assert np.array_equal(C0[:, :M, M:], C[:, :M, M:])
    assert not C0[:, M:, M:].any() and not C0[:, :M, :M].any()

    # rho may be given as its transpose, as VAFQMC has it
    rho_T = jnp.swapaxes(rho, -1, -2)
    assert np.array_equal(contraction_matrix(rho_T, kappa, transposed=True), C)


@pytest.mark.parametrize("cplx", [False, True], ids=["real", "cplx"])
def test_expectation_is_the_sum_of_pfaffians(cplx):
    # The recursive expansion against the Pfaffians of an independent routine, for
    # strings of 0, 2, 4 and 6 operators and a batch of arbitrary matrices C. The
    # identity is algebraic, so C doesn't have to belong to a state.
    rng = np.random.default_rng(1)
    M, nterms = 4, 5
    C = _random(rng, (3, 2 * M, 2 * M), cplx)
    terms = tuple(
        WickTerms(
            _random(rng, nterms, cplx),
            rng.integers(0, 2 * M, size=(nterms, length)).astype(np.int32),
        )
        for length in (0, 2, 4, 6)
    )
    ref = _pfaffian_reference(C, terms)

    out = wick_expectation(jnp.asarray(C), terms)
    assert out.shape == (3,)
    np.testing.assert_allclose(out, ref, rtol=1e-12)

    # VAFQMC closes over the strings as constants, the mean-field states pass them
    # as traced arguments of a compiled function
    traced = jax.jit(wick_expectation)(jnp.asarray(C), terms)
    np.testing.assert_allclose(traced, out, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_result_dtype(dtype):
    # The result has the precision of C, although the coefficients are in double
    # precision. It is complex if a coefficient is: the imaginary part of the
    # coefficients must not be lost in a real state.
    rng = np.random.default_rng(2)
    C = jnp.asarray(rng.standard_normal((4, 4)), dtype)
    idx = np.array([[0, 3], [2, 1]], dtype=np.int32)
    const = WickTerms(np.array([1.5]), np.zeros((1, 0), dtype=np.int32))

    out = wick_expectation(C, (const, WickTerms(np.array([0.5, 2.0]), idx)))
    assert out.dtype == dtype
    np.testing.assert_allclose(out, 1.5 + 0.5 * C[0, 3] + 2.0 * C[2, 1], rtol=1e-6)

    out = wick_expectation(C, (const, WickTerms(np.array([0.5j, 2.0]), idx)))
    assert out.dtype == jnp.result_type(dtype, jnp.complex64)
    np.testing.assert_allclose(out, 1.5 + 0.5j * C[0, 3] + 2.0 * C[2, 1], rtol=1e-6)


def test_complex_operator_on_real_state():
    # quantax asks for a complex default data type to apply an operator with complex
    # strengths to samples. The exact expectation value in a mean-field state with
    # real parameters doesn't need it.
    L, N = 4, 2
    Chain(L, boundary=1, particle_type=qtx.PARTICLE_TYPE.spinless_fermion, Nparticles=N)
    rng = np.random.default_rng(3)
    model = fmf.GeneralDet(U=jnp.asarray(rng.standard_normal((L, N))))
    state = fmf.GeneralDetState(model)
    rho = np.asarray(state.rho_from_model(model))
    assert rho.dtype == np.float64

    op = Operator([OpTerm("+-", [1j, 2.0 - 1j], [[0, 1], [1, 2]])])
    out = state.mf_expectation(op)
    assert out.dtype == np.complex128
    np.testing.assert_allclose(out, 1j * rho[0, 1] + (2.0 - 1j) * rho[1, 2], rtol=1e-12)
