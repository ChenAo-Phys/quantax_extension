"""
Tests of the spin-resolved determinant models ``RestrictedDet`` and
``UnrestrictedDet`` in ``quantax_extension.fermion_mf``: their amplitudes against
the equivalent `~quantax.model.GeneralDet`, the Fermi-sea default orbitals, the
storage of complex parameters as real numbers and the input validation. Their
density matrices are checked in ``test_fermion_mf.py``.
"""

import itertools
import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import pytest
from quantax.sites import Chain
from quantax.global_defs import PARTICLE_TYPE
from quantax_extension.fermion_mf import GeneralDet, RestrictedDet, UnrestrictedDet


# --------------------------------------------------------------------------- #
# helpers (one lattice per test; conftest resets Sites._SITES between tests)
# --------------------------------------------------------------------------- #
def _spinless_chain(L=6, N=3):
    return Chain(
        L, boundary=1, particle_type=PARTICLE_TYPE.spinless_fermion, Nparticles=N
    )


def _spinful_chain(L=4, Nparticles=(2, 2)):
    return Chain(
        L,
        boundary=1,
        particle_type=PARTICLE_TYPE.spinful_fermion,
        Nparticles=Nparticles,
    )


def _sector_configs(L, N):
    """All +-1 configurations of N fermions on L modes."""
    configs = []
    for occ in itertools.combinations(range(L), N):
        s = -np.ones(L)
        s[list(occ)] = 1
        configs.append(s)
    return np.stack(configs)


def _spinful_sector_configs(L, Nup, Ndn):
    up, dn = _sector_configs(L, Nup), _sector_configs(L, Ndn)
    return np.concatenate(
        [np.repeat(up, len(dn), axis=0), np.tile(dn, (len(up), 1))], axis=1
    )


def _amplitudes(model, spins):
    return np.asarray(jax.jit(jax.vmap(lambda s: model(s).value()))(spins))


def _hopping(L):
    """Nearest-neighbour hopping matrix of a periodic chain, h_ij = -1."""
    h = np.zeros((L, L))
    i = np.arange(L)
    h[i, (i + 1) % L] = h[(i + 1) % L, i] = -1.0
    return h


def _orbital_energy(U, h):
    """Hopping energy tr(h rho) of the Slater determinant of the columns of U."""
    U = np.asarray(U)
    rho = U @ np.linalg.inv(U.conj().T @ U) @ U.conj().T
    return np.trace(h @ rho).real


def _cplx(rng, shape):
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


# --------------------------------------------------------------------------- #
# amplitudes
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "restricted, Nparticles",
    [(True, (2, 2)), (False, (3, 1))],
    ids=["restricteddet", "unrestricteddet"],
)
def test_amplitudes_match_block_generaldet(restricted, Nparticles):
    # A spin-resolved determinant is the GeneralDet of the block-diagonal orbitals
    # [[Uup, 0], [0, Udn]], with the same reordering sign. Complex orbitals tell a
    # transpose from an adjoint, and unequal populations the two spins apart.
    L = 4
    _spinful_chain(L, Nparticles)
    rng = np.random.default_rng(3)
    if restricted:
        U = _cplx(rng, (L, Nparticles[0]))
        model = RestrictedDet(U=U)
        Uup = Udn = np.asarray(U)
    else:
        Uup, Udn = (_cplx(rng, (L, n)) for n in Nparticles)
        model = UnrestrictedDet(U=(Uup, Udn))
    Nup, Ndn = Nparticles
    U_block = np.block([[Uup, np.zeros((L, Ndn))], [np.zeros((L, Nup)), Udn]])
    spins = jnp.asarray(_spinful_sector_configs(L, Nup, Ndn))
    psi = _amplitudes(model, spins)
    expected = _amplitudes(GeneralDet(U=jnp.asarray(U_block)), spins)
    np.testing.assert_allclose(psi, expected, rtol=1e-10)
    assert np.abs(psi).min() > 1e-6


# --------------------------------------------------------------------------- #
# Fermi-sea default orbitals
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "model_cls, Nparticles",
    [(RestrictedDet, (3, 3)), (UnrestrictedDet, (3, 1))],
    ids=["restricteddet", "unrestricteddet"],
)
def test_default_orbitals_fill_the_fermi_sea(model_cls, Nparticles):
    # The default orbitals are the lowest tight-binding orbitals plus 10% noise, so
    # the hopping energy is close to the exact Fermi sea. The 6-site chain is closed
    # shell for 3 and 1 fermions (levels -2 | -1, -1 | 1, 1, 2): a wrong orbital
    # choice costs >= 1 (>= 2 for 3 fermions), while the noise costs < 0.14 (60
    # seeds).
    L = 6
    h = _hopping(L)
    E0 = np.cumsum(np.linalg.eigvalsh(h))  # E0[n - 1]: Fermi sea of n fermions
    _spinful_chain(L, Nparticles)

    U = model_cls().U_full
    if model_cls is RestrictedDet:
        blocks = [(U, E0[2])]
    else:
        # unequal populations tell the spin-up and spin-down orbitals apart
        blocks = [(U[0], E0[2]), (U[1], E0[0])]

    # the lower bound is variational, up to the rounding of the orbitals
    for orbitals, E_sea in blocks:
        assert E_sea - 1e-6 < _orbital_energy(orbitals, h) < E_sea + 0.5


# --------------------------------------------------------------------------- #
# complex parameters stored as real numbers (real dtype, complex out_dtype)
# --------------------------------------------------------------------------- #
# model factories on a (2, 2) spinful 4-site chain
_REAL_TO_CPL_CASES = {
    "restricteddet": lambda rng, **kw: RestrictedDet(U=_cplx(rng, (4, 2)), **kw),
    "unrestricteddet": lambda rng, **kw: UnrestrictedDet(
        U=(_cplx(rng, (4, 2)), _cplx(rng, (4, 2))), **kw
    ),
}


@pytest.mark.parametrize("case", _REAL_TO_CPL_CASES)
def test_real_dtype_complex_out_dtype_stores_real_and_imag(case):
    # With a real dtype and a complex out_dtype the complex parameters are stored as
    # stacked (real, imag) parts; the full matrices must reproduce the complex input
    # exactly, and the model is not holomorphic in its real parameters.
    _spinful_chain(4, (2, 2))
    make = _REAL_TO_CPL_CASES[case]

    @eqx.filter_jit
    def build(**dtypes):
        # with explicit parameters the construction is a pure function, so it is
        # jitted: one compilation instead of many eager ones
        model = make(np.random.default_rng(0), **dtypes)
        return model, model.U_full

    cpl, cpl_full = build(dtype=jnp.complex64)
    split, split_full = build(dtype=jnp.float32, out_dtype=jnp.complex64)
    assert cpl.holomorphic and not split.holomorphic

    params = jax.tree.leaves(eqx.filter(split, eqx.is_inexact_array))
    assert all(p.dtype == jnp.float32 for p in params)
    assert len(jax.tree.leaves(split_full)) > 0
    for x, y in zip(jax.tree.leaves(cpl_full), jax.tree.leaves(split_full)):
        assert y.dtype == jnp.complex64
        np.testing.assert_allclose(y, x, rtol=1e-6)


# --------------------------------------------------------------------------- #
# input validation
# --------------------------------------------------------------------------- #
# wrong parameter shapes on a (2, 2) spinful 4-site chain
_WRONG_SHAPES = {
    "restricteddet": (lambda: RestrictedDet(U=jnp.zeros((4, 3))), "Expected U"),
    "unrestricteddet-up": (
        lambda: UnrestrictedDet(U=(jnp.zeros((4, 3)), jnp.zeros((4, 2)))),
        "Expected Uup",
    ),
    "unrestricteddet-dn": (
        lambda: UnrestrictedDet(U=(jnp.zeros((4, 2)), jnp.zeros((4, 3)))),
        "Expected Udn",
    ),
}


@pytest.mark.parametrize("case", _WRONG_SHAPES)
def test_rejects_wrong_parameter_shape(case):
    _spinful_chain(4, (2, 2))
    make, match = _WRONG_SHAPES[case]
    with pytest.raises(ValueError, match=match):
        make()


# unsupported systems: (lattice, constructor, message)
_UNSUPPORTED = {
    "restricteddet-spinless": (_spinless_chain, RestrictedDet, "spinful"),
    "restricteddet-unequal": (
        lambda: _spinful_chain(4, (2, 1)),
        RestrictedDet,
        "equal number of spin-up and spin-down",
    ),
    "unrestricteddet-spinless": (_spinless_chain, UnrestrictedDet, "spinful"),
    # an integer (total-only) particle number doesn't fix the spin populations
    "unrestricteddet-total-N": (
        lambda: _spinful_chain(4, 4),
        UnrestrictedDet,
        "UnrestrictedDet requires",
    ),
}


@pytest.mark.parametrize("case", _UNSUPPORTED)
def test_rejects_unsupported_system(case):
    make_sites, make_model, match = _UNSUPPORTED[case]
    make_sites()
    with pytest.raises(ValueError, match=match):
        make_model()
