"""Twisted boundary conditions as an input of the model: ``VAFQMC(..., twist=...)``
with one twist. Batches of twists are in ``test_twist_batch.py``."""

from typing import Any
import numpy as np
import pytest
import jax.numpy as jnp
import quantax as qtx
from quantax.operator import Hubbard
from quantax.sites import Sites
from quantax_extension import vafqmc as vaq
from quantax_extension.vafqmc.hamiltonian import site_cells, twist_phases
from _cases import SQUARE_SHELLS, build_twisted, exact, exact_energy, hopping_matrix
from _cases import reference_vector, twisted_hubbard

CASES = ["det", "det_mixing", "bcs", "hfb"]
THETA = 0.9


def _chain_phases(L, theta):
    """The phases of a chain from the definition: the nearest image of site j
    seen from site i is d = j - i wrapped to (-L/2, L/2)."""
    i, j = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    d = (j - i + L // 2) % L - L // 2
    if L % 2 == 0:
        d = np.where(np.abs(j - i) == L // 2, 0, d)  # two nearest images: unused
    p = np.exp(1j * theta * d / L)
    one = np.ones_like(p)
    return np.block([[p, one], [one, p.conj()]]), np.block([[one, p], [p.conj(), one]])


#: The lattice, the lattice vectors of the bonds of its first two neighbor shells,
#: and the twist angles.
LATTICES = {
    "chain": (lambda f: qtx.sites.Chain(5, **f), [[[1]], [[2]]], [0.7]),
    "grid": (lambda f: qtx.sites.Grid([4, 3], **f), SQUARE_SHELLS, [0.7, -1.3]),
    "anti-periodic": (
        lambda f: qtx.sites.Grid([6, 4], boundary=[1, -1], **f),
        SQUARE_SHELLS,
        [0.4, 2.2],
    ),
    "triangular": (
        lambda f: qtx.sites.Triangular(5, **f),
        [[[1, 0], [0, 1], [-1, 1]], [[1, 1], [-1, 2], [-2, 1]]],
        [0.3, 1.1],
    ),
    "open axis": (
        lambda f: qtx.sites.Grid([8, 2], boundary=[1, 0], **f),
        SQUARE_SHELLS,
        [0.9, 0.0],
    ),
}


@pytest.mark.parametrize("name", list(LATTICES))
def test_twist_phases_match_quantax(name):
    """The phases reproduce the twisted Hubbard Hamiltonian of quantax, i.e. its
    complex hoppings along the directions of the bonds."""
    make, directions, theta = LATTICES[name]
    neighbors = [1, 2]
    fermion: dict[str, Any] = dict(particle_type="spinful_fermion")
    lattice = make(fermion)
    M = 2 * lattice.Nsites
    t = [1.0, 0.3]
    cells, ambiguous = site_cells()
    assert np.array_equal(cells, -cells.transpose(1, 0, 2))
    extent = np.asarray(lattice.shape[1:])
    Ph, Pd = twist_phases(cells, extent, jnp.asarray(theta))
    K0 = hopping_matrix(Hubbard(4.0, t, neighbors), M)
    # the phases have modulus 1: this also compares the bonds of the two operators
    K = hopping_matrix(twisted_hubbard(4.0, t, directions, theta), M)
    assert np.abs(np.imag(K)).max() > 0.05
    assert np.allclose(K0 * np.asarray(Ph), K, atol=1e-13)
    # Hermitian phases for h, and the antisymmetry of Delta is kept
    assert np.allclose(Ph, np.asarray(Ph).conj().T)
    assert np.allclose(Pd, np.asarray(Pd).T)

    # the same matrix in a model; on-site pairing gaps the reference state
    ref = [vaq.singlet_pairing(0.5, 0)]
    model = vaq.VAFQMC(Hubbard(4.0, t, neighbors), 0.5, ref, twist=theta)
    assert np.allclose(model.hamiltonian_matrix(), K, atol=1e-13)


def test_undefined_twists_are_rejected():
    fermion: dict[str, Any] = dict(particle_type="spinful_fermion")
    # the neighbors along the axis of two cells have two nearest images
    qtx.sites.Grid([4, 2], Nparticles=(4, 4), **fermion)
    H = Hubbard(4.0)
    with pytest.raises(ValueError, match=r"axes \[1\] is not defined"):
        vaq.VAFQMC(H, 0.5, [vaq.spin_field(0.3, staggered=True)], twist=[0.3, 0.2])
    ref = [vaq.spin_field(0.3, staggered=True)]
    model = vaq.VAFQMC(H, 0.5, ref, twist=[0.3, 0.0])
    assert model.twist is not None and model.twist.shape == (2,)
    assert model.ntwist is None
    state = vaq.AFState(model)
    with pytest.raises(ValueError, match="not defined"):
        state.twist = [0.3, 0.1]
    state.twist = [0.5, 2 * np.pi]  # a full turn is no twist
    angles = state.twist
    assert angles is not None and np.allclose(angles, [0.5, 2 * np.pi])
    for bad in ([0.1, 0.2, 0.3], np.zeros((2, 3)), [np.nan, 0.0]):
        with pytest.raises(ValueError):
            vaq.VAFQMC(H, 0.5, ref, twist=bad)
    with pytest.raises(ValueError, match="keep its shape"):
        state.twist = np.zeros((2, 2))
    plain = vaq.AFState(vaq.VAFQMC(H, 0.5, ref))
    assert plain.twist is None and plain.ntwist is None
    # an open axis has no twist: one angle is for the periodic axes
    Sites._SITES = None
    qtx.sites.Grid([4, 3], boundary=[1, 0], Nparticles=(6, 6), **fermion)
    with pytest.raises(ValueError, match=r"axes \[1\] are open"):
        vaq.VAFQMC(Hubbard(4.0), 0.5, ref, twist=[0.3, 0.2])
    cylinder = vaq.VAFQMC(Hubbard(4.0), 0.5, ref, twist=0.3)
    assert cylinder.twist is not None and np.allclose(cylinder.twist, [0.3, 0.0])
    with pytest.raises(ValueError, match="are open"):
        vaq.AFState(cylinder).twist = [0.3, 0.2]
    with pytest.raises(ValueError, match="no twist"):
        plain.twist = [0.1, 0.0]
    # one angle is the twist of all axes
    Sites._SITES = None
    qtx.sites.Grid([4, 3], **fermion)
    model = vaq.VAFQMC(Hubbard(4.0), 0.5, [vaq.singlet_pairing(0.5, 0)], twist=0.3)
    assert model.twist is not None and np.allclose(model.twist, [0.3, 0.3])


def _matrices(model, name):
    """The one-body matrices of the reference state or of the projector."""
    if name == "projector":
        return model.projector_matrices()
    return model.mf_matrices(model.reference)


@pytest.mark.parametrize("per_slice", [False, True, "mixed"])
@pytest.mark.parametrize("case", CASES)
def test_twist_enters_all_one_body_matrices(case, per_slice):
    """The matrices of the Hamiltonian, of the reference state and of the
    projector are those without twist times the same phases: p for the hoppings of
    spin-up fermions and for the pairs of opposite spins, its conjugate for
    spin-down, none for spin flips and equal-spin pairs."""
    plain = build_twisted(case, None, per_slice=per_slice)
    model = build_twisted(case, THETA, per_slice=per_slice)
    assert plain.twist is None and model.twist is not None
    assert model.backend.name == plain.backend.name
    L = model.nsites
    Ph, Pd = _chain_phases(L, THETA)
    K = np.asarray(model.hamiltonian_matrix())
    assert np.iscomplexobj(K) and np.allclose(K, K.conj().T)
    assert np.allclose(K, np.asarray(plain.hamiltonian_matrix()) * Ph, atol=1e-14)
    for name in ("reference", "projector"):
        h, delta = _matrices(model, name)
        h0, delta0 = _matrices(plain, name)
        assert np.allclose(h, np.asarray(h0) * Ph, atol=1e-14)
        assert np.allclose(h, np.asarray(h).conj().swapaxes(-1, -2))
        if delta0 is None:
            assert delta is None
        else:
            assert delta is not None
            assert np.allclose(delta, np.asarray(delta0) * Pd, atol=1e-14)
            assert np.allclose(delta, -np.asarray(delta).swapaxes(-1, -2))
    # the mean-field terms are twisted: their matrices are not real
    h = np.asarray(model.projector_matrices()[0])
    assert np.abs(np.imag(h)).max() > 1e-2


@pytest.mark.parametrize("case", ["det", "bcs"])
def test_twist_is_a_change_of_gauge_of_the_boundary_twist(case):
    """Twisted boundary conditions written at the boundary,
    c(x + L, up) = e^{i theta} c(x, up) and c(x + L, down) = e^{-i theta} c(x, down),
    give a phase to a hopping or a pair only if one of its operators is taken
    across the boundary: e^{i theta w} for c_up or c_down^+ taken w times around,
    the conjugate for c_down or c_up^+. The change of gauge
    c(x, up) -> e^{i theta x / L} c(x, up), c(x, down) -> e^{-i theta x / L} c(x, down)
    spreads these phases over the bonds, which is what the model does. This fixes
    the phases of the pairs without `twist_phases`."""
    plain = build_twisted(case, None)
    model = build_twisted(case, THETA)
    L = model.nsites
    x = np.arange(L)
    i, j = np.meshgrid(x, x, indexing="ij")
    d = (j - i + L // 2) % L - L // 2
    used = np.abs(j - i) != L / 2  # the nearest image is unique
    wraps = np.where(used, (i + d - j) // L, 0)
    b = np.exp(1j * THETA * wraps)
    one = np.ones_like(b)
    g = np.exp(1j * THETA * x / L)
    G = np.diag(np.concatenate([g, g.conj()]))
    Bh = np.block([[b, one], [one, b.conj()]])
    Bd = np.block([[one, b], [b.conj(), one]])
    for name in ("reference", "projector"):
        h, delta = _matrices(model, name)
        h0, delta0 = _matrices(plain, name)
        h0 = np.asarray(h0)
        assert np.allclose(h0[..., :L, L:], 0)  # no spin flips in these cases
        assert np.allclose(h, G.conj().T @ (h0 * Bh) @ G, atol=1e-13)
        if delta0 is not None:
            delta0 = np.asarray(delta0)
            assert delta is not None and np.abs(delta0).max() > 0.1
            assert np.allclose(delta0[..., :L, :L], 0)  # no pairs of equal spins
            assert np.allclose(delta, G.conj().T @ (delta0 * Bd) @ G.conj(), atol=1e-13)
    K0 = np.asarray(plain.hamiltonian_matrix())
    assert np.allclose(model.hamiltonian_matrix(), G.conj().T @ (K0 * Bh) @ G)
    assert np.abs(wraps).max() == 1 and np.abs(np.imag(b)).max() > 0.1


def test_twist_keeps_the_translations():
    """Terms that are translation invariant without twist stay so with it, also
    those that flip a spin, which get no phase."""
    L = 5
    qtx.sites.Chain(L, particle_type="spinful_fermion")
    ref = [
        vaq.chemical_potential(0.4),
        vaq.singlet_pairing(0.6, 1, "s"),
        vaq.spin_field(0.5, axis="x"),
    ]
    proj = [vaq.hopping(0.3, 2), vaq.spin_field(0.2, axis="x")]
    H = Hubbard(6.0, [1.0, 0.4], [1, 2])
    model = vaq.VAFQMC(H, 1.0, ref, proj, mu=1.0, twist=THETA)
    assert model.backend.name == "hfb"
    shift = np.roll(np.eye(L), 1, axis=0)
    T = np.kron(np.eye(2), shift)
    for mf in (model.reference, model.projector):
        h, delta = model.mf_matrices(mf)
        h = np.asarray(h)
        assert np.abs(np.imag(h)).max() > 0.05
        assert np.abs(h[:L, L:]).max() > 0.1  # the spin flips are there
        assert np.allclose(T @ h @ T.T, h, atol=1e-14)
        if delta is not None:
            delta = np.asarray(delta)
            assert np.abs(delta).max() > 0.1
            assert np.allclose(T @ delta @ T.T, delta, atol=1e-14)
    K = np.asarray(model.hamiltonian_matrix())
    assert np.allclose(T @ K @ T.T, K, atol=1e-14)


@pytest.mark.parametrize("per_slice", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_twisted_weights_and_energies_match_fock_space(case, per_slice):
    model = build_twisted(case, THETA, per_slice=per_slice)
    state = vaq.AFState(model)
    fock, x, W, e = exact(model)
    out = state.measure(x, return_number=True)
    sign, logabs, eloc, nloc = (np.asarray(v) for v in out)
    assert np.iscomplexobj(sign) and np.iscomplexobj(eloc)

    # complex weights: moduli agree up to one constant factor, phases exactly
    offset = logabs - np.log(np.abs(W))
    assert np.std(offset) < 1e-8
    scale = np.abs(W) / np.abs(W).max()
    assert np.max(np.abs(sign - W / np.abs(W)) * scale) < 1e-8
    assert np.mean(np.abs(sign.imag)) > 0.02
    assert np.max(np.abs(eloc - e) * scale) < 1e-7

    kets, _ = fock.kets(model, reference_vector(model, fock))
    Ntot = fock.Nup + fock.Ndn
    n = (kets.conj() @ Ntot @ kets.T).ravel() / W
    assert np.max(np.abs(nloc - n) * scale) < 1e-7

    # The energy of the ansatz is real: the weights of (bra, ket) and (ket, bra)
    # are conjugate.
    w = np.exp(logabs - logabs.max()) * sign
    psi = kets.sum(0)
    E = np.real(psi.conj() @ fock.H @ psi) / np.real(psi.conj() @ psi)
    assert abs(np.sum(w).imag) < 1e-9 * abs(np.sum(w).real)
    assert np.isclose(np.sum(w * eloc).real / np.sum(w).real, E, atol=1e-9)
    assert abs(np.sum(w * eloc).imag) < 1e-8 * abs(np.sum(w).real)


@pytest.mark.parametrize("case", CASES)
def test_zero_twist_is_the_model_without_twist(case):
    plain = vaq.AFState(build_twisted(case, None))
    x = np.random.default_rng(0).choice([-1, 1], size=(32, *plain.field_shape))
    x = jnp.asarray(x, jnp.int8)
    ref = [np.asarray(v) for v in plain.measure(x, return_number=True)]
    weights = np.random.default_rng(1).standard_normal(len(x))
    ref += [np.asarray(v) for v in plain.jacobian(x, weights)]

    state = vaq.AFState(build_twisted(case, 0.0))
    assert state.nparams == plain.nparams
    out = state.measure(x, return_number=True)
    out += state.jacobian(x, weights, np.zeros(len(x)))
    for a, b in zip(out, ref):
        assert np.allclose(a, b, rtol=1e-7, atol=1e-7)
    assert np.allclose(np.imag(out[0]), 0, atol=1e-10)


@pytest.mark.parametrize("per_slice", [False, True])
@pytest.mark.parametrize("case", CASES)
def test_twisted_energy_gradient_matches_finite_differences(case, per_slice):
    """The gradient for complex weights W = |W| exp(i phi),
    dE = sum Re{W [de + (e - E) (dlog|W| + i dphi)]} / sum Re W,
    evaluated with exact weights over all field configurations."""
    state = vaq.AFState(build_twisted(case, THETA, tau=0.8, per_slice=per_slice))
    theta = np.asarray(state.get_params_flatten())
    _, x, W, e = exact(state.model)

    sign, logabs, eloc = (np.asarray(v) for v in state.measure(x))
    w = np.exp(logabs - logabs.max()) * sign
    norm = np.sum(w).real
    E = np.sum(w * eloc).real / norm
    a = w / norm
    p = -np.imag(w * (eloc - E)) / norm
    dlogw, explicit = (np.asarray(v) for v in state.jacobian(x, a, p))
    assert dlogw.shape == (len(x), state.nparams) and not np.iscomplexobj(dlogw)
    assert explicit.shape == (state.nparams,) and not np.iscomplexobj(explicit)
    grad = explicit + np.real(w * (eloc - E)) @ dlogw / norm
    # the phases contribute: the formula for real weights is wrong here
    real_only = np.asarray(state.jacobian(x, a, np.zeros(len(x)))[1])
    real_only = real_only + np.real(w * (eloc - E)) @ dlogw / norm

    eps = 1e-5
    fd = np.zeros_like(theta)
    for k in range(theta.size):
        d = np.zeros_like(theta)
        d[k] = eps
        state.set_params_flatten(jnp.asarray(theta + d))
        Ep = exact_energy(state.model)
        state.set_params_flatten(jnp.asarray(theta - d))
        fd[k] = (Ep - exact_energy(state.model)) / (2 * eps)
    assert np.allclose(grad, fd, atol=1e-6, rtol=1e-5)
    assert np.abs(fd).max() > 1e-3
    assert np.abs(real_only - fd).max() > 1e-3
