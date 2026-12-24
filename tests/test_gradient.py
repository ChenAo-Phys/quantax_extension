import numpy as np
import pytest
import jax.numpy as jnp
import equinox as eqx
from quantax_extension import vafqmc as vaq
from _cases import build, exact, exact_energy


@pytest.mark.parametrize("mu_input", [False, True])
@pytest.mark.parametrize("per_slice", [False, True, "mixed"])
@pytest.mark.parametrize("case", ["det", "det_mixing", "bcs", "hfb"])
def test_energy_gradient_matches_finite_differences(case, per_slice, mu_input):
    """Eq. (16) of the VAFQMC paper, evaluated with exact weights over all field
    configurations, is the derivative of the exact energy of the ansatz. With
    per-slice terms, this checks the coloured Jacobian of `AFState.jacobian`
    (with shared projector terms next to them for ``"mixed"``), and
    with ``mu_input`` the energy of H - mu N with the chemical potential as an
    input of the model."""
    tau = 0.8 if case in ("bcs", "hfb") else None
    state = vaq.AFState(build(case, tau, per_slice, mu_input))
    theta = np.asarray(state.get_params_flatten())
    _, x, W, e = exact(state.model)

    sign, logabs, eloc = (np.asarray(v) for v in state.measure(x))
    w = np.exp(logabs - logabs.max())
    norm = np.sum(w * sign)
    E = np.sum(w * sign * eloc) / norm
    # the derivatives of the local energies, summed with the exact weights
    dlogw, explicit = (np.asarray(v) for v in state.jacobian(x, w * sign / norm))
    assert dlogw.shape == (len(x), state.nparams)
    assert explicit.shape == (state.nparams,)
    grad = explicit + (w * sign * (eloc - E)) @ dlogw / norm

    eps = 1e-5
    fd = np.zeros_like(theta)
    for p in range(theta.size):
        d = np.zeros_like(theta)
        d[p] = eps
        state.set_params_flatten(jnp.asarray(theta + d))
        Ep = exact_energy(state.model)
        state.set_params_flatten(jnp.asarray(theta - d))
        fd[p] = (Ep - exact_energy(state.model)) / (2 * eps)
    assert np.allclose(grad, fd, atol=1e-6, rtol=1e-5)
    assert np.abs(fd).max() > 1e-3  # the test is not vacuous


@pytest.mark.parametrize("which", ["reference", "projector", "slices", "mixed"])
def test_gradient_with_parameters_in_one_part(which):
    """`AFState.jacobian` differentiates the reference state and the propagators
    on their own: models whose parameters are all in the reference, all in the
    projector, all in the per-slice terms of the one-body factors, or in shared and
    per-slice terms of the projector only."""
    import quantax as qtx
    from quantax.operator import Hubbard

    qtx.sites.Chain(4, boundary=0, Nparticles=(2, 1), particle_type="spinful_fermion")
    # one slice: the Trotter steps have no parameter
    if which == "reference":
        ref = [vaq.spin_field(0.2, staggered=True), vaq.chemical_potential(0.1, "site")]
        proj = None
    else:
        ref = None  # the hopping alone has a closed shell
        proj = [vaq.hopping(0.2, 2), vaq.spin_field(0.1, "site")]
    sliced = {"slices": ("t2", "m_z"), "mixed": ("t2",)}.get(which, ())
    H = Hubbard(6.0, [1.0, 0.6], [1, 2])
    model = vaq.VAFQMC(H, 1.2, ref, proj, nslices=1, per_slice_params=sliced)
    if model.projector_slices is not None:
        alpha = np.asarray(model.projector_slices.alpha)
        alpha = alpha + 0.2 * np.random.default_rng(0).standard_normal(alpha.shape)
        where = lambda m: m.projector_slices.alpha
        model = eqx.tree_at(where, model, jnp.asarray(alpha))
    state = vaq.AFState(model)
    theta = np.asarray(state.get_params_flatten())
    nref, nproj = model.reference.alpha.size, model.projector.alpha.size
    nsl = 0 if model.projector_slices is None else model.projector_slices.alpha.size
    assert model.trotter.size == 0 and theta.size == nref + nproj + nsl
    assert (nref, nproj, nsl) == {
        "reference": (5, 0, 0),
        "projector": (0, 5, 0),
        "slices": (0, 0, 10),
        "mixed": (0, 4, 2),
    }[which]
    _, x, W, e = exact(state.model)

    sign, logabs, eloc = (np.asarray(v) for v in state.measure(x))
    w = np.exp(logabs - logabs.max())
    norm = np.sum(w * sign)
    E = np.sum(w * sign * eloc) / norm
    dlogw, explicit = (np.asarray(v) for v in state.jacobian(x, w * sign / norm))
    grad = explicit + (w * sign * (eloc - E)) @ dlogw / norm

    eps = 1e-5
    fd = np.zeros_like(theta)
    for p in range(theta.size):
        d = np.zeros_like(theta)
        d[p] = eps
        state.set_params_flatten(jnp.asarray(theta + d))
        Ep = exact_energy(state.model)
        state.set_params_flatten(jnp.asarray(theta - d))
        fd[p] = (Ep - exact_energy(state.model)) / (2 * eps)
    assert np.allclose(grad, fd, atol=1e-6, rtol=1e-5)
    assert np.abs(fd).max() > 1e-3


@pytest.mark.parametrize("per_slice", [False, True, "mixed"])
@pytest.mark.parametrize("case", ["det", "det_mixing", "bcs", "hfb"])
def test_the_two_parts_of_the_jacobian(case, per_slice):
    """What the split of `AFState.jacobian` relies on: the propagators and the
    couplings of the fields don't depend on the parameters of the reference, and
    the reference state depends on nothing else."""
    import jax

    model = build(case, per_slice=per_slice)
    state = vaq.AFState(model)
    flat, unravel = state._ravel(state.model)
    nref = model.reference.alpha.size  # the first parameters of `flat`
    assert np.array_equal(flat[:nref], model.reference.alpha)
    assert flat.size > nref or case == "det"

    def parts(theta):
        new = unravel(theta)
        props = new._propagators(None, new.steps()[1])
        return new._reference_state(None), (props, new.couplings())

    dref, drest = jax.jacfwd(parts)(flat)
    for d in jax.tree.leaves(drest):
        assert np.all(np.asarray(d)[..., :nref] == 0)
    for d in jax.tree.leaves(dref):
        assert np.all(np.asarray(d)[..., nref:] == 0)
    # and both depend on their own parameters
    if nref > 0:
        assert max(np.abs(d[..., :nref]).max() for d in jax.tree.leaves(dref)) > 1e-3
    assert max(np.abs(d[..., nref:]).max() for d in jax.tree.leaves(drest)) > 1e-3
    # `Shared` is made of these parts
    shared = state.model.prepare()
    phi0, (props, lam) = parts(flat)
    phi_in, tail = model._compose(phi0, props)
    for a, b in zip(shared.props + (shared.lam,), tail + (lam,)):
        assert np.allclose(a, b, atol=1e-12)
    for a, b in zip(shared.phi_in, phi_in):
        a, b = np.asarray(a), np.asarray(b)
        assert np.allclose(a @ np.linalg.pinv(a), b @ np.linalg.pinv(b), atol=1e-10)
