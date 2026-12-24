import numpy as np
import pytest
import jax.numpy as jnp
import quantax as qtx
from quantax.operator import create_u, create_d, annihilate_u, annihilate_d
from quantax.operator import number_u, number_d
from quantax_extension import vafqmc as vaq
from _cases import build, exact, jacobian
from _fock import FockRef, all_fields

CASES = ["det", "det_doped", "det_mixing", "bcs", "hfb"]
NEGATIVE = {"det_doped", "bcs", "hfb"}


@pytest.mark.parametrize("per_slice", [False, True, "mixed"])
@pytest.mark.parametrize("case", CASES)
def test_weight_and_energy_match_fock_space(case, per_slice):
    model = build(case, per_slice=per_slice)
    state = vaq.AFState(model)
    _, x, W, e = exact(model)
    assert np.allclose(np.imag(W), 0, atol=1e-12)
    W, e = np.real(W), np.real(e)
    sign, logabs, eloc = (np.asarray(v) for v in state.measure(x))

    # weights agree up to one constant factor, signs agree exactly
    offset = logabs - np.log(np.abs(W))
    assert np.std(offset) < 1e-8
    if model.backend.name == "det":
        assert abs(np.mean(offset)) < 1e-10
    assert np.array_equal(sign, np.sign(W))
    if per_slice is False:
        assert (np.mean(W < 0) > 0.01) == (case in NEGATIVE)

    # local energies, compared through W e which stays regular where W -> 0
    # (the worst configurations sit next to zeros of W, with cond(O) ~ 1e9)
    scale = np.abs(W) / np.abs(W).max()
    assert np.max(np.abs(eloc - e) * scale) < 1e-7

    # full enumeration reproduces the energy of the ansatz
    E = np.sum(W * e) / np.sum(W)
    w = np.exp(logabs - logabs.max())
    assert np.isclose(np.sum(w * sign * eloc) / np.sum(w * sign), E, atol=1e-9)


def test_per_slice_parameters():
    """The per-slice terms start from the initial values of the projector in every
    one-body factor, the other terms are shared; `projector_alpha` and
    `with_projector_alpha` give all projector parameters per factor."""
    import jax
    from _cases import _build

    shared = _build("det_mixing", None, False)
    names = shared.projector_names
    assert shared.projector_slices is None and shared.per_slice_params == ()
    assert names == shared.projector.names
    nf = shared.nslices + 1
    for per_slice, sliced in ((True, ("m_x", "mu")), ("mixed", ("mu",))):
        model = _build("det_mixing", None, per_slice)
        assert model.per_slice_params == sliced
        assert model.projector_names == names
        nsl = sum(n in sliced for n in names)
        assert model.projector_slices is not None
        assert model.projector_slices.alpha.shape == (nf, nsl)
        assert model.projector.alpha.shape == (len(names) - nsl,)
        assert model.projector_slices.get("mu").shape == (nf, model.nsites)
        assert np.array_equal(
            model.projector_alpha(), np.tile(shared.projector.alpha, (nf, 1))
        )
        for a, b in zip(
            jax.tree.leaves(shared.prepare()), jax.tree.leaves(model.prepare())
        ):
            assert np.allclose(a, b, atol=1e-14)
        # all projector parameters per factor, round trip
        alpha = np.tile(np.asarray(shared.projector.alpha), (nf, 1))
        rows = np.random.default_rng(1).standard_normal((nf, len(names)))
        is_sliced = np.array([n in sliced for n in names])
        alpha[:, is_sliced] += rows[:, is_sliced]
        new = model.with_projector_alpha(alpha)
        assert np.array_equal(new.projector_alpha(), alpha)
        assert np.array_equal(
            model.with_projector_alpha(alpha[0]).projector_alpha(),
            np.tile(alpha[0], (nf, 1)),
        )
        if not is_sliced.all():
            alpha[0, ~is_sliced] += 0.1
            with pytest.raises(ValueError, match="shared terms differ"):
                model.with_projector_alpha(alpha)

    H, tau = qtx.operator.Hubbard(5.0), 1.0
    with pytest.raises(ValueError, match="per_slice_params"):
        vaq.VAFQMC(H, tau, shared.reference, shared.projector, per_slice_params="nu")
    model = _build("det_mixing", None, True)
    with pytest.raises(ValueError, match="1D array"):
        vaq.VAFQMC(H, tau, model.reference, model.projector_slices)
    # a single name is taken as one term
    one = vaq.VAFQMC(H, tau, shared.reference, shared.projector, per_slice_params="mu")
    assert one.per_slice_params == ("mu",)


def test_auxiliary_fields_reproduce_interaction():
    """The sum over the fields of an interaction layer is 2^N exp(-h V)."""
    model = build("det")
    T = model.hubbard
    fock = FockRef(T.K, T.U, T.const)
    h = 0.37
    lam = np.arccosh(np.exp(h * T.U / 2))
    total = sum(fock.hs_factor(lam, s[0]) for s in all_fields(1, fock.N))
    V = sum(
        T.U[i] * np.real(np.diag(fock.n[i] @ fock.n[i + fock.N])) for i in range(fock.N)
    )
    assert np.allclose(total, 2**fock.N * np.exp(-h * V))


def test_zero_parameters_is_trotterised_projection():
    """Without mean-field parameters the ansatz is the symmetric Trotter
    decomposition of exp(-tau H / 2) applied to the reference state."""
    import scipy.linalg as sla
    from _cases import reference_vector

    qtx.sites.Chain(3, boundary=0, particle_type="spinful_fermion", Nparticles=(2, 1))
    tau = 0.4
    energy = lambda v: (v.conj() @ fock.H @ v).real / (v.conj() @ v).real
    errors = []
    for nslices in (2, 4):
        model = vaq.VAFQMC(
            qtx.operator.Hubbard(4.0), tau, nslices=nslices, trotter="fixed"
        )
        T = model.hubbard
        fock = FockRef(T.K, T.U, T.const)
        psi = reference_vector(model, fock)
        kets, _ = fock.kets(model, psi)  # the ansatz is the sum over the fields
        exact_state = sla.expm(-tau / 2 * fock.H) @ psi
        errors.append(abs(energy(kets.sum(0)) - energy(exact_state)))
        assert energy(exact_state) < energy(psi) - 1e-2
    # second-order Trotter error: 4 times smaller with half the step
    assert errors[0] < 1e-2 and errors[1] < 0.35 * errors[0]


@pytest.mark.parametrize("case", ["det_mixing", "bcs", "hfb"])
def test_wick_observables(case):
    model = build(case)
    state = vaq.AFState(model)
    fock, x, W, e = exact(model)
    N = fock.N
    hop01, hop10 = create_u(0) @ annihilate_u(1), create_u(1) @ annihilate_u(0)
    ops = {
        "density": number_u(0) + number_d(1),
        "spin flip": create_u(0) @ annihilate_d(1) + create_d(2) @ annihilate_u(0),
        "pair": create_u(0) @ create_d(1) + annihilate_d(1) @ annihilate_u(0),
        "nn": (number_u(0) + number_d(0)) @ (number_u(2) + number_d(2)),
        "szsz": (number_u(0) - number_d(0)) @ (number_u(1) - number_d(1)),
        # complex coefficients give complex estimators, also for real parameters
        "current": 1j * (hop01 - hop10),
    }
    c, cd = fock.c, fock.cd
    dense = {
        "density": fock.n[0] + fock.n[N + 1],
        "spin flip": cd[0] @ c[N + 1] + cd[N + 2] @ c[0],
        "pair": cd[0] @ cd[N + 1] + c[N + 1] @ c[0],
        "nn": (fock.n[0] + fock.n[N]) @ (fock.n[2] + fock.n[N + 2]),
        "szsz": (fock.n[0] - fock.n[N]) @ (fock.n[1] - fock.n[N + 1]),
        "current": 1j * (cd[0] @ c[1] - cd[1] @ c[0]),
    }
    from _cases import reference_vector

    kets, _ = fock.kets(model, reference_vector(model, fock))
    scale = np.abs(W) / np.abs(W).max()
    for name, op in ops.items():
        ref = (kets.conj() @ dense[name] @ kets.T).ravel() / W
        got = np.asarray(state.local_operator(op, x))
        assert np.max(np.abs(got - ref) * scale) < 1e-7, name


def _choose_chart_reference(W0, M):
    """The pivoted Gram-Schmidt selection of `HFBBackend.choose_chart`, written as
    a loop: at every step the row of largest remaining norm among the pairs
    (c_j, c_j^+) not yet decided, with the row of c_j^+ swapped in if it wins."""
    R = np.array(W0, dtype=np.complex128)
    perm = np.arange(2 * M)
    alive = np.ones(M, dtype=bool)
    for _ in range(M):
        norms = np.sum(np.abs(R) ** 2, axis=1) * np.tile(alive, 2)
        a = int(np.argmax(norms))
        j = a % M
        if a >= M:
            perm[j], perm[j + M] = j + M, j
        q = R[a] / np.sqrt(norms[a])
        R = R - np.outer(R @ q.conj(), q)
        alive[j] = False
    return perm


def test_hfb_sign_is_consistent():
    """Checks of the Pfaffian sign that need no exact reference: a configuration
    with equal bra and ket fields has the weight |phi|^2 > 0, and the sign doesn't
    depend on the reference configuration of the chart."""
    import jax
    import equinox as eqx
    from quantax.operator import Hubbard

    lat = qtx.sites.Square(4, particle_type="spinful_fermion")
    mu = 2.0 * sum((number_u(i) + number_d(i) for i in range(lat.Nsites)), start=0)
    ref = [
        vaq.singlet_pairing(0.3, 1, "d"),
        vaq.spin_field(0.3, axis="x", staggered=True),
    ]
    proj = [vaq.singlet_pairing(0.1, 1, "d"), vaq.spin_field(0.2, "site")]
    model = vaq.VAFQMC(Hubbard(6.0) - mu, 1.2, ref, proj, nslices=2)
    assert model.backend.name == "hfb"
    state = vaq.AFState(model)

    key = jax.random.key(0)
    x = jax.random.randint(key, (64, *state.field_shape), 0, 2, jnp.int8) * 2 - 1
    sign = np.asarray(state.measure(x)[0])
    assert set(np.unique(sign)) == {-1.0, 1.0}  # both signs occur

    mirror = jnp.stack([x[:, 0], x[:, 0]], axis=1)
    assert np.all(np.asarray(state.measure(mirror)[0]) == 1)

    # the bare vacuum is not a valid reference for this state, which is the reason
    # for normalising against a Fock configuration
    M = model.backend.nmodes
    W0 = np.asarray(model.prepare().phi_in[0])
    assert np.linalg.cond(W0[:M]) > 1e12
    assert np.linalg.cond(W0[np.asarray(model.chart)][:M]) < 1e3

    # another valid chart, from the pivoting on randomly reweighted rows
    weights = np.random.default_rng(0).uniform(0.2, 5.0, size=(2 * M, 1))
    alt = np.asarray(model.backend.choose_chart(jnp.asarray(W0 * weights)))
    assert not np.array_equal(alt, np.asarray(model.chart))
    assert np.array_equal(alt, _choose_chart_reference(W0 * weights, M))
    assert np.linalg.cond(W0[alt][:M]) < 1e6
    other = eqx.tree_at(lambda m: m.chart, model, jnp.asarray(alt))
    # measure through the model: the state would refresh the chart
    from quantax_extension.vafqmc.model import measure

    sign_alt = measure(other.backend, other.energy_terms, other.prepare(), x)[0]
    assert np.array_equal(np.asarray(sign_alt), sign)


def test_spin_blocks_match_general_determinant():
    """The same state evaluated with one block per spin and with one matrix of
    all spin-orbitals."""
    from quantax.operator import Hubbard

    def make(Nparticles):
        qtx.sites.Sites._SITES = None
        qtx.sites.Chain(
            4, boundary=-1, particle_type="spinful_fermion", Nparticles=Nparticles
        )
        proj = [vaq.hopping(0.1), vaq.spin_field(0.2, staggered=True)]
        model = vaq.VAFQMC(Hubbard(4.0), 0.8, None, proj, nslices=3)
        return vaq.AFState(model)

    x = np.random.default_rng(0).choice([-1, 1], size=(32, 2, 3, 4))
    x = jnp.asarray(x, jnp.int8)
    blocks, general = make((2, 2)), make(4)
    assert blocks.model.backend.nblocks == 2 and general.model.backend.nblocks == 1
    for a, b in zip(blocks.measure(x), general.measure(x)):
        assert np.allclose(a, b, atol=1e-10)
    for a, b in zip(jacobian(blocks, x), jacobian(general, x)):
        assert np.allclose(a, b, atol=1e-8)
