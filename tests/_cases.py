"""Small VAFQMC models with their exact Fock-space references."""

from typing import Any
import numpy as np
import jax.numpy as jnp
import equinox as eqx
import quantax as qtx
from quantax.operator import Hubbard, number_u, number_d
from quantax_extension import vafqmc as vaq
from _fock import FockRef


def _mu_term(N, mu):
    return mu * sum((number_u(i) + number_d(i) for i in range(N)), start=0)


#: The chemical potential of the test cases with ``mu_input``.
MU = {"det": 0.7, "det_doped": 0.7, "det_mixing": 0.7, "bcs": 2.0, "hfb": 2.0}


def _per_slice_params(proj, per_slice: bool | str) -> tuple[str, ...]:
    """The per-slice terms of a test case: none for ``False``, all terms of the
    projector for ``True``, and only its last term for ``"mixed"``."""
    names = tuple(term.name for term in proj or ())
    if per_slice == "mixed":
        return names[-1:]
    return names if per_slice is True else ()


def _perturb_slices(model: vaq.VAFQMC) -> vaq.VAFQMC:
    """Distinct parameters of the per-slice terms in every one-body factor."""
    if model.projector_slices is None:
        return model
    alpha = np.asarray(model.projector_slices.alpha)
    alpha = alpha + 0.2 * np.random.default_rng(0).standard_normal(alpha.shape)
    where = lambda m: m.projector_slices.alpha
    return eqx.tree_at(where, model, jnp.asarray(alpha))


def build(
    case: str,
    tau: float | None = None,
    per_slice: bool | str = False,
    mu_input: bool | float = False,
) -> vaq.VAFQMC:
    """Build the lattice (a global of quantax) and the model of a test case. With
    ``per_slice`` (``True`` for all projector terms, ``"mixed"`` for its last term
    only), the one-body factors get distinct projector parameters. With
    ``mu_input``, the chemical potential is the input ``mu`` of the model, with the
    given value or ``MU[case]`` for ``True``: the ``bcs`` and ``hfb`` cases have
    ``MU[case]`` in the operator otherwise, and the other cases have none."""
    return _perturb_slices(_build(case, tau, per_slice, mu_input))


def _build(
    case: str, tau: float | None, per_slice: bool | str, mu_input: bool | float = False
) -> vaq.VAFQMC:
    fermion: dict[str, Any] = dict(particle_type="spinful_fermion")
    kwargs: dict[str, Any] = {}
    slices = lambda proj: _per_slice_params(proj, per_slice)
    if mu_input is not False:
        kwargs["mu"] = MU[case] if mu_input is True else mu_input
    if case == "det":
        # closed shell with anti-periodic boundary, half filling
        qtx.sites.Chain(4, boundary=-1, Nparticles=(2, 2), **fermion)
        proj = [vaq.hopping(0.1), vaq.spin_field(0.2, staggered=True)]
        kwargs["per_slice_params"] = slices(proj)
        return vaq.VAFQMC(Hubbard(4.0), tau or 0.6, None, proj, nslices=2, **kwargs)
    if case == "det_doped":
        # doped, with next-nearest hopping: some weights are negative
        qtx.sites.Chain(4, boundary=0, Nparticles=(2, 1), **fermion)
        H = Hubbard(6.0, [1.0, 0.6], [1, 2])
        ref = [vaq.spin_field(0.2, staggered=True)]
        proj = [vaq.hopping(0.2, 2)]
        kwargs["per_slice_params"] = slices(proj)
        return vaq.VAFQMC(H, tau or 1.6, ref, proj, nslices=1, **kwargs)
    if case == "det_mixing":
        # spin-flip fields, two slices with a trainable geometric Trotter step
        qtx.sites.Chain(3, boundary=0, Nparticles=3, **fermion)
        ref = [
            vaq.spin_field(0.5, axis="x", staggered=True),
            vaq.spin_field(0.3, "site"),
        ]
        proj = [
            vaq.spin_field(0.2, "site", axis="x"),
            vaq.chemical_potential(0.1, "site"),
        ]
        kwargs["per_slice_params"] = slices(proj)
        return vaq.VAFQMC(Hubbard(5.0), tau or 1.0, ref, proj, nslices=2, **kwargs)
    if case in ("bcs", "hfb"):
        qtx.sites.Chain(3, boundary=0, **fermion)
        H = Hubbard(6.0, [1.0, 0.7], [1, 2])
        if mu_input is False:
            H = H - _mu_term(3, MU[case])
        ref = [
            vaq.chemical_potential(0.4),
            vaq.singlet_pairing(0.6, 1, "s"),
            vaq.spin_field(0.3, "site"),
        ]
        proj = [vaq.singlet_pairing(0.4, 0), vaq.hopping(0.3, 2)]
        if case == "hfb":
            ref.append(vaq.spin_field(0.6, axis="x", staggered=True))
            proj.append(vaq.spin_field(0.5, "site", axis="x"))
        kwargs["per_slice_params"] = slices(proj)
        return vaq.VAFQMC(H, tau or 1.6, ref, proj, nslices=2, **kwargs)
    raise ValueError(case)


def build_twisted(
    case: str,
    twist,
    tau: float | None = None,
    per_slice: bool | str = False,
) -> vaq.VAFQMC:
    """The model of a test case with twisted boundary conditions, on a chain whose
    nearest images are unique. ``twist`` is one angle or an array ``(ntwist, 1)``;
    ``None`` gives the same model without the input. ``per_slice`` as in
    `build`."""
    return _perturb_slices(_build_twisted(case, twist, tau, per_slice))


def _build_twisted(case: str, twist, tau, per_slice: bool | str) -> vaq.VAFQMC:
    fermion: dict[str, Any] = dict(particle_type="spinful_fermion")
    kwargs: dict[str, Any] = dict(nslices=2, twist=twist)
    slices = lambda proj: _per_slice_params(proj, per_slice)
    if case == "det":
        # anti-periodic and twisted: the sign of the boundary and the phase
        qtx.sites.Chain(4, boundary=-1, Nparticles=(2, 2), **fermion)
        proj = [vaq.hopping(0.1), vaq.spin_field(0.2, staggered=True)]
        kwargs["per_slice_params"] = slices(proj)
        return vaq.VAFQMC(Hubbard(4.0), tau or 0.6, None, proj, **kwargs)
    if case == "det_mixing":
        qtx.sites.Chain(3, Nparticles=3, **fermion)
        ref = [
            vaq.spin_field(0.5, axis="x", staggered=True),
            vaq.spin_field(0.3, "site"),
        ]
        proj = [
            vaq.spin_field(0.2, "site", axis="x"),
            vaq.chemical_potential(0.1, "site"),
            vaq.hopping(0.2),
        ]
        kwargs["per_slice_params"] = slices(proj)
        return vaq.VAFQMC(Hubbard(5.0), tau or 1.0, ref, proj, **kwargs)
    if case in ("bcs", "hfb"):
        qtx.sites.Chain(3, **fermion)
        ref = [
            vaq.chemical_potential(0.4),
            vaq.singlet_pairing(0.6, 1, "s"),
            vaq.spin_field(0.3, "site"),
        ]
        proj = [vaq.singlet_pairing(0.4, 0), vaq.hopping(0.3)]
        if case == "hfb":
            ref.append(vaq.spin_field(0.6, axis="x", staggered=True))
            proj.append(vaq.spin_field(0.5, "site", axis="x"))
        H = Hubbard(6.0)
        kwargs["per_slice_params"] = slices(proj)
        return vaq.VAFQMC(H, tau or 1.2, ref, proj, mu=MU[case], **kwargs)
    raise ValueError(case)


def chart_is_valid(model: vaq.VAFQMC, chart=None) -> bool:
    """Whether a reference configuration of the HFB sign, by default the one of
    the model, suits the reference state of every twist: the upper block of the
    permuted annihilator matrix is well conditioned. Rows of equal norm are
    chosen by rounding, so two valid charts of one state can differ."""
    backend = model.backend
    M = backend.nmodes
    charts = np.asarray(model.chart if chart is None else chart).reshape(-1, 2 * M)
    twist = model.twist
    twists = [twist] if twist is None or twist.ndim == 1 else list(twist)
    assert len(charts) == len(twists)
    for perm, twist in zip(charts, twists):
        if not np.array_equal(np.sort(perm), np.arange(2 * M)):
            return False
        G0 = backend.generator(*model._matrices(model.reference, twist))
        W0 = np.asarray(backend.reference(G0)[0])
        if not np.linalg.cond(W0[perm][:M]) < 1e6:
            return False
    return True


#: The lattice vectors of the bonds of the first two neighbor shells of a square
#: lattice, as `twisted_hubbard` takes them.
SQUARE_SHELLS = [[[1, 0], [0, 1]], [[1, 1], [1, -1]]]


def twisted_hubbard(U: float, t, directions, twist):
    """The Hubbard Hamiltonian of quantax with twisted boundary conditions, which
    quantax writes as complex hoppings along the directions of the bonds: ``t[n]``
    on the bonds along the lattice vectors ``directions[n]``, each times the phase
    ``exp(i sum_a twist_a d_a / L_a)`` of the twist spread over a bond ``d`` of a
    lattice of extent ``L``. Without twist this is ``Hubbard(U, t, shells)`` if
    ``directions[n]`` are the bonds of the n'th shell."""
    extent = np.asarray(qtx.get_lattice().shape[1:])
    twist = np.broadcast_to(np.asarray(twist, dtype=float), extent.shape)
    amplitudes, bonds = [], []
    for tn, shell in zip(t, directions):
        for d in shell:
            amplitudes.append(tn * np.exp(1j * np.sum(twist * np.asarray(d) / extent)))
            bonds.append(list(d))
    return Hubbard(U, amplitudes, bonds)


def hopping_matrix(operator, M: int) -> np.ndarray:
    """The one-body matrix of the hoppings of an operator, with complex amplitudes
    as in the twisted Hamiltonians of quantax, which `parse_hubbard` rejects."""
    K = np.zeros((M, M), complex)
    for term in operator.op_list:
        for J, inds in zip(term.strength, term.indices):
            if term.opstr == "+-":
                K[inds[0], inds[1]] += J
            elif term.opstr == "-+":
                K[inds[1], inds[0]] -= J
    return K


def reference_vector(model: vaq.VAFQMC, fock: FockRef) -> np.ndarray:
    """The reference state of the model as a Fock vector, built in the Fock space
    from the one-body matrices of `VAFQMC.mf_matrices`. These matrices are checked
    on their own in ``test_mu.py`` and ``test_twist.py``."""
    lat = qtx.get_lattice()
    N = lat.Nsites
    # with the chemical potential of the model, if it has one
    h0, d0 = model.mf_matrices(model.reference)
    h0 = np.asarray(h0)
    name = model.backend.name
    if name == "bcs":
        return fock.ground_state(fock.quad(h0, np.asarray(d0)), fock.sz_sector(0))
    if name == "hfb":
        d0 = None if d0 is None else np.asarray(d0)
        return fock.ground_state(fock.quad(h0, d0))
    if isinstance(lat.Nparticles, tuple):
        Nup, Ndn = lat.Nparticles
        phi = np.zeros((2 * N, Nup + Ndn), dtype=h0.dtype)
        phi[:N, :Nup] = np.linalg.eigh(h0[:N, :N])[1][:, :Nup]
        phi[N:, Nup:] = np.linalg.eigh(h0[N:, N:])[1][:, :Ndn]
        return fock.slater(phi)
    return fock.slater(np.linalg.eigh(h0)[1][:, : lat.Nparticles])


def exact(model: vaq.VAFQMC):
    """``(fock, x, W, e)``: all field configurations with exact weights and local
    energies of the model."""
    T = model.hubbard
    fock = FockRef(np.asarray(model.hamiltonian_matrix()), T.U, T.const)
    x, W, e, _ = fock.exact(model, reference_vector(model, fock))
    return fock, jnp.asarray(x), W, e


def jacobian(state: vaq.AFState, x, seed: int = 0):
    """``state.jacobian`` with random weights of the local energies, the same for
    every call with the same number of samples: ``(dlogw, explicit)``."""
    weights = np.random.default_rng(seed).standard_normal(len(x))
    return state.jacobian(x, weights)


def exact_energy(model: vaq.VAFQMC) -> float:
    _, _, W, e = exact(model)
    return float(np.sum(W * e).real / np.sum(W).real)
