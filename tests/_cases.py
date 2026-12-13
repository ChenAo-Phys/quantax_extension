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


def build(case: str, tau: float | None = None, per_slice: bool = False) -> vaq.VAFQMC:
    """Build the lattice (a global of quantax) and the model of a test case. With
    ``per_slice``, the one-body factors get distinct projector parameters."""
    model = _build(case, tau, per_slice)
    if per_slice:
        alpha = np.asarray(model.projector.alpha)
        alpha = alpha + 0.2 * np.random.default_rng(0).standard_normal(alpha.shape)
        model = eqx.tree_at(lambda m: m.projector.alpha, model, jnp.asarray(alpha))
    return model


def _build(case: str, tau: float | None, per_slice: bool) -> vaq.VAFQMC:
    fermion: dict[str, Any] = dict(particle_type="spinful_fermion")
    if case == "det":
        # closed shell with anti-periodic boundary, half filling
        qtx.sites.Chain(4, boundary=-1, Nparticles=(2, 2), **fermion)
        proj = [vaq.hopping(0.1), vaq.spin_field(0.2, staggered=True)]
        return vaq.VAFQMC(
            Hubbard(4.0), tau or 0.6, None, proj, nslices=2, per_slice=per_slice
        )
    if case == "det_doped":
        # doped, with next-nearest hopping: some weights are negative
        qtx.sites.Chain(4, boundary=0, Nparticles=(2, 1), **fermion)
        H = Hubbard(6.0, [1.0, 0.6], [1, 2])
        ref = [vaq.spin_field(0.2, staggered=True)]
        return vaq.VAFQMC(
            H, tau or 1.6, ref, [vaq.hopping(0.2, 2)], nslices=1, per_slice=per_slice
        )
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
        return vaq.VAFQMC(
            Hubbard(5.0), tau or 1.0, ref, proj, nslices=2, per_slice=per_slice
        )
    if case in ("bcs", "hfb"):
        qtx.sites.Chain(3, boundary=0, **fermion)
        H = Hubbard(6.0, [1.0, 0.7], [1, 2]) - _mu_term(3, 2.0)
        ref = [
            vaq.chemical_potential(0.4),
            vaq.singlet_pairing(0.6, 1, "s"),
            vaq.spin_field(0.3, "site"),
        ]
        proj = [vaq.singlet_pairing(0.4, 0), vaq.hopping(0.3, 2)]
        if case == "hfb":
            ref.append(vaq.spin_field(0.6, axis="x", staggered=True))
            proj.append(vaq.spin_field(0.5, "site", axis="x"))
        return vaq.VAFQMC(H, tau or 1.6, ref, proj, nslices=2, per_slice=per_slice)
    raise ValueError(case)


def reference_vector(model: vaq.VAFQMC, fock: FockRef) -> np.ndarray:
    """The reference state of the model as a Fock vector, built independently."""
    lat = qtx.get_lattice()
    N = lat.Nsites
    h0 = np.asarray(model.reference.h())
    d0 = model.reference.delta()
    name = model.backend.name
    if name == "bcs":
        return fock.ground_state(fock.quad(h0, np.asarray(d0)), fock.sz_sector(0))
    if name == "hfb":
        d0 = None if d0 is None else np.asarray(d0)
        return fock.ground_state(fock.quad(h0, d0))
    if isinstance(lat.Nparticles, tuple):
        Nup, Ndn = lat.Nparticles
        phi = np.zeros((2 * N, Nup + Ndn))
        phi[:N, :Nup] = np.linalg.eigh(h0[:N, :N])[1][:, :Nup]
        phi[N:, Nup:] = np.linalg.eigh(h0[N:, N:])[1][:, :Ndn]
        return fock.slater(phi)
    return fock.slater(np.linalg.eigh(h0)[1][:, : lat.Nparticles])


def exact(model: vaq.VAFQMC):
    """``(fock, x, W, e)``: all field configurations with exact weights and local
    energies of the model."""
    T = model.hubbard
    fock = FockRef(T.K, T.U, T.const)
    x, W, e, _ = fock.exact(model, reference_vector(model, fock))
    return fock, jnp.asarray(x), W, e


def exact_energy(model: vaq.VAFQMC) -> float:
    _, _, W, e = exact(model)
    return float(np.sum(W * e).real / np.sum(W).real)
