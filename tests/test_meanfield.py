import numpy as np
import pytest
import quantax as qtx
from quantax.operator import Hubbard
from quantax_extension import vafqmc as vaq


def test_stripe_terms():
    lat = qtx.sites.Grid([8, 2], particle_type="spinful_fermion", Nparticles=(7, 7))
    N, W = lat.Nsites, 4
    H = Hubbard(8.0)
    af = np.array([0.1, 0.3, 0.3, 0.1])
    mf = vaq.mean_field(H, vaq.stripe_terms(W, af=af, mu=0.2))
    assert mf.nparams == 4 * W
    assert not mf.pairing and not mf.spin_mixing
    h = np.asarray(mf.h())
    assert np.allclose(h, h.T)
    x, y = lat.xyz_from_index[:, 1], lat.xyz_from_index[:, 2]
    field = (np.diag(h)[:N] - np.diag(h)[N:]) / 2
    expected = af[x % W] * (-1.0) ** (x + y) * (-1.0) ** (x // W)
    assert np.allclose(field, expected)
    # antiperiodic under a translation by W, periodic by 2 W
    shift = lambda d: lat.index_from_xyz[0, (x + d) % 8, y]
    assert np.allclose(field[shift(W)], -field) and np.allclose(
        field[shift(2 * W)], field
    )
    assert np.allclose((np.diag(h)[:N] + np.diag(h)[N:]) / 2, -0.2)
    assert np.allclose(mf.get("af"), af)
    with pytest.raises(ValueError, match="multiple"):
        vaq.stripe_terms(3)


def test_uniform_dwave_terms():
    lat = qtx.sites.Square(4, particle_type="spinful_fermion")
    N = lat.Nsites
    mf = vaq.mean_field(Hubbard(8.0), vaq.uniform_terms(mu=1.0, tprime=-0.2, dwave=0.1))
    assert mf.nparams == 3 and mf.pairing and not mf.spin_mixing
    D = np.asarray(mf.delta())
    assert np.allclose(D, -D.T)
    assert np.allclose(D[:N, :N], 0) and np.allclose(D[N:, N:], 0)
    pair = D[:N, N:]
    assert np.allclose(pair, pair.T)  # singlet
    i = lat.index_from_xyz[0, 1, 1]
    jx, jy = lat.index_from_xyz[0, 2, 1], lat.index_from_xyz[0, 1, 2]
    assert np.isclose(pair[i, jx], 0.1) and np.isclose(pair[i, jy], -0.1)
    # next-nearest hopping t' = -0.2 enters as +0.2 in h
    jd = lat.index_from_xyz[0, 2, 2]
    assert np.isclose(np.asarray(mf.h())[i, jd], 0.2)


def test_backend_selection():
    qtx.sites.Chain(4, boundary=-1, particle_type="spinful_fermion")
    H = Hubbard(4.0)
    bare = vaq.mean_field(H)
    paired = vaq.mean_field(H, [vaq.singlet_pairing(0.3, 1, "s")])
    flipped = vaq.mean_field(H, [vaq.spin_field(0.3, axis="x", staggered=True)])
    assert vaq.make_backend(None, paired, bare).name == "bcs"
    assert vaq.make_backend(None, paired, flipped).name == "hfb"
    assert flipped.spin_mixing and not paired.spin_mixing
    with pytest.raises(ValueError, match="fixed particle number"):
        vaq.make_backend("det", bare, bare)
    with pytest.raises(ValueError, match="conserved Sz"):
        vaq.make_backend("bcs", paired, flipped)


def test_open_shell_reference_is_rejected():
    qtx.sites.Chain(4, particle_type="spinful_fermion", Nparticles=(2, 2))
    with pytest.raises(ValueError, match="not gapped"):
        vaq.VAFQMC(Hubbard(4.0), 0.5)
