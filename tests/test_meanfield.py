from typing import Any

import numpy as np
import equinox as eqx
import pytest
import quantax as qtx
from quantax.operator import Hubbard
from quantax_extension import vafqmc as vaq


def test_stripe_terms():
    lat = qtx.sites.Grid([8, 2], particle_type="spinful_fermion", Nparticles=(7, 7))
    N, W = lat.Nsites, 4
    H = Hubbard(8.0)
    af = np.array([0.1, 0.3, 0.3, 0.1])
    mu = np.array([0.2, 0.5, -0.1, 0.4])
    mf = vaq.mean_field(H, vaq.stripe_terms(W, af=af, mu=mu))
    # af, mu without its uniform part, t_x, t_y and t'(r_x), the default
    assert mf.nparams == 5 * W - 1
    assert vaq.mean_field(H, vaq.stripe_terms(W, tprime=None)).nparams == 4 * W - 1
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
    # at fixed particle number, mu(r_x) starts from its initial profile minus its mean
    assert np.allclose((np.diag(h)[:N] + np.diag(h)[N:]) / 2, -(mu - mu.mean())[x % W])
    assert np.allclose(mf.get("af"), af)
    with pytest.raises(ValueError, match="multiple"):
        vaq.stripe_terms(3)


def test_stripe_terms_tprime():
    W = 4
    tp = np.array([-0.1, -0.02, 0.03, -0.07])
    for shape, axis in (([8, 4], 0), ([4, 8], 1)):
        lat = qtx.sites.Grid(
            shape, particle_type="spinful_fermion", Nparticles=(14, 14)
        )
        N, L = lat.Nsites, np.asarray(shape)
        mf = vaq.mean_field(Hubbard(8.0), vaq.stripe_terms(W, axis=axis, tprime=tp))
        assert mf.nparams == 5 * W - 1
        assert np.allclose(mf.get("tprime"), tp)
        h = np.asarray(mf.h())
        e, o = np.eye(2, dtype=int)[axis], np.eye(2, dtype=int)[1 - axis]
        for i in range(N):
            r = lat.xyz_from_index[i, 1:]
            for sgn in (1, -1):  # both diagonals from r_x to r_x + 1 carry t'(r_x)
                j = lat.index_from_xyz[(0, *((r + e + sgn * o) % L))]
                assert np.isclose(h[i, j], -tp[r[axis] % W]) and np.isclose(
                    h[j, i], h[i, j]
                )
                assert np.isclose(h[i + N, j + N], h[i, j])
    # equal values give the uniform next-nearest-neighbor hopping
    qtx.sites.Grid([8, 4], particle_type="spinful_fermion", Nparticles=(14, 14))
    uniform = vaq.mean_field(Hubbard(8.0), [vaq.hopping(-0.2, 2)])
    striped = vaq.mean_field(Hubbard(8.0), vaq.stripe_terms(W, tprime=-0.2))
    assert np.allclose(np.asarray(striped.h()), np.asarray(uniform.h()))


def test_stripe_terms_fixed_t():
    # t_d(r_x) = t_x - t_y and the zero-mean modulation s(r_x) of t_x + t_y: no uniform t
    rng = np.random.default_rng(0)
    for W, shape, axis in ((4, [8, 4], 0), (4, [4, 8], 1), (3, [6, 4], 0)):
        lat = qtx.sites.Grid(
            shape, particle_type="spinful_fermion", Nparticles=(10, 10)
        )
        N, L = lat.Nsites, np.asarray(shape)
        H = Hubbard(8.0)
        count = lambda **kw: vaq.mean_field(
            H, vaq.stripe_terms(W, axis=axis, **kw)
        ).nparams
        assert count() == 5 * W - 1 and count(hopping=None) == 3 * W - 1
        fixed: dict[str, Any] = dict(hopping="fixed_t")
        assert count(**fixed) == 5 * W - 2 and count(**fixed, tprime=None) == 4 * W - 2
        mf = vaq.mean_field(H, vaq.stripe_terms(W, axis=axis, **fixed))
        names = np.array(mf.names)

        def shifts(td, beta):
            """delta t_x, delta t_y of the bonds of each group r_x."""
            alpha = mf.alpha.at[names == "t_d"].set(td).at[names == "t_s"].set(beta)
            h = np.asarray(eqx.tree_at(lambda m: m.alpha, mf, alpha).h())
            dt = np.full((2, W), np.nan)
            for i in range(N):
                r = lat.xyz_from_index[i, 1:]
                p = r[axis] % W  # a bond takes the parameter of its end i
                for ax, e in enumerate(np.eye(2, dtype=int)):
                    j = lat.index_from_xyz[(0, *((r + e) % L))]
                    v = -h[i, j] - 1.0
                    assert np.isnan(dt[ax, p]) or np.isclose(dt[ax, p], v)
                    assert np.isclose(h[j, i], h[i, j])
                    assert np.isclose(h[i + N, j + N], h[i, j])
                    dt[ax, p] = v
            return dt

        td = rng.normal(size=W)
        dtx, dty = shifts(td, 0.0)
        assert np.allclose(dtx - dty, td) and np.allclose(dtx + dty, 0)
        # s(r_x) of every beta_k: orthonormal and of zero mean, i.e. all modulations
        # of t_x + t_y but the uniform one
        S = np.array([shifts(0.0, e).sum(0) for e in np.eye(W - 1)])
        assert np.allclose(S.sum(1), 0) and np.allclose(S @ S.T, np.eye(W - 1))
        beta = rng.normal(size=W - 1)
        dtx, dty = shifts(td, beta)
        assert np.allclose(dtx - dty, td) and np.allclose(dtx + dty, beta @ S)
        with pytest.raises(ValueError, match="hopping"):
            vaq.stripe_terms(W, axis=axis, hopping="td")
    qtx.sites.Chain(8, particle_type="spinful_fermion", Nparticles=(3, 3))
    with pytest.raises(ValueError, match="2D"):
        vaq.stripe_terms(4, hopping="fixed_t")


def test_stripe_mu_at_fixed_and_free_particle_number():
    # at fixed particle number, mu(r_x) has only the W - 1 modulations of zero mean;
    # a grand-canonical lattice keeps its W values, the uniform one included
    for W, shape in ((4, [8, 4]), (3, [6, 4])):
        for fixed in (True, False):
            kw: dict[str, Any] = dict(Nparticles=(10, 10)) if fixed else {}
            lat = qtx.sites.Grid(shape, particle_type="spinful_fermion", **kw)
            N, x = lat.Nsites, lat.xyz_from_index[:, 1]
            H = Hubbard(8.0)
            terms = vaq.stripe_terms(W, hopping=None, tprime=None)
            mf = vaq.mean_field(H, terms)
            names = np.array(mf.names)
            assert np.sum(names == "mu") == (W - 1 if fixed else W)

            def profile(g):
                """mu(r_x) of the parameters g of the term mu."""
                alpha = mf.alpha.at[names == "mu"].set(g)
                h = np.asarray(eqx.tree_at(lambda m: m.alpha, mf, alpha).h())
                mu = -(np.diag(h)[:N] - np.diag(H_K)[:N])
                assert np.allclose(np.diag(h)[N:] - np.diag(H_K)[N:], -mu)
                col = np.array([mu[x == r].mean() for r in range(W)])
                assert np.allclose(mu, col[x % W])
                return col

            H_K = np.asarray(vaq.mean_field(H).h())
            S = np.array([profile(e) for e in np.eye(np.sum(names == "mu"))])
            if fixed:
                assert np.allclose(S.sum(1), 0) and np.allclose(S @ S.T, np.eye(W - 1))
            else:
                assert np.allclose(S, np.eye(W))
    # uniform states: no chemical potential at fixed particle number
    qtx.sites.Grid([4, 4], particle_type="spinful_fermion", Nparticles=(7, 7))
    H = Hubbard(8.0)
    assert vaq.mean_field(H, vaq.uniform_terms(mu=1.0, tprime=0.0)).names == ("tprime",)
    qtx.sites.Grid([4, 4], particle_type="spinful_fermion")
    H = Hubbard(8.0)
    names = vaq.mean_field(H, vaq.uniform_terms(mu=1.0, tprime=0.0)).names
    assert names == ("mu", "tprime")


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
