import numpy as np
import pytest
import jax
import jax.numpy as jnp
import jax.random as jr
import quantax as qtx
from quantax_extension import vafqmc as vaq
from quantax_extension.vafqmc import sampler
from quantax_extension.vafqmc.model import log_scalar, overlap, slogdet_inv_blocks
from quantax_extension.vafqmc.sampler import sweep_fields
from _cases import build, exact


def _codes(fields):
    flat = np.asarray(fields).reshape(len(fields), -1) > 0
    return flat @ (1 << np.arange(flat.shape[1]))


@pytest.mark.parametrize("case,tau", [("det_doped", 1.0), ("bcs", 0.6), ("hfb", 0.6)])
def test_sampler_follows_exact_distribution(case, tau):
    state = vaq.AFState(build(case, tau))
    _, x, W, e = exact(state.model)
    W, e = np.real(W), np.real(e)
    p = np.abs(W) / np.abs(W).sum()
    lookup = np.zeros(len(W), dtype=np.int64)
    lookup[_codes(x)] = np.arange(len(W))
    assert np.mean(W < 0) > 0.005  # the weights have both signs

    nsamples, nrep = 4096, 8
    sampler = vaq.AFSampler(state, nsamples, thermal_sweeps=0)
    counts = np.zeros(len(W))
    for seed in range(nrep):
        # independent chains: restart from random fields every time
        qtx.set_random_seed(seed)
        sampler.reset(30)
        idx = lookup[_codes(sampler.fields)]
        counts += np.bincount(idx, minlength=len(W))
        acceptance = sampler.acceptance
        assert acceptance is not None and 0.05 < acceptance < 0.95
    ntot = nsamples * nrep

    # chi-square test, lumping the rare configurations into one bin
    expected = ntot * p
    rare = expected < 10
    obs = np.append(counts[~rare], counts[rare].sum())
    exp = np.append(expected[~rare], expected[rare].sum())
    dof = len(obs) - 1
    chi2 = np.sum((obs - exp) ** 2 / exp)
    assert abs(chi2 - dof) < 5 * np.sqrt(2 * dof), (chi2, dof)

    # sign-reweighted energy against the exact energy of the ansatz
    E = np.sum(W * e) / np.sum(W)
    sign, _, eloc = state.measure(x)
    w = counts / ntot
    S, el = np.asarray(sign), np.asarray(eloc)
    E_mc = np.sum(w * S * el) / np.sum(w * S)
    resid = S * (el - E_mc)
    err = np.sqrt(np.sum(w * resid**2) / ntot) / abs(np.sum(w * S))
    assert abs(E_mc - E) < 5 * err, (E_mc, E, err)


def test_sampler_arguments():
    state = vaq.AFState(build("det"))
    ndev = jax.device_count()
    if ndev > 1:
        with pytest.raises(ValueError, match="multiple"):
            vaq.AFSampler(state, 4 * ndev + 1)
    with pytest.raises(ValueError, match="refresh"):
        vaq.AFSampler(state, 4 * ndev, refresh=0)
    init = np.ones(state.field_shape, dtype=np.int8)
    sampler = vaq.AFSampler(state, 8, thermal_sweeps=0, initial_fields=init)
    assert np.all(np.asarray(sampler.fields) == 1)
    samples = sampler.sweep(2)
    assert samples.fields.shape == (8, *state.field_shape)
    assert set(np.unique(np.asarray(samples.fields))) <= {-1, 1}


def _reference_sweeps(model, x, keydata, nsweeps):
    """Metropolis sweeps in the order of `sweep_fields` with the same random
    numbers, but with the weight of every proposal computed from scratch."""
    backend, shared = model.backend, model.prepare()

    @jax.jit
    def logw(x):
        _, _, _, logabs, _ = overlap(backend, shared, x)
        return backend.power * logabs + log_scalar(backend, shared, x)

    keys = jr.wrap_key_data(keydata)
    x = np.array(x)
    L, N = x.shape[-2:]
    cur = np.asarray(logw(x))
    nacc = np.zeros(len(x), dtype=np.int64)
    for _ in range(nsweeps):
        for side in (0, 1):  # ket, then bra
            for l in range(L):
                split = jax.vmap(jr.split)(keys)
                keys = split[:, 0]
                uniform = lambda k: jr.uniform(k, (N,), shared.lam.dtype)
                logu = np.log(np.asarray(jax.vmap(uniform)(split[:, 1])))
                for j in range(N):
                    y = x.copy()
                    y[:, side, l, j] *= -1
                    new = np.asarray(logw(y))
                    acc = logu[:, j] < new - cur
                    x = np.where(acc[:, None, None, None], y, x)
                    cur = np.where(acc, new, cur)
                    nacc += acc
    return x, nacc


@pytest.mark.parametrize(
    "case,per_slice",
    [(c, False) for c in ["det", "det_doped", "det_mixing", "bcs", "hfb"]]
    + [("det_mixing", True), ("hfb", True)],
)
def test_delayed_sweep_matches_brute_force(case, per_slice, monkeypatch):
    # with per_slice, the propagators of all layers differ
    model = build(case, 1.0, per_slice)
    backend, shared = model.backend, model.prepare()
    nchains, nsweeps = 32, 2
    x = np.asarray(jr.randint(jr.key(1), (nchains, *model.field_shape), 0, 2)) * 2 - 1
    x = x.astype(np.int8)
    keys = jax.vmap(jr.fold_in, in_axes=(None, 0))(jr.key(2), np.arange(nchains))
    keydata = jr.key_data(keys)
    x_ref, nacc_ref = _reference_sweeps(model, x, keydata, nsweeps)
    assert 0.05 < nacc_ref.sum() / (nsweeps * x[0].size * nchains) < 0.95

    sweep = jax.jit(sweep_fields, static_argnums=(0, 5, 6))
    N = model.nsites
    # refresh: None (factorisations only when the carried inverse has drifted, so
    # one per side for these small systems), and factorisations at every layer or
    # every second layer
    configs = [(d, None) for d in sorted({1, 2, N - 1, N, 64})] + [(2, 1), (N, 2)]
    for delay, refresh in configs:
        x_new, _, nacc = sweep(
            backend, shared, x, keydata, np.int32(nsweeps), delay, refresh
        )
        assert np.array_equal(np.asarray(x_new), x_ref), (delay, refresh)
        assert np.array_equal(np.asarray(nacc), nacc_ref), (delay, refresh)

    # every branch of the residual check: a factorisation at every layer, and the
    # carried inverse always kept with one or two Newton-Schulz steps
    for tols in ((0.0, 0.0), (np.inf, np.inf), (np.inf, 0.0)):
        monkeypatch.setattr(sampler, "RESIDUAL_CARRY", tols[0])
        monkeypatch.setattr(sampler, "RESIDUAL_ONE_STEP", tols[1])
        sweep = jax.jit(  # traced anew
            lambda shared, x, keydata, nsweeps: sweep_fields(
                backend, shared, x, keydata, nsweeps, 2, None
            )
        )
        x_new, _, nacc = sweep(shared, x, keydata, np.int32(nsweeps))
        assert np.array_equal(np.asarray(x_new), x_ref), tols
        assert np.array_equal(np.asarray(nacc), nacc_ref), tols


@pytest.mark.parametrize("case", ["det_doped", "det_mixing", "hfb"])
def test_carried_inverse(case):
    """The residuals reported by the sweep of one side, and the carried inverse at
    its end against the inverse of the final overlap matrix."""
    model = build(case, 1.0)
    backend, shared = model.backend, model.prepare()
    nchains = 16
    x = np.asarray(jr.randint(jr.key(3), (nchains, *model.field_shape), 0, 2)) * 2 - 1
    x = x.astype(np.int8)
    keys = jax.vmap(jr.fold_in, in_axes=(None, 0))(jr.key(4), np.arange(nchains))

    @jax.jit
    def one_side(shared, x, keys):
        basis = sampler._sweep_basis(backend, shared)
        F_bra = sampler._propagate_t(backend, shared.lam, x[:, 1], basis[0], basis[2])
        nacc = jnp.zeros(nchains, jnp.int32)
        out = sampler._sweep_side(
            backend, basis, shared.lam, x[:, 0], F_bra, keys, nacc, 2
        )
        _, F_ket, _, nacc, Oinv, res = out
        # the overlap matrices after the last layer
        O = tuple(
            jnp.einsum("bid,bjd->bij", Fb.conj(), Fk) for Fb, Fk in zip(F_bra, F_ket)
        )
        return nacc, Oinv, slogdet_inv_blocks(O)[2], res

    nacc, Oinv, fresh, res = one_side(shared, x, keys)
    assert np.all(np.asarray(nacc) > 0)
    res = np.asarray(res)
    assert res.shape == (model.field_shape[1], nchains)
    if backend.carry_inverse:
        # the updates of one layer leave residuals of 1e-14 to 1e-7 in these systems
        assert np.all(np.isnan(res[0])) and np.all(res[1:] < 1e-6), res
    else:
        # factorised at every layer: no residual check
        assert np.all(np.isnan(res))
    for X, Y in zip(Oinv, fresh):
        X, Y = np.asarray(X), np.asarray(Y)
        err = np.linalg.norm(X - Y, axis=(1, 2)) / np.linalg.norm(Y, axis=(1, 2))
        assert np.all(err < 1e-7), err  # the last layer is not corrected


@pytest.mark.parametrize("case", ["det_doped", "bcs", "hfb"])
def test_chunked_sweep(case):
    """Chains swept in chunks, the last one filled up, are those of one batch, and
    the temporary memory of the compiled sweep follows the chunk."""
    model = build(case, 1.0)
    backend, shared = model.backend, model.prepare()
    nchains = 64
    x = np.asarray(jr.randint(jr.key(5), (nchains, *model.field_shape), 0, 2)) * 2 - 1
    x = x.astype(np.int8)
    keys = jax.vmap(jr.fold_in, in_axes=(None, 0))(jr.key(6), np.arange(nchains))
    keydata, n = jr.key_data(keys), np.int32(2)

    def compiled(chunk):
        # refresh=None: the decision to keep the carried inverse is one per chunk
        fn = lambda x, kd, n: sweep_fields(backend, shared, x, kd, n, 2, None, chunk)
        return jax.jit(fn).lower(x, keydata, n).compile()

    def temp_size(fn):
        stats = fn.memory_analysis()
        assert stats is not None
        return stats.temp_size_in_bytes

    full = compiled(None)
    ref = full(x, keydata, n)
    for chunk in (5, 8, nchains):
        part = compiled(chunk)
        for u, v in zip(part(x, keydata, n), ref):
            assert np.array_equal(u, v), chunk
        if chunk < nchains:
            assert temp_size(part) < temp_size(full) / 4, chunk
