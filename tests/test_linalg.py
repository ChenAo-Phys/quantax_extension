import numpy as np
import scipy.linalg as sla
import jax
import jax.numpy as jnp
from quantax_extension.vafqmc.linalg import slogdet_inv, lowest_eigvecs, expm_hermitian


def _degenerate_hermitian(key, D=8):
    """A symmetric matrix with degenerate levels below and above a gap."""
    Q, _ = jnp.linalg.qr(jax.random.normal(key, (D, D)))
    w = jnp.array([-2.0, -2.0, -1.0, -1.0, 1.0, 1.0, 1.0, 3.0])
    return (Q * w) @ Q.T


def test_slogdet_inv():
    A = jax.random.normal(jax.random.key(0), (2, 3, 6, 6)) + 3 * jnp.eye(6)
    sign, logabs, inv = slogdet_inv(A)
    s0, l0 = jnp.linalg.slogdet(A)
    assert jnp.allclose(sign, s0) and jnp.allclose(logabs, l0)
    assert jnp.allclose(inv, jnp.linalg.inv(A))

    w = jax.random.normal(jax.random.key(1), A.shape)
    f = lambda A: jnp.sum(slogdet_inv(A)[1]) + jnp.sum(slogdet_inv(A)[2] * w)
    dA = jax.random.normal(jax.random.key(2), A.shape)
    eps = 1e-6
    fd = (f(A + eps * dA) - f(A - eps * dA)) / (2 * eps)
    _, jvp = jax.jvp(f, (A,), (dA,))
    assert jnp.isclose(jvp, fd, rtol=1e-7)
    assert jnp.isclose(jnp.sum(jax.grad(f)(A) * dA), fd, rtol=1e-7)


def test_lowest_eigvecs_degenerate():
    H = _degenerate_hermitian(jax.random.key(1))
    k = 4

    def projector(H):
        V = lowest_eigvecs(H, k)
        return V @ V.T

    dH = jax.random.normal(jax.random.key(2), H.shape)
    dH = (dH + dH.T) / 2
    _, dP = jax.jvp(projector, (H,), (dH,))
    assert jnp.all(jnp.isfinite(dP))
    eps = 1e-6
    fd = (projector(H + eps * dH) - projector(H - eps * dH)) / (2 * eps)
    assert jnp.allclose(dP, fd, atol=1e-7)
    # reverse mode agrees with forward mode
    g = jax.grad(lambda H: jnp.sum(projector(H) * dH))(H)
    assert jnp.isclose(jnp.sum(g * dH), jnp.sum(dP * dH))


def test_expm_hermitian_degenerate():
    H = _degenerate_hermitian(jax.random.key(3))
    ts = jnp.array([0.0, 0.3, 1.1])
    out = expm_hermitian(H, ts)
    for t, o in zip(ts, out):
        assert np.allclose(o, sla.expm(-float(t) * np.asarray(H)))

    dH = jax.random.normal(jax.random.key(4), H.shape)
    dH = (dH + dH.T) / 2
    dts = jnp.array([0.5, -1.0, 2.0])
    _, dout = jax.jvp(expm_hermitian, (H, ts), (dH, dts))
    assert jnp.all(jnp.isfinite(dout))
    eps = 1e-6
    fd = expm_hermitian(H + eps * dH, ts + eps * dts)
    fd = (fd - expm_hermitian(H - eps * dH, ts - eps * dts)) / (2 * eps)
    assert jnp.allclose(dout, fd, atol=1e-7)
    w = jax.random.normal(jax.random.key(5), out.shape)
    gH, gt = jax.grad(lambda H, ts: jnp.sum(expm_hermitian(H, ts) * w), (0, 1))(H, ts)
    assert jnp.isclose(jnp.sum(gH * dH) + jnp.sum(gt * dts), jnp.sum(dout * w))


def test_eigh_fallback():
    """A failed decomposition (all NaN, as JAX marks a cuSOLVER error) is redone by
    the fallback solver, and under vmap once for the whole batch."""
    from quantax_extension.vafqmc.linalg import _with_fallback, _eigh_default

    H = jnp.stack([_degenerate_hermitian(jax.random.key(i)) for i in range(3)])
    H = H.at[1].add(jnp.eye(H.shape[-1]))  # the matrix with trace > 4 fails

    def flaky(H):
        w, V = _eigh_default(H)
        bad = jnp.trace(H, axis1=-2, axis2=-1) > 4
        w = jnp.where(bad[..., None], jnp.nan, w)
        return w, jnp.where(bad[..., None, None], jnp.nan, V)

    traced = []

    def fallback(H):
        traced.append(H.shape)
        return _eigh_default(H)

    f = _with_fallback(flaky, fallback)
    w0 = jnp.linalg.eigvalsh(H)

    def check(wV, H):
        w, V = wV
        assert jnp.allclose(w, jnp.linalg.eigvalsh(H))
        assert jnp.allclose(H @ V, V * w[..., None, :])

    check(jax.jit(f)(H[0]), H[0])
    check(jax.jit(f)(H[1]), H[1])
    traced.clear()
    check(jax.jit(jax.vmap(f))(H), H)
    # the fallback is traced for the whole batch, inside a cond (not a select)
    assert traced == [H.shape]
    assert "cond" in str(jax.make_jaxpr(jax.vmap(f))(H))
    # nested vmap
    w, V = jax.vmap(jax.vmap(f))(jnp.stack([H, H[::-1]]))
    assert jnp.allclose(w, jnp.stack([w0, w0[::-1]]))
