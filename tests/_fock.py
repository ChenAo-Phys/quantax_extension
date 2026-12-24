"""Exact Fock-space reference of the VAFQMC ansatz for small systems (numpy)."""

import itertools
import numpy as np
import scipy.linalg as sla


def fock_ops(M):
    """Jordan-Wigner annihilation operators of M modes, dimension 2^M."""
    a = np.array([[0.0, 1.0], [0.0, 0.0]])
    Z = np.diag([1.0, -1.0])
    I2 = np.eye(2)
    ops = []
    for j in range(M):
        mats = [Z] * j + [a] + [I2] * (M - j - 1)
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        ops.append(out)
    return ops


def all_fields(nlayers, nsites):
    """All field configurations of one side, shape (2^(L N), L, N)."""
    if nlayers * nsites > 12:
        raise ValueError("Too many auxiliary fields for an exact enumeration.")
    cfg = itertools.product([1, -1], repeat=nlayers * nsites)
    return np.array(list(cfg), dtype=np.int8).reshape(-1, nlayers, nsites)


class FockRef:
    def __init__(self, K, U, const=0.0):
        self.M = K.shape[0]
        self.N = self.M // 2
        self.c = fock_ops(self.M)
        self.cd = [x.T for x in self.c]
        self.n = [cd @ c for cd, c in zip(self.cd, self.c)]
        N = self.N
        self.dim = 2**self.M
        self.H = self.quad(K) + const * np.eye(self.dim)
        for i in range(N):
            self.H = self.H + U[i] * self.n[i] @ self.n[i + N]
        self.Nup = sum(self.n[:N])
        self.Ndn = sum(self.n[N:])

    def quad(self, h, delta=None):
        """c^+ h c + 1/2 (c^+ Delta c^+T + h.c.)"""
        H = np.zeros((self.dim, self.dim), complex)
        for a in range(self.M):
            for b in range(self.M):
                if h[a, b] != 0:
                    H += h[a, b] * self.cd[a] @ self.c[b]
                if delta is not None and delta[a, b] != 0:
                    H += 0.5 * delta[a, b] * self.cd[a] @ self.cd[b]
                    H += 0.5 * np.conj(delta[a, b]) * self.c[b] @ self.c[a]
        return H

    def slater(self, phi):
        """The determinant of the orbitals phi (M, Ne)."""
        v = np.zeros(self.dim, complex)
        v[0] = 1.0
        for k in range(phi.shape[1]):
            v = sum(phi[a, k] * self.cd[a] for a in range(self.M)) @ v
        return v / np.linalg.norm(v)

    def ground_state(self, H, sector=None):
        """Lowest eigenvector of H, optionally within a sector given by a mask."""
        if sector is None:
            return np.linalg.eigh(H)[1][:, 0]
        idx = np.flatnonzero(sector)
        w, v = np.linalg.eigh(H[np.ix_(idx, idx)])
        out = np.zeros(self.dim, complex)
        out[idx] = v[:, 0]
        return out

    def sz_sector(self, twice_sz=0):
        return np.isclose(np.real(np.diag(self.Nup - self.Ndn)), twice_sz)

    def hs_factor(self, lam, s):
        """prod_j exp(lam_j s_j (n_up - n_dn)) / cosh(lam_j)^(n_up + n_dn)"""
        N = self.N
        d = np.zeros(self.dim)
        for j in range(N):
            d += lam[j] * s[j] * np.real(np.diag(self.n[j] - self.n[j + N]))
            d -= np.log(np.cosh(lam[j])) * np.real(np.diag(self.n[j] + self.n[j + N]))
        return np.exp(d)

    def kets(self, model, psi_mf):
        """The Fock vectors |phi(s)> for all fields of one side, (ncfg, dim), and
        the fields (ncfg, L, N)."""
        U = np.asarray(model.hubbard.U)
        h, t = (np.asarray(v) for v in model.steps())
        n = h.size
        # with the chemical potential of the model, if it has one
        hs, ds = model.projector_matrices()
        hs = np.asarray(hs).reshape(-1, self.M, self.M)
        ds = [None] * len(hs) if ds is None else np.asarray(ds).reshape(hs.shape)
        Hmf = [self.quad(hk, dk) for hk, dk in zip(hs, ds)]
        if model.projector_slices is None:
            Hmf = Hmf * (n + 1)
        # A[i] = exp(-t_{i+1} H_MF(alpha_{i+1}))
        A = [sla.expm(-ti * Hk) for ti, Hk in zip(t, Hmf)]
        lam = [np.arccosh(np.exp(hi * U / 2)) for hi in h]
        fields = all_fields(model.nlayers, self.N)
        out = []
        for s in fields:
            v = psi_mf
            layer = 0
            v = A[n] @ v
            for i in range(n - 1, -1, -1):
                v = A[i] @ (self.hs_factor(lam[i], s[layer]) * v)
                layer += 1
            out.append(v)
        return np.array(out), fields

    def exact(self, model, psi_mf):
        """All pairs x = (ket, bra): fields (npair, 2, L, N), W and local energy."""
        if model.nlayers * self.N > 8:
            raise ValueError("Too many auxiliary fields to enumerate all pairs.")
        kets, fields = self.kets(model, psi_mf)
        W = kets.conj() @ kets.T  # [bra, ket]
        Hk = kets.conj() @ self.H @ kets.T
        nc = len(fields)
        bra, ket = np.meshgrid(np.arange(nc), np.arange(nc), indexing="ij")
        x = np.stack([fields[ket.ravel()], fields[bra.ravel()]], axis=1)
        return x, W.ravel(), (Hk / W).ravel(), kets
