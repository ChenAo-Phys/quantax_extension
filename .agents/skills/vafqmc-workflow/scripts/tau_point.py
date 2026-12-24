"""
One point (n slices of length h per side, tau = 2 n h) of a VAFQMC tau series with quantax_extension.vafqmc:
SR training, parameter averaging, and a measurement with fixed parameters. Template: adapt `build_model`,
`build_observables` (and the lattice / Hamiltonian block) to the target system. Single process (all local devices);
for several processes add `jax.distributed.initialize` and gather the sample-sharded arrays before the numpy
reductions.

Modes (see SKILL.md):
  initial sign   --measure-only --nmeas 20                    (untrained state at this n, h)
  shared         --niter 500 --cap 0.3                        (shared projector from the mean-field start)
  per slice      --per-slice-params <names> --load-shared <shared>/params_avg.eqx --cap 0.5 --niter 500
  stretched h    --measure-only --load <run>/params_avg.eqx --h <h*> [--per-slice-params <names>]

Outputs in --out: train_log.txt (one row per SR step, read by check_training.py), checkpoint.eqx + hist.npz (a rerun
resumes the training, also with another --nsamples), params_avg.eqx, measure.json.

Energies are per site. With a chemical potential (bcs), E = <H - mu N> + mu Ne, and mu is fed back every step so that
<N> = Ne; the averaged parameters get the mu averaged over the same steps, and mu is re-tuned at fixed parameters
before the measurement.

The measurement evaluates the energy, the particle number, the local estimator of H^2 and every operator of
`build_observables` from one propagation per sample (`AFState.measure(..., return_energy_squared=True,
operators=...)`). measure.json holds Var(H) per site (of H - mu N for bcs) and, under "obs", the order parameters of
`order_parameters`: the column profiles n_x*, ms_x* with cdw_amplitude and sdw_amplitude for a stripe; m_s and Phi_d
for bcs.
"""

import argparse
import json
import os
import time

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
g = p.add_argument_group("system")
g.add_argument("--L", type=int, default=16)
g.add_argument("--Ly", type=int, default=0, help="0: L")
g.add_argument("--U", type=float, default=8.0)
g.add_argument("--tp", type=float, default=0.0, help="next-nearest-neighbour hopping t' of H")
g.add_argument("--doping", type=float, default=0.125)
g.add_argument("--nt", type=int, default=0, help="N_T x N_T twist mesh, theta_i = -1/2 + (i - 1/2) / N_T (0: no twist)")
g = p.add_argument_group("trial state")
g.add_argument("--state", choices=("stripe", "bcs"), default="stripe")
g.add_argument("--W", type=int, default=8, help="stripe period (charge W, spin 2W)")
g.add_argument("--af0", type=float, default=0.4, help="initial AF amplitude of the stripe reference")
g.add_argument("--dw0", type=float, default=0.1, help="initial d-wave pairing of the bcs reference")
g.add_argument("--tp0", type=float, default=0.0, help="initial t' of the bcs reference, a shift of the bare t' (--tp)")
g.add_argument("--mu", type=float, default=1.78, help="initial input mu of H - mu N (bcs)")
g.add_argument("--mu-ref", type=float, default=-0.35, help="total chemical potential of the bcs reference")
g = p.add_argument_group("slices")
g.add_argument("--n", type=int, default=5, help="slices per side")
g.add_argument("--h", type=float, default=0.1, help="slice length; tau = 2 n h")
g.add_argument("--per-slice-params", default="",
               help="comma-separated projector terms with parameters per one-body factor, e.g. af,t_0,t_1,tprime; "
                    "the other terms are shared (empty: all shared)")
g.add_argument("--load-shared", default="", help="params of a shared run: warm start of a per-slice run")
g.add_argument("--load", default="", help="params of a run with the same layout (any h)")
g = p.add_argument_group("training")
g.add_argument("--nsamples", type=int, default=16384)
g.add_argument("--niter", type=int, default=500)
g.add_argument("--navg", type=int, default=50, help="average the parameters (and mu) over the last NAVG accepted steps")
g.add_argument("--lr", type=float, default=0.01)
g.add_argument("--rshift", type=float, default=0.01)
g.add_argument("--cap", type=float, default=0.0, help="trust region on |lr * step| (0: off)")
g.add_argument("--de-factor", type=float, default=5.0, help="skip a step whose energy error exceeds this x the median")
g.add_argument("--gap-floor", type=float, default=0.0, help="revert a step that closes the reference gap below this")
g.add_argument("--mu-gain", type=float, default=0.5, help="per-step mu feedback dmu = gain (Ne - <N>) / Nsite (bcs)")
g.add_argument("--mu-clip", type=float, default=0.01)
g.add_argument("--ckpt-every", type=int, default=25)
g = p.add_argument_group("measurement")
g.add_argument("--measure-only", action="store_true")
g.add_argument("--nmeas", type=int, default=1000)
g.add_argument("--therm", type=int, default=30)
g.add_argument("--mu-tune", type=int, default=5, help="secant rounds on mu at fixed parameters (bcs; 0: off)")
g.add_argument("--mu-tune-sweeps", type=int, default=60)
g.add_argument("--mu-tol", type=float, default=0.15)
g.add_argument("--chi", type=float, default=65.0, help="initial dN/dmu at fixed parameters")
g = p.add_argument_group("other")
g.add_argument("--max-parallel", default="512,64", help="forward,backward chunk per device")
g.add_argument("--delay", type=int, default=32)
g.add_argument("--seed", type=int, default=42)
g.add_argument("--out", default=".")
a = p.parse_args()

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import quantax as qtx

qtx.set_default_dtype(jnp.float64)
from quantax_extension import vafqmc as vaq

T0 = time.time()


def log(*s):
    print(f"[{time.time() - T0:8.1f}s]", *s, flush=True)


os.makedirs(a.out, exist_ok=True)
path = lambda f: os.path.join(a.out, f)

# ---------------------------------------------------------------- lattice, Hamiltonian, twists
LY = a.Ly or a.L
NS = a.L * LY
NE = int(round(NS * (1 - a.doping)))
assert NE % 2 == 0, "an S_z = 0 sector needs an even electron number"
BCS = a.state == "bcs"
qtx.sites.Grid([a.L, LY], particle_type="spinful_fermion", Nparticles=None if BCS else (NE // 2, NE // 2))
qtx.set_random_seed(a.seed)
if a.tp == 0:
    H = qtx.operator.Hubbard(a.U)
else:  # the keyword of the bond shells is `neighbor` (quantax 0.4.0: `n_neighbor`)
    kw = "neighbor" if "neighbor" in qtx.operator.Hubbard.__code__.co_varnames else "n_neighbor"
    H = qtx.operator.Hubbard(a.U, t=[1.0, a.tp], **{kw: [1, 2]})
if a.nt > 0:
    th = -np.pi + 2 * np.pi * (np.arange(a.nt) + 0.5) / a.nt
    TWIST = np.array([(x, y) for x in th for y in th])
else:
    TWIST = None
NTW = 1 if TWIST is None else len(TWIST)
NPER = a.nsamples // NTW
assert NPER * NTW == a.nsamples and NPER >= 2, "nsamples must be a multiple of the number of twists (>= 2 each)"


PER_SLICE = tuple(v for v in a.per_slice_params.split(",") if v)


def build_model(per_slice_params, h=a.h):
    """The ansatz. Adapt the reference and projector terms to the target state."""
    if BCS:  # uniform d-wave BCS, grand canonical: mu is an input of the model, not a parameter
        ref = vaq.uniform_terms(mu=a.mu_ref - a.mu, tprime=a.tp0, dwave=a.dw0)
        proj = [vaq.hopping(0.0, 1, name="t")] + vaq.uniform_terms(mu=0.0, tprime=0.0, dwave=0.0)
        kw = dict(mu=a.mu)
    else:  # Sorella's stripe (Eq. 19) with t'(r_x) (default of stripe_terms), bond-centred domain walls
        ref = vaq.stripe_terms(a.W, af=a.af0 * np.sin(np.pi * (np.arange(a.W) + 0.5) / a.W))
        proj = vaq.stripe_terms(a.W)
        kw = {}
    if TWIST is not None:
        kw["twist"] = TWIST
    return vaq.VAFQMC(H, 2 * a.n * h, reference=ref, projector=proj, nslices=a.n, trotter="fixed",
                      per_slice_params=per_slice_params, **kw)


def opsum(ops):
    out = None
    for op in ops:
        out = op if out is None else out + op
    return out


def build_observables():
    """The operators measured with the energy, {name: quantax Operator}: the order parameters of the competing state
    (SKILL.md, step 5). All come from one propagation per sample, so each costs only its Wick contractions. Adapt to
    the study, together with `order_parameters`. The bond pairs are measured without the phases of the twist, which
    `order_parameters` puts on twist by twist."""
    from quantax.operator import annihilate_d, annihilate_u, number_d, number_u

    xy = np.rint(np.asarray(qtx.get_sites().coord)).astype(int)  # site i at (x, y)
    stag = (-1.0) ** xy.sum(1)
    ops = {"double_occupancy": (1 / NS) * opsum(number_u(i) @ number_d(i) for i in range(NS))}
    if BCS:  # uniform order: antiferromagnet (m_s) and d-wave superconductor (Phi_d from the bond pairs)
        ops["m_s"] = (1 / (2 * NS)) * opsum(stag[i] * (number_u(i) - number_d(i)) for i in range(NS))
        site = {(x, y): i for i, (x, y) in enumerate(xy)}
        for axis, (dx, dy) in (("x", (1, 0)), ("y", (0, 1))):
            nb = [site[((x + dx) % a.L, (y + dy) % LY)] for x, y in xy]
            ops[f"pair_{axis}_ud"] = opsum(annihilate_u(i) @ annihilate_d(nb[i]) for i in range(NS))
            ops[f"pair_{axis}_du"] = opsum(annihilate_d(i) @ annihilate_u(nb[i]) for i in range(NS))
    else:  # stripe: charge density (CDW) and staggered spin density (SDW) of every column
        for x in range(a.L):
            col = np.nonzero(xy[:, 0] == x)[0]
            ops[f"n_x{x}"] = (1 / LY) * opsum(number_u(i) + number_d(i) for i in col)
            ops[f"ms_x{x}"] = (1 / (2 * LY)) * opsum(stag[i] * (number_u(i) - number_d(i)) for i in col)
    return ops


def order_parameters(P):
    """The reported observables from the estimates of every twist, P[name] of shape (NTW,), complex. An observable is
    averaged over the twists; the order parameters are those of SKILL.md, step 5."""
    out = {k: float(np.mean(v.real)) for k, v in P.items() if not k.startswith("pair_")}
    if BCS:  # Phi_d = (1/2 Ns) sum_r [B(r, r+x) - B(r, r+y)], B(i, j) = (p_ij^* c_iu c_jd - p_ij c_id c_ju) / sqrt2:
        # the annihilated pairs carry the conjugate of the twist phase p_ij of the pairs c_iu^+ c_jd^+ (twist_phases)
        th = np.zeros((NTW, 2)) if TWIST is None else TWIST
        px, py = np.exp(1j * th[:, 0] / a.L), np.exp(1j * th[:, 1] / LY)  # twist phase of a bond along x, y
        phi = (px.conj() * P["pair_x_ud"] - px * P["pair_x_du"] - py.conj() * P["pair_y_ud"] + py * P["pair_y_du"])
        phi = phi / (2 * np.sqrt(2) * NS)
        out.update(Phi_d=float(np.mean(phi.real)), Phi_d_imag=float(np.mean(phi.imag)))
    else:  # amplitudes of the twist-averaged profiles: charge period W, spin period 2W
        x = np.arange(a.L)
        n = np.array([out[f"n_x{i}"] for i in x])
        m = np.array([out[f"ms_x{i}"] for i in x])
        out.update(cdw_amplitude=float(2 * abs(np.mean(n * np.exp(2j * np.pi * x / a.W)))),
                   sdw_amplitude=float(2 * abs(np.mean(m * np.exp(1j * np.pi * x / a.W)))))
    return out


# ---------------------------------------------------------------- state
maxpar = tuple(int(v) for v in a.max_parallel.split(","))
model = build_model(PER_SLICE)
resume = not a.measure_only and os.path.exists(path("checkpoint.eqx"))
if a.load_shared and not resume:
    # per-slice ansatz from a shared run: the per-slice terms start from the shared values in every factor
    assert PER_SLICE and not a.load, "--load-shared needs --per-slice-params and no --load"
    sh = vaq.AFState(build_model(()), param_file=a.load_shared).model
    model = model.with_projector_alpha(sh.projector.alpha)
    model = eqx.tree_at(lambda m: (m.reference.alpha, m.trotter), model, (sh.reference.alpha, sh.trotter))
    if BCS:
        model = eqx.tree_at(lambda m: m.mu, model, sh.mu)
    log("per-slice parameters from", a.load_shared)
state = vaq.AFState(model, max_parallel=maxpar,
                    param_file=path("checkpoint.eqx") if resume else (a.load or None))
gap = float(state.reference_gap())
log(f"tau {2 * a.n * a.h:g} = 2 x {a.n} x {a.h:g}, {state.nparams} parameters, "
    + (f"{NTW} twists, " if TWIST is not None else "")
    + f"reference gap {gap:.4f}" + (f", mu {state.mu:.5f}" if BCS else ""))
if not gap > 0:
    raise SystemExit("the reference state is not gapped (open shell): change the trial state")

# ---------------------------------------------------------------- training
COLS = "step energy energy_error sign nparticles mu step_norm capped rejected"
rows = np.loadtxt(path("train_log.txt"), ndmin=2).tolist() if resume else []
hist, muhist = [], []
if resume and os.path.exists(path("hist.npz")):
    _h = np.load(path("hist.npz"))
    hist, muhist = list(_h["hist"])[-a.navg:], list(_h["muhist"])[-a.navg:]
if resume:
    log(f"resumed at step {len(rows)}")
sampler = None
if not a.measure_only and len(rows) < a.niter:
    sampler = vaq.AFSampler(state, a.nsamples, thermal_sweeps=a.therm, delay=a.delay)
    opt = vaq.SR(state, rshift=a.rshift)
    errs = [r[2] for r in rows if not r[8]]
    fh = open(path("train_log.txt"), "a")
    if not rows:
        fh.write(f"# {COLS}\n")
    for it in range(len(rows), a.niter):
        step = np.asarray(opt.get_step(sampler.sweep()))
        mu = state.mu if BCS else 0.0
        e = (opt.energy + mu * NE) / NS  # first-order Legendre correction of <H - mu N>
        de, s = opt.energy_error / NS, opt.sign
        nb = opt.particle_number if BCS else NE
        lrstep = a.lr * step
        norm = float(np.linalg.norm(lrstep))
        rejected = not np.all(np.isfinite(lrstep)) or not np.isfinite(de) or (
            len(errs) >= 2 and de > a.de_factor * np.median(errs[-50:]))
        capped = False
        if not rejected:
            if a.cap > 0 and norm > a.cap:
                lrstep, capped = lrstep * (a.cap / norm), True
            old = state.get_params_flatten()
            state.update(lrstep)
            gap = float(state.reference_gap())
            if not gap > a.gap_floor:
                state.set_params_flatten(old)
                rejected = True
        if BCS and a.mu_gain > 0 and np.isfinite(nb):
            state.mu = state.mu + float(np.clip(a.mu_gain * (NE - nb) / NS, -a.mu_clip, a.mu_clip))
        if not rejected:
            errs.append(de)
            hist = (hist + [np.asarray(state.get_params_flatten())])[-a.navg:]
            muhist = (muhist + [state.mu if BCS else 0.0])[-a.navg:]
        row = [it, e, de, s, nb, mu, norm, int(capped), int(rejected)]
        rows.append(row)
        fh.write(" ".join(f"{v:.10g}" for v in row) + "\n")
        fh.flush()
        log(f"step {it:4d}  E/N {e:.6f} +- {de:.6f}  sign {s:.4f}" + (f"  N {nb:.2f}  mu {mu:.5f}" if BCS else "")
            + f"  |step| {norm:.3f}" + ("  capped" if capped else "") + ("  REJECTED" if rejected else ""))
        if (it + 1) % a.ckpt_every == 0 or it + 1 == a.niter:
            state.save(path("checkpoint.eqx"))
            np.savez(path("hist.npz"), hist=np.asarray(hist), muhist=np.asarray(muhist))
    fh.close()

if not a.measure_only:
    if hist:
        state.set_params_flatten(jnp.mean(jnp.stack([jnp.asarray(x) for x in hist]), axis=0))
        if BCS:
            state.mu = float(np.mean(muhist))
        log(f"parameters averaged over the last {len(hist)} accepted steps")
    state.save(path("params_avg.eqx"))
if a.nmeas <= 0:
    raise SystemExit(0)

# ---------------------------------------------------------------- measurement with fixed parameters
G = min(32, NPER)
GROUP = (np.arange(a.nsamples) % NPER) % G  # jackknife groups of chains, every group holds chains of every twist


def twist_avg(num, den):
    """Average over the twists of the ratio estimates of the twists (one ratio without twists)."""
    return float(np.mean(num.reshape(NTW, NPER).sum(1) / den.reshape(NTW, NPER).sum(1)))


def jackknife(f, *arr):
    """f(*arr), a dict of floats, with its jackknife errors over the groups of chains."""
    full = f(*arr)
    reps = [f(*[x * (GROUP != k).reshape(-1, *[1] * (x.ndim - 1)) for x in arr]) for k in range(G)]
    err = {key: float(np.sqrt((G - 1) * np.mean((np.array([r[key] for r in reps]) - np.mean([r[key] for r in reps])) ** 2)))
           for key in full}
    return full, err


OBS = build_observables()
OPS = list(OBS.values())


def sums(nsweeps):
    """Per-chain sums over sweeps of Re S, Re(S e), Re(S n), Re(S h2) and S o_k, all from one measurement per sweep:
    the chains are independent, the sweeps are not. h2 is the local estimator of H^2 (of H - mu N for bcs)."""
    den, num, nnum, e2num = (np.zeros(a.nsamples) for _ in range(4))
    onum = np.zeros((a.nsamples, len(OPS)), complex)
    for _ in range(nsweeps):
        out = state.measure(sampler.sweep().fields, return_number=True, return_energy_squared=True, operators=OPS)
        S, _, el, nl, e2, *ol = (np.asarray(v) for v in out)
        den += np.real(S)
        num += np.real(S * el)
        nnum += np.real(S * nl)
        e2num += np.real(S * e2)
        if OPS:
            onum += S[:, None] * ol[0]
    return den, num, nnum, e2num, onum


def estimate(den, num, nnum, e2num, onum):
    """One ratio per twist, averaged over the twists: E, Var(H) = <H^2> - <H>^2 and the observables."""
    d = den.reshape(NTW, NPER).sum(1)
    per_twist = lambda v: v.reshape(NTW, NPER, *v.shape[1:]).sum(1) / d.reshape(-1, *[1] * (v.ndim - 1))
    e, e2, o = per_twist(num), per_twist(e2num), per_twist(onum)
    out = dict(E=float(np.mean(e)), var=float(np.mean(e2 - e**2)), N=float(np.mean(per_twist(nnum))))
    out.update(order_parameters({name: o[:, k] for k, name in enumerate(OBS)}))
    return out


if sampler is None:
    sampler = vaq.AFSampler(state, a.nsamples, thermal_sweeps=a.therm, delay=a.delay)
else:
    sampler.sweep(20)  # relax the chains to the averaged parameters
if BCS and a.mu_tune > 0:  # secant on mu at fixed parameters: <N> drifts with tau
    chi, prev = a.chi, None
    for r in range(a.mu_tune):
        den, _, nnum, _, _ = sums(a.mu_tune_sweeps)
        N = twist_avg(nnum, den)
        log(f"mu tune round {r}: mu {state.mu:.5f}  <N> {N:.3f}")
        if abs(N - NE) < a.mu_tol:
            break
        if prev is not None and abs(N - prev[1]) > 0.05 and state.mu != prev[0]:
            chi = max((N - prev[1]) / (state.mu - prev[0]), 1.0)
        prev = (state.mu, N)
        state.mu = state.mu + float(np.clip((NE - N) / chi, -0.1, 0.1))
        sampler.sweep(5)
t1 = time.time()
den, num, nnum, e2num, onum = sums(a.nmeas)
est, err = jackknife(estimate, den, num, nnum, e2num, onum)
E = est["E"]
res = dict(tau=2 * a.n * a.h, n=a.n, h=a.h, per_slice_params=list(PER_SLICE), ntwist=NTW, nsamples=a.nsamples, nsweeps=a.nmeas,
           seconds=time.time() - t1, acceptance=sampler.acceptance,
           sign=float(den.sum() / (a.nsamples * a.nmeas)),
           sign_min_twist=float((den.reshape(NTW, NPER).sum(1) / (NPER * a.nmeas)).min()))
if BCS:
    N = est["N"]
    res.update(mu=state.mu, N=N, N_err=err["N"], E_per_site=(E + state.mu * NE) / NS, H_per_site=(E + state.mu * N) / NS)
else:
    res.update(E_per_site=E / NS)
res["err_per_site"] = err["E"] / NS
res["E_pooled_per_site"] = (num.sum() / den.sum() + (state.mu * NE if BCS else 0.0)) / NS  # common-sign ratio
res["var_per_site"], res["var_err_per_site"] = est["var"] / NS, err["var"] / NS  # Var(H - mu N) for bcs
res["obs"] = {k: dict(value=v, err=err[k]) for k, v in est.items() if k not in ("E", "var", "N")}
with open(path("measure.json"), "w") as f:
    json.dump(res, f, indent=1)
log(f"E/N {res['E_per_site']:.6f}({res['err_per_site'] * 1e6:.0f}e-6)  sign {res['sign']:.4f}"
    + (f" (worst twist {res['sign_min_twist']:.4f})" if TWIST is not None else "")
    + (f"  <N> {res['N']:.3f}  mu {state.mu:.5f}" if BCS else "")
    + f"  Var(H)/N {res['var_per_site']:.5f}({res['var_err_per_site'] * 1e5:.0f}e-5)")
for name, o in res["obs"].items():
    if not name.startswith(("n_x", "ms_x")):
        log(f"{name} {o['value']:.6f} +- {o['err']:.6f}")
