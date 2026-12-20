"""
Convergence and sign check of VAFQMC training logs.

Input, one file per run (globs allowed):
- a text table with a header line naming the columns, e.g. the train_log.txt of tau_point.py
  ("# step energy energy_error sign nparticles mu step_norm capped rejected");
- or a JSON file holding a list of per-step records, or a dict with such a list under "rows" (and optionally the
  sample number under "config"/"nsamples").
Required columns: the energy (--energy, default "energy") and the sign (--sign, default "sign"). Optional:
"rejected" and "capped" (0/1). Energies are taken as logged (per site in tau_point.py).

Usage:
    python check_training.py "runs/*/train_log.txt" [--block 100] [--tol 5e-5] [--n0 16384 --nsamples 16384]

Per run it prints
- the sign at step 0, over the first 10 and the last 100 accepted steps, (s_0 / s_end)^2, and Ns <S>^2 / n0 (Ns: number of samples);
- block means of the energy relative to the last block (blocks aligned to the end of the run), in units of 1e-5;
- the tail drift E(last 200) - E(previous 200) with its error and significance (negative: still descending);
- the relaxation time T of E = Einf + A exp(-step / T) fitted to 50-step block means (first block skipped) and the
  remaining gain E(last 100) - Einf, when the fit determines T (scipy needed);
- a verdict: CONVERGED (|drift| < 2 sigma and < tol), DESCENDING (drift < -2 sigma), or NOISY (anything else).
"""

import argparse
import glob
import json
import os

import numpy as np


def load(f, ekey, skey):
    """Return (energy, sign, rejected, capped, nsamples) arrays of all logged steps."""
    if f.endswith(".json"):
        t = json.load(open(f))
        rows = t["rows"] if isinstance(t, dict) else t
        ns = t.get("config", t).get("nsamples") if isinstance(t, dict) else None
        col = lambda k, d=0.0: np.array([float(r.get(k, d)) for r in rows])
        return col(ekey, np.nan), col(skey, np.nan), col("rejected"), col("capped"), ns
    with open(f) as fh:
        head = fh.readline().lstrip("#").split()
    d = np.loadtxt(f, ndmin=2)
    col = lambda k: d[:, head.index(k)] if k in head else np.zeros(len(d))
    if ekey not in head or skey not in head:
        raise KeyError(f"columns {ekey!r} and {skey!r} needed, header has {head}")
    return col(ekey), col(skey), col("rejected"), col("capped"), None


def relax_time(e, B=50):
    """Einf + A exp(-x / T) fitted to B-step block means (first block skipped); None if T is not determined."""
    try:
        from scipy.optimize import curve_fit
    except ImportError:
        return None
    n = len(e) // B
    if n < 5:
        return None
    eb = e[: n * B].reshape(n, B)
    m, se = eb.mean(1)[1:], eb.std(1, ddof=1)[1:] / np.sqrt(B)
    x = ((np.arange(n) + 0.5) * B)[1:]
    f = lambda x, Ei, A, T: Ei + A * np.exp(-x / T)
    try:
        par, cov = curve_fit(f, x, m, p0=[m[-1], m[0] - m[-1], 200], sigma=se, maxfev=20000,
                             bounds=([-np.inf, -np.inf, 5], [np.inf, np.inf, 1e5]))
    except Exception:
        return None
    T, dT = par[2], np.sqrt(cov[2, 2])
    if not np.isfinite(dT) or T > 3 * len(e) or dT > T:
        return None  # a linear drift or noise
    return T, par[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--energy", default="energy", help="energy column / key")
    p.add_argument("--sign", default="sign", help="sign column / key")
    p.add_argument("--block", type=int, default=100)
    p.add_argument("--tol", type=float, default=5e-5, help="largest tail drift of a converged run, in log units")
    p.add_argument("--n0", type=float, default=16384, help="target Ns <S>^2")
    p.add_argument("--nsamples", type=int, default=0, help="samples of the runs (if the log doesn't hold it)")
    p.add_argument("--min-steps", type=int, default=200)
    a = p.parse_args()

    files = sorted(set(f for g in a.files for f in glob.glob(g)))
    if not files:
        raise SystemExit("no file matched")
    for f in files:
        try:
            e, s, rej, cap, ns = load(f, a.energy, a.sign)
        except Exception as err:
            print(f"{f}: {err}")
            continue
        ns = a.nsamples or ns
        ok = (rej == 0) & np.isfinite(e)
        nrej, ncap = int((rej != 0).sum()), int((cap != 0).sum())
        e, s = e[ok], s[ok]
        if len(e) < a.min_steps:
            print(f"{f}: only {len(e)} accepted steps, skipped")
            continue
        s0, s10, send = s[0], s[:10].mean(), s[-100:].mean()
        B = a.block
        nb = len(e) // B
        eb = e[len(e) - nb * B:].reshape(nb, B).mean(1)
        if len(e) >= 400:
            x, y = e[-200:], e[-400:-200]
        else:
            x, y = e[len(e) // 2:], e[: len(e) // 2]
        d = x.mean() - y.mean()
        dse = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
        z = d / dse
        verdict = "CONVERGED" if abs(z) < 2 and abs(d) < a.tol else ("DESCENDING" if z < -2 else "NOISY")
        rt = relax_time(e)

        print(f"== {f}  ({len(e)} accepted steps, {nrej} rejected, {ncap} capped)")
        line = (f"   sign: step0 {s0:.3f}, first10 {s10:.3f}, last100 {send:.3f}; (s_0 / s_end)^2 = "
                f"{(s0 / send) ** 2:.2f}")
        if ns and a.n0:
            line += f"; Ns<S>^2/n0 = {ns * send ** 2 / a.n0:.2f}"
        print(line)
        print(f"   E last100 {e[-100:].mean():.6f}; {B}-step blocks - last [1e-5]: "
              + " ".join(f"{(v - eb[-1]) * 1e5:+.0f}" for v in eb))
        tail = f"   tail drift {d * 1e5:+.1f}({dse * 1e5:.1f})e-5 = {z:+.1f} sigma"
        if rt:
            tail += f"; relaxation time {rt[0]:.0f} steps, remaining gain {(e[-100:].mean() - rt[1]) * 1e5:+.1f}e-5"
        print(tail + f"  -> {verdict}")


if __name__ == "__main__":
    main()
