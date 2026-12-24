"""
Zero-T_eff extrapolation of a VAFQMC tau series with the shifted power law

    E(tau) = E0 + a / (tau + tau0)^p,    a > 0,  tau0 >= -h,

and the statistical error of E0 from the profile likelihood (all three parameters free).

p = 2: the Fermi-surface term, leading for a doped system in any dimension (default).
p = 3: 2D Goldstone modes, the leading term at half filling (charge gap).
tau0 is the extrapolation length of the mean-field reference. At fixed (tau0, p) the model is linear in (E0, a), so
chi^2 is scanned on a tau0 grid and the rest is exact. The statistical error is the half width of the E0 range of all
(E0, a, tau0 >= -h) with chi^2 <= chi^2_min + s^2, s^2 = max(1, chi^2_min / dof). The error at a fixed tau0 is
several times smaller, because E0 and tau0 are nearly degenerate: don't quote it.

Lower bound tau0 >= -h (--h, required for a profile), with h the slice length of the series (h* for stretched
measurements). With equal steps h, the factor next to the reference is the one-body half step exp(-h H_MF / 2), in the
ket and in the bra. The reference with these two half steps is still a Gaussian state, at nominal tau = h, and the
projection counts from that state. The script marks when the tau0 interval of the profile reaches the bound: then the
bound cuts the error of E0 (and moves E0 if the best tau0 sits on it).

For comparison only (never as an error bar), the paper's truncated forms E0 + a T^(D+1) + b T^(D+2), T = 1/tau,
D = 1 and 2, and the shifted form with p = 3 are fitted too.

Other observables O(tau) of the same states: O0 + b / (tau + tau0) (--p 1) with b of either sign (--any-sign) and
tau0 taken from the energy fit: --tau0 X fixes it, --tau0 LO HI profiles it over the energy's tau0 interval (printed by
the energy fit). The leading term is linear in T = 1/tau (2D Goldstone modes: the paper's Eq. A21; Fermi surface:
int dxi exp(-|xi| tau) ~ T); the shift adds -b tau0 T^2. The paper's linear fit O0 + b T (tau0 = 0) is printed for
comparison. In a free-fermion known-answer test both under-extrapolate (linear more), so their spread is no error bar.

Small-tau outliers: the script prints the pull (data - fit) / error of every point, and the pull of the smallest-tau
point against the fit of the other points (with that fit's band). If it is clearly off, drop it with --min-tau and
refit.

Usage:
    python teff_fit.py points.txt --h H [--p 2] [--min-tau X] [--plot extrap.pdf]  # energy, H = h* of the series
    python teff_fit.py obs.txt --p 1 --any-sign --tau0 LO HI [--min-tau X]        # other observable
points.txt: columns tau, value, error, '#' comments allowed.
Also importable: fit(tau, e, de, p, tau0_grid, positive), make_tau0_grid(h), curve(res, tau), band(res, tau),
report(...).
"""

import argparse

import numpy as np

TAU0_MAX = 3.0


def make_tau0_grid(h, tau0_max=TAU0_MAX, step=1e-3):
    """The tau0 grid of the profile, from the lower bound -h (h = h* of the series, see the module docstring) to
    tau0_max."""
    return np.linspace(-h, tau0_max, int(round((tau0_max + h) / step)) + 1)


def linfit(tau, e, de, tau0, p):
    """Weighted least squares for (E0, a) at fixed tau0 and p; returns params, covariance, chi2."""
    A = np.stack([np.ones_like(tau), (tau + tau0) ** -p], axis=1) / de[:, None]
    cov = np.linalg.inv(A.T @ A)
    c = cov @ A.T @ (e / de)
    return c, cov, float(np.sum((A @ c - e / de) ** 2))


def fit(tau, e, de, p, tau0_grid, positive=True):
    """Best fit over the tau0 grid and the profile-likelihood interval [lo, hi] of E0; stat = (hi - lo) / 2.
    positive: require a > 0 (the energy decreases with tau); False for other observables."""
    tau, e, de = (np.asarray(x, float) for x in (tau, e, de))
    tau0_grid = np.atleast_1d(np.asarray(tau0_grid, float))
    if np.min(tau) + np.min(tau0_grid) <= 0:
        raise ValueError(f"tau + tau0 must stay positive: tau0 >= {np.min(tau0_grid):g} reaches the point at "
                         f"tau = {np.min(tau):g}")
    scan = []
    for t0 in tau0_grid:
        c, cov, chi2 = linfit(tau, e, de, t0, p)
        if c[1] > 0 or not positive:
            scan.append((t0, c, cov, chi2))
    if not scan:
        raise ValueError("no fit with a > 0: the points do not decrease with tau")
    t0, c, cov, chi2 = min(scan, key=lambda r: r[3])
    dof = len(tau) - (3 if len(tau0_grid) > 1 else 2)
    s2 = max(1.0, chi2 / dof) if dof > 0 else 1.0
    lo, hi, t0lo, t0hi = np.inf, -np.inf, np.inf, -np.inf
    for t0_, c_, cov_, chi2_ in scan:
        left = s2 - (chi2_ - chi2)
        if left > 0:
            w = np.sqrt(left * cov_[0, 0])
            lo, hi = min(lo, c_[0] - w), max(hi, c_[0] + w)
            t0lo, t0hi = min(t0lo, t0_), max(t0hi, t0_)
    return dict(p=p, E0=c[0], a=c[1], tau0=t0, chi2=chi2, dof=dof, s2=s2, lo=lo, hi=hi, stat=0.5 * (hi - lo),
                tau0_range=(t0lo, t0hi), fixed_tau0=float(np.sqrt(cov[0, 0])),
                at_edge=bool(len(tau0_grid) > 1 and t0 >= tau0_grid[-1]),
                at_bound=bool(len(tau0_grid) > 1 and t0lo <= tau0_grid[0]), scan=scan)


def curve(res, tau):
    return res["E0"] + res["a"] * (np.asarray(tau, float) + res["tau0"]) ** -res["p"]


def band(res, tau):
    """Profile-likelihood band of the curve: all parameter sets with chi^2 <= chi^2_min + s^2."""
    tau = np.asarray(tau, float)
    lo, hi = np.full(tau.shape, np.inf), np.full(tau.shape, -np.inf)
    for t0, c, cov, chi2 in res["scan"]:
        left = res["s2"] - (chi2 - res["chi2"])
        if left <= 0:
            continue
        x = (tau + t0) ** -res["p"]
        f = c[0] + c[1] * x
        w = np.sqrt(left * (cov[0, 0] + 2 * cov[0, 1] * x + cov[1, 1] * x**2))
        lo, hi = np.minimum(lo, f - w), np.maximum(hi, f + w)
    return lo, hi


def report(tau, e, de, p, label, tau0_grid, positive=True):
    """Fit, print the extrapolated value with its statistical error, and return the `fit` dict."""
    r = fit(tau, e, de, p, tau0_grid, positive)
    u = 1e5
    print(f"[{label}] {len(tau)} points, tau {min(tau):g} .. {max(tau):g}")
    print(f"  p = {p:g}: value(tau -> inf) = {r['E0']:.6f}, a = {r['a']:.5g}, tau0 = {r['tau0']:.3f}, "
          f"chi2/dof = {r['chi2']:.2f}/{r['dof']}" + ("  (tau0 at the grid edge)" if r["at_edge"] else ""))
    pull = (np.asarray(e, float) - curve(r, tau)) / np.asarray(de, float)
    print("  pulls (data - fit) / error: " + "  ".join(f"tau {t:g}: {q:+.1f}" for t, q in zip(tau, pull)))
    if len(np.atleast_1d(tau0_grid)) > 1:
        print(f"  statistical error (profile over tau0 = {np.min(tau0_grid):g} .. {np.max(tau0_grid):g}, "
              f"s^2 = {r['s2']:.2f}): -{(r['E0'] - r['lo']) * u:.1f} / +{(r['hi'] - r['E0']) * u:.1f} e-5   "
              f"[at fixed tau0, not to be quoted: {r['fixed_tau0'] * u:.1f} e-5]")
        print(f"  tau0 interval of the profile: {r['tau0_range'][0]:.3f} .. {r['tau0_range'][1]:.3f}"
              + (f"  (reaches the lower bound {np.min(tau0_grid):g}, which cuts the error)" if r["at_bound"] else ""))
    else:
        print(f"  error at the fixed tau0 = {r['tau0']:g} (s^2 = {r['s2']:.2f}): {r['stat'] * u:.1f} e-5; it leaves out "
              "the uncertainty of tau0: prefer --tau0 LO HI")
    print(f"  => {r['E0']:.5f}({r['stat'] * u:.0f})")
    q = first_point_pull(tau, e, de, p, tau0_grid, positive)
    if q is not None:
        print(f"  smallest tau {min(tau):g} against the fit of the other points (with its band): pull {q:+.1f}")
    return r


def first_point_pull(tau, e, de, p, tau0_grid, positive):
    """Pull of the smallest-tau point against the fit of the other points, including the band of that fit."""
    tau, e, de = (np.asarray(x, float) for x in (tau, e, de))
    i = np.argsort(tau)
    tau, e, de = tau[i], e[i], de[i]
    if len(tau) - 1 < (3 if len(np.atleast_1d(tau0_grid)) > 1 else 2):
        return None
    try:
        r = fit(tau[1:], e[1:], de[1:], p, tau0_grid, positive)
    except ValueError:
        return None
    lo, hi = band(r, tau[:1])
    return float((e[0] - curve(r, tau[:1])[0]) / np.hypot(0.5 * (hi[0] - lo[0]), de[0]))


def truncated(tau, e, de, D):
    """E0 + a T^(D+1) + b T^(D+2), T = 1/tau: (E0, its error from the covariance, chi2, dof)."""
    T = 1.0 / np.asarray(tau, float)
    A = np.stack([np.ones_like(T), T ** (D + 1), T ** (D + 2)], axis=1) / de[:, None]
    cov = np.linalg.inv(A.T @ A)
    c = cov @ A.T @ (e / de)
    return c[0], float(np.sqrt(cov[0, 0])), float(np.sum((A @ c - e / de) ** 2)), len(T) - 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("points")
    ap.add_argument("--p", type=float, default=2.0)
    ap.add_argument("--min-tau", type=float, default=0.0, help="drop points below this tau")
    ap.add_argument("--tau0", type=float, nargs="+", default=None,
                    help="fix tau0 (one value) or profile it over [LO, HI] (two values), e.g. from the energy fit")
    ap.add_argument("--h", type=float, default=None,
                    help="slice length of the series (h* of the finals): the profile has tau0 >= -h; required "
                         "unless --tau0 is given")
    ap.add_argument("--any-sign", action="store_true", help="allow a < 0 (observables other than the energy)")
    ap.add_argument("--plot", default="")
    a = ap.parse_args()
    if a.tau0 is not None and a.h is not None:
        raise SystemExit("--tau0 sets the tau0 range itself: don't combine it with --h")
    if a.tau0 is None:
        if a.h is None:
            raise SystemExit("give --h, the h* of the series: the lower bound of tau0 is -h*")
        grid = make_tau0_grid(a.h)
    elif len(a.tau0) == 1:
        grid = np.array(a.tau0)
    else:
        grid = np.linspace(a.tau0[0], a.tau0[1], 301)
    tau, e, de = np.loadtxt(a.points, ndmin=2, usecols=(0, 1, 2)).T
    keep = tau >= a.min_tau
    tau, e, de = tau[keep], e[keep], de[keep]
    order = np.argsort(tau)
    tau, e, de = tau[order], e[order], de[order]
    observable = a.any_sign or a.tau0 is not None
    if len(tau) < (3 if observable and len(grid) == 1 else 4):
        raise SystemExit("too few points for the fit")
    r = report(tau, e, de, a.p, "observable" if observable else "energy", grid, not a.any_sign)
    if observable:
        rl = fit(tau, e, de, 1.0, np.array([0.0]), positive=False)
        print(f"comparison only (paper, linear in T_eff = 1/tau, tau0 = 0): value(tau -> inf) = {rl['E0']:.6f}"
              f"({rl['stat'] * 1e6:.0f}e-6), chi2/dof = {rl['chi2']:.2f}/{rl['dof']}")
        if a.plot:
            plot(a.plot, tau, e, de, r)
        return
    print("comparison only (a spread of forms is not an error bar):")
    other = 3.0 if a.p != 3 else 2.0
    r2 = fit(tau, e, de, other, grid)
    print(f"  shifted p = {other:g}: E0 = {r2['E0']:.6f}({r2['stat'] * 1e6:.0f}e-6), chi2/dof = {r2['chi2']:.2f}/{r2['dof']}")
    for D in (1, 2):
        E0, dE0, chi2, dof = truncated(tau, e, de, D)
        print(f"  E0 + a T^{D + 1} + b T^{D + 2}: E0 = {E0:.6f}({dE0 * 1e6:.0f}e-6), chi2/dof = {chi2:.2f}/{dof}")
    if a.plot:
        plot(a.plot, tau, e, de, r)


def plot(path, tau, e, de, r):
    import matplotlib.pyplot as plt

    x = np.linspace(0.0, 1.1 / tau.min(), 300)
    t = 1.0 / np.maximum(x, 1e-9)
    lo, hi = band(r, t)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.fill_between(x, lo, hi, alpha=0.3, lw=0)
    ax.plot(x, curve(r, t), "-", lw=1)
    ax.errorbar(1.0 / tau, e, de, fmt="o", ms=4)
    ax.errorbar([0], [r["E0"]], [r["stat"]], fmt="s", ms=5)
    ax.set_xlabel(r"$T_\mathrm{eff} = 1/\tau$")
    fig.tight_layout()
    fig.savefig(path)
    print("figure:", path)


if __name__ == "__main__":
    main()
