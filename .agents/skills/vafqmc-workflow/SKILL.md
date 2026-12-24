---
name: vafqmc-workflow
description: Systematic VAFQMC simulations with quantax_extension.vafqmc and their zero-T_eff extrapolation. Use when planning, running or analysing VAFQMC calculations of the Hubbard model.
---

# Overview

With `trotter="fixed"`, a `VAFQMC` ansatz applies $n$ interaction factors of length $h$ per side, so the total projection time is $\tau = 2 n h$. The average sign $\langle S \rangle$ of the weights falls exponentially in $\tau$ and in the system size. With $N_s$ samples (Markov chains), $N_s \langle S \rangle^2$ sets the quality of an SR step and of a measurement, not $N_s$ alone. $N_e$ is the number of electrons and $N_\mathrm{site}$ the number of sites.
Equations refer to the [VAFQMC paper](https://arxiv.org/abs/2101.07045).

Steps:

1. Check the trial state.
2. Choose $h$, $n$ and $N_s$.
3. Train with shared projectors.
4. Train with per-slice projectors.
5. Scan $h$ on the largest $n$ to find $h^*$, then measure at $h^*$.
6. Fit $E(\tau)$ and the other measured quantities.


The workflow does not depend on the boundary condition. Points that apply only to twist-averaged boundaries (a batch of twists: `twist=` of `VAFQMC`, `--nt` of `tau_point.py`) are marked **With twists**.

# Scripts

| script | purpose |
| --- | --- |
| [scripts/tau_point.py](scripts/tau_point.py) | One $(n, h)$ point: SR training with guards, parameter averaging and measurement. It covers the initial sign, shared training, the per-slice warm start and the stretched-$h$ measurement. It is a template: adapt `build_model` to the competing state that the user specified (step 1), and `build_observables` with `order_parameters` to the order of that state (step 5). |
| [scripts/check_training.py](scripts/check_training.py) | Sign and convergence check of training logs: block means, tail drift with its significance, relaxation time and a verdict. |
| [scripts/teff_fit.py](scripts/teff_fit.py) | $T_\mathrm{eff}$ extrapolation of the energy and of other observables, with the profile-likelihood error and an optional plot. |

Each script prints its options with `--help`. `tau_point.py` runs one process over all local devices. To run several processes, add `jax.distributed.initialize` and gather the sample-sharded arrays before the numpy reductions (see the hpc-usage skill of quantax).

# 1. Check the trial state

**The user specifies the competing states to study. Never search for them.**
- A competing state is a physical order: a stripe of a given period, a d-wave superconductor, an antiferromagnet, or a coexistence of them.
- Do not scan orders, stripe periods or pairing symmetries, and do not select a state by its energy. If the specification is missing or incomplete, ask the user before running anything.
- SR stays in the basin it starts in, so the competing state is physics input that decides the result.

Choose the backend and the mean-field terms, as described in the next section. Then check that the resulting trial state can be trained, above all that its shell is closed. When a check fails, report it to the user with the options listed below and wait for the decision. Do not change the competing state yourself.

## Backend and mean-field terms

The reference state is the ground state of $H_\mathrm{MF}(\alpha_0)$, and the one-body factors of the projector are $e^{-t_i H_\mathrm{MF}(\alpha)}$ (Eq. 2). Both are built from the same terms: the hoppings $t$ and $t'$, the chemical potential $\mu$, the antiferromagnetic field $\Delta_\mathrm{AF}$ and the d-wave pairing $\Delta_d$.

**Backend.** Take the cheapest backend that can represent the state. `backend=None`, the default of `VAFQMC`, does this.

| backend | state | particle number | rough cost per SR step |
| --- | --- | --- | --- |
| `det`, lattice with `Nparticles=(N_up, N_dn)` | no pairing, $S_z$ conserved | fixed | 1x |
| `det`, lattice with the total `Nparticles` | no pairing, spin mixing (e.g. a spiral) | fixed | 4x |
| `bcs`, lattice without `Nparticles` | singlet pairing, $S_z$ conserved | grand canonical | 4x |
| `hfb`, lattice without `Nparticles` | pairing with spin mixing | grand canonical | 25x, and the most memory per chain |

**Terms.** `tau_point.py` implements the first two rows.

| competing state | backend | reference $H_\mathrm{MF}(\alpha_0)$ | projector $H_\mathrm{MF}(\alpha)$ | source |
| --- | --- | --- | --- | --- |
| stripe of charge period $W$ | `det` | $t_x$, $t_y$, $t'$, $\Delta_\mathrm{AF}$ and $\mu$, each a function of $r_x$ with period $W$ (`stripe_terms(W)`) | the same form | Eq. (19) with $t'$ added |
| uniform d-wave superconductor | `bcs` | $t'$, $\mu$, $\Delta_d$ | $t$, $t'$, $\mu$, $\Delta_d$ | Eq. (21) |
| uniform antiferromagnet | `det` | $t'$, $\Delta_\mathrm{AF}$ | $t$, $t'$, $\Delta_\mathrm{AF}$ |  |
| antiferromagnet with d-wave pairing | `bcs` | $t'$, $\mu$, $\Delta_\mathrm{AF}$, $\Delta_d$ | $t$, $t'$, $\mu$, $\Delta_\mathrm{AF}$, $\Delta_d$ | Eq. (21) |
| stripe with d-wave pairing | `bcs` | $t_x$, $t_y$, $t'$, $\Delta_\mathrm{AF}$, $\mu$ and $\Delta_d$, each a function of $r_x$ with period $W$ | the same form | Eq. (19) with $t'$ and $\Delta_d$ added |

- **$t$.** It sets the energy scale of $H_\mathrm{MF}(\alpha_0)$, so a uniform reference state has no $t$ parameter. The projector has one (`hopping(0.0, 1, name="t")`, a shift of the bare $t$): it sets the ratio of the kinetic part to the interaction in the projector. A stripe has $t_x(r_x)$ and $t_y(r_x)$ in the reference and in the projector (`stripe_terms(W)`, names `t_0` and `t_1`).
  - Only when the user asks to exclude the uniform $t$: `stripe_terms(W, hopping="fixed_t")` keeps $t_x + t_y$ at its bare mean, with $2W - 1$ hopping parameters: $t_d(r_x) = t_x(r_x) - t_y(r_x)$ (`t_d`, `hopping_anisotropy`) and the zero-mean modulation $t_x(r_x) + t_y(r_x) = 2t + \sum_k \beta_k v_k(r_x)$ on the $W - 1$ orthonormal real Fourier modes $v_k$ of period $W$ (`t_s`).
- **$t'$.** A parameter of the reference and of the projector of every state, also when the Hamiltonian has $t' = 0$.
  - Uniform states have one $t'$.
  - Eq. (19) for stripes has none; add it. In a stripe it depends on $r_x$ like the other terms: $t'(r_x)$ is the hopping on the two diagonal bonds from column $r_x$ to column $r_x + 1$ (added by `stripe_terms` by default; `tprime=None` leaves it out and gives Eq. (19) exactly). The mirror $y \to -y$ maps the two diagonals onto each other, so they share one parameter.
- **$\mu$.** A uniform $\mu$ has no effect at fixed particle number: it adds a constant to $H_\mathrm{MF}(\alpha_0)$ and a constant factor to the projector, an exact null direction of SR. On a lattice with `Nparticles` (`det`), `stripe_terms` therefore gives only the modulation of $\mu(r_x)$, $W - 1$ orthonormal real Fourier modes of period $W$ and zero mean, named `mu`, and `uniform_terms` leaves $\mu$ out. A grand-canonical state has a uniform $\mu$ as a parameter of the reference and of the projector, next to the input `mu=` that sets $\langle N \rangle$ (see the grand-canonical backends below). In a stripe with pairing, the uniform part of $\mu(r_x)$ is this parameter.
- **$\Delta_\mathrm{AF}$.** Only for a state with magnetic order. Put it along $z$, the default of `stripe_terms` and `uniform_terms`: $S_z$ stays conserved, so `det` with spin blocks or `bcs` is enough. In a stripe it changes sign from one domain to the next.
- **$\Delta_d$.** Only for a state with pairing. It makes the state grand canonical.
  - A uniform state has one amplitude $\Delta_d$, with $+\Delta_d$ on the x bonds and $-\Delta_d$ on the y bonds.
  - A stripe has $\Delta_d(r_x)$, a function of $r_x$ with period $W$, with $+\Delta_d(r_x)$ on the x bonds and $-\Delta_d(r_x)$ on the y bonds: `singlet_pairing(dwave, 1, "d", group=lambda xyz: xyz[axis + 1] % W, name="dwave")`, next to `stripe_terms(W)`.
  - Do not split it into separate amplitudes $\Delta_x(r_x)$ and $\Delta_y(r_x)$ of the x and y bonds (an extra `singlet_pairing(form="s", group=...)`), although the stripe breaks the symmetry between x and y: they are unstable in training.
- **`hfb`.** Needed only when the user asks for pairing together with spin mixing: an in-plane or spiral magnetic order, or equal-spin triplet pairing.  **With twists,** the spin twists lift the energy for in-plane magnetic order and triplet pairing.

## Open shell

- `AFState.reference_gap()` gives the gap between the occupied and the empty levels of the reference state. Check it on CPU for the lattice and the boundary condition of the production runs, and for every size of a size series.
- A vanishing or very small gap means a degenerate or nearly degenerate level at the Fermi energy: an open shell. It lets SR jump between shells.
- **With twists:** `reference_gap()` is the minimum over the twists, and `AFState.reference_gaps()` gives the gap of every twist. Check every twist.
- Options to offer the user:
  - Pairing, spin mixing (a general determinant) or twist averaging.
  - A fixed weak random periodic potential in the reference.
  - Another boundary condition is no fix for a size series, because whether it closes the shell alternates with the lattice size.

## Other checks

- **Smoke test.** Run the driver on CPU on a small lattice, e.g. `tau_point.py --nsamples 32` for a few steps, covering every mode you will use. **With twists:** use a small mesh as well (`--nt 2`).
- **Grand-canonical backends** (`bcs`, `hfb`).
  - Build the lattice without `Nparticles` and pass the chemical potential as `mu=`. `AFState.mu` changes it without a new compilation.
  - Tune $\mu$ so that $\langle N \rangle = N_e$, and report $E = \langle H - \mu N \rangle + \mu N_e$. This first-order estimate is off by about $\frac{1}{2} (d\mu/dN) \Delta N^2$, so keep $|\langle N \rangle - N_e| \lesssim 0.1$.

# 2. Choose $h$, $n$ and $N_s$

## Slice length $h$

- One series uses `trotter="fixed"` and one $h$. Never fit two $h$ series together.
- Choose $h \lesssim 1/U$. For $U=8$, choose $h \approx 0.1$.
- This $h$ is the training slice length. The final measurements use a longer $h^*$ (step 5).

## Number of slices $n$

- Use $n = 3, \dots, n_\mathrm{max}$, never $n < 3$. $n_\mathrm{max}$ is the largest $n$ whose sign fits the sample budget below.
- Plan at least 4 points after the stretch of step 5, not counting a possible small-$\tau$ outlier, because the energy fit has 3 parameters.
- If fewer than 4 points remain, do not fit. A smaller $h$ puts more slices below the same sign limit: suggest it to the user, and let the user decide.

## Number of samples $N_s$

**Rule:** $N_s \langle S \rangle^2 \approx n_0$, where $n_0=16384$ is the sample number that trains well at $\langle S \rangle \approx 1$.

**Estimate $\langle S \rangle$ from the untrained state.**
- Measure the untrained state at each $n$ with `tau_point.py --measure-only --nmeas 20` (no `--load`), after at least 30 thermalisation sweeps.

**Rounding:**
- Take $N_s = k \, n_0$ with an integer $k \approx 1/\langle S \rangle^2$, so that $N_s$ stays a multiple of $n_0$.
- $1/\langle S \rangle^2$ shouldn't exceed the largest affordable $k$ by more than a factor $\sqrt{2}$ during optimization. With at most $16 n_0$, that means $\langle S \rangle \gtrsim 0.2$.
- Considering the drop of sign during optimization, it should be $\langle S \rangle \gtrsim 0.4$ in the beginning and $\langle S \rangle \gtrsim 0.3$ after shared training (step 3).

**With twists,** use a $16 \times 16$ twist mesh (`--nt 16`, 256 twists) by default. The chains are split evenly over the twists, $m$ chains per twist:
- Every device holds whole twists, so the number of devices must divide the number of twists (`AFState.check_batch`).
- The optimizer uses the average sign of all samples for every twist, so training needs only a few chains per twist.
- Measurements take one ratio per twist (the default of `reweighted_mean`). Its bias is of order $1/m$, and averaging over the twists does not reduce it.

**Never train at a longer $\tau$ than the sign allows.**
- With fixed $N_s$, SR is noise-dominated near $\langle S \rangle \approx 0.1$: it pushes the sign down without lowering $E$.
- Near 0.05 it gives NaN within a few steps.
- Train where the sign is good and measure at a longer $\tau$ (step 5).

**Before production,** time one SR step and one sweep of the largest $n$ on the target devices, and check the memory at the chosen chains per device. `--max-parallel forward,backward` (`max_parallel` of `AFState`) bounds the configurations that a device handles at a time: `forward` in sweeps and measurements, `backward` in gradients. If the chains per device don't fit, lower these numbers instead of using fewer chains. The chains stay the same, and chunks of 512 cost a few percent of the sweep time on 16x16.

# 3. Train with shared projectors

`tau_point.py --niter 500 --cap 0.3` runs the following loop. The loose cap stops early outlier steps from the mean-field start.
- `SR(state, rshift=0.01)` with learning rate 0.01.
- **Guards.**
  - Skip a step whose energy error is more than 5 times the median of the last 50 accepted steps. Such a batch has a nearly cancelling sign and gives an exploding step.
  - Revert a step that closes the reference gap. `AFState.update` already refuses non-finite steps.
- **Trust region.** `--cap` scales $|\mathrm{lr}\,\delta\theta|$ down to the cap when it is larger.
- **Averaging.** The parameters (and $\mu$) are averaged over the last 50 accepted steps into `params_avg.eqx`. Then 1000 sweeps measure the averaged state at the training $\tau$ (see step 5 for the measurement).
- **bcs.** $\mu$ is fed back at every step, $d\mu = 0.5 (N_e - \langle N \rangle)/N_\mathrm{site}$ clipped at 0.01, until the end.

Train 500 steps. Then check the training curve, also in step 4:

```bash
python scripts/check_training.py "runs/*/train_log.txt" --n0 16384 --nsamples 16384
```

The script prints:
- the sign at step 0 and at the end, and $N_s \langle S \rangle^2 / n_0$;
- 100-step block means relative to the last block;
- the tail drift (the last 200 steps minus the 200 before) with its significance;
- the relaxation time and the remaining gain;
- a verdict: CONVERGED, DESCENDING or NOISY.

Act on it:
- **DESCENDING:** continue training with shared projectors from the checkpoint.
- **$N_s \langle S \rangle^2 / n_0$ below about 0.5:** continue training with more samples.
- **Sign below the drop threshold of step 2:** give up that $n$.
- **More than a few percent of steps rejected, or an energy above that of the next smaller $n$ at the same $h$:** the run is noise-limited. Raise $N_s$ and retrain.

# 4. Train with per-slice projectors

Run `tau_point.py --per-slice-params <names> --load-shared <shared>/params_avg.eqx --cap 0.5`, with the loop of step 3, once `check_training.py` reports the shared run CONVERGED.

- **Per-slice terms.** `VAFQMC(..., per_slice_params=(...))` gives the named projector terms (the names of `projector_names`, e.g. `af`, `t_0`, `t_1`, `tprime`, `mu`, `t`, `dwave`) their own parameters in every one-body factor; the other terms stay shared. `--per-slice-params` takes them comma-separated. The choice is the user's: ask which terms, and record it with the run.
  - Per-slice $\mu$: with pairing in the projector, the differences of $\mu$ between factors are near-null directions of the Fisher matrix, and SR can blow up at small $\tau$.
  - Per-slice pairing: its difference between neighbouring factors enters only through commutators, $O(h^2)$. It can grow with alternating signs and trade sign for energy.
  - `projector_alpha()` gives all projector parameters per factor, the shared ones repeated; watch the per-slice ones during training.
- **Always warm-start from the converged shared parameters.** `--load-shared` starts every per-slice term from its shared value (`with_projector_alpha`).
- **Steps.** Plan 500 steps. Continue while `check_training.py` says DESCENDING.
- **The sign can keep falling.** Re-budget $N_s$ as in step 3.
- **Stop when the energy is flat but the sign keeps falling.** Then SR trades sign for nothing.

# 5. Scan $h$ on the largest $n$ to find $h^*$, then measure at $h^*$

`AFState.save` stores only the array leaves, and $\tau$ is static, so a file loads into a model with the same $n$ and layout at any $h$:

```bash
tau_point.py --measure-only --load <run>/params_avg.eqx --h <h> [--per-slice-params <names>]
```

A longer $h$ stretches every factor with the same generators, and $\cosh\lambda = e^{hU/2}$ is recomputed, so the energy stays variational. This gains projection at no training cost.

1. **Scan.** Locate $h^*$, where $\langle S \rangle \approx 0.1$, on the fine-tuned parameters of the largest $n$. A short test suffices.
   - Run several $h$ above the training $h$, with the chains of the fine tune and about 100 sweeps each.
   - $\ln \langle S \rangle$ is close to linear in $h$. Interpolate it to $\langle S \rangle = 0.1$.
   - If $E$ rises noticeably with $h$, take the $h$ with the lowest $E$ as $h^*$ instead.
2. **Finals.** Measure every $n$ at $h^*$ ($\tau = 2 n h^*$) with its fine-tuned parameters and the chain count of its fine tune. These points enter the fit, so measure every quantity of interest here.
   - **Sweeps.** Measure the sign of every $n$ over about 100 sweeps first. Then give each $n$ the number of sweeps that its target error needs (the error scaling below).
   - **One pass per sample.** The propagation of a sample $x$ through every slice, to its sign $S$ and its contraction matrix $C(x)$, dominates the cost. Every one- and two-body local estimator follows from $C$ by Wick contraction at little extra cost. Compute $C$ once per sample and evaluate from it the local energy $e(x)$, the local particle number $n(x)$ and the local estimator $o(x)$ of every other operator.
     - `AFState.measure(x, return_number=True, return_energy_squared=True, operators=ops)` gives $S$, $\log|W|$, $e$, $n$, the local estimator $h_2(x)$ of $H^2$ and the local estimators of all operators `ops`, shape `(nsamples, len(ops))`, from one pass. `tau_point.py` measures this way, with the operators of its `build_observables`.
     - `AFState.local_operator(op, x)` repeats the whole pass on every call, so $k$ operators cost $k$ extra passes. Do not use it for production measurements.
     - Contract inside the pass. Two-body estimators are nonlinear in $C$, so per-chain sums of $S\,C$ cannot rebuild them, and storing $C$ per sample does not fit in memory.
   - **Accumulate.** Sum $\mathrm{Re}\,S$, $\mathrm{Re}(S e)$, $\mathrm{Re}(S h_2)$ and $S o$ for every $o$ per chain over the sweeps. The chains are independent, the sweeps are not. Keep $S o$ complex: a pair operator is not Hermitian, and its twist phase is applied after the ratio.
   - **Var(H).** $\mathrm{Var}(H) = \langle h_2 \rangle - \langle e \rangle^2$, with $H - \mu N$ for bcs and hfb. `hubbard_square` (`fermion_mf.wick`) sums the Wick expansion of $H^2$ by matrix products, $O(M^3)$ per sample.
   - **Estimate.** Each quantity is the ratio of its sums over all chains, e.g. $\sum \mathrm{Re}(S e) / \sum \mathrm{Re}\,S$. Estimate its error by jackknife over groups of chains, with the same groups for every quantity.
   - **With twists:** take one ratio per twist and average the ratios over the twists. Each jackknife group must hold chains of every twist. Compare the result with the common-sign ratio of all chains (`E_pooled_per_site`).
   - bcs and hfb: re-tune $\mu$ to $\langle N \rangle = N_e$ at fixed parameters first (`--mu-tune`). At fixed parameters, $\langle N \rangle$ drifts upward with $\tau$.
   - The error scales as $1/(\langle S \rangle \sqrt{N_s \cdot \mathrm{sweeps}})$.
   - All quantities share the sweeps, so the quantity that needs the most sweeps sets their number, usually an observable other than $H$ (step 6).
3. **Order parameters.** Measure the order of every competing state in its finals. The reference breaks the symmetry, so the order parameters are one-body expectation values, cheap to add to the pass.

   | competing state | order parameters |
   | --- | --- |
   | stripe of charge period $W$ | charge profile $n(x)$ (CDW) and staggered spin profile $m_s(x)$ (SDW) of every column, with their amplitudes $A_c$ and $A_s$ |
   | uniform antiferromagnet | $m_s$ |
   | uniform d-wave superconductor | $\Phi_d$ |
   | antiferromagnet with d-wave pairing | $m_s$, $\Phi_d$ |
   | stripe with d-wave pairing | $n(x)$, $m_s(x)$, and the pair amplitudes of the x and y bonds of every column, $\Phi_x(x)$ and $\Phi_y(x)$ |

   - **Definitions.** $\eta = \pm\hat x, \pm\hat y$ are the four neighbours, with $h_\eta = +1$ along x and $-1$ along y.
     - $n(x) = \frac{1}{L_y} \sum_y \langle n_{x,y} \rangle$.
     - $m_s(x) = \frac{1}{2 L_y} \sum_y (-1)^{x+y} \langle n_{x,y\uparrow} - n_{x,y\downarrow} \rangle$, and $m_s = \frac{1}{2 N_\mathrm{site}} \sum_r (-1)^r \langle n_{r\uparrow} - n_{r\downarrow} \rangle$.
     - $\Phi_d = \frac{1}{N_\mathrm{site}} \sum_r \langle \Delta(r) \rangle$, with $\Delta(r) = \frac{1}{4} \sum_\eta h_\eta B(r, r+\eta)$ and $B(i, j) = (c_{i\uparrow} c_{j\downarrow} - c_{i\downarrow} c_{j\uparrow})/\sqrt{2}$.
     - $A_c = 2 \left| \frac{1}{L} \sum_x n(x) e^{2\pi i x/W} \right|$ and $A_s = 2 \left| \frac{1}{L} \sum_x m_s(x) e^{i\pi x/W} \right|$: the spin period is $2W$. Take them from the twist-averaged profiles.
   - **With twists,** the phases follow from `twist_phases`: the pairs $c_{i\uparrow}^\dagger c_{j\downarrow}^\dagger$ carry $p_{ij}$ and $c_{i\downarrow}^\dagger c_{j\uparrow}^\dagger$ carry $p_{ij}^*$. The annihilated pairs of $B$ carry the conjugates: $c_{i\uparrow} c_{j\downarrow}$ carries $p_{ij}^*$ and $c_{i\downarrow} c_{j\uparrow}$ carries $p_{ij}$. The phases differ between twists, so measure the bond-pair sums without them and apply them to the ratio of each twist.
   - `tau_point.py` implements the stripe and the uniform d-wave rows in `build_observables` and `order_parameters`. Adapt both for the other rows.

# 6. Fit $E(\tau)$ and the other measured quantities

Fit the finals of one series only: one $h^*$ and one protocol.

**Small-$\tau$ outliers.** Fit all points first, then drop a clear outlier at the smallest $\tau$ and refit.
- The script prints the pull of every point and the pull of the smallest-$\tau$ point against the fit of the other points, including the band of that fit.
- Judge by the latter. A 3-parameter fit bends towards an outlier, so its own pull stays small and the misfit shows up at the other points.
- Drop the point when that pull is clearly large (about 3 or more) and $\chi^2/\mathrm{dof}$ becomes about 1 without it. Refit with `--min-tau` between its $\tau$ and the next. Repeat while the new smallest point is clearly off, and keep at least 4 points.
- If dropping does not bring $\chi^2/\mathrm{dof}$ near 1, the form is the problem, not the point: keep the point and report the misfit.
- Every observable of the series uses at least the cut of the energy fit, since its $\tau_0$ interval comes from that fit.

## Energy

```bash
python scripts/teff_fit.py energy.txt --h <h*> --plot extrap.pdf    # columns: tau, E, dE; add --min-tau X after an outlier
```

- **Form:** $E(\tau) = E_0 + a / (\tau + \tau_0)^2$, with $a > 0$ and $\tau_0 \ge -h^*$ (see below).
  - The finite-$\tau$ error is a Casimir term between the two boundaries of the projection, where the reference state sits on both sides. Each soft mode contributes like a gas at temperature $1 / [2(\tau + \tau_0)]$.
  - The Fermi surface gives the power 2 in any dimension. 2D Goldstone modes give 3, which leads at half filling (`--p 3`). $\tau_0$ is the extrapolation length of the reference state.
  - **Lower bound $\tau_0 \ge -h^*$** (`--h <h*>`, required). The factor next to the reference is the one-body half step $e^{-h H_\mathrm{MF}/2}$, in the ket and in the bra. With these two half steps the reference is still a Gaussian state, at nominal $\tau = h$, and the projection counts from that state.
    - Counting from that state shifts $\tau$ by the constant $h$, which $\tau_0$ absorbs, so only the bound changes. The script marks when the $\tau_0$ interval of the profile reaches the bound: the bound then cuts the error of $E_0$, or moves $E_0$ if the best $\tau_0$ sits on it.
  - The paper's $E_0 + a T^{D+1} + b T^{D+2}$ ($D = 1, 2$) is a truncated expansion of this form.
  - In a known-answer test (free fermions, BCS reference, exact projection, $\tau = 0.7$ to 1.6), this form put $E_0$ within 1 to 12 % of the remaining error. The paper's forms missed by 26 to 43 % ($D = 1$) and 63 to 73 % ($D = 2$).
  - The script also fits the paper's forms. Use them as a comparison only, and never turn their spread into an error bar.

## Other observables

$\langle N \rangle$, magnetisation, charge modulation, and pair amplitudes or correlations are measured in the same finals (step 5).

- **Form:** $O(\tau) = O_0 + b / (\tau + \tau_0)$, with $b$ of either sign and $\tau_0$ profiled over the $\tau_0$ interval of the energy fit of the same series. The energy fit prints this interval. The script also prints the paper's linear fit $O_0 + b \, T_\mathrm{eff}$ for comparison. Report both.

  ```bash
  python scripts/teff_fit.py obs.txt --p 1 --any-sign --tau0 <lo> <hi> [--min-tau X]
  ```

- **Why linear in $T_\mathrm{eff}$ at leading order.** The power is one or two below the energy's, so $O - O_0$ is not a fixed power of $E - E_0$.
  - Goldstone modes (Eq. A21): $\Delta m \propto T^{D-1}$, linear in $D = 2$, while $E - E_0 \propto T^{D+1}$.
  - Fermi surface: the error of a one-body observable is $\propto \int d\xi \, e^{-|\xi| \tau} \propto T$. The energy has an extra factor $\xi$, which gives $T^2$.
- **Why the shift.** $b / (\tau + \tau_0) = b T - b \tau_0 T^2 + \dots$. The paper's linear fit is the case $\tau_0 = 0$, with the same two free parameters.
  - If the reference acts like a state already projected for a time $\tau_0$, $E$ and $O$ depend only on $\tau + \tau_0$, with one common $\tau_0$. Otherwise sharing $\tau_0$ is an approximation.
  - With $\tau_0 = 0.2$ and $\tau = 0.6$ to 1.6, a linear fit to exact $b / (\tau + \tau_0)$ data leaves out 28 % of the distance from the last point to $O_0$.
  - Known-answer test (free fermions, $n = 0.875$, d- and s-wave BCS references, exact projection, $\tau = 0.6$ to 1.6), pairing amplitude with $O_0 = 0$. The linear fit missed 56 to 88 % of the remaining distance; this form with the energy's $\tau_0$ missed 16 to 48 %. The pairing amplitude's own $\tau_0$ was 0.8 to 3.6 times the energy's.
  - Both forms under-extrapolate, so their difference does not bracket $O_0$. Never turn it into an error bar.
- **When the linear term cancels, no form is validated.** For $\langle N \rangle$ it cancels by particle-hole symmetry, and in the same test $p = 2$ with the energy's $\tau_0$ still missed 40 to 85 %. Flag any extrapolation of such an observable as unreliable.
- **Cylinders** ($D = 1$). The integral of Eq. A22 diverges, so the Goldstone correction to a spin order parameter depends on $\ln \tau$: there is no linear form, and the spin order vanishes in the ground state. A charge modulation pinned by open ends is not covered by this argument.
- **Order parameters converge slowly.** States with a symmetry-broken reference are over-ordered at accessible $\tau$. Expect large extrapolation distances, and compare with other methods through the extrapolated value.
- **Error bars are larger than for the energy.** An observable other than $H$ has no zero-variance property, so its error does not shrink as the state improves. It usually sets the number of sweeps of the finals.
- **Grand-canonical states have no number projection.** For a BCS state, the d-wave pair-pair correlation saturates at $|\langle \Delta \rangle|^2$. Measure every observable at $\langle N \rangle = N_e$.
