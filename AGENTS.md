# quantax-extension - agent guide

## General rules

### Scope
quantax-extension implements several extensions based on the framework established in quantax.

### Dependency
Dependencies of quantax, including the following.

- numpy
- JAX: Efficient GPU-parallel computations.
- Equinox: Elegant easy-to-use neural networks + scientific computing in JAX.
- fermix: Fast batched determinants and Pfaffians in JAX.

## VAFQMC

### Scope
VAFQMC implements Sandro Sorella's variational auxiliary-field quantum Monte Carlo method. The paper is available on [arxiv](https://arxiv.org/pdf/2101.07045) or `references/VAFQMC.pdf`. The simulations are expected to be efficient on GPUs.

### Caveats
- Precision: Double precision should be used in most cases.
- Compiling the hfb measurement takes minutes (4 min, 10 min with a twist): a slow first call is not a hang.

### Layout
The package lives in `quantax_extension/vafqmc/` and is imported as `from quantax_extension import vafqmc as vaq`, with one module per step of the pipeline
`hamiltonian → meanfield → backend → model → state → sampler → optimizer`.
The docstrings describe the algorithms; this guide keeps the rules that span several modules.

- `hamiltonian.py`: lattice checks and the decomposition of a quantax `Operator` into the one-body matrix and the on-site repulsion. Other inputs raise an error.
- `meanfield.py`: `MFHamiltonian`, linear in its parameters. It defines both the reference state (its ground state) and the one-body part of the projector.
- `backend.py`: the Gaussian-state backends `det`, `bcs` (Nambu determinant) and `hfb` (annihilator matrix, sign by Pfaffians), with one shared interface. `det` uses one block per spin when the lattice conserves `(Nup, Ndown)`; every other case has a single block.
- `model.py`: the `VAFQMC` ansatz (an `equinox.Module`). `per_slice_params` names the projector terms with their own parameters in every one-body factor; the model then stores the projector in two parts, `projector` (its fixed part and the shared terms) and `projector_slices` (the per-slice terms on a zero base, parameters `(nslices + 1, nparams)`). Use `projector_matrices` for the matrices of the factors, and `projector_alpha` / `with_projector_alpha` for all projector parameters in the order of `projector_names`. `prepare` composes `Shared` from `_reference_state` (a function of the parameters of `reference` only) and `_propagators` (independent of them); `AFState.jacobian` differentiates the two on their own, so a new parameter has to be given its place there (`tests/test_gradient.py` checks the two dependences).
- `linalg.py`: degeneracy-safe derivatives of eigenvector subspaces and matrix exponentials. Every eigendecomposition of the package goes through `linalg.eigh` (it works around cuSOLVER `syevd` returning NaN on rare matrices). Determinants with their inverses come directly from fermix (`fermix.slogdet(..., return_inv=True)`), without a wrapper.
- `state.py`, `sampler.py`, `optimizer.py`: `AFState`, `AFSampler` and `SR`. They don't inherit from the quantax classes.
- `examples/vafqmc_hubbard_16x16.py`: the 16x16 stripe benchmark of varbench, configured by constants at the top of the script.

A field configuration has shape `(2, nlayers, Nsites)`: ket fields first, then bra fields, with the layers in the order they act on the reference state.

### Rules
- Wick contractions: VAFQMC has no Wick code of its own and uses `fermion_mf/wick.py`. The strings are constants of the compiled functions (wrapped in `Static`); with a twist, the coefficients of the hopping strings are traced (`VAFQMC.energy_coefs`). `det` and `bcs` pass `G`, the transpose of ρ, as `contraction_matrix(G, transposed=True)`: transposing `G` first adds transpositions to the Jacobian that XLA doesn't remove. Check the compiled graph of `measure` and `AFState.jacobian` when changing `contraction_matrix`, `wick_expectation` or `_contract`.
- Inputs: the chemical potential `mu` (a scalar) and the twist angles `twist` (`(ndim,)`, or `(ntwist, ndim)` for a batch of twists) are array leaves of `VAFQMC`, not variational parameters. The Hamiltonian and the mean-field terms are given without them. All matrices go through `VAFQMC._matrices(mf, twist)`, which subtracts `mu` and applies the phases of `hamiltonian.twist_phases`, so no code may use `MFHamiltonian.h()` directly. New values of the same shape (`AFState.mu`, `AFState.twist`) must compile nothing (`tests/test_mu.py` and `tests/test_twist_batch.py` count the compilations). `AFState.partition` leaves the inputs out of the parameters, and `AFState.save` stores them: a file only loads into a model built with the same inputs.
- Measurements: the local energy includes `-mu N`. The energy kernel also returns the particle number for bcs and hfb (`Backend.nparticles = None`), so `measure(x)`, `measure(x, return_number=True)` and the optimizers share one compiled function. `measure(x, operators=...)` and `measure(x, return_energy_squared=True)` reuse the contraction matrix of the energy; `local_operator` propagates the samples again on every call.
- Twist: the convention is the one of the complex hoppings of `quantax.operator.Hubbard` (periodic lattice, the twist spread over the bonds, opposite angles for the two spins). `parse_hubbard` rejects such a Hamiltonian, as the twist is an input here, and an angle along an open axis is rejected. All matrices and weights are complex with a twist, and the half-filled bipartite model is no longer sign-free.
- Batch of twists: `Shared.phi_in`, `props` and `chart` get a leading axis over the twists, the samples are ordered by twist with the same number for each, and the number of twists is a multiple of the number of devices (`AFState.check_batch`). The diagonalisations of a parameter update are done once per twist, never once per chain, and `AFState.prepare` keeps `Shared` until the parameters or inputs change. A state and its derivative have to come from the same diagonalisation, which fixes the basis of degenerate levels (separate evaluations are not bitwise equal on GPU). Don't `vmap` `_sweep_side` over the twists: its `lax.switch` would become a select that runs all three branches. Only the products with the propagators are per twist (`sampler._shared_matmul`). The chart of the HFB sign has one row per twist, and `AFState.refresh_chart` recomputes it after every update of the parameters or inputs.
- Gradient: `AFState.jacobian` returns `dlog|W|` of every sample, but only the sum over the samples of the other terms, so the second reverse pass is contracted once per chunk. Complex weights need the phase term of `optimizer._energy_gradient`. Measurements average the ratio estimates of the twists, while the optimizers use the average sign of all samples for every twist (`common_sign=True`). The docstrings of `_ratios` and `_energy_gradient` give the rules that keep this gradient exact and zero-variance; `tests/test_twist_batch.py` checks them.
- Sweep: the sites of a layer are updated in blocks of `delay` sites, and the inverse overlap matrix is carried from layer to layer, checked by its residual (`_sweep_side`). bcs and hfb (`carry_inverse = False`) factorise at every layer instead. `AFSampler` sweeps at most `AFState.forward_chunk` chains at a time. The chains depend on `delay` and on the chunk only by rounding.

### Test
- Run `pytest tests -q -p no:warnings` from the repo root. The tests run on CPU (`JAX_PLATFORMS=cpu` is set in `tests/conftest.py`) and compare against exact Fock-space references on small systems (`tests/_fock.py`).
- Set `XLA_FLAGS="--xla_force_host_platform_device_count=4"` to run the same tests on 4 emulated devices.
- An exact reference enumerates all auxiliary fields, so keep `nlayers * Nsites <= 8` when all pairs of bra and ket fields are needed.
- `tests/test_mu.py`, `tests/test_twist.py` and `tests/test_twist_batch.py` cover the inputs, on the chains of `_cases.build_twisted`. Compare charts of the HFB sign with `_cases.chart_is_valid`, not for equality: two valid charts of the same state can differ. `test_twist_batch.py` uses 4 and 8 twists, so that 4 emulated devices hold 1 and 2 twists each.

## Fermion mean field

### Scope
`fermion_mf` holds the fermionic mean-field states that quantax removed in its commit `cc4ac0a` ("remove mean-field fermion wavefunctions"). Their energy is exact by Wick's theorem, so they are trained by exact gradients: Hartree-Fock for determinants, Hartree-Fock-Bogoliubov for paired states. Only `GeneralDetState`, `RestrictedDetState`, `UnrestrictedDetState`, `SingletPairState` (here `BCS_State`) and `GeneralPfState` were migrated.

### Layout
The package lives in `quantax_extension/fermion_mf/` and is imported as `from quantax_extension import fermion_mf as fmf`.

- The models `GeneralDet`, `RestrictedDet`, `UnrestrictedDet`, `GeneralPf` and `BCS` live in `quantax.model` (quantax 0.4.1 or later) and are re-exported by `fermion_mf`. There is no model code in this package.
- `orbitals.py`: `lattice_orbitals` (the former `Lattice.orbitals`) and `fermi_sea`, the orbital matrix of `GeneralDet` from the lowest plane waves. The determinant states start from the Fermi sea with 10% noise, the paired states from on-site singlets with 10% noise (`_check_model` of each state). Don't replace the paired start by the random default of the quantax models: the scale of `F` sets the density, and the random default starts far from the target filling and converges to the wrong particle number.
- `wick.py`: the Wick contractions of the whole repository, used by the mean-field states and by `vafqmc`. Keep it free of imports from `vafqmc`, which imports it. The same code handles strings that are constants (VAFQMC) or traced arrays (mean-field states) of a compiled function. `hubbard_square` gives <H^2> of a Hubbard Hamiltonian, which has far too many strings for `wick_expectation`.
- `state.py`: `MeanFieldFermionState`, a `quantax.state.Variational`, and its five subclasses, each with its `rho_from_model`, `_matrices` (the matrices of the model, linear in its parameters) and `_rho_from_projectors`. The strings of `mf_expectation` are traced arguments, so operators with the same number of strings of every length share one compiled function. `get_step` returns the conjugated gradient of the exact energy; `get_loss_fn` gives the energy as a function of the parameters, for other optimizers. `minimize` is the default way to optimize a state.
- `density.py`: the projectors on the occupied orbitals with hand-written derivatives. They are `jax.custom_jvp`, not `custom_vjp`, so that forward mode and `jax.linearize` (used by optimistix) work. `pair_projector` goes through a QR decomposition because the entries of `F` can be large; don't replace it by the inverse of `1 + F^+ F`, which loses all digits at `|F| = 1e8`. `minimize` keeps the entries of `F` around 1e8 or below (`_MIN_ANGLE`).
- `minimize.py`: the L-BFGS of `minimize`, preconditioned by the orbital energies. It works with rotations from a reference state (`_Chart`), not with the parameters: `F` is infinite for a state without pairing (e.g. the repulsive Hubbard model), and an L-BFGS in `F` jumps there and returns energies below the exact ground state. The parameters keep the symmetries of the model exactly (sublattice, antisymmetric `F`), so rounding errors can't break them.
- `examples/fermion_mf.ipynb`: the former quantax tutorial. It needs matplotlib.

### Test
- `tests/test_fermion_mf.py` needs QuSpin (in the `test` extra). It checks the states against the dense wavefunction (determinants), the full Fock space (Pfaffians) and finite differences of the energy (`get_step`). The models themselves are tested in quantax.
- `tests/test_fermion_mf_minimize.py` compares the derivatives of `density.py` with automatic ones, and `minimize` with the exact ground states of random one-body Hamiltonians. The states can't represent every such ground state (see `_SEED`), so a new random Hamiltonian can fail without a bug.
- `tests/test_wick.py` checks `wick.py` on its own.
- `tests/conftest.py` resets the quantax lattice, random key and memoized symmetries around every test.
