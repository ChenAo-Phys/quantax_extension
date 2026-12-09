# quantax-extension - agent guide

## General rules

### Scope
quantax-extension implements several extensions based on the framework established in quantax.

### Dependency
Dependencies of quantax, including the following.

- numpy
- JAX: Effcient GPU-parallel computations.
- Equinox: Elegant easy-to-use neural networks + scientific computing in JAX.
- fermix: Fast batched determinants and Pfaffians in JAX.

## VAFQMC

### Scope
VAFQMC implements Sandro Sorella's variational auxiliary-field quantum Monte Carlo method. The paper is available on [arxiv](https://arxiv.org/pdf/2101.07045) or `references/VAFQMC.pdf`. The simulations are expected to be efficient on GPUs.

### Dependency
- JAX: Effcient GPU-parallel computations.
- fermix: Fast batched determinants and Pfaffians in JAX.

### Caveats
- Precision: Double precision should be used in most cases.

### Layout
The package lives in `quantax_extension/vafqmc/` and is imported as `from quantax_extension import vafqmc as vaq`, with one module per step of the pipeline
`hamiltonian → meanfield → backend → model → state → sampler → optimizer`.

- `hamiltonian.py`: lattice checks and the decomposition of a quantax `Operator` into the one-body matrix and the on-site repulsion. Other inputs raise an error.
- `meanfield.py`: `MFHamiltonian`, linear in its parameters. It defines both the reference state (its ground state) and the one-body part of the projector.
- `backend.py`: the Gaussian-state backends `det`, `bcs` (Nambu determinant) and `hfb` (annihilator matrix, sign by Pfaffians). They share one interface: one tall matrix per independent block, a Hermitian generator, row multipliers of the auxiliary fields and the mixed contractions. `det` uses one block per spin when the lattice conserves `(Nup, Ndown)`; every other case has a single block.
- `model.py`: the `VAFQMC` ansatz (an `equinox.Module`) and the batched evaluation of weights and local estimators.
- `wick.py`: Wick contractions of quantax operators, migrated from quantax.
- `linalg.py`: `slogdet_inv` (sign, log|det| and inverse from one LU, by `fermix.slogdet(..., return_inv=True)`), and the degeneracy-safe derivatives of eigenvector subspaces and matrix exponentials.
- `state.py`, `sampler.py`, `optimizer.py`: `AFState`, `AFSampler`, `SR` and `Adam`. They don't inherit from the quantax classes. `SR` solves through a quantax solver (`auto_shift_eig`) when there are more parameters than samples.
- The sweep of `sampler.py` visits the sites of a layer in blocks of `delay` sites (default 32) that share one update of the inverse overlap matrices (`_flip_block`). The flips are decided on the small matrix `U_J^T O^{-1} V_J` of the block, so the memory-bound rank-1 updates of `O^{-1}` become matrix products. The Markov chains don't depend on `delay` up to rounding; `delay=1` gives ordinary local updates. `O^{-1}` continues from one layer to the next (the overlap matrix is the same at the end of a layer and the start of the next). With `refresh=None` (default), every later layer checks the carried inverse `X` against the overlap matrix `O` of the layer: if the largest residual `|1 - O X|_F` of all chains is below `sampler.RESIDUAL_CARRY` (1e-2), `X` is kept and corrected by Newton-Schulz steps `X + X (1 - O X)`, each of which squares the residual: one step below `sampler.RESIDUAL_ONE_STEP` (1e-4), two above, so the corrected residual is at most about 1e-8. Otherwise, or for a NaN residual, `O` is factorised from scratch. Backends with `carry_inverse = False` (bcs and hfb: their carried inverses drift to residuals of order 1 within one layer on the stripe benchmark) factorise at every layer instead. An integer `refresh` factorises every `refresh` layers without checks. `_sweep_side` also returns these residuals, shape `(nlayers, b)`. The sweep works in its own basis (`_sweep_basis`): rows in site-major order, so the rows of a block of sites are a contiguous slice, and transposed states `phi^T` of shape `(b, nocc, dim)`, so the propagation by the shared propagators is one matrix product over all chains.
- `examples/vafqmc_hubbard_16x16.py`: the 16x16 stripe benchmark of varbench, configured by constants at the top of the script.

A field configuration has shape `(2, nlayers, Nsites)`: ket fields first, then bra fields, with the layers in the order they act on the reference state.

### Test
- Run `pytest tests -q -p no:warnings` from the repo root. The tests run on CPU (`JAX_PLATFORMS=cpu` is set in `tests/conftest.py`) and compare against exact Fock-space references on small systems (`tests/_fock.py`).
- Set `XLA_FLAGS="--xla_force_host_platform_device_count=4"` to run the same tests on 4 emulated devices.
- An exact reference enumerates all auxiliary fields, so keep `nlayers * Nsites <= 8` when all pairs of bra and ket fields are needed.
