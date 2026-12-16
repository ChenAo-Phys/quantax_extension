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

- `hamiltonian.py`: lattice checks and the decomposition of a quantax `Operator` into the one-body matrix and the on-site repulsion. Other inputs raise an error. `hubbard_wick_terms` turns this decomposition into Wick strings for the local energy.
- `meanfield.py`: `MFHamiltonian`, linear in its parameters. It defines both the reference state (its ground state) and the one-body part of the projector.
- `backend.py`: the Gaussian-state backends `det`, `bcs` (Nambu determinant) and `hfb` (annihilator matrix, sign by Pfaffians). They share one interface: one tall matrix per independent block, a Hermitian generator, row multipliers of the auxiliary fields and the mixed contractions. `det` uses one block per spin when the lattice conserves `(Nup, Ndown)`; every other case has a single block.
- `model.py`: the `VAFQMC` ansatz (an `equinox.Module`) and the batched evaluation of weights and local estimators. With `per_slice=True`, every one-body factor `e^{-t_i H_MF(alpha_i)}`, `i = 1..nslices+1`, has its own projector parameters (`projector.alpha` of shape `(nslices + 1, nparams)`, all starting from the shared initial values). `AFState.jacobian` then differentiates `prepare` with respect to one common shift of all `alpha_i`: every leaf of `Shared` depends on a single factor, so this gives the block-diagonal Jacobian at the cost of the shared one.
- Wick contractions: VAFQMC has no Wick code of its own. The backends return the mixed contractions as the matrix `C` of `fermion_mf/wick.py` (see Fermion mean field); `wick_terms` and `wick_expectation` of that module give the local estimators. The strings are constants of the compiled functions (wrapped in `Static`). `det` and `bcs` pass `G = Φ_R (Φ_L^† Φ_R)^{-1} Φ_L^†`, the transpose of ρ, as `contraction_matrix(G, transposed=True)`: transposing `G` first adds transpositions of `(chunk, 2N, 2N)` arrays to the Jacobian, which XLA doesn't remove. `measure` and `AFState.jacobian` compile to the same instructions as with the former `vafqmc/wick.py` (compared on CPU and CUDA for all backends), so check the compiled graph again when changing `contraction_matrix`, `wick_expectation` or `_contract`.
- `linalg.py`: the degeneracy-safe derivatives of eigenvector subspaces and matrix exponentials. Determinants with their inverses come directly from fermix (`fermix.slogdet(..., return_inv=True)`, `fermix.det(..., return_inv=True)`), without a wrapper.
- Every eigendecomposition of the package goes through `linalg.eigh`. On CUDA, cuSOLVER `syevd` fails on rare matrices and JAX then returns all NaN (one 256 x 256 reference generator of the 16x16 stripe, deterministically on A100, not on GH200). A batch with a non-finite eigenvalue is then decomposed again by Jacobi rotations (`syevj`). The check is one `lax.cond` per batch: a `custom_vmap` rule keeps it a branch under `vmap`, where a batched predicate would turn it into a select that runs the Jacobi solver every time. Other platforms call `jnp.linalg.eigh` directly (`lax.platform_dependent`).
- `state.py`, `sampler.py`, `optimizer.py`: `AFState`, `AFSampler`, `SR` and `Adam`. They don't inherit from the quantax classes. `SR` solves through a quantax solver (`auto_shift_eig`) when there are more parameters than samples.
- The sweep of `sampler.py` visits the sites of a layer in blocks of `delay` sites (default 32) that share one update of the inverse overlap matrices (`_flip_block`). The flips are decided on the small matrix `U_J^T O^{-1} V_J` of the block, so the memory-bound rank-1 updates of `O^{-1}` become matrix products. The Markov chains don't depend on `delay` up to rounding; `delay=1` gives ordinary local updates. `O^{-1}` continues from one layer to the next (the overlap matrix is the same at the end of a layer and the start of the next). With `refresh=None` (default), every later layer checks the carried inverse `X` against the overlap matrix `O` of the layer: if the largest residual `|1 - O X|_F` of all chains is below `sampler.RESIDUAL_CARRY` (1e-2), `X` is kept and corrected by Newton-Schulz steps `X + X (1 - O X)`, each of which squares the residual: one step below `sampler.RESIDUAL_ONE_STEP` (1e-4), two above, so the corrected residual is at most about 1e-8. Otherwise, or for a NaN residual, `O` is factorised from scratch. Backends with `carry_inverse = False` (bcs and hfb: their carried inverses drift to residuals of order 1 within one layer on the stripe benchmark) factorise at every layer instead. An integer `refresh` factorises every `refresh` layers without checks. `_sweep_side` also returns these residuals, shape `(nlayers, b)`. The sweep works in its own basis (`_sweep_basis`): rows in site-major order, so the rows of a block of sites are a contiguous slice, and transposed states `phi^T` of shape `(b, nocc, dim)`, so the propagation by the shared propagators is one matrix product over all chains.
- `examples/vafqmc_hubbard_16x16.py`: the 16x16 stripe benchmark of varbench, configured by constants at the top of the script.

A field configuration has shape `(2, nlayers, Nsites)`: ket fields first, then bra fields, with the layers in the order they act on the reference state.

### Test
- Run `pytest tests -q -p no:warnings` from the repo root. The tests run on CPU (`JAX_PLATFORMS=cpu` is set in `tests/conftest.py`) and compare against exact Fock-space references on small systems (`tests/_fock.py`).
- Set `XLA_FLAGS="--xla_force_host_platform_device_count=4"` to run the same tests on 4 emulated devices.
- An exact reference enumerates all auxiliary fields, so keep `nlayers * Nsites <= 8` when all pairs of bra and ket fields are needed.

## Fermion mean field

### Scope
`fermion_mf` holds the fermionic mean-field states that quantax removed in its commit `cc4ac0a` ("remove mean-field fermion wavefunctions"). Their energy is exact by Wick's theorem, so they are trained by exact gradients: Hartree-Fock for determinants, Hartree-Fock-Bogoliubov for paired states. Only `GeneralDetState`, `RestrictedDetState`, `UnrestrictedDetState`, `SingletPairState` and `GeneralPfState` were migrated; `MultiDet`, `MultiPf`, `PartialPair` and their states were not.

### Layout
The package lives in `quantax_extension/fermion_mf/` and is imported as `from quantax_extension import fermion_mf as fmf`.

- `model.py`: `RestrictedDet` and `UnrestrictedDet`, deleted from quantax. They use the private helpers `_check_dtype`, `_init_spinless_orbs` and `_to_comp_mat` of `quantax.model.fermion_mf`. `GeneralDet`, `GeneralPf` and `SingletPair` stay in quantax and are re-exported by `fermion_mf`.
- `wick.py`: the Wick contractions of the whole repository, used by the mean-field states and by `vafqmc`. Keep it free of imports from `vafqmc`, which imports it. `wick_terms` translates the `op_list` of a quantax operator to `WickTerms`: strings of indices of `Ψ = (c_1..c_M, c_1^†..c_M^†)`, grouped by their length. Fermion lattices take `+`, `-`, `n`, `I`; on spin lattices the spins are mapped to Abrikosov fermions (`+`, `-`, `x`, `y`, `z`, `I`). `contraction_matrix` builds `C_ab = <Ψ_a Ψ_b>` of shape `(..., 2M, 2M)` from ρ (and κ), or from the transpose of ρ with `transposed=True`, and `wick_expectation` contracts the strings with `C`. The same code handles strings that are constants (VAFQMC) or traced arrays (mean-field states) of a compiled function. The result is complex if `C` or a coefficient is, in the precision of `C`.
- `state.py`: `MeanFieldFermionState`, a `quantax.state.Variational`, and its five subclasses. Each subclass defines `rho_from_model` (ρ, and κ for paired states). `mf_expectation` evaluates a quantax operator by `wick.py`. The strings are traced arguments, so operators with the same number of strings of every length share one compiled function. `get_step` returns the conjugated gradient of the exact energy and stores the energy in `energy`; `get_loss_fn` gives the energy as a function of the parameters, e.g. for BFGS.
- `examples/fermion_mf.ipynb`: the former quantax tutorial. It needs `optimistix` and matplotlib.

### Test
- `tests/test_fermion_mf.py` needs QuSpin (in the `test` extra), which quantax uses for `Operator.todense` and the basis. It checks the states against expectations of the dense wavefunction (determinants), of the full Fock space (Pfaffians) and against finite differences of the energy (`get_step`). `tests/test_fermion_mf_model.py` checks `RestrictedDet` and `UnrestrictedDet` against the block-diagonal `GeneralDet`.
- `tests/test_wick.py` checks `wick.py` on its own: the strings of fermion and spin operators, and the contraction against Pfaffians of `fermix.pf` for constant and traced strings.
- `tests/conftest.py` resets the quantax lattice, random key and memoized symmetries (`Identity`, whose basis would keep the dimension of an earlier lattice) around every test.
