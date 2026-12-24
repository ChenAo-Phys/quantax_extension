<h1 align='center'>quantax-extension</h1>

<p align="center">
  <strong>Extensions built on <a href="https://github.com/ChenAo-Phys/quantax">quantax</a></strong>
</p>

quantax-extension adds methods to the quantax framework. It reuses quantax lattices, operators and solvers. It currently contains two packages:

- **`vafqmc`**: Sandro Sorella's variational auxiliary-field quantum Monte Carlo ([Phys. Rev. B 107, 115133 (2023)](https://arxiv.org/abs/2101.07045)) for Hubbard models, written in JAX to run fast on GPUs.
- **`fermion_mf`**: fermionic mean-field states (determinants, BCS and Pfaffian states) trained by their exact energy, i.e. Hartree-Fock and Hartree-Fock-Bogoliubov. They were moved here from quantax.

## Installation

The package is not on PyPI yet. Install it from a clone:

```bash
git clone https://github.com/ChenAo-Phys/quantax_extension.git
cd quantax_extension
pip install -e .            # or pip install -e ".[test]" to run the tests
```

For GPUs, install the CUDA build of JAX that matches your driver, e.g. `pip install -U "jax[cuda13]"`.

Requirements: Python 3.12-3.13, `jax>=0.8`, `equinox`, `quantax>=0.4.1,<0.5` and `fermix>=0.2.0`.

## Fermion mean-field

The energy of a mean-field state follows exactly from its one-body density matrices by Wick's theorem. No sampling is needed, so the states are optimized with exact gradients.

| State | Model | Wavefunction |
| --- | --- | --- |
| `GeneralDetState` | `GeneralDet` (from quantax) | Slater determinant, orbitals of any spin |
| `RestrictedDetState` | `RestrictedDet` (from quantax) | one set of orbitals for both spins, `Nup = Ndown` |
| `UnrestrictedDetState` | `UnrestrictedDet` (from quantax) | separate orbitals for each spin |
| `BCS_State` | `BCS` (from quantax) | singlet BCS state |
| `GeneralPfState` | `GeneralPf` (from quantax) | general Pfaffian (Hartree-Fock-Bogoliubov) state |

- `minimize(H)` finds a local minimum of the energy by an L-BFGS preconditioned with the mean-field orbital energies, usually in tens to a few hundred steps. Start from several initial states if the energy has several minima.
- `get_step(H)` gives the exact energy gradient, and `get_loss_fn(H)` the energy as a function of the parameters, for other optimizers.
- `mf_expectation(op)` measures any quantax operator exactly. Spin operators are mapped to Abrikosov fermions.
- The states are `quantax.state.Variational` states of their models, so a trained state can also be sampled.
- Without a model, the determinant states start from the Fermi sea and the paired states from on-site singlets at half filling, both with 10% noise. The models of quantax start from random parameters instead, which suits Monte Carlo at a fixed particle number but not a mean-field optimization, where the scale of the pairing matrix sets the density. `fmf.fermi_sea()` gives the orbital matrix of the Fermi sea, e.g. for `qtx.model.GeneralDet(U=fmf.fermi_sea())`, and `fmf.lattice_orbitals()` all plane-wave orbitals of the lattice.

### Quick start

```python
import jax.numpy as jnp
import quantax as qtx
from quantax_extension import fermion_mf as fmf

qtx.set_default_dtype(jnp.float64)

# 16x4 Hubbard model at 1/8 hole doping, U = 3
qtx.sites.Grid((16, 4), particle_type="spinful_fermion", Nparticles=(28, 28))
H = qtx.operator.Hubbard(U=3)

state = fmf.GeneralDetState()  # starts from the Fermi sea
result = state.minimize(H)
print(result.energies[-1], result.nsteps, result.converged)
print(state.mf_expectation(H))
```

### Examples

- [`examples/fermion_mf.ipynb`](examples/fermion_mf.ipynb): Hartree-Fock of the 16x4 Hubbard model at 1/8 doping, and BCS and Pfaffian states of the attractive Hubbard model, with the charge, spin and pairing densities. It needs matplotlib.

## VAFQMC

The ansatz applies a projector to a mean-field reference state. The projector alternates one-body propagators with Hubbard-Stratonovich decoupled interaction factors. Everything is differentiable: the mean-field parameters of the reference state and of the projector are optimized together with the Trotter steps. Use stochastic reconfiguration (SR) for this. By default all one-body propagators share the projector parameters; the terms named in `VAFQMC(..., per_slice_params=(...))` have their own parameters in each of them.

- **Gaussian-state backends**:
  - `det`: Slater determinants, one block per spin when `(Nup, Ndown)` is conserved.
  - `bcs`: Nambu determinants, for singlet pairing.
  - `hfb`: general Hartree-Fock-Bogoliubov states, with the sign from Pfaffians. Use it when `S_z` is not conserved.

  By default the cheapest compatible backend is chosen.
- **Mean-field parametrizations**: chemical potentials, spin fields (collinear or not), hoppings and singlet pairings, each with its own site grouping. There are also ready-made sets: the stripe set (Eq. 19 of the paper, with a next-nearest-neighbor hopping added by default) and the uniform set (Eq. 21).
- **Chemical potential**: `VAFQMC(H, ..., mu=...)` works with `H - mu N`, with `H` given without the chemical potential. `mu` enters the Hamiltonian, the reference state and the projector together, and `state.mu = ...` changes it without recompiling anything.
- **Twisted boundary conditions**: `VAFQMC(H, ..., twist=...)` takes one twist or a batch of twists for twist averaging, with every Markov chain on one of the twists. The twists can be changed without recompiling as well.
- **Measurements**: local estimators of any quantax operator by Wick contractions (`AFState.local_operator`), not only the energy.
- **Performance**: batched determinants and Pfaffians from [fermix](https://github.com/ChenAo-Phys/fermix). The sampler delays the low-rank updates of the field flips over blocks of sites, so that most of the work is matrix products. Chains are sharded over all visible devices.

### Quick start

```python
import jax.numpy as jnp
import quantax as qtx

qtx.set_default_dtype(jnp.float64)  # VAFQMC runs in double precision
from quantax_extension import vafqmc as vaq

# 4x4 Hubbard model at half filling, U = 4
qtx.sites.Square(4, Nparticles=(8, 8), particle_type="spinful_fermion")
H = qtx.operator.Hubbard(4.0)

# reference: ground state of the kinetic term plus an antiferromagnetic field;
# projector: the kinetic term plus a trainable antiferromagnetic field
model = vaq.VAFQMC(
    H, tau=1.0, reference=vaq.uniform_terms(af=0.3), projector=vaq.uniform_terms(af=0.0)
)

state = vaq.AFState(model)
sampler = vaq.AFSampler(state, nsamples=256, thermal_sweeps=10)
optimizer = vaq.SR(state)

for it in range(100):
    step = optimizer.get_step(sampler.sweep())
    state.update(0.02 * step)
    print(it, optimizer.energy / 16, "+-", optimizer.energy_error / 16)
```

### Examples

- [`examples/vafqmc_hubbard_16x16.py`](examples/vafqmc_hubbard_16x16.py): the 16x16 stripe benchmark of [varbench](https://github.com/varbench/varbench) at 1/8 hole doping and U = 8. The settings are constants at the top of the script.

### Reference

S. Sorella, *Systematically improvable mean-field variational ansatz for strongly correlated systems: Application to the Hubbard model*, Phys. Rev. B **107**, 115133 (2023), [arXiv:2101.07045](https://arxiv.org/abs/2101.07045).

## License

MIT, see [LICENSE](LICENSE).
