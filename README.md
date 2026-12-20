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

Requirements: Python 3.11-3.13, `jax>=0.8`, `equinox`, `quantax>=0.4.1,<0.5` and `fermix>=0.2.0`.

## Fermion mean-field

The energy of a mean-field state follows exactly from its one-body density matrices by Wick's theorem. No sampling is needed, so the states are optimized with exact gradients.

| State | Model | Wavefunction |
| --- | --- | --- |
| `GeneralDetState` | `GeneralDet` (from quantax) | Slater determinant, orbitals of any spin |
| `RestrictedDetState` | `RestrictedDet` (from quantax) | one set of orbitals for both spins, `Nup = Ndown` |
| `UnrestrictedDetState` | `UnrestrictedDet` (from quantax) | separate orbitals for each spin |
| `BCS_State` | `BCS` (from quantax) | singlet BCS state |
| `GeneralPfState` | `GeneralPf` (from quantax) | general Pfaffian (Hartree-Fock-Bogoliubov) state |

- `get_step(H)` gives the exact energy gradient, and `state.energy` the energy before the step.
- `get_loss_fn(H)` gives the energy as a function of the parameters, for optimizers like BFGS.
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
for it in range(1000):
    step = state.get_step(H)
    state.update(0.1 * step)
print(state.mf_expectation(H))
```

### Examples

- [`examples/fermion_mf.ipynb`](examples/fermion_mf.ipynb): Hartree-Fock of the 16x4 Hubbard model at 1/8 doping, and BCS and Pfaffian states of the attractive Hubbard model, refined by BFGS, with the charge, spin and pairing densities. It needs `optimistix` and matplotlib.

## VAFQMC

The ansatz applies a projector to a mean-field reference state. The projector alternates one-body propagators with Hubbard-Stratonovich decoupled interaction factors. Everything is differentiable: the mean-field parameters of the reference state and of the projector are optimized together with the Trotter steps. Use stochastic reconfiguration (SR) or Adam for this. By default all one-body propagators share the projector parameters; with `VAFQMC(..., per_slice=True)` each of them has its own.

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
# projector: the kinetic term plus a trainable chemical potential
model = vaq.VAFQMC(
    H, tau=1.0, reference=vaq.uniform_terms(af=0.3), projector=vaq.uniform_terms()
)

state = vaq.AFState(model)
sampler = vaq.AFSampler(state, nsamples=256, thermal_sweeps=10)
optimizer = vaq.SR(state)

for it in range(100):
    step = optimizer.get_step(sampler.sweep())
    state.update(0.02 * step)
    print(it, optimizer.energy / 16, "+-", optimizer.energy_error / 16)
```

A field configuration has shape `(2, nlayers, Nsites)`. It holds the ket fields first, then the bra fields. The layers are in the order they act on the reference state.

JAX reserves most of the GPU memory by default. On a shared GPU, limit it before you import JAX, e.g. `XLA_PYTHON_CLIENT_MEM_FRACTION=0.3`.

### Grand-canonical ensemble

The `bcs` and `hfb` backends don't conserve the particle number, so the density is set by a chemical potential. Give it as `mu` instead of adding `-mu N` to the operator. Then you can tune it during the optimization, and nothing is compiled again:

```python
# no Nparticles; the anti-periodic axis keeps the momenta off the nodes of the
# d-wave pairing, so that the density changes smoothly with mu
qtx.sites.Grid([4, 4], boundary=[1, -1], particle_type="spinful_fermion")
model = vaq.VAFQMC(
    qtx.operator.Hubbard(4.0),
    tau=1.0,
    reference=vaq.uniform_terms(dwave=0.3),
    projector=vaq.uniform_terms(),
    mu=1.5,
)
state = vaq.AFState(model)
sampler = vaq.AFSampler(state, nsamples=256, thermal_sweeps=10)
optimizer = vaq.SR(state)

N_target = 14
for it in range(80):
    state.update(0.01 * optimizer.get_step(sampler.sweep()))
    # optimizer.energy is the energy of H - mu N for the mu of this step
    print(it, state.mu, optimizer.energy, optimizer.particle_number)
    state.mu -= 0.02 * (optimizer.particle_number - N_target)
```

`mu` is subtracted from the one-body matrix of the Hamiltonian and of both mean-field Hamiltonians, so the reference state and the projector follow it. Trainable chemical potentials of the mean-field Hamiltonians (`vaq.chemical_potential`) add to it. `state.save` stores `mu` with the parameters, and such a file only loads into a model that is also built with `mu`.

### Twisted boundary conditions

Give the Hamiltonian and the mean-field terms without a twist, on a periodic lattice, and pass the angles as `twist`. The phases follow the complex hoppings of `quantax.operator.Hubbard`: a twist `theta` along an axis of `L` cells is the hopping `t * exp(1j * theta / L)` of spin-up fermions along it, and its conjugate for spin-down. All backends work with a twist. The weights become complex, so each step takes a few times the time and memory of the real case.

A batch of twists of shape `(ntwist, ndim)` gives twist-averaged boundary conditions. The chains are ordered by twist, with `nsamples / ntwist` chains for each, and the optimizers minimize the average of the energies of the twists:

```python
import numpy as np

qtx.sites.Square(4, Nparticles=(8, 8), particle_type="spinful_fermion")
twists = np.random.default_rng(0).uniform(-np.pi, np.pi, (16, 2))
model = vaq.VAFQMC(
    qtx.operator.Hubbard(4.0),  # without twist
    tau=1.0,
    reference=vaq.uniform_terms(af=0.3),
    projector=vaq.uniform_terms(),
    twist=twists,
)
state = vaq.AFState(model)
sampler = vaq.AFSampler(state, nsamples=16 * 32, thermal_sweeps=10)  # 32 chains per twist
optimizer = vaq.SR(state)

for it in range(100):
    state.update(0.02 * optimizer.get_step(sampler.sweep()))
    print(it, optimizer.energy / 16, "+-", optimizer.energy_error / 16)
```

- After every parameter update, the reference state and the propagators of a twist are diagonalised once for all sweeps and measurements, whatever the number of chains of the twist, and once more with their derivatives for the gradient.
- With a twist the matrices and the weights are complex, which costs a few times the time and memory of the real case. The energy is still real: `sign` is the phase of the weight, and the estimators use its real part. With opposite angles for the two spins, the weights are complex at half filling as well, where they are positive without twist.
- The energy of every twist is its own ratio estimate, `vaq.reweighted_mean(sign, eloc, ntwist)`, with a bias of the order of the inverse number of chains of the twist. Use enough chains per twist; 2 is the minimum.
- `state.twist = new_twists` changes the twists without recompiling, e.g. to draw new random twists. The shape has to stay the same. The chains continue from the fields of the old twists, so sweep a few times before the next samples, e.g. `sampler.sweep(5)`.
- With several devices, the number of twists has to be a multiple of the number of devices.
- The gradient differentiates the propagators of every twist, so its time grows with the number of twists times the number of projector parameters: on the 16x16 stripe with 2048 chains on an A100, 2.3 s for one twist and 5.4 s for 64. These derivatives are held for `max_parallel / chains per twist` twists at a time, each the number of projector parameters times the size of the propagators. Set `max_parallel` for large lattices: without it, all twists of a device are handled at once.
- A twist along an axis needs unique nearest neighbors along it: it is not defined for an axis of 2 cells. Angles along open axes have to be 0.

### Examples

- [`examples/vafqmc_hubbard_16x16.py`](examples/vafqmc_hubbard_16x16.py): the 16x16 stripe benchmark of [varbench](https://github.com/varbench/varbench) at 1/8 hole doping and U = 8. The settings are constants at the top of the script.

### Reference

S. Sorella, *Systematically improvable mean-field variational ansatz for strongly correlated systems: Application to the Hubbard model*, Phys. Rev. B **107**, 115133 (2023), [arXiv:2101.07045](https://arxiv.org/abs/2101.07045).

## License

MIT, see [LICENSE](LICENSE).
