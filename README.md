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

Requirements: Python 3.11-3.13, `jax>=0.8`, `equinox`, `quantax 0.4.x` and `fermix>=0.2.0` (for `slogdet(..., return_inv=True)`).

## VAFQMC

The ansatz applies a projector to a mean-field reference state. The projector alternates one-body propagators with Hubbard-Stratonovich decoupled interaction factors. Everything is differentiable: the mean-field parameters of the reference state and of the projector are optimized together with the Trotter steps. Use stochastic reconfiguration (SR) or Adam for this. By default all one-body propagators share the projector parameters; with `VAFQMC(..., per_slice=True)` each of them has its own.

- **Gaussian-state backends**:
  - `det`: Slater determinants, one block per spin when `(Nup, Ndown)` is conserved.
  - `bcs`: Nambu determinants, for singlet pairing.
  - `hfb`: general Hartree-Fock-Bogoliubov states, with the sign from Pfaffians. Use it when `S_z` is not conserved.

  By default the cheapest compatible backend is chosen.
- **Mean-field parametrizations**: chemical potentials, spin fields (collinear or not), hoppings and singlet pairings, each with its own site grouping. There are also ready-made sets: the stripe set (Eq. 19 of the paper) and the uniform set (Eq. 21).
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

### Examples

- [`examples/vafqmc_hubbard_16x16.py`](examples/vafqmc_hubbard_16x16.py): the 16x16 stripe benchmark of [varbench](https://github.com/varbench/varbench) at 1/8 hole doping and U = 8. The settings are constants at the top of the script.

### Reference

S. Sorella, *Systematically improvable mean-field variational ansatz for strongly correlated systems: Application to the Hubbard model*, Phys. Rev. B **107**, 115133 (2023), [arXiv:2101.07045](https://arxiv.org/abs/2101.07045).

## Fermion mean field

The energy of a mean-field state follows exactly from its one-body density matrices by Wick's theorem. No sampling is needed, so the states are optimized with exact gradients.

| State | Model | Wavefunction |
| --- | --- | --- |
| `GeneralDetState` | `GeneralDet` (from quantax) | Slater determinant, orbitals of any spin |
| `RestrictedDetState` | `RestrictedDet` | one set of orbitals for both spins, `Nup = Ndown` |
| `UnrestrictedDetState` | `UnrestrictedDet` | separate orbitals for each spin |
| `SingletPairState` | `SingletPair` (from quantax) | singlet BCS state |
| `GeneralPfState` | `GeneralPf` (from quantax) | general Pfaffian (Hartree-Fock-Bogoliubov) state |

- `get_step(H)` gives the exact energy gradient, and `state.energy` the energy before the step.
- `get_loss_fn(H)` gives the energy as a function of the parameters, for optimizers like BFGS.
- `mf_expectation(op)` measures any quantax operator exactly. Spin operators are mapped to Abrikosov fermions.
- The states are `quantax.state.Variational` states of their models, so a trained state can also be sampled.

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

## License

MIT, see [LICENSE](LICENSE).
