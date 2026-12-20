"""
VAFQMC for the 16x16 Hubbard model with periodic boundaries, U = 8 and 112 + 112
electrons (1/8 hole doping), with a stripe of length 8: the benchmark of
https://github.com/varbench/varbench/blob/main/Hubbard/square_256_P_112_8.md ,
whose VAFQMC energy is -194.215(7).
"""

import numpy as np
import jax.numpy as jnp
import quantax as qtx

qtx.set_default_dtype(jnp.float64)
from quantax_extension import vafqmc as vaq

L, W, U, TAU = 16, 8, 8.0, 1.3  # TAU is the total projection time
NSAMPLES, NITER, LR, NAVG, NMEAS = 1024, 300, 0.01, 50, 200

nel = L * L * (W - 1) // (2 * W)
qtx.sites.Grid([L, L], particle_type="spinful_fermion", Nparticles=(nel, nel))
qtx.set_random_seed(42)

# the reference state has an antiferromagnetic field vanishing at the domain walls;
# tprime=None keeps Sorella's Eq. (19), without the next-nearest-neighbor hopping
af = 0.4 * np.sin(np.pi * (np.arange(W) + 0.5) / W)
model = vaq.VAFQMC(
    qtx.operator.Hubbard(U),
    TAU,
    reference=vaq.stripe_terms(W, af=af, tprime=None),
    projector=vaq.stripe_terms(W, tprime=None),
)
state = vaq.AFState(model, max_parallel=(None, 64))
sampler = vaq.AFSampler(state, NSAMPLES)
optimizer = vaq.SR(state)

params = []
for it in range(NITER):
    state.update(LR * optimizer.get_step(sampler.sweep()))
    params.append(state.get_params_flatten())
    e, de = optimizer.energy / L**2, optimizer.energy_error / L**2
    print(f"iter {it}  E/N {e:.5f} +- {de:.5f}  sign {optimizer.sign:.3f}", flush=True)

# average the parameters over the last iterations, as in the VAFQMC paper
state.set_params_flatten(jnp.mean(jnp.stack(params[-NAVG:]), axis=0))
state.save("vafqmc_hubbard_16x16.eqx")
sampler.sweep(20)

# energy with fixed parameters; the chains are independent, the sweeps are not
num = den = 0
for _ in range(NMEAS):
    sign, _, eloc = state.measure(sampler.sweep().fields)
    num, den = num + np.asarray(sign * eloc), den + np.asarray(sign)
E = num.sum() / den.sum()
err = np.std(num - E * den) / (np.sqrt(NSAMPLES) * den.mean())
print(f"E = {E:.4f} +- {err:.4f}  E/N = {E / L**2:.6f}  sign {den.mean() / NMEAS:.3f}")
