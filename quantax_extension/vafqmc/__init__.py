"""Variational auxiliary-field quantum Monte Carlo on top of quantax."""

from .hamiltonian import (
    HubbardTerms,
    parse_hubbard,
    check_lattice,
    site_cells,
    twist_phases,
)
from .meanfield import (
    MFHamiltonian,
    MFTerm,
    mean_field,
    chemical_potential,
    spin_field,
    hopping,
    hopping_anisotropy,
    singlet_pairing,
    stripe_terms,
    uniform_terms,
    site_field_terms,
)
from .backend import Backend, DetBackend, NambuBackend, HFBBackend, make_backend
from ..fermion_mf.wick import WickTerms, wick_terms, wick_expectation
from .model import VAFQMC, Shared, propagate, measure
from .state import AFState
from .sampler import AFSampler, AFSamples
from .optimizer import SR, Estimate, reweighted_mean
