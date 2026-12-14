"""
Fermionic mean-field states optimized by their exact energy, migrated from quantax.

The models `GeneralDet`, `GeneralPf` and `SingletPair` are those of `quantax.model`,
re-exported here. The Wick contractions of `quantax_extension.fermion_mf.wick` are
also used by `quantax_extension.vafqmc`.
"""

from quantax.model import GeneralDet, GeneralPf, SingletPair
from .model import RestrictedDet, UnrestrictedDet
from .wick import WickTerms, wick_terms, wick_expectation, contraction_matrix
from .state import (
    MeanFieldFermionState,
    GeneralDetState,
    RestrictedDetState,
    UnrestrictedDetState,
    GeneralPfState,
    SingletPairState,
)
