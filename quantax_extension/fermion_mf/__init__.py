"""
Fermionic mean-field states optimized by their exact energy, migrated from quantax.

The models `GeneralDet`, `GeneralPf` and `SingletPair` are those of `quantax.model`,
re-exported here.
"""

from quantax.model import GeneralDet, GeneralPf, SingletPair
from .model import RestrictedDet, UnrestrictedDet
from .state import (
    MeanFieldFermionState,
    GeneralDetState,
    RestrictedDetState,
    UnrestrictedDetState,
    GeneralPfState,
    SingletPairState,
)
