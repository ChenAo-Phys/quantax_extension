"""
Fermionic mean-field states optimized by their exact energy, migrated from quantax.

The models `GeneralDet`, `RestrictedDet`, `UnrestrictedDet`, `GeneralPf` and
`BCS` are those of `quantax.model`, re-exported here. They start from random
parameters, unlike the states of this package: `lattice_orbitals` and `fermi_sea`
give the plane-wave orbitals of the lattice that the determinant states start from,
and the paired states start from on-site singlets. The Wick contractions of
`quantax_extension.fermion_mf.wick` are also used by `quantax_extension.vafqmc`.
"""

from quantax.model import (
    GeneralDet,
    RestrictedDet,
    UnrestrictedDet,
    GeneralPf,
    BCS,
)
from .orbitals import lattice_orbitals, fermi_sea
from .wick import WickTerms, wick_terms, wick_expectation, contraction_matrix
from .minimize import MinimizeResult
from .state import (
    MeanFieldFermionState,
    GeneralDetState,
    RestrictedDetState,
    UnrestrictedDetState,
    GeneralPfState,
    BCS_State,
)
