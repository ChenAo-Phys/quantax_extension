import os
import sys
import warnings

# CPU tests: the shared GPU is not touched. Set XLA_FLAGS, e.g.
# "--xla_force_host_platform_device_count=4", to emulate several devices.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import jax

jax.config.update("jax_enable_x64", True)

import quantax as qtx
import quantax.symmetry.common_symmetries as common_symmetries
from quantax.sites import Sites
from fermix import FermixFallbackWarning

warnings.filterwarnings("ignore", category=FermixFallbackWarning)


def _reset_globals():
    qtx.set_random_seed(42)
    # before the dtype, which a lattice with complex boundary conditions restricts
    Sites._SITES = None
    qtx.set_default_dtype(jax.numpy.float64)
    # The Identity / Z2Inversion symmetries are memoized module-level singletons
    # whose cached QuSpin basis would otherwise outlive the lattice and lock its
    # dimension across tests.
    common_symmetries._Identity = None
    common_symmetries._Z2Inverse = dict()


@pytest.fixture(autouse=True)
def reset_quantax_globals():
    """quantax allows a single `Sites` per process: reset it, and the symmetries
    memoized for it, around every test."""
    _reset_globals()
    yield
    _reset_globals()
