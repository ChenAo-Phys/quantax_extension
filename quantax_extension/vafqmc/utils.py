from __future__ import annotations
import numpy as np
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike


class Frozen:
    """
    A constant numpy array stored in an ``equinox.Module``.

    Equinox treats every inexact array, numpy arrays included, as a trainable leaf.
    Constant data of a model (bare hopping matrices, templates of the mean-field
    Hamiltonian, ...) is wrapped in this class and stored in a static field, which
    hides it from the parameter filters. The wrapper is hashed by identity, so a
    model keeps hitting the same compiled functions as long as it is derived from
    the same instance, e.g. after a parameter update.
    """

    __slots__ = ("value",)

    def __init__(self, value):
        value = np.array(value)
        value.setflags(write=False)
        self.value = value

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other) -> bool:
        return self is other

    def __repr__(self) -> str:
        return f"Frozen(shape={self.value.shape}, dtype={self.value.dtype})"

    @property
    def shape(self) -> tuple[int, ...]:
        return self.value.shape

    def array(self, dtype: DTypeLike | None = None) -> jax.Array:
        """The constant as a jax array."""
        return jnp.asarray(self.value, dtype=dtype)


def require_x64(dtype: DTypeLike) -> None:
    """Raise if ``dtype`` needs double precision but x64 is disabled in jax."""
    if jnp.finfo(dtype).bits == 64 and not jax.config.jax_enable_x64:
        raise RuntimeError(
            "VAFQMC runs in double precision by default. Enable it with "
            "`quantax.set_default_dtype(jnp.float64)` or "
            '`jax.config.update("jax_enable_x64", True)` before building the model, '
            "or pass `dtype=jnp.float32` explicitly."
        )


class Static:
    """
    An arbitrary constant Python object stored in a static field of an
    ``equinox.Module``, hashed by identity like `Frozen`.
    """

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __hash__(self) -> int:
        return id(self)

    def __eq__(self, other) -> bool:
        return self is other

    def __repr__(self) -> str:
        return f"Static({type(self.value).__name__})"
