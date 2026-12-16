import sys

import numpy as np


def xp_from(*values):
    """
    The array module to compute with: `jax.numpy` if any of `values` is a JAX array or
    tracer, otherwise `numpy`.

    A profile whose constructor converts its parameters to others cannot be passed `xp`.
    It passes this function every parameter that enters the conversion, because any one of
    them can be the traced one while the rest are fixed.

    JAX is looked up rather than imported: no value can be a JAX array in a process that
    has not imported it.
    """
    jax = sys.modules.get("jax")

    if jax is None or not any(isinstance(value, jax.Array) for value in values):
        return np

    import jax.numpy as jnp

    return jnp
