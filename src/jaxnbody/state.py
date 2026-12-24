"""Phase-space state shared by every solver in the package."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

jax.config.update("jax_enable_x64", True)


class PhaseState(NamedTuple):
    """Positions and momenta of an N-body system.

    Both arrays have shape ``(body_count, dimension)``. A trajectory is stored in
    the same structure with one extra leading axis for time. The class is a named
    tuple so that JAX treats it as a pytree and can differentiate through it.
    """

    positions: Array
    momenta: Array

    def to_vector(self) -> Array:
        """Return the state as one flat vector, positions first and momenta second."""
        return jnp.concatenate([self.positions.ravel(), self.momenta.ravel()])

    @classmethod
    def from_vector(cls, *, vector: Array, body_count: int, dimension: int) -> "PhaseState":
        """Rebuild a state from the flat vector produced by ``to_vector``.

        Args:
            vector: Flat array of length ``2 * body_count * dimension``.
            body_count: Number of bodies.
            dimension: Spatial dimension of each position.

        Returns:
            The state with positions and momenta of shape ``(body_count, dimension)``.
        """
        half: int = body_count * dimension
        shape: tuple[int, int] = (body_count, dimension)
        return cls(positions=vector[:half].reshape(shape), momenta=vector[half:].reshape(shape))
