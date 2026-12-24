"""Linear solves for matrices that are singular along symmetry directions."""

import jax.numpy as jnp
from jax import Array


class TruncatedSolver:
    """Solve linear systems through a truncated pseudo-inverse.

    Singular values below a fraction of the largest are discarded, which gives the
    minimum-norm solution when the matrix has a null space.
    """

    def __init__(self, *, relative_cutoff: float) -> None:
        """Create the solver.

        Args:
            relative_cutoff: Fraction of the largest singular value below which a
                singular value is treated as zero.
        """
        self.relative_cutoff: float = relative_cutoff

    def solve(self, *, matrix: Array, right_hand_side: Array) -> Array:
        """Return the minimum-norm least-squares solution of ``matrix @ x = right_hand_side``.

        Args:
            matrix: Array of shape ``(rows, columns)``.
            right_hand_side: Array of shape ``(rows,)``.

        Returns:
            The solution of shape ``(columns,)``.
        """
        inverse: Array = jnp.linalg.pinv(matrix, rtol=self.relative_cutoff)
        return inverse @ right_hand_side
