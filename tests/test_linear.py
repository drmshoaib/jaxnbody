"""Behaviour of the truncated linear solver and of settings validation."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from pydantic import ValidationError

from jaxnbody import LeastSquaresSettings, NewtonSettings, TruncatedSolver


def test_regular_system_is_solved_exactly() -> None:
    matrix: Array = jnp.array([[2.0, 1.0], [1.0, 3.0]])
    solution: Array = TruncatedSolver(relative_cutoff=1e-8).solve(
        matrix=matrix, right_hand_side=jnp.array([3.0, 5.0])
    )
    np.testing.assert_allclose(matrix @ solution, [3.0, 5.0], atol=1e-12)


def test_singular_system_returns_the_minimum_norm_solution() -> None:
    matrix: Array = jnp.array([[1.0, 1.0], [1.0, 1.0]])
    solution: Array = TruncatedSolver(relative_cutoff=1e-8).solve(
        matrix=matrix, right_hand_side=jnp.array([2.0, 2.0])
    )
    np.testing.assert_allclose(solution, [1.0, 1.0], atol=1e-12)


def test_settings_reject_values_that_are_not_positive() -> None:
    with pytest.raises(ValidationError):
        NewtonSettings(tolerance=-1.0)
    with pytest.raises(ValidationError):
        LeastSquaresSettings(max_iterations=0)
