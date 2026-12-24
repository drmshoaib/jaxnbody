"""Behaviour of the central-configuration solver against known and derived results."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from jaxnbody import (
    CentralConfiguration,
    CentralConfigurationSolver,
    GravitationalSystem,
)


@pytest.fixture
def solver(system: GravitationalSystem) -> CentralConfigurationSolver:
    """Return a central-configuration solver with default settings."""
    return CentralConfigurationSolver(system=system)


def pairwise_distances(*, positions: Array) -> np.ndarray:
    """Return the sorted mutual distances of a configuration."""
    separations: Array = positions[:, None, :] - positions[None, :, :]
    distances: np.ndarray = np.asarray(jnp.sqrt(jnp.sum(separations**2, axis=-1)))
    return np.sort(distances[np.triu_indices(n=positions.shape[0], k=1)])


def test_three_unequal_masses_settle_on_the_lagrange_equilateral_triangle(
    solver: CentralConfigurationSolver,
) -> None:
    start: Array = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.4, 0.8]])
    masses: Array = jnp.array([1.0, 2.0, 3.0])
    found: CentralConfiguration = solver.solve(positions=start, masses=masses)
    sides: np.ndarray = pairwise_distances(positions=found.positions)
    assert float(found.residual_norm) < 1e-11
    np.testing.assert_allclose(sides, sides[0], rtol=1e-10)


def test_four_equal_masses_near_a_square_settle_on_the_square(
    solver: CentralConfigurationSolver,
) -> None:
    start: Array = jnp.array([[1.0, 0.05], [-0.03, 1.0], [-1.0, 0.0], [0.02, -0.96]])
    found: CentralConfiguration = solver.solve(positions=start, masses=jnp.ones(4))
    distances: np.ndarray = pairwise_distances(positions=found.positions)
    np.testing.assert_allclose(distances[:4], distances[0], rtol=1e-10)
    np.testing.assert_allclose(distances[4:], np.sqrt(2.0) * distances[0], rtol=1e-10)


def test_solution_is_scaled_to_unit_inertia_about_the_origin(
    solver: CentralConfigurationSolver, system: GravitationalSystem
) -> None:
    start: Array = jnp.array([[3.0, 3.0], [5.0, 3.0], [3.7, 4.9]])
    masses: Array = jnp.array([1.0, 2.0, 3.0])
    found: CentralConfiguration = solver.solve(positions=start, masses=masses)
    centre: Array = system.centre_of_mass(positions=found.positions, masses=masses)
    inertia: Array = system.moment_of_inertia(positions=found.positions, masses=masses)
    np.testing.assert_allclose(centre, [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(inertia, 1.0, atol=1e-12)
    assert float(found.multiplier) > 0.0


def test_residual_separates_central_from_non_central_configurations(
    solver: CentralConfigurationSolver,
) -> None:
    masses: Array = jnp.array([1.0, 2.0, 3.0])
    scalene: Array = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.4, 0.8]])
    height: float = float(np.sqrt(3.0) / 2.0)
    equilateral: Array = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.5, height]])
    assert float(jnp.linalg.norm(solver.residual(positions=scalene, masses=masses))) > 1e-2
    assert float(jnp.linalg.norm(solver.residual(positions=equilateral, masses=masses))) < 1e-12


def test_rhombus_family_obeys_the_closed_form_mass_relation(
    solver: CentralConfigurationSolver,
) -> None:
    mass_ratios: Array = jnp.array([0.5, 1.0, 2.0, 4.0])
    square: Array = jnp.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    starts: Array = jnp.tile(square, reps=(4, 1, 1))
    masses: Array = jnp.stack([jnp.ones(4), jnp.ones(4), mass_ratios, mass_ratios], axis=1)
    found: CentralConfiguration = solver.solve_batch(positions=starts, masses=masses)
    assert found.positions.shape == (4, 4, 2)
    assert float(jnp.max(found.residual_norm)) < 1e-10
    for index in range(4):
        half_width: float = float(jnp.linalg.norm(found.positions[index, 0]))
        half_height: float = float(jnp.linalg.norm(found.positions[index, 2]))
        side_cubed: float = (half_width**2 + half_height**2) ** 1.5
        predicted: float = (half_height**3 * (8.0 * half_width**3 - side_cubed)) / (
            half_width**3 * (8.0 * half_height**3 - side_cubed)
        )
        np.testing.assert_allclose(predicted, float(mass_ratios[index]), rtol=1e-9)
        assert 1.0 / np.sqrt(3.0) < half_height / half_width < np.sqrt(3.0)
