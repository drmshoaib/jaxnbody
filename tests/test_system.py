"""Behaviour of the gravitational system: forces, energy and conserved quantities."""

import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxnbody import GravitationalSystem, OrbitSeed, PhaseState, ReferenceOrbits


def test_force_matches_the_pairwise_newtonian_sum() -> None:
    system: GravitationalSystem = GravitationalSystem(gravitational_constant=2.0)
    positions: Array = jnp.array([[0.0, 0.0], [1.0, 0.2], [-0.4, 0.9], [0.3, -1.1]])
    masses: Array = jnp.array([1.0, 2.0, 0.5, 1.5])
    expected: np.ndarray = np.zeros(shape=(4, 2))
    for first in range(4):
        for second in range(4):
            if first != second:
                separation: np.ndarray = np.asarray(positions[second] - positions[first])
                pull: float = 2.0 * float(masses[first]) * float(masses[second])
                expected[first] += pull * separation / np.linalg.norm(separation) ** 3
    np.testing.assert_allclose(
        system.force(positions=positions, masses=masses), expected, atol=1e-12
    )


def test_accelerations_do_not_depend_on_the_mass_of_the_body_itself(
    system: GravitationalSystem,
) -> None:
    positions: Array = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.2, 0.7]])
    light: Array = system.accelerations(positions=positions, masses=jnp.array([1.0, 2.0, 3.0]))
    heavy: Array = system.accelerations(positions=positions, masses=jnp.array([9.0, 2.0, 3.0]))
    np.testing.assert_allclose(light[0], heavy[0], atol=1e-12)


def test_circular_binary_has_the_textbook_energy_and_angular_momentum(
    system: GravitationalSystem,
) -> None:
    seed: OrbitSeed = ReferenceOrbits.circular_binary()
    energy: Array = system.energy(state=seed.state, masses=seed.masses)
    spin: Array = system.angular_momentum(state=seed.state)
    np.testing.assert_allclose(energy, -0.5, atol=1e-12)
    np.testing.assert_allclose(spin, np.sqrt(0.5), atol=1e-12)


def test_moment_of_inertia_is_measured_about_the_centre_of_mass(
    system: GravitationalSystem,
) -> None:
    positions: Array = jnp.array([[2.0, 1.0], [4.0, 1.0]])
    masses: Array = jnp.array([1.0, 3.0])
    centre: Array = system.centre_of_mass(positions=positions, masses=masses)
    inertia: Array = system.moment_of_inertia(positions=positions, masses=masses)
    np.testing.assert_allclose(centre, [3.5, 1.0], atol=1e-12)
    np.testing.assert_allclose(inertia, 1.0 * 1.5**2 + 3.0 * 0.5**2, atol=1e-12)


def test_phase_state_survives_a_round_trip_through_a_flat_vector() -> None:
    state: PhaseState = ReferenceOrbits.figure_eight().state
    rebuilt: PhaseState = PhaseState.from_vector(
        vector=state.to_vector(), body_count=3, dimension=2
    )
    np.testing.assert_array_equal(rebuilt.positions, state.positions)
    np.testing.assert_array_equal(rebuilt.momenta, state.momenta)
