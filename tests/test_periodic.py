"""Behaviour of the periodic-orbit solver: refinement, symplecticity and linear stability."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from jaxnbody import (
    GravitationalSystem,
    OrbitSeed,
    PeriodicOrbit,
    PeriodicOrbitSolver,
    PhaseState,
    ReferenceOrbits,
    SymplecticIntegrator,
)


@pytest.fixture
def solver(integrator: SymplecticIntegrator) -> PeriodicOrbitSolver:
    """Return a solver for the equal-mass three-body problem."""
    seed: OrbitSeed = ReferenceOrbits.figure_eight()
    return PeriodicOrbitSolver(integrator=integrator, masses=seed.masses, step_count=1000)


@pytest.fixture
def refined(solver: PeriodicOrbitSolver) -> PeriodicOrbit:
    """Return the figure-eight orbit recovered from a perturbed initial state."""
    seed: OrbitSeed = ReferenceOrbits.figure_eight()
    noise: Array = 1e-3 * jax.random.normal(key=jax.random.PRNGKey(seed=1), shape=(12,))
    perturbed: PhaseState = PhaseState.from_vector(
        vector=seed.state.to_vector() + noise, body_count=3, dimension=2
    )
    return solver.refine(state=perturbed, period=seed.period)


def test_newton_iteration_closes_a_perturbed_figure_eight(refined: PeriodicOrbit) -> None:
    assert refined.residual_history[0] > 1e-4
    assert refined.residual_history[-1] < 1e-10
    assert len(refined.residual_history) <= 10


def test_refined_orbit_has_the_invariants_of_the_figure_eight(
    system: GravitationalSystem, refined: PeriodicOrbit
) -> None:
    seed: OrbitSeed = ReferenceOrbits.figure_eight()
    expected: Array = system.energy(state=seed.state, masses=seed.masses)
    found: Array = system.energy(state=refined.state, masses=seed.masses)
    np.testing.assert_allclose(found, expected, rtol=1e-6)
    np.testing.assert_allclose(system.angular_momentum(state=refined.state), 0.0, atol=1e-10)
    np.testing.assert_allclose(jnp.sum(refined.state.momenta, axis=0), [0.0, 0.0], atol=1e-10)


def test_monodromy_matrix_is_symplectic(solver: PeriodicOrbitSolver) -> None:
    seed: OrbitSeed = ReferenceOrbits.figure_eight()
    monodromy: Array = solver.monodromy(state=seed.state, period=seed.period)
    identity: Array = jnp.eye(6)
    zero: Array = jnp.zeros(shape=(6, 6))
    form: Array = jnp.block([[zero, identity], [-identity, zero]])
    np.testing.assert_allclose(monodromy.T @ form @ monodromy, form, atol=1e-8)


def test_figure_eight_is_linearly_stable(
    solver: PeriodicOrbitSolver, refined: PeriodicOrbit
) -> None:
    multipliers: Array = solver.floquet_multipliers(state=refined.state, period=refined.period)
    assert multipliers.shape == (12,)
    assert float(jnp.max(jnp.abs(jnp.abs(multipliers) - 1.0))) < 1e-4


def test_residual_measures_how_far_an_orbit_is_from_closing(
    solver: PeriodicOrbitSolver, refined: PeriodicOrbit
) -> None:
    seed: OrbitSeed = ReferenceOrbits.figure_eight()
    published: Array = jnp.linalg.norm(solver.residual(state=seed.state, period=seed.period))
    improved: Array = jnp.linalg.norm(solver.residual(state=refined.state, period=seed.period))
    assert 1e-9 < float(published) < 1e-5
    assert float(improved) < 1e-10
