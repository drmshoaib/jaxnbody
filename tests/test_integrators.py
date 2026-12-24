"""Behaviour of the symplectic integrators: accuracy, order, invariants and reversibility."""

import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from jaxnbody import (
    GravitationalSystem,
    OrbitSeed,
    PhaseState,
    ReferenceOrbits,
    RungeKuttaIntegrator,
    SymplecticIntegrator,
)
from jaxnbody.integrators import VectorField


def closure_error(*, integrator: SymplecticIntegrator, step_count: int) -> float:
    """Return how far a circular binary is from its start after exactly one period."""
    seed: OrbitSeed = ReferenceOrbits.circular_binary()
    final: PhaseState = integrator.flow(
        state=seed.state, masses=seed.masses, duration=seed.period, step_count=step_count
    )
    return float(jnp.linalg.norm(final.to_vector() - seed.state.to_vector()))


def test_circular_binary_closes_after_one_period(integrator: SymplecticIntegrator) -> None:
    assert closure_error(integrator=integrator, step_count=800) < 1e-7


def test_default_scheme_converges_at_fourth_order(integrator: SymplecticIntegrator) -> None:
    coarse: float = closure_error(integrator=integrator, step_count=100)
    fine: float = closure_error(integrator=integrator, step_count=200)
    assert 12.0 < coarse / fine < 20.0


def test_leapfrog_converges_at_second_order(system: GravitationalSystem) -> None:
    leapfrog: SymplecticIntegrator = SymplecticIntegrator(system=system, order=2)
    coarse: float = closure_error(integrator=leapfrog, step_count=200)
    fine: float = closure_error(integrator=leapfrog, step_count=400)
    assert 3.5 < coarse / fine < 4.5


def test_unsupported_order_is_rejected(system: GravitationalSystem) -> None:
    with pytest.raises(ValueError, match="order must be 2 or 4"):
        SymplecticIntegrator(system=system, order=3)


def test_energy_and_angular_momentum_are_conserved_on_the_figure_eight(
    system: GravitationalSystem, integrator: SymplecticIntegrator
) -> None:
    seed: OrbitSeed = ReferenceOrbits.figure_eight()
    final: PhaseState = integrator.flow(
        state=seed.state, masses=seed.masses, duration=seed.period, step_count=2000
    )
    before: Array = system.energy(state=seed.state, masses=seed.masses)
    after: Array = system.energy(state=final, masses=seed.masses)
    assert abs(float((after - before) / before)) < 1e-9
    np.testing.assert_allclose(system.angular_momentum(state=final), 0.0, atol=1e-12)


def test_trajectory_starts_at_the_initial_state_and_ends_at_the_flow(
    integrator: SymplecticIntegrator,
) -> None:
    seed: OrbitSeed = ReferenceOrbits.figure_eight()
    path: PhaseState = integrator.trajectory(
        state=seed.state, masses=seed.masses, duration=1.0, step_count=50
    )
    final: PhaseState = integrator.flow(
        state=seed.state, masses=seed.masses, duration=1.0, step_count=50
    )
    assert path.positions.shape == (51, 3, 2)
    np.testing.assert_array_equal(path.positions[0], seed.state.positions)
    np.testing.assert_allclose(path.positions[-1], final.positions, atol=1e-13)
    np.testing.assert_allclose(path.momenta[-1], final.momenta, atol=1e-13)


def test_integrating_backwards_returns_to_the_initial_state(
    integrator: SymplecticIntegrator,
) -> None:
    seed: OrbitSeed = ReferenceOrbits.figure_eight()
    forward: PhaseState = integrator.flow(
        state=seed.state, masses=seed.masses, duration=2.0, step_count=500
    )
    back: PhaseState = integrator.flow(
        state=forward, masses=seed.masses, duration=-2.0, step_count=500
    )
    np.testing.assert_allclose(back.to_vector(), seed.state.to_vector(), atol=1e-10)


class RotationField(VectorField):
    """Uniform rotation of every body's position into its momentum, with unit frequency."""

    def derivative(self, *, vector: Array, masses: Array) -> Array:
        """Return the derivative of the harmonic motion ``q' = p``, ``p' = -q``."""
        half: int = vector.shape[0] // 2
        return jnp.concatenate([vector[half:], -vector[:half]])


def test_runge_kutta_scheme_is_fourth_order_on_a_known_solution() -> None:
    integrator: RungeKuttaIntegrator = RungeKuttaIntegrator(field=RotationField())
    start: PhaseState = PhaseState(
        positions=jnp.array([[1.0, 0.0], [0.0, -0.5]]), momenta=jnp.array([[0.0, 0.3], [0.2, 0.0]])
    )
    exact: Array = jnp.cos(1.0) * start.positions + jnp.sin(1.0) * start.momenta
    errors: list[float] = []
    for step_count in (10, 20):
        end: PhaseState = integrator.flow(
            state=start, masses=jnp.ones(2), duration=1.0, step_count=step_count
        )
        errors.append(float(jnp.max(jnp.abs(end.positions - exact))))
    assert 14.0 < errors[0] / errors[1] < 18.0
