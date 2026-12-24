"""Behaviour of the mass estimator: recovery from clean and noisy position data."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from jaxnbody import (
    MassEstimate,
    MassEstimator,
    OrbitSeed,
    ReferenceOrbits,
    SymplecticIntegrator,
)

STEP_COUNT: int = 400


@pytest.fixture
def estimator(integrator: SymplecticIntegrator) -> MassEstimator:
    """Return an estimator that differentiates through 400 integration steps."""
    return MassEstimator(integrator=integrator, step_count=STEP_COUNT)


def observe(*, estimator: MassEstimator, noise_level: float) -> Array:
    """Return positions of the reference triple, with optional Gaussian noise."""
    seed: OrbitSeed = ReferenceOrbits.unequal_triple()
    clean: Array = estimator.predicted_positions(
        masses=seed.masses,
        initial_positions=seed.state.positions,
        initial_velocities=seed.state.momenta / seed.masses[:, None],
        duration=seed.period,
    )
    noise: Array = jax.random.normal(key=jax.random.PRNGKey(seed=7), shape=clean.shape)
    return clean + noise_level * noise


def fit(*, estimator: MassEstimator, observed: Array) -> MassEstimate:
    """Fit the masses of the reference triple, starting from three unit masses."""
    seed: OrbitSeed = ReferenceOrbits.unequal_triple()
    return estimator.fit(
        observed_positions=observed,
        initial_positions=seed.state.positions,
        initial_velocities=seed.state.momenta / seed.masses[:, None],
        duration=seed.period,
        initial_masses=jnp.ones(3),
    )


def test_masses_are_recovered_from_clean_positions(estimator: MassEstimator) -> None:
    truth: Array = ReferenceOrbits.unequal_triple().masses
    estimate: MassEstimate = fit(
        estimator=estimator, observed=observe(estimator=estimator, noise_level=0.0)
    )
    np.testing.assert_allclose(estimate.masses, truth, rtol=1e-8)
    assert float(estimate.residual_rms) < 1e-9


def test_noisy_positions_give_estimates_within_their_standard_errors(
    estimator: MassEstimator,
) -> None:
    truth: Array = ReferenceOrbits.unequal_triple().masses
    estimate: MassEstimate = fit(
        estimator=estimator, observed=observe(estimator=estimator, noise_level=1e-3)
    )
    errors: Array = jnp.abs(estimate.masses - truth)
    assert bool(jnp.all(estimate.standard_errors > 0.0))
    assert bool(jnp.all(errors < 4.0 * estimate.standard_errors))
    assert float(jnp.max(errors)) < 1e-2
    np.testing.assert_allclose(estimate.residual_rms, 1e-3, rtol=0.1)
