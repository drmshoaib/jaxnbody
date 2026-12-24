"""Behaviour of the forecast evaluator."""

import jax
import jax.numpy as jnp
import pytest

from jaxnbody import (
    GravitationalSystem,
    ReferenceModel,
    RolloutEvaluator,
    RolloutScore,
    SamplerSettings,
    SymplecticIntegrator,
    TrajectorySampler,
    TrajectorySet,
    VectorFieldModel,
)

SAMPLING: SamplerSettings = SamplerSettings(batch_size=64)


@pytest.fixture(scope="module")
def system() -> GravitationalSystem:
    """Return the system that generates the test trajectories."""
    return GravitationalSystem(gravitational_constant=1.0)


@pytest.fixture(scope="module")
def data(system: GravitationalSystem) -> TrajectorySet:
    """Return trajectories of three bodies over three time units."""
    sampler: TrajectorySampler = TrajectorySampler(
        integrator=SymplecticIntegrator(system=system, order=4), settings=SAMPLING
    )
    return sampler.sample(key=jax.random.PRNGKey(seed=0), trajectory_count=12, step_count=60)


def score_of_gravity(
    *, constant: float, system: GravitationalSystem, data: TrajectorySet
) -> RolloutScore:
    """Score Newtonian gravity with the given constant against the data."""
    model: ReferenceModel = ReferenceModel(
        system=GravitationalSystem(gravitational_constant=constant)
    )
    evaluator: RolloutEvaluator = RolloutEvaluator(
        model=model, system=system, substeps=SAMPLING.substeps
    )
    return evaluator.score(parameters=model.initialise(key=jax.random.PRNGKey(seed=0)), data=data)


def test_the_generating_system_forecasts_without_error(
    system: GravitationalSystem, data: TrajectorySet
) -> None:
    score: RolloutScore = score_of_gravity(constant=1.0, system=system, data=data)
    assert score.times.shape == (60,)
    assert float(score.times[-1]) == pytest.approx(3.0)
    assert float(jnp.max(score.position_errors)) < 1e-10
    assert float(jnp.max(score.energy_errors)) < 1e-5
    assert bool(jnp.all(score.valid_times == 3.0))


def test_a_worse_force_law_is_valid_for_a_shorter_time(
    system: GravitationalSystem, data: TrajectorySet
) -> None:
    close: RolloutScore = score_of_gravity(constant=1.1, system=system, data=data)
    far: RolloutScore = score_of_gravity(constant=1.5, system=system, data=data)
    assert float(jnp.median(far.valid_times)) < float(jnp.median(close.valid_times)) < 3.0
    assert bool(jnp.all(far.valid_times <= close.valid_times))
    assert float(jnp.median(far.position_errors[:, -1])) > float(
        jnp.median(close.position_errors[:, -1])
    )


def test_a_forecast_that_diverges_gets_the_capped_error(
    system: GravitationalSystem, data: TrajectorySet
) -> None:
    model: VectorFieldModel = VectorFieldModel(body_count=3, hidden_sizes=(4,))
    evaluator: RolloutEvaluator = RolloutEvaluator(model=model, system=system, error_cap=50.0)
    wild: tuple = tuple(
        (1e6 * weights, biases)
        for weights, biases in model.initialise(key=jax.random.PRNGKey(seed=1))
    )
    score: RolloutScore = evaluator.score(parameters=wild, data=data)
    assert bool(jnp.all(jnp.isfinite(score.position_errors)))
    assert float(jnp.max(score.position_errors)) == 50.0
    assert float(jnp.max(score.energy_errors)) == 50.0
    assert float(jnp.max(score.valid_times)) < 0.5
