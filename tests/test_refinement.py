"""Behaviour of the Gauss-Newton refinement of a trained model."""

import jax
import jax.numpy as jnp
import pytest
from jax import Array

from jaxnbody import (
    GaussNewtonRefiner,
    GravitationalSystem,
    PairwiseHamiltonianModel,
    RefinedModel,
    RefinementSettings,
    RolloutTrainer,
    SamplerSettings,
    SymplecticIntegrator,
    TrainedModel,
    TrainingSettings,
    TrajectorySampler,
    TrajectorySet,
)

DISTANCES: Array = jnp.array([1.0, 1.5, 2.0, 2.5])


@pytest.fixture(scope="module")
def data() -> TrajectorySet:
    """Return clean training trajectories of three bodies."""
    system: GravitationalSystem = GravitationalSystem(gravitational_constant=1.0)
    sampler: TrajectorySampler = TrajectorySampler(
        integrator=SymplecticIntegrator(system=system, order=4),
        settings=SamplerSettings(batch_size=96),
    )
    return sampler.sample(key=jax.random.PRNGKey(seed=0), trajectory_count=48, step_count=40)


@pytest.fixture(scope="module")
def model() -> PairwiseHamiltonianModel:
    """Return a small pairwise model."""
    return PairwiseHamiltonianModel(hidden_sizes=(16, 16))


@pytest.fixture(scope="module")
def trainer(model: PairwiseHamiltonianModel) -> RolloutTrainer:
    """Return a trainer that stops well short of convergence."""
    settings: TrainingSettings = TrainingSettings(
        iteration_count=300, batch_size=32, window_length=6, learning_rate=1e-2
    )
    return RolloutTrainer(model=model, settings=settings)


@pytest.fixture(scope="module")
def trained(trainer: RolloutTrainer, data: TrajectorySet) -> TrainedModel:
    """Return the model after first-order training."""
    return trainer.fit(key=jax.random.PRNGKey(seed=1), data=data)


@pytest.fixture(scope="module")
def refined(trainer: RolloutTrainer, trained: TrainedModel, data: TrajectorySet) -> RefinedModel:
    """Return the model after two Gauss-Newton iterations over uneven chunks."""
    refiner: GaussNewtonRefiner = GaussNewtonRefiner(
        trainer=trainer, settings=RefinementSettings(iteration_count=2, chunk_size=500)
    )
    return refiner.refine(parameters=trained.parameters, data=data)


def force_error(*, model: PairwiseHamiltonianModel, parameters: tuple) -> float:
    """Return the largest relative departure of the learned attraction from 1/r^2."""
    attraction: Array = model.system(parameters=parameters).attraction(distances=DISTANCES)
    return float(jnp.max(jnp.abs(attraction * DISTANCES**2 - 1.0)))


def test_refinement_never_raises_the_loss(refined: RefinedModel) -> None:
    assert len(refined.loss_history) == 3
    assert refined.loss_history[1] <= refined.loss_history[0]
    assert refined.loss_history[2] <= refined.loss_history[1]
    assert refined.loss_history[2] < 0.1 * refined.loss_history[0]


def test_refinement_brings_the_force_law_closer_to_newton(
    model: PairwiseHamiltonianModel, trained: TrainedModel, refined: RefinedModel
) -> None:
    before: float = force_error(model=model, parameters=trained.parameters)
    after: float = force_error(model=model, parameters=refined.parameters)
    assert after < 0.2 * before
    assert after < 5e-3


def test_only_the_output_layer_changes(trained: TrainedModel, refined: RefinedModel) -> None:
    for before, after in zip(trained.parameters[:-1], refined.parameters[:-1], strict=True):
        assert bool(jnp.all(before[0] == after[0]))
        assert bool(jnp.all(before[1] == after[1]))
    assert not bool(jnp.all(trained.parameters[-1][0] == refined.parameters[-1][0]))


def test_a_step_that_does_not_lower_the_loss_is_rejected(
    trainer: RolloutTrainer, refined: RefinedModel, data: TrajectorySet
) -> None:
    overshooting: GaussNewtonRefiner = GaussNewtonRefiner(
        trainer=trainer,
        settings=RefinementSettings(iteration_count=1, chunk_size=2000, step_fractions=(1e6,)),
    )
    kept: RefinedModel = overshooting.refine(parameters=refined.parameters, data=data)
    assert kept.loss_history[1] == pytest.approx(kept.loss_history[0], rel=1e-9)
    assert bool(jnp.all(kept.parameters[-1][0] == refined.parameters[-1][0]))
