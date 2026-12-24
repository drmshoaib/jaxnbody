"""Behaviour of rollout training, on problems small enough for a test."""

import jax
import jax.numpy as jnp
import pytest
from jax import Array

from jaxnbody import (
    GravitationalSystem,
    PairwiseHamiltonianModel,
    RolloutTrainer,
    SamplerSettings,
    SymplecticIntegrator,
    TrainedModel,
    TrainingSettings,
    TrajectorySampler,
    TrajectorySet,
)
from jaxnbody.networks import Parameters

SETTINGS: TrainingSettings = TrainingSettings(
    iteration_count=400, batch_size=32, window_length=6, learning_rate=1e-2
)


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
    """Return a trainer for the small pairwise model."""
    return RolloutTrainer(model=model, settings=SETTINGS)


@pytest.fixture(scope="module")
def trained(trainer: RolloutTrainer, data: TrajectorySet) -> TrainedModel:
    """Return the model trained on all the trajectories."""
    return trainer.fit(key=jax.random.PRNGKey(seed=1), data=data)


def test_training_reduces_the_rollout_loss(trained: TrainedModel) -> None:
    assert trained.loss_history.shape == (SETTINGS.iteration_count,)
    assert float(jnp.mean(trained.loss_history[-20:])) < 0.02 * float(
        jnp.mean(trained.loss_history[:20])
    )


def test_trajectories_alone_recover_the_inverse_square_law(
    model: PairwiseHamiltonianModel, trained: TrainedModel
) -> None:
    distances: Array = jnp.array([1.0, 1.5, 2.0, 2.5])
    attraction: Array = model.system(parameters=trained.parameters).attraction(distances=distances)
    assert float(jnp.max(jnp.abs(attraction * distances**2 - 1.0))) < 0.1


def test_training_is_reproducible(
    trainer: RolloutTrainer, data: TrajectorySet, trained: TrainedModel
) -> None:
    again: TrainedModel = trainer.fit(key=jax.random.PRNGKey(seed=1), data=data)
    assert bool(jnp.all(again.loss_history == trained.loss_history))


def test_only_the_requested_trajectories_are_used(
    trainer: RolloutTrainer, data: TrajectorySet
) -> None:
    spoiled: TrajectorySet = data._replace(
        positions=data.positions.at[8:].set(jnp.nan), momenta=data.momenta.at[8:].set(jnp.nan)
    )
    restricted: TrainedModel = trainer.fit(
        key=jax.random.PRNGKey(seed=2), data=spoiled, trajectory_count=8
    )
    unrestricted: TrainedModel = trainer.fit(key=jax.random.PRNGKey(seed=2), data=spoiled)
    assert bool(jnp.all(jnp.isfinite(restricted.loss_history)))
    assert not bool(jnp.all(jnp.isfinite(unrestricted.loss_history)))


def test_ensemble_members_differ_and_can_be_taken_apart(
    trainer: RolloutTrainer, data: TrajectorySet
) -> None:
    ensemble: TrainedModel = trainer.fit_ensemble(
        key=jax.random.PRNGKey(seed=3), data=data, member_count=2
    )
    first: Parameters = RolloutTrainer.member(trained=ensemble, index=0)
    second: Parameters = RolloutTrainer.member(trained=ensemble, index=1)
    assert ensemble.loss_history.shape == (2, SETTINGS.iteration_count)
    assert first[0][0].shape == (1, 16)
    assert not bool(jnp.all(first[0][0] == second[0][0]))
    assert float(jnp.mean(ensemble.loss_history[:, -20:])) < 0.02 * float(
        jnp.mean(ensemble.loss_history[:, :20])
    )


def test_trajectories_shorter_than_a_window_are_rejected(
    trainer: RolloutTrainer, data: TrajectorySet
) -> None:
    short: TrajectorySet = data._replace(
        positions=data.positions[:, :6], momenta=data.momenta[:, :6]
    )
    with pytest.raises(ValueError, match="shorter"):
        trainer.windows(data=short)
