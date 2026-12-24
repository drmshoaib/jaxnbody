"""Behaviour of the trajectory sampler and the sets it returns."""

import jax
import jax.numpy as jnp
import pytest
from jax import Array

from jaxnbody import (
    GravitationalSystem,
    PhaseState,
    SamplerSettings,
    SymplecticIntegrator,
    TrajectorySampler,
    TrajectorySet,
)

SETTINGS: SamplerSettings = SamplerSettings(batch_size=24)


@pytest.fixture(scope="module")
def sampler() -> TrajectorySampler:
    """Return a sampler that simulates small batches."""
    system: GravitationalSystem = GravitationalSystem(gravitational_constant=1.0)
    return TrajectorySampler(
        integrator=SymplecticIntegrator(system=system, order=4), settings=SETTINGS
    )


@pytest.fixture(scope="module")
def trajectories(sampler: TrajectorySampler) -> TrajectorySet:
    """Return a set that needs more than one batch of candidates."""
    return sampler.sample(key=jax.random.PRNGKey(seed=0), trajectory_count=30, step_count=40)


def test_sampler_returns_the_requested_number_of_trajectories(
    trajectories: TrajectorySet,
) -> None:
    assert trajectories.positions.shape == (30, 41, 3, 2)
    assert trajectories.momenta.shape == (30, 41, 3, 2)
    assert trajectories.masses.shape == (3,)
    assert trajectories.time_step == SETTINGS.time_step


def test_every_trajectory_avoids_close_encounters_and_escapes(
    trajectories: TrajectorySet,
) -> None:
    assert float(jnp.min(trajectories.pair_distances())) > SETTINGS.minimum_distance
    assert float(jnp.max(jnp.abs(trajectories.positions))) < SETTINGS.maximum_extent


def test_centre_of_mass_stays_at_rest_at_the_origin(trajectories: TrajectorySet) -> None:
    assert float(jnp.max(jnp.abs(jnp.mean(trajectories.positions, axis=2)))) < 1e-9
    assert float(jnp.max(jnp.abs(jnp.sum(trajectories.momenta, axis=2)))) < 1e-10


def test_trajectories_obey_newtonian_gravity(trajectories: TrajectorySet) -> None:
    system: GravitationalSystem = GravitationalSystem(gravitational_constant=1.0)

    def energy(positions: Array, momenta: Array) -> Array:
        return system.energy(
            state=PhaseState(positions=positions, momenta=momenta), masses=trajectories.masses
        )

    energies: Array = jax.vmap(jax.vmap(energy))(trajectories.positions, trajectories.momenta)
    assert float(jnp.max(jnp.abs(energies / energies[:, :1] - 1.0))) < 1e-5


def test_sampling_is_reproducible_and_depends_on_the_key(sampler: TrajectorySampler) -> None:
    first: TrajectorySet = sampler.sample(
        key=jax.random.PRNGKey(seed=1), trajectory_count=4, step_count=10
    )
    again: TrajectorySet = sampler.sample(
        key=jax.random.PRNGKey(seed=1), trajectory_count=4, step_count=10
    )
    other: TrajectorySet = sampler.sample(
        key=jax.random.PRNGKey(seed=2), trajectory_count=4, step_count=10
    )
    assert bool(jnp.all(first.positions == again.positions))
    assert not bool(jnp.all(first.positions == other.positions))


def test_sampler_handles_other_numbers_of_bodies(sampler: TrajectorySampler) -> None:
    states: PhaseState = sampler.initial_states(
        key=jax.random.PRNGKey(seed=3), state_count=6, body_count=5
    )
    four: TrajectorySet = sampler.sample(
        key=jax.random.PRNGKey(seed=3), trajectory_count=2, step_count=10, body_count=4
    )
    assert states.positions.shape == (6, 5, 2)
    assert four.positions.shape == (2, 11, 4, 2)


def test_noise_has_the_requested_size_and_leaves_the_original_unchanged(
    trajectories: TrajectorySet,
) -> None:
    noisy: TrajectorySet = trajectories.with_noise(key=jax.random.PRNGKey(seed=4), noise_level=0.01)
    assert float(jnp.std(noisy.positions - trajectories.positions)) == pytest.approx(0.01, rel=0.1)
    assert float(jnp.std(noisy.momenta - trajectories.momenta)) == pytest.approx(0.01, rel=0.1)
    assert noisy.time_step == trajectories.time_step


def test_head_keeps_the_first_trajectories(trajectories: TrajectorySet) -> None:
    first: TrajectorySet = trajectories.head(trajectory_count=5)
    assert first.positions.shape == (5, 41, 3, 2)
    assert bool(jnp.all(first.momenta == trajectories.momenta[:5]))
