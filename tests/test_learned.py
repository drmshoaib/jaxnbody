"""Behaviour of the learned force models, before any training."""

import jax
import jax.numpy as jnp
import pytest
from jax import Array

from jaxnbody import (
    ConfigurationHamiltonianModel,
    GravitationalSystem,
    PairwiseHamiltonianModel,
    PhaseState,
    ReferenceModel,
    SymplecticIntegrator,
    VectorFieldModel,
)
from jaxnbody.learned import ConfigurationNeuralSystem, DynamicsModel, PairwiseNeuralSystem
from jaxnbody.networks import Parameters

POSITIONS: Array = jnp.array([[1.0, 0.1], [-0.4, 0.9], [-0.7, -0.8]])
MOMENTA: Array = jnp.array([[0.1, 0.5], [-0.4, -0.2], [0.3, -0.3]])
MASSES: Array = jnp.array([1.0, 0.7, 1.3])


@pytest.fixture
def pairwise() -> PairwiseNeuralSystem:
    """Return a pairwise system with random, untrained parameters."""
    model: PairwiseHamiltonianModel = PairwiseHamiltonianModel(hidden_sizes=(8, 8))
    return model.system(parameters=model.initialise(key=jax.random.PRNGKey(seed=0)))


def test_pairwise_forces_sum_to_zero(pairwise: PairwiseNeuralSystem) -> None:
    forces: Array = pairwise.force(positions=POSITIONS, masses=MASSES)
    assert float(jnp.max(jnp.abs(jnp.sum(forces, axis=0)))) < 1e-12


def test_pairwise_potential_ignores_translation_rotation_and_relabelling(
    pairwise: PairwiseNeuralSystem,
) -> None:
    angle: float = 0.8
    rotation: Array = jnp.array(
        [[jnp.cos(angle), -jnp.sin(angle)], [jnp.sin(angle), jnp.cos(angle)]]
    )
    order: Array = jnp.array([2, 0, 1])
    reference: Array = pairwise.potential_energy(positions=POSITIONS, masses=MASSES)
    moved: Array = pairwise.potential_energy(
        positions=POSITIONS @ rotation.T + jnp.array([3.0, -2.0]), masses=MASSES
    )
    relabelled: Array = pairwise.potential_energy(positions=POSITIONS[order], masses=MASSES[order])
    assert float(jnp.abs(moved - reference)) < 1e-12
    assert float(jnp.abs(relabelled - reference)) < 1e-12


def test_attraction_is_the_slope_of_the_pair_potential(pairwise: PairwiseNeuralSystem) -> None:
    distances: Array = jnp.array([0.5, 1.0, 2.5])
    width: float = 1e-5
    slope: Array = (
        pairwise.pair_potential(distances=distances + width)
        - pairwise.pair_potential(distances=distances - width)
    ) / (2.0 * width)
    assert float(jnp.max(jnp.abs(pairwise.attraction(distances=distances) - slope))) < 1e-8


def test_pairwise_model_conserves_momentum_and_angular_momentum() -> None:
    model: PairwiseHamiltonianModel = PairwiseHamiltonianModel(hidden_sizes=(8, 8))
    parameters: Parameters = model.initialise(key=jax.random.PRNGKey(seed=1))
    start: PhaseState = PhaseState(positions=POSITIONS, momenta=MOMENTA)
    path: PhaseState = model.rollout(
        parameters=parameters, state=start, masses=MASSES, time_step=0.02, step_count=200
    )
    spin: Array = jnp.sum(
        path.positions[..., 0] * path.momenta[..., 1]
        - path.positions[..., 1] * path.momenta[..., 0],
        axis=1,
    )
    start_spin: Array = jnp.sum(POSITIONS[:, 0] * MOMENTA[:, 1] - POSITIONS[:, 1] * MOMENTA[:, 0])
    assert float(jnp.max(jnp.abs(jnp.sum(path.momenta, axis=1) - jnp.sum(MOMENTA, axis=0)))) < 1e-11
    assert float(jnp.max(jnp.abs(spin - start_spin))) < 1e-11


def test_hamiltonian_models_conserve_their_own_energy() -> None:
    model: ConfigurationHamiltonianModel = ConfigurationHamiltonianModel(
        body_count=3, hidden_sizes=(8, 8)
    )
    parameters: Parameters = model.initialise(key=jax.random.PRNGKey(seed=2))
    system: ConfigurationNeuralSystem = ConfigurationNeuralSystem(
        network=model.network, parameters=parameters
    )
    start: PhaseState = PhaseState(positions=POSITIONS, momenta=MOMENTA)
    path: PhaseState = model.rollout(
        parameters=parameters, state=start, masses=MASSES, time_step=0.01, step_count=300
    )
    end: PhaseState = PhaseState(positions=path.positions[-1], momenta=path.momenta[-1])
    drift: Array = system.energy(state=end, masses=MASSES) - system.energy(
        state=start, masses=MASSES
    )
    assert float(jnp.abs(drift)) < 1e-8


@pytest.mark.parametrize(
    argnames="model",
    argvalues=[
        PairwiseHamiltonianModel(hidden_sizes=(8,)),
        ConfigurationHamiltonianModel(body_count=3, hidden_sizes=(8,)),
        VectorFieldModel(body_count=3, hidden_sizes=(8,)),
    ],
)
def test_every_model_predicts_one_state_per_requested_time(model: DynamicsModel) -> None:
    parameters: Parameters = model.initialise(key=jax.random.PRNGKey(seed=3))
    path: PhaseState = model.rollout(
        parameters=parameters,
        state=PhaseState(positions=POSITIONS, momenta=MOMENTA),
        masses=MASSES,
        time_step=0.05,
        step_count=7,
        substeps=2,
    )
    assert path.positions.shape == (7, 3, 2)
    assert path.momenta.shape == (7, 3, 2)
    assert bool(jnp.all(jnp.isfinite(path.positions)))


def test_substeps_refine_the_integration_without_changing_the_output_times() -> None:
    system: GravitationalSystem = GravitationalSystem(gravitational_constant=1.0)
    model: ReferenceModel = ReferenceModel(system=system)
    start: PhaseState = PhaseState(positions=POSITIONS, momenta=MOMENTA)
    exact: PhaseState = SymplecticIntegrator(system=system, order=4).trajectory(
        state=start, masses=MASSES, duration=0.5, step_count=2000
    )
    errors: list[float] = []
    for substeps in (1, 4):
        path: PhaseState = model.rollout(
            parameters=model.initialise(key=jax.random.PRNGKey(seed=4)),
            state=start,
            masses=MASSES,
            time_step=0.1,
            step_count=5,
            substeps=substeps,
        )
        errors.append(float(jnp.max(jnp.abs(path.positions - exact.positions[400::400]))))
    assert errors[1] < errors[0] / 50.0
    assert errors[1] < 1e-6
