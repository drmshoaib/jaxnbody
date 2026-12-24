"""Scores of a model's long forecasts against trajectories it has not seen."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from jaxnbody.datasets import TrajectorySet
from jaxnbody.learned import DynamicsModel
from jaxnbody.networks import Parameters
from jaxnbody.state import PhaseState
from jaxnbody.system import HamiltonianSystem


class RolloutScore(NamedTuple):
    """Forecast errors of one model on a set of trajectories.

    Attributes:
        times: Forecast times, of shape ``(step_count,)``.
        position_errors: Root-mean-square position error over the bodies, of shape
            ``(trajectory_count, step_count)``.
        energy_errors: Relative error of the true energy along the forecast, of the
            same shape.
        valid_times: Time for which each forecast stays within the error threshold,
            of shape ``(trajectory_count,)``.
    """

    times: Array
    position_errors: Array
    energy_errors: Array
    valid_times: Array


class RolloutEvaluator:
    """Roll a model forward from the first state of each trajectory and score it.

    Each forecast starts from the true initial state and is never corrected. The
    energy is that of the reference system, evaluated on the forecast states, so a
    model is charged for leaving the energy surface of the true dynamics.
    """

    def __init__(
        self,
        *,
        model: DynamicsModel,
        system: HamiltonianSystem,
        error_threshold: float = 0.1,
        error_cap: float = 1e3,
        substeps: int = 1,
    ) -> None:
        """Create the evaluator.

        Args:
            model: The model to score.
            system: The system that generated the data. It supplies the energy.
            error_threshold: Position error at which a forecast stops being valid.
            error_cap: Errors are capped at this value, so that a forecast that
                diverges to infinity still has a finite score.
            substeps: Integration steps of the model between two stored states.
        """
        self.model: DynamicsModel = model
        self.system: HamiltonianSystem = system
        self.error_threshold: float = error_threshold
        self.error_cap: float = error_cap
        self.substeps: int = substeps
        self._score_compiled = jax.jit(self._score)

    def _capped(self, *, errors: Array) -> Array:
        """Replace values that are not finite, or exceed the cap, by the cap."""
        return jnp.minimum(jnp.nan_to_num(errors, nan=jnp.inf), self.error_cap)

    def _score(
        self, parameters: Parameters, positions: Array, momenta: Array, masses: Array, step: Array
    ) -> RolloutScore:
        """Score every trajectory; arguments are arrays so that the function compiles once."""
        step_count: int = positions.shape[1] - 1

        def forecast(start_positions: Array, start_momenta: Array) -> PhaseState:
            return self.model.rollout(
                parameters=parameters,
                state=PhaseState(positions=start_positions, momenta=start_momenta),
                masses=masses,
                time_step=step,
                step_count=step_count,
                substeps=self.substeps,
            )

        def energy(state_positions: Array, state_momenta: Array) -> Array:
            return self.system.energy(
                state=PhaseState(positions=state_positions, momenta=state_momenta), masses=masses
            )

        predicted: PhaseState = jax.vmap(forecast)(positions[:, 0], momenta[:, 0])
        position_errors: Array = self._capped(
            errors=jnp.sqrt(jnp.mean((predicted.positions - positions[:, 1:]) ** 2, axis=(2, 3)))
        )
        initial_energy: Array = jax.vmap(energy)(positions[:, 0], momenta[:, 0])
        energies: Array = jax.vmap(jax.vmap(energy))(predicted.positions, predicted.momenta)
        energy_errors: Array = self._capped(
            errors=jnp.abs(energies / initial_energy[:, None] - 1.0)
        )
        failed: Array = position_errors >= self.error_threshold
        first_failure: Array = jnp.where(
            jnp.any(failed, axis=1), jnp.argmax(failed, axis=1), step_count
        )
        return RolloutScore(
            times=step * jnp.arange(1, step_count + 1),
            position_errors=position_errors,
            energy_errors=energy_errors,
            valid_times=step * first_failure,
        )

    def score(self, *, parameters: Parameters, data: TrajectorySet) -> RolloutScore:
        """Score the model on a set of trajectories.

        Args:
            parameters: Parameters of the model.
            data: Trajectories the model was not trained on.

        Returns:
            The forecast errors and valid times.
        """
        return self._score_compiled(
            parameters, data.positions, data.momenta, data.masses, jnp.asarray(data.time_step)
        )
