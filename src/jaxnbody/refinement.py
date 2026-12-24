"""Gauss-Newton refinement of the output layer of a trained dynamics model."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.flatten_util import ravel_pytree
from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt

from jaxnbody.datasets import TrajectorySet
from jaxnbody.linear import TruncatedSolver
from jaxnbody.networks import Parameters
from jaxnbody.state import PhaseState
from jaxnbody.training import RolloutTrainer, Windows


class RefinementSettings(BaseModel):
    """Settings of the Gauss-Newton refinement.

    Attributes:
        iteration_count: Number of Gauss-Newton iterations.
        chunk_size: Number of windows whose Jacobians are formed at a time.
        singular_value_cutoff: Singular values of the normal matrix below this
            fraction of the largest are treated as zero.
        step_fractions: Fractions of the Gauss-Newton step that are tried. The one
            with the lowest loss is taken, and the step is rejected if none lowers it.
    """

    model_config = ConfigDict(frozen=True)

    iteration_count: PositiveInt = 2
    chunk_size: PositiveInt = 512
    singular_value_cutoff: PositiveFloat = 1e-10
    step_fractions: tuple[PositiveFloat, ...] = (1.0, 0.5)


class RefinedModel(NamedTuple):
    """Parameters after refinement and the loss before each iteration and at the end."""

    parameters: Parameters
    loss_history: tuple[float, ...]


class GaussNewtonRefiner:
    """Solve for the output layer of a trained model by nonlinear least squares.

    Rollout training is a least-squares problem, and Adam approaches its minimum
    slowly. With the hidden layers held fixed, the output layer has few weights,
    so the full Jacobian of every residual with respect to them is affordable. It
    is taken by forward-mode differentiation through the rollout, the normal
    equations are accumulated over all the windows, and a truncated solve gives the
    Gauss-Newton step. A few iterations reach the least-squares optimum that the
    data allow for the features the hidden layers have learned.
    """

    def __init__(
        self, *, trainer: RolloutTrainer, settings: RefinementSettings | None = None
    ) -> None:
        """Create the refiner.

        Args:
            trainer: Supplies the model, the windows and the rollout settings.
            settings: Refinement settings. Defaults are used when omitted.
        """
        self.trainer: RolloutTrainer = trainer
        self.settings: RefinementSettings = settings or RefinementSettings()
        self._solver: TruncatedSolver = TruncatedSolver(
            relative_cutoff=self.settings.singular_value_cutoff
        )
        self._normal_compiled = jax.jit(self._normal_equations)
        self._squares_compiled = jax.jit(self._sum_of_squares)

    def _residuals(
        self,
        *,
        output: Array,
        hidden: Parameters,
        window: Windows,
        masses: Array,
        time_step: Array,
        template: tuple[Array, Array],
    ) -> Array:
        """Return the flat rollout residuals of one window for a flat output layer."""
        layer: tuple[Array, Array] = ravel_pytree(template)[1](output)
        path: PhaseState = self.trainer.model.rollout(
            parameters=(*hidden, layer),
            state=PhaseState(positions=window.start_positions, momenta=window.start_momenta),
            masses=masses,
            time_step=time_step,
            step_count=self.trainer.settings.window_length,
            substeps=self.trainer.settings.substeps,
        )
        return jnp.concatenate(
            [
                (path.positions - window.target_positions).ravel(),
                (path.momenta - window.target_momenta).ravel(),
            ]
        )

    def _normal_equations(
        self,
        output: Array,
        hidden: Parameters,
        batch: Windows,
        masses: Array,
        time_step: Array,
        template: tuple[Array, Array],
    ) -> tuple[Array, Array, Array]:
        """Return ``J^T J``, ``J^T r`` and ``r^T r`` summed over a batch of windows."""

        def single(window: Windows) -> tuple[Array, Array, Array]:
            def residuals(candidate: Array) -> Array:
                return self._residuals(
                    output=candidate,
                    hidden=hidden,
                    window=window,
                    masses=masses,
                    time_step=time_step,
                    template=template,
                )

            values: Array = residuals(output)
            jacobian: Array = jax.jacfwd(residuals)(output)
            return jacobian.T @ jacobian, jacobian.T @ values, jnp.sum(values**2)

        parts: tuple[Array, Array, Array] = jax.vmap(single)(batch)
        return jnp.sum(parts[0], axis=0), jnp.sum(parts[1], axis=0), jnp.sum(parts[2])

    def _sum_of_squares(
        self,
        output: Array,
        hidden: Parameters,
        batch: Windows,
        masses: Array,
        time_step: Array,
        template: tuple[Array, Array],
    ) -> Array:
        """Return the sum of squared residuals over a batch of windows."""

        def single(window: Windows) -> Array:
            values: Array = self._residuals(
                output=output,
                hidden=hidden,
                window=window,
                masses=masses,
                time_step=time_step,
                template=template,
            )
            return jnp.sum(values**2)

        return jnp.sum(jax.vmap(single)(batch))

    def _chunks(self, *, windows: Windows) -> list[Windows]:
        """Flatten the trajectory and window axes and split the result into chunks."""
        flat: Windows = Windows(*(field.reshape((-1, *field.shape[2:])) for field in windows))
        starts: range = range(0, flat.start_positions.shape[0], self.settings.chunk_size)
        return [
            Windows(*(field[start : start + self.settings.chunk_size] for field in flat))
            for start in starts
        ]

    def refine(self, *, parameters: Parameters, data: TrajectorySet) -> RefinedModel:
        """Refine the output layer of a trained model on all the windows of the data.

        Args:
            parameters: Parameters after first-order training.
            data: Observed trajectories.

        Returns:
            The refined parameters and the loss history. The loss has the same
            definition as in ``RolloutTrainer``, so the two histories are comparable.
        """
        chunks: list[Windows] = self._chunks(windows=self.trainer.windows(data=data))
        hidden: Parameters = tuple(parameters[:-1])
        template: tuple[Array, Array] = parameters[-1]
        output: Array = ravel_pytree(template)[0]
        step: Array = jnp.asarray(data.time_step)
        window_count: int = sum(chunk.start_positions.shape[0] for chunk in chunks)
        normaliser: float = float(window_count * chunks[0].target_positions[0].size)

        def squares(candidate: Array) -> float:
            total: float = sum(
                float(self._squares_compiled(candidate, hidden, chunk, data.masses, step, template))
                for chunk in chunks
            )
            return total if np.isfinite(total) else float("inf")

        history: list[float] = []
        for _ in range(self.settings.iteration_count):
            matrix: Array = jnp.zeros(shape=(output.shape[0], output.shape[0]))
            gradient: Array = jnp.zeros(shape=output.shape)
            current: float = 0.0
            for chunk in chunks:
                parts: tuple[Array, Array, Array] = self._normal_compiled(
                    output, hidden, chunk, data.masses, step, template
                )
                matrix = matrix + parts[0]
                gradient = gradient + parts[1]
                current += float(parts[2])
            history.append(current / normaliser)
            full_step: Array = self._solver.solve(matrix=matrix, right_hand_side=-gradient)
            candidates: list[tuple[float, Array]] = [(current, output)] + [
                (squares(output + fraction * full_step), output + fraction * full_step)
                for fraction in self.settings.step_fractions
            ]
            output = min(candidates, key=lambda candidate: candidate[0])[1]
        history.append(squares(output) / normaliser)
        return RefinedModel(
            parameters=(*hidden, ravel_pytree(template)[1](output)),
            loss_history=tuple(history),
        )
