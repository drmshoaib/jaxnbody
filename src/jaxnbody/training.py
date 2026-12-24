"""Training of a dynamics model by matching short rollouts to observed trajectories."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array
from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt

from jaxnbody.datasets import TrajectorySet
from jaxnbody.learned import DynamicsModel
from jaxnbody.networks import Parameters
from jaxnbody.state import PhaseState


class TrainingSettings(BaseModel):
    """Settings of the rollout training.

    Attributes:
        iteration_count: Number of Adam steps.
        batch_size: Number of windows in each step.
        learning_rate: Initial learning rate of the cosine schedule.
        final_learning_rate_fraction: Final learning rate as a fraction of the initial one.
        window_length: Number of observed states that each rollout is compared with.
        window_stride: Spacing between the starts of consecutive windows.
        gradient_clip: Largest allowed global norm of the gradient.
        substeps: Integration steps of the model between two observed states.
    """

    model_config = ConfigDict(frozen=True)

    iteration_count: PositiveInt = 4000
    batch_size: PositiveInt = 16
    learning_rate: PositiveFloat = 3e-3
    final_learning_rate_fraction: PositiveFloat = 0.01
    window_length: PositiveInt = 10
    window_stride: PositiveInt = 2
    gradient_clip: PositiveFloat = 1.0
    substeps: PositiveInt = 1


class TrainedModel(NamedTuple):
    """Parameters after training and the loss at every iteration.

    For an ensemble both fields have one extra leading axis, one entry per member.
    """

    parameters: Parameters
    loss_history: Array


class Windows(NamedTuple):
    """Starting states and the observed states that follow each of them.

    The starting arrays have shape ``(trajectory_count, window_count, body_count,
    dimension)``. The target arrays have one more axis of length ``window_length``
    after the window axis.
    """

    start_positions: Array
    start_momenta: Array
    target_positions: Array
    target_momenta: Array


class RolloutTrainer:
    """Fit a model so that its rollouts reproduce windows of observed trajectories.

    The loss is the mean squared difference between predicted and observed positions
    and momenta over a window. Its gradient passes through every integration step of
    the rollout, so the model is trained on trajectories alone: no force or
    acceleration is ever observed.
    """

    def __init__(self, *, model: DynamicsModel, settings: TrainingSettings | None = None) -> None:
        """Create the trainer.

        Args:
            model: The model to fit.
            settings: Training settings. Defaults are used when omitted.
        """
        self.model: DynamicsModel = model
        self.settings: TrainingSettings = settings or TrainingSettings()
        schedule: optax.Schedule = optax.cosine_decay_schedule(
            init_value=self.settings.learning_rate,
            decay_steps=self.settings.iteration_count,
            alpha=self.settings.final_learning_rate_fraction,
        )
        self._optimiser: optax.GradientTransformation = optax.chain(
            optax.clip_by_global_norm(max_norm=self.settings.gradient_clip),
            optax.adam(learning_rate=schedule),
        )
        self._fit_compiled = jax.jit(self._fit)
        self._fit_batch_compiled = jax.jit(self._fit_batch)

    def windows(self, *, data: TrajectorySet) -> Windows:
        """Cut every trajectory into overlapping windows.

        Args:
            data: Observed trajectories.

        Returns:
            The starting state and the following observed states of each window.

        Raises:
            ValueError: If the trajectories are shorter than one window.
        """
        last_start: int = data.positions.shape[1] - self.settings.window_length
        if last_start < 1:
            raise ValueError("trajectories are shorter than one training window")
        starts: np.ndarray = np.arange(0, last_start, self.settings.window_stride)
        targets: np.ndarray = starts[:, None] + 1 + np.arange(self.settings.window_length)
        return Windows(
            start_positions=data.positions[:, starts],
            start_momenta=data.momenta[:, starts],
            target_positions=data.positions[:, targets],
            target_momenta=data.momenta[:, targets],
        )

    def loss(
        self, *, parameters: Parameters, batch: Windows, masses: Array, time_step: Array
    ) -> Array:
        """Return the mean squared rollout error over a batch of windows.

        Args:
            parameters: Parameters of the model.
            batch: Windows with one leading batch axis.
            masses: Array of shape ``(body_count,)``.
            time_step: Time between two observed states.

        Returns:
            A scalar, the sum of the mean squared errors of positions and momenta.
        """

        def predict(positions: Array, momenta: Array) -> PhaseState:
            return self.model.rollout(
                parameters=parameters,
                state=PhaseState(positions=positions, momenta=momenta),
                masses=masses,
                time_step=time_step,
                step_count=self.settings.window_length,
                substeps=self.settings.substeps,
            )

        predicted: PhaseState = jax.vmap(predict)(batch.start_positions, batch.start_momenta)
        return jnp.mean((predicted.positions - batch.target_positions) ** 2) + jnp.mean(
            (predicted.momenta - batch.target_momenta) ** 2
        )

    def _fit(
        self, key: Array, windows: Windows, masses: Array, time_step: Array, trajectory_count: Array
    ) -> TrainedModel:
        """Run the whole optimisation as one scan."""
        keys: Array = jax.random.split(key=key, num=2)
        parameters: Parameters = self.model.initialise(key=keys[0])
        window_count: int = windows.start_positions.shape[1]
        shape: tuple[int] = (self.settings.batch_size,)

        def objective(candidate: Parameters, batch: Windows) -> Array:
            return self.loss(parameters=candidate, batch=batch, masses=masses, time_step=time_step)

        def update(
            carry: tuple[Parameters, optax.OptState], step_key: Array
        ) -> tuple[tuple[Parameters, optax.OptState], Array]:
            step_keys: Array = jax.random.split(key=step_key, num=2)
            rows: Array = jax.random.randint(
                key=step_keys[0], shape=shape, minval=0, maxval=trajectory_count
            )
            columns: Array = jax.random.randint(
                key=step_keys[1], shape=shape, minval=0, maxval=window_count
            )
            batch: Windows = Windows(*(field[rows, columns] for field in windows))
            value, gradient = jax.value_and_grad(objective)(carry[0], batch)
            updates, optimiser_state = self._optimiser.update(gradient, carry[1])
            improved: Parameters = jax.tree_util.tree_map(
                lambda leaf, change: leaf + change, carry[0], updates
            )
            return (improved, optimiser_state), value

        final, losses = jax.lax.scan(
            f=update,
            init=(parameters, self._optimiser.init(parameters)),
            xs=jax.random.split(key=keys[1], num=self.settings.iteration_count),
        )
        return TrainedModel(parameters=final[0], loss_history=losses)

    def _fit_batch(
        self,
        keys: Array,
        windows: Windows,
        masses: Array,
        time_step: Array,
        trajectory_counts: Array,
    ) -> TrainedModel:
        """Train one model per key and trajectory count, all in one vectorised scan."""

        def single(key: Array, trajectory_count: Array) -> TrainedModel:
            return self._fit(key, windows, masses, time_step, trajectory_count)

        return jax.vmap(single)(keys, trajectory_counts)

    def fit(
        self, *, key: Array, data: TrajectorySet, trajectory_count: int | None = None
    ) -> TrainedModel:
        """Train the model from a random initialisation.

        Args:
            key: Pseudo-random key for the initial parameters and the batches.
            data: Observed trajectories.
            trajectory_count: Use only this many trajectories, counted from the start
                of ``data``. All of them are used when omitted. Changing this value
                does not trigger a new compilation.

        Returns:
            The trained parameters and the loss history.
        """
        count: int = data.positions.shape[0] if trajectory_count is None else trajectory_count
        return self._fit_compiled(
            key,
            self.windows(data=data),
            data.masses,
            jnp.asarray(data.time_step),
            jnp.asarray(count),
        )

    def fit_batch(
        self, *, keys: Array, data: TrajectorySet, trajectory_counts: tuple[int, ...]
    ) -> TrainedModel:
        """Train several independent models at once.

        The models share the data and the settings. Each has its own key, which sets
        its initial parameters and batch order, and its own number of trajectories.
        Training them in one vectorised scan is faster than training them in turn.

        Args:
            keys: One pseudo-random key per model.
            data: Observed trajectories.
            trajectory_counts: Number of trajectories each model may use, counted
                from the start of ``data``.

        Returns:
            Parameters and loss histories with a leading axis over the models.
        """
        return self._fit_batch_compiled(
            keys,
            self.windows(data=data),
            data.masses,
            jnp.asarray(data.time_step),
            jnp.asarray(trajectory_counts),
        )

    def fit_ensemble(self, *, key: Array, data: TrajectorySet, member_count: int) -> TrainedModel:
        """Train several members that differ in initialisation and batch order.

        Args:
            key: Pseudo-random key, split into one key per member.
            data: Observed trajectories.
            member_count: Number of members.

        Returns:
            Parameters and loss histories with a leading axis over the members.
        """
        return self.fit_batch(
            keys=jax.random.split(key=key, num=member_count),
            data=data,
            trajectory_counts=(data.positions.shape[0],) * member_count,
        )

    @staticmethod
    def member(*, trained: TrainedModel, index: int) -> Parameters:
        """Return the parameters of one member of a trained ensemble."""
        return jax.tree_util.tree_map(lambda leaf: leaf[index], trained.parameters)
