"""Sets of simulated trajectories for training and testing learned dynamics."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from pydantic import BaseModel, ConfigDict, PositiveFloat, PositiveInt

from jaxnbody.integrators import Integrator
from jaxnbody.state import PhaseState


class SamplerSettings(BaseModel):
    """Distribution of the initial conditions and the rule that accepts a trajectory.

    Attributes:
        radius_spread: Each body starts at a radius drawn uniformly from one minus
            this value to one plus this value.
        angle_spread: Largest angular displacement of a body from its vertex of the
            regular polygon, as a fraction of the angle between neighbouring vertices.
        slowest_speed: Smallest tangential speed, as a fraction of the circular speed.
        fastest_speed: Largest tangential speed, as a fraction of the circular speed.
        velocity_jitter: Standard deviation of the Gaussian velocity added to each body.
        minimum_distance: A trajectory is rejected if two bodies come closer than this.
        maximum_extent: A trajectory is rejected if a coordinate exceeds this value.
        time_step: Time between two stored states.
        substeps: Integration steps taken between two stored states.
        batch_size: Number of candidate trajectories simulated at a time.
    """

    model_config = ConfigDict(frozen=True)

    radius_spread: PositiveFloat = 0.3
    angle_spread: PositiveFloat = 0.25
    slowest_speed: PositiveFloat = 0.75
    fastest_speed: PositiveFloat = 1.1
    velocity_jitter: PositiveFloat = 0.15
    minimum_distance: PositiveFloat = 0.3
    maximum_extent: PositiveFloat = 4.0
    time_step: PositiveFloat = 0.05
    substeps: PositiveInt = 5
    batch_size: PositiveInt = 256


class TrajectorySet(NamedTuple):
    """Trajectories of unit masses sampled at equal times.

    ``positions`` and ``momenta`` have shape
    ``(trajectory_count, step_count + 1, body_count, dimension)``.
    """

    positions: Array
    momenta: Array
    masses: Array
    time_step: float

    def with_noise(self, *, key: Array, noise_level: float) -> "TrajectorySet":
        """Return a copy with independent Gaussian noise on every coordinate.

        Args:
            key: Pseudo-random key.
            noise_level: Standard deviation of the noise.

        Returns:
            The noisy set. Positions and momenta receive noise of the same size.
        """
        keys: Array = jax.random.split(key=key, num=2)
        return self._replace(
            positions=self.positions
            + noise_level * jax.random.normal(key=keys[0], shape=self.positions.shape),
            momenta=self.momenta
            + noise_level * jax.random.normal(key=keys[1], shape=self.momenta.shape),
        )

    def head(self, *, trajectory_count: int) -> "TrajectorySet":
        """Return the set restricted to its first ``trajectory_count`` trajectories."""
        return self._replace(
            positions=self.positions[:trajectory_count], momenta=self.momenta[:trajectory_count]
        )

    def pair_distances(self) -> Array:
        """Return every distance between two bodies, over all trajectories and times."""
        pairs: tuple[np.ndarray, np.ndarray] = np.triu_indices(n=self.positions.shape[2], k=1)
        separations: Array = self.positions[:, :, pairs[0]] - self.positions[:, :, pairs[1]]
        return jnp.sqrt(jnp.sum(separations**2, axis=-1)).ravel()


class TrajectorySampler:
    """Draw bounded trajectories of unit masses in units where G is one.

    The bodies start near the vertices of a regular polygon of unit radius, with
    tangential speeds near the speed of the rigidly rotating polygon. That relative
    equilibrium is unstable, so the motions that follow are varied. Trajectories with
    a close encounter or an escape are rejected, which keeps the data in the range
    of distances where a fixed time step is accurate.
    """

    def __init__(self, *, integrator: Integrator, settings: SamplerSettings | None = None) -> None:
        """Create the sampler.

        Args:
            integrator: Generates the trajectories.
            settings: Sampling settings. Defaults are used when omitted.
        """
        self.integrator: Integrator = integrator
        self.settings: SamplerSettings = settings or SamplerSettings()

    def initial_states(self, *, key: Array, state_count: int, body_count: int) -> PhaseState:
        """Draw initial states with the centre of mass at rest at the origin.

        Args:
            key: Pseudo-random key.
            state_count: Number of states.
            body_count: Number of bodies in each state.

        Returns:
            A state whose arrays have shape ``(state_count, body_count, 2)``.
        """
        keys: Array = jax.random.split(key=key, num=5)
        shape: tuple[int, int] = (state_count, body_count)
        offsets: Array = self.settings.angle_spread * jax.random.uniform(
            key=keys[0], shape=shape, minval=-1.0, maxval=1.0
        )
        turn: Array = jax.random.uniform(key=keys[1], shape=(state_count, 1))
        angles: Array = 2.0 * jnp.pi * ((jnp.arange(body_count) + offsets) / body_count + turn)
        radii: Array = jax.random.uniform(
            key=keys[2],
            shape=shape,
            minval=1.0 - self.settings.radius_spread,
            maxval=1.0 + self.settings.radius_spread,
        )
        neighbours: Array = jnp.arange(1, body_count)
        circular_speed: Array = jnp.sqrt(
            jnp.sum(1.0 / (4.0 * jnp.sin(jnp.pi * neighbours / body_count)))
        )
        speeds: Array = circular_speed * jax.random.uniform(
            key=keys[3],
            shape=(state_count, 1),
            minval=self.settings.slowest_speed,
            maxval=self.settings.fastest_speed,
        )
        outward: Array = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)
        tangent: Array = jnp.stack([-jnp.sin(angles), jnp.cos(angles)], axis=-1)
        positions: Array = radii[..., None] * outward
        velocities: Array = (speeds / jnp.sqrt(radii))[
            ..., None
        ] * tangent + self.settings.velocity_jitter * jax.random.normal(
            key=keys[4], shape=(state_count, body_count, 2)
        )
        return PhaseState(
            positions=positions - jnp.mean(positions, axis=1, keepdims=True),
            momenta=velocities - jnp.mean(velocities, axis=1, keepdims=True),
        )

    def _candidates(
        self, *, key: Array, step_count: int, body_count: int
    ) -> tuple[Array, Array, Array]:
        """Simulate one batch and return its positions, momenta and acceptance mask."""
        starts: PhaseState = self.initial_states(
            key=key, state_count=self.settings.batch_size, body_count=body_count
        )
        masses: Array = jnp.ones(body_count)

        def simulate(positions: Array, momenta: Array) -> PhaseState:
            return self.integrator.trajectory(
                state=PhaseState(positions=positions, momenta=momenta),
                masses=masses,
                duration=step_count * self.settings.time_step,
                step_count=step_count * self.settings.substeps,
            )

        paths: PhaseState = jax.vmap(simulate)(starts.positions, starts.momenta)
        stride: int = self.settings.substeps
        positions: Array = paths.positions[:, ::stride]
        separations: Array = positions[:, :, :, None, :] - positions[:, :, None, :, :]
        distances: Array = jnp.sqrt(jnp.sum(separations**2, axis=-1)) + jnp.inf * jnp.eye(
            body_count
        )
        accepted: Array = (jnp.min(distances, axis=(1, 2, 3)) > self.settings.minimum_distance) & (
            jnp.max(jnp.abs(positions), axis=(1, 2, 3)) < self.settings.maximum_extent
        )
        return positions, paths.momenta[:, ::stride], accepted

    def sample(
        self, *, key: Array, trajectory_count: int, step_count: int, body_count: int = 3
    ) -> TrajectorySet:
        """Draw accepted trajectories until the requested number is reached.

        Args:
            key: Pseudo-random key.
            trajectory_count: Number of trajectories to return.
            step_count: Number of time steps in each trajectory.
            body_count: Number of bodies.

        Returns:
            The trajectories, each with ``step_count + 1`` stored states.
        """

        def candidates(batch_key: Array) -> tuple[Array, Array, Array]:
            return self._candidates(key=batch_key, step_count=step_count, body_count=body_count)

        compiled = jax.jit(candidates)
        positions: list[np.ndarray] = []
        momenta: list[np.ndarray] = []
        found: int = 0
        batch_index: int = 0
        while found < trajectory_count:
            batch: tuple[Array, Array, Array] = compiled(jax.random.fold_in(key, batch_index))
            accepted: np.ndarray = np.asarray(batch[2])
            positions.append(np.asarray(batch[0])[accepted])
            momenta.append(np.asarray(batch[1])[accepted])
            found += int(accepted.sum())
            batch_index += 1
        return TrajectorySet(
            positions=jnp.asarray(np.concatenate(positions)[:trajectory_count]),
            momenta=jnp.asarray(np.concatenate(momenta)[:trajectory_count]),
            masses=jnp.ones(body_count),
            time_step=self.settings.time_step,
        )
