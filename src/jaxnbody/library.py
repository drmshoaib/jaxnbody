"""Reference initial conditions used by the tests and the experiments."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from jaxnbody.state import PhaseState


class OrbitSeed(NamedTuple):
    """Initial state, masses and time span of a reference orbit."""

    state: PhaseState
    masses: Array
    period: float


class ReferenceOrbits:
    """Initial conditions in units where the gravitational constant is one."""

    @staticmethod
    def circular_binary() -> OrbitSeed:
        """Return two unit masses on a circular orbit of separation one.

        The energy is -1/2, the angular momentum is the square root of 1/2 and the
        period is 2 pi divided by the square root of 2.
        """
        speed: float = 0.5**0.5
        positions: Array = jnp.array([[0.5, 0.0], [-0.5, 0.0]])
        momenta: Array = jnp.array([[0.0, speed], [0.0, -speed]])
        return OrbitSeed(
            state=PhaseState(positions=positions, momenta=momenta),
            masses=jnp.ones(2),
            period=float(2.0 * jnp.pi / 2.0**0.5),
        )

    @staticmethod
    def figure_eight() -> OrbitSeed:
        """Return the figure-eight choreography of three equal masses.

        The initial conditions are those of Chenciner and Montgomery (2000), as
        computed by Simo, quoted to eight digits.
        """
        outer: Array = jnp.array([0.97000436, -0.24308753])
        middle_velocity: Array = jnp.array([-0.93240737, -0.86473146])
        positions: Array = jnp.stack([outer, -outer, jnp.zeros(2)])
        momenta: Array = jnp.stack(
            [-0.5 * middle_velocity, -0.5 * middle_velocity, middle_velocity]
        )
        return OrbitSeed(
            state=PhaseState(positions=positions, momenta=momenta),
            masses=jnp.ones(3),
            period=6.32591398,
        )

    @staticmethod
    def unequal_triple() -> OrbitSeed:
        """Return three unequal masses in bounded motion without close encounters.

        The ``period`` field holds the observation time used by the mass-recovery
        experiment; the motion is not periodic.
        """
        masses: Array = jnp.array([1.0, 0.8, 1.2])
        positions: Array = jnp.array([[1.0, 0.0], [-0.5, 0.85], [-0.5, -0.9]])
        velocities: Array = jnp.array([[0.0, 0.75], [-0.65, -0.4], [0.6, -0.35]])
        return OrbitSeed(
            state=PhaseState(positions=positions, momenta=masses[:, None] * velocities),
            masses=masses,
            period=3.0,
        )
