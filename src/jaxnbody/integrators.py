"""Integrators whose flow map can be differentiated end to end."""

from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
from jax import Array

from jaxnbody.state import PhaseState
from jaxnbody.system import HamiltonianSystem


class Integrator(ABC):
    """One-step method advanced over many steps with ``jax.lax.scan``.

    A subclass supplies the single step. The loop over steps is a scan, so the map
    from initial state, masses and duration to the final state is one differentiable,
    compilable function.
    """

    @abstractmethod
    def step(self, *, state: PhaseState, masses: Array, step_size: Array) -> PhaseState:
        """Advance the state by one step.

        Args:
            state: Current positions and momenta.
            masses: Array of shape ``(body_count,)``.
            step_size: Time step. A negative value integrates backwards.

        Returns:
            The state after one step.
        """

    def trajectory(
        self, *, state: PhaseState, masses: Array, duration: Array | float, step_count: int
    ) -> PhaseState:
        """Integrate and return every state along the way.

        Args:
            state: Initial positions and momenta.
            masses: Array of shape ``(body_count,)``.
            duration: Total integration time.
            step_count: Number of equal steps.

        Returns:
            A state whose arrays have shape ``(step_count + 1, body_count, dimension)``,
            the initial state included.
        """
        step_size: Array = jnp.asarray(duration) / step_count

        def advance(current: PhaseState, _: None) -> tuple[PhaseState, PhaseState]:
            following: PhaseState = self.step(state=current, masses=masses, step_size=step_size)
            return following, following

        path: PhaseState = jax.lax.scan(f=advance, init=state, xs=None, length=step_count)[1]
        return PhaseState(
            positions=jnp.concatenate([state.positions[None], path.positions]),
            momenta=jnp.concatenate([state.momenta[None], path.momenta]),
        )

    def flow(
        self, *, state: PhaseState, masses: Array, duration: Array | float, step_count: int
    ) -> PhaseState:
        """Integrate and return only the final state.

        Args:
            state: Initial positions and momenta.
            masses: Array of shape ``(body_count,)``.
            duration: Total integration time.
            step_count: Number of equal steps.

        Returns:
            The state at the end of the integration.
        """
        step_size: Array = jnp.asarray(duration) / step_count

        def advance(current: PhaseState, _: None) -> tuple[PhaseState, None]:
            return self.step(state=current, masses=masses, step_size=step_size), None

        return jax.lax.scan(f=advance, init=state, xs=None, length=step_count)[0]


class SymplecticIntegrator(Integrator):
    """Leapfrog integrator and its fourth-order Yoshida composition.

    Both schemes are symplectic and time-reversible for any Hamiltonian system,
    whether its potential is Newtonian or a neural network.
    """

    _OUTER_WEIGHT: float = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    _INNER_WEIGHT: float = 1.0 - 2.0 * _OUTER_WEIGHT

    def __init__(self, *, system: HamiltonianSystem, order: int = 4) -> None:
        """Create the integrator.

        Args:
            system: Supplies the forces.
            order: Order of accuracy, 2 for leapfrog or 4 for the Yoshida scheme.

        Raises:
            ValueError: If ``order`` is neither 2 nor 4.
        """
        if order not in (2, 4):
            raise ValueError("order must be 2 or 4")
        self.system: HamiltonianSystem = system
        self.order: int = order

    def _leapfrog(self, *, state: PhaseState, masses: Array, step_size: Array) -> PhaseState:
        """Advance one kick-drift-kick leapfrog step."""
        first_force: Array = self.system.force(positions=state.positions, masses=masses)
        half_kicked: Array = state.momenta + 0.5 * step_size * first_force
        positions: Array = state.positions + step_size * half_kicked / masses[:, None]
        second_force: Array = self.system.force(positions=positions, masses=masses)
        return PhaseState(positions=positions, momenta=half_kicked + 0.5 * step_size * second_force)

    def step(self, *, state: PhaseState, masses: Array, step_size: Array) -> PhaseState:
        """Advance the state by one step of the configured order.

        Args:
            state: Current positions and momenta.
            masses: Array of shape ``(body_count,)``.
            step_size: Time step. A negative value integrates backwards.

        Returns:
            The state after one step.
        """
        if self.order == 2:
            return self._leapfrog(state=state, masses=masses, step_size=step_size)
        weights: tuple[float, float, float] = (
            self._OUTER_WEIGHT,
            self._INNER_WEIGHT,
            self._OUTER_WEIGHT,
        )
        for weight in weights:
            state = self._leapfrog(state=state, masses=masses, step_size=weight * step_size)
        return state


class VectorField(ABC):
    """Right-hand side of a first-order system on the flat phase-space vector."""

    @abstractmethod
    def derivative(self, *, vector: Array, masses: Array) -> Array:
        """Return the time derivative of the flat state.

        Args:
            vector: Flat state, positions first and momenta second.
            masses: Array of shape ``(body_count,)``.

        Returns:
            An array of the same shape as ``vector``.
        """


class RungeKuttaIntegrator(Integrator):
    """Classical fourth-order Runge-Kutta method for a general vector field.

    The method is neither symplectic nor time-reversible. It is the integrator for
    models that do not have Hamiltonian structure.
    """

    def __init__(self, *, field: VectorField) -> None:
        """Create the integrator.

        Args:
            field: Supplies the time derivative of the state.
        """
        self.field: VectorField = field

    def step(self, *, state: PhaseState, masses: Array, step_size: Array) -> PhaseState:
        """Advance the state by one Runge-Kutta step."""
        vector: Array = state.to_vector()
        first: Array = self.field.derivative(vector=vector, masses=masses)
        second: Array = self.field.derivative(
            vector=vector + 0.5 * step_size * first, masses=masses
        )
        third: Array = self.field.derivative(
            vector=vector + 0.5 * step_size * second, masses=masses
        )
        fourth: Array = self.field.derivative(vector=vector + step_size * third, masses=masses)
        advanced: Array = vector + step_size * (first + 2.0 * second + 2.0 * third + fourth) / 6.0
        return PhaseState.from_vector(
            vector=advanced, body_count=state.positions.shape[0], dimension=state.positions.shape[1]
        )
