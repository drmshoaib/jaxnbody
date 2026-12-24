"""Periodic orbits and their linear stability, by differentiating the flow map."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from jaxnbody.integrators import SymplecticIntegrator
from jaxnbody.linear import TruncatedSolver
from jaxnbody.settings import NewtonSettings
from jaxnbody.state import PhaseState


class PeriodicOrbit(NamedTuple):
    """A periodic orbit and the residual norms of the iteration that found it."""

    state: PhaseState
    period: float
    residual_history: tuple[float, ...]


class PeriodicOrbitSolver:
    """Find periodic orbits by Newton iteration on the return map.

    The Jacobian of the return map is the monodromy matrix. It is obtained by
    forward-mode automatic differentiation through every integration step, so no
    variational equations are written or integrated by hand. The N-body problem is
    invariant under translation, rotation and time shift, which makes the Newton
    matrix singular at a solution; a truncated solve removes those directions.
    """

    def __init__(
        self,
        *,
        integrator: SymplecticIntegrator,
        masses: Array,
        step_count: int,
        settings: NewtonSettings | None = None,
    ) -> None:
        """Create the solver.

        Args:
            integrator: Advances the state over one period.
            masses: Array of shape ``(body_count,)``.
            step_count: Number of integration steps per period.
            settings: Newton settings. Defaults are used when omitted.
        """
        self.integrator: SymplecticIntegrator = integrator
        self.masses: Array = masses
        self.step_count: int = step_count
        self.settings: NewtonSettings = settings or NewtonSettings()
        self._solver: TruncatedSolver = TruncatedSolver(
            relative_cutoff=self.settings.singular_value_cutoff
        )
        self._linearise_compiled = jax.jit(self._linearise)

    def _return_map(self, *, vector: Array, period: Array | float) -> Array:
        """Return the flat state reached one period after the flat state ``vector``."""
        body_count: int = self.masses.shape[0]
        state: PhaseState = PhaseState.from_vector(
            vector=vector, body_count=body_count, dimension=vector.shape[0] // (2 * body_count)
        )
        final: PhaseState = self.integrator.flow(
            state=state, masses=self.masses, duration=period, step_count=self.step_count
        )
        return final.to_vector()

    def _linearise(self, *, vector: Array, period: Array | float) -> tuple[Array, Array]:
        """Return the closure residual and the monodromy matrix at ``vector``."""

        def advance(candidate: Array) -> Array:
            return self._return_map(vector=candidate, period=period)

        return advance(vector) - vector, jax.jacfwd(advance)(vector)

    def residual(self, *, state: PhaseState, period: float) -> Array:
        """Return the difference between the state after one period and the state."""
        return self._linearise_compiled(vector=state.to_vector(), period=period)[0]

    def monodromy(self, *, state: PhaseState, period: float) -> Array:
        """Return the Jacobian of the return map with respect to the initial state."""
        return self._linearise_compiled(vector=state.to_vector(), period=period)[1]

    def floquet_multipliers(self, *, state: PhaseState, period: float) -> Array:
        """Return the eigenvalues of the monodromy matrix.

        An orbit is linearly stable when every multiplier lies on the unit circle.
        """
        return jnp.linalg.eigvals(self.monodromy(state=state, period=period))

    def refine(self, *, state: PhaseState, period: float) -> PeriodicOrbit:
        """Improve an approximate periodic orbit of fixed period.

        Args:
            state: Initial guess for a point on the orbit.
            period: Period, held fixed during the iteration.

        Returns:
            The refined orbit with the residual norm at every iteration.
        """
        vector: Array = state.to_vector()
        identity: Array = jnp.eye(vector.shape[0])
        history: list[float] = []
        for _ in range(self.settings.max_iterations + 1):
            linearised: tuple[Array, Array] = self._linearise_compiled(vector=vector, period=period)
            history.append(float(jnp.linalg.norm(linearised[0])))
            if history[-1] < self.settings.tolerance:
                break
            vector = vector + self._solver.solve(
                matrix=linearised[1] - identity, right_hand_side=-linearised[0]
            )
        refined: PhaseState = PhaseState.from_vector(
            vector=vector, body_count=state.positions.shape[0], dimension=state.positions.shape[1]
        )
        return PeriodicOrbit(state=refined, period=period, residual_history=tuple(history))
