"""Recover masses from observed positions by differentiating through the integrator."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from jaxnbody.integrators import SymplecticIntegrator
from jaxnbody.settings import LeastSquaresSettings
from jaxnbody.state import PhaseState


class MassEstimate(NamedTuple):
    """Fitted masses, their standard errors and the root-mean-square residual."""

    masses: Array
    standard_errors: Array
    residual_rms: Array


class MassEstimator:
    """Estimate masses by nonlinear least squares on simulated positions.

    The model output is a full trajectory, so the Jacobian of the residuals with
    respect to the masses is the derivative of the integrator itself. It is taken
    by forward-mode automatic differentiation. Masses are fitted in logarithms,
    which keeps them positive.
    """

    def __init__(
        self,
        *,
        integrator: SymplecticIntegrator,
        step_count: int,
        settings: LeastSquaresSettings | None = None,
    ) -> None:
        """Create the estimator.

        Args:
            integrator: Produces the simulated trajectory.
            step_count: Number of integration steps; one position sample per step.
            settings: Levenberg-Marquardt settings. Defaults are used when omitted.
        """
        self.integrator: SymplecticIntegrator = integrator
        self.step_count: int = step_count
        self.settings: LeastSquaresSettings = settings or LeastSquaresSettings()
        self._fit_compiled = jax.jit(self._fit)

    def predicted_positions(
        self,
        *,
        masses: Array,
        initial_positions: Array,
        initial_velocities: Array,
        duration: Array | float,
    ) -> Array:
        """Return simulated positions of shape ``(step_count + 1, body_count, dimension)``.

        Args:
            masses: Array of shape ``(body_count,)``.
            initial_positions: Positions at the first sample.
            initial_velocities: Velocities at the first sample.
            duration: Time between the first and last samples.
        """
        start: PhaseState = PhaseState(
            positions=initial_positions, momenta=masses[:, None] * initial_velocities
        )
        path: PhaseState = self.integrator.trajectory(
            state=start, masses=masses, duration=duration, step_count=self.step_count
        )
        return path.positions

    def _fit(
        self,
        *,
        observed_positions: Array,
        initial_positions: Array,
        initial_velocities: Array,
        duration: Array | float,
        initial_masses: Array,
    ) -> MassEstimate:
        """Run the Levenberg-Marquardt iteration and attach standard errors."""

        def residuals(log_masses: Array) -> Array:
            predicted: Array = self.predicted_positions(
                masses=jnp.exp(log_masses),
                initial_positions=initial_positions,
                initial_velocities=initial_velocities,
                duration=duration,
            )
            return (predicted - observed_positions).ravel()

        def iterate(_: int, carried: tuple[Array, Array]) -> tuple[Array, Array]:
            current: Array = residuals(carried[0])
            jacobian: Array = jax.jacfwd(residuals)(carried[0])
            normal: Array = jacobian.T @ jacobian
            damped: Array = normal + carried[1] * jnp.diag(jnp.diag(normal))
            trial: Array = carried[0] + jnp.linalg.solve(damped, -jacobian.T @ current)
            accepted: Array = jnp.sum(residuals(trial) ** 2) < jnp.sum(current**2)
            factor: float = self.settings.damping_factor
            return (
                jnp.where(accepted, trial, carried[0]),
                jnp.where(accepted, carried[1] / factor, carried[1] * factor),
            )

        fitted: Array = jax.lax.fori_loop(
            lower=0,
            upper=self.settings.max_iterations,
            body_fun=iterate,
            init_val=(jnp.log(initial_masses), jnp.asarray(self.settings.initial_damping)),
        )[0]
        final: Array = residuals(fitted)
        jacobian: Array = jax.jacfwd(residuals)(fitted)
        variance: Array = jnp.sum(final**2) / (final.shape[0] - fitted.shape[0])
        covariance: Array = variance * jnp.linalg.inv(jacobian.T @ jacobian)
        masses: Array = jnp.exp(fitted)
        return MassEstimate(
            masses=masses,
            standard_errors=masses * jnp.sqrt(jnp.diag(covariance)),
            residual_rms=jnp.sqrt(jnp.mean(final**2)),
        )

    def fit(
        self,
        *,
        observed_positions: Array,
        initial_positions: Array,
        initial_velocities: Array,
        duration: float,
        initial_masses: Array,
    ) -> MassEstimate:
        """Fit the masses to observed positions.

        Args:
            observed_positions: Array of shape ``(step_count + 1, body_count, dimension)``.
            initial_positions: Known positions at the first sample.
            initial_velocities: Known velocities at the first sample.
            duration: Time between the first and last samples.
            initial_masses: Starting guess, all positive.

        Returns:
            The fitted masses with standard errors from the Gauss-Newton covariance,
            propagated from log-masses by the delta method.
        """
        return self._fit_compiled(
            observed_positions=observed_positions,
            initial_positions=initial_positions,
            initial_velocities=initial_velocities,
            duration=duration,
            initial_masses=initial_masses,
        )
