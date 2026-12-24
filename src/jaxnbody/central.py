"""Planar central configurations as critical points of a scale-invariant potential."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from jaxnbody.linear import TruncatedSolver
from jaxnbody.settings import NewtonSettings
from jaxnbody.system import GravitationalSystem


class CentralConfiguration(NamedTuple):
    """A configuration, its multiplier and the norm of the defining equations.

    A batch of solutions is stored in the same structure with one leading axis.
    """

    positions: Array
    multiplier: Array
    residual_norm: Array


class CentralConfigurationSolver:
    """Find planar central configurations by Newton iteration.

    A configuration is central when the acceleration of every body points at the
    centre of mass and is proportional to its distance from it. Such configurations
    are the critical points of ``U * sqrt(I)``, where ``U`` is the mutual potential
    and ``I`` the moment of inertia. The gradient and Hessian of that function come
    from automatic differentiation. The function is invariant under translation,
    rotation and scaling, so each Newton step is taken in the complement of those
    four directions.
    """

    def __init__(
        self, *, system: GravitationalSystem, settings: NewtonSettings | None = None
    ) -> None:
        """Create the solver.

        Args:
            system: Supplies the potential, inertia and accelerations.
            settings: Newton settings. Defaults are used when omitted.
        """
        self.system: GravitationalSystem = system
        self.settings: NewtonSettings = settings or NewtonSettings()
        self._solver: TruncatedSolver = TruncatedSolver(
            relative_cutoff=self.settings.singular_value_cutoff
        )
        self._solve_one = jax.jit(self._solve)
        self._solve_many = jax.jit(jax.vmap(self._solve))

    def shape_potential(self, *, positions: Array, masses: Array) -> Array:
        """Return ``U * sqrt(I)``, whose critical points are the central configurations."""
        potential: Array = self.system.mutual_potential(positions=positions, masses=masses)
        inertia: Array = self.system.moment_of_inertia(positions=positions, masses=masses)
        return potential * jnp.sqrt(inertia)

    def normalise(self, *, positions: Array, masses: Array) -> Array:
        """Move the centre of mass to the origin and scale to unit moment of inertia."""
        centre: Array = self.system.centre_of_mass(positions=positions, masses=masses)
        inertia: Array = self.system.moment_of_inertia(positions=positions, masses=masses)
        return (positions - centre) / jnp.sqrt(inertia)

    def multiplier(self, *, positions: Array, masses: Array) -> Array:
        """Return the constant ``G U / I`` of a central configuration."""
        potential: Array = self.system.mutual_potential(positions=positions, masses=masses)
        inertia: Array = self.system.moment_of_inertia(positions=positions, masses=masses)
        return self.system.gravitational_constant * potential / inertia

    def residual(self, *, positions: Array, masses: Array) -> Array:
        """Return ``a_i + lambda (q_i - c)`` for every body.

        The result has shape ``(body_count, 2)`` and vanishes exactly when the
        configuration is central.
        """
        centre: Array = self.system.centre_of_mass(positions=positions, masses=masses)
        accelerations: Array = self.system.accelerations(positions=positions, masses=masses)
        scale: Array = self.multiplier(positions=positions, masses=masses)
        return accelerations + scale * (positions - centre)

    def _symmetry_projector(self, *, positions: Array) -> Array:
        """Return the projector onto the complement of the four symmetry directions."""
        body_count: int = positions.shape[0]
        directions: Array = jnp.stack(
            [
                jnp.tile(jnp.array([1.0, 0.0]), body_count),
                jnp.tile(jnp.array([0.0, 1.0]), body_count),
                jnp.stack([-positions[:, 1], positions[:, 0]], axis=1).ravel(),
                positions.ravel(),
            ],
            axis=1,
        )
        basis: Array = jnp.linalg.qr(directions)[0]
        return jnp.eye(2 * body_count) - basis @ basis.T

    def _newton_step(self, *, positions: Array, masses: Array) -> Array:
        """Return the normalised configuration after one projected Newton step."""

        def objective(flat: Array) -> Array:
            return self.shape_potential(positions=flat.reshape(positions.shape), masses=masses)

        flat_positions: Array = positions.ravel()
        gradient: Array = jax.grad(objective)(flat_positions)
        hessian: Array = jax.hessian(objective)(flat_positions)
        projector: Array = self._symmetry_projector(positions=positions)
        step: Array = -self._solver.solve(
            matrix=projector @ hessian @ projector, right_hand_side=projector @ gradient
        )
        length: Array = jnp.linalg.norm(step)
        shortened: Array = step * jnp.minimum(1.0, self.settings.max_step / (length + 1e-300))
        return self.normalise(
            positions=positions + shortened.reshape(positions.shape), masses=masses
        )

    def _solve(self, *, positions: Array, masses: Array) -> CentralConfiguration:
        """Run a fixed number of Newton steps from one starting configuration."""

        def iterate(_: int, current: Array) -> Array:
            return self._newton_step(positions=current, masses=masses)

        final: Array = jax.lax.fori_loop(
            lower=0,
            upper=self.settings.max_iterations,
            body_fun=iterate,
            init_val=self.normalise(positions=positions, masses=masses),
        )
        return CentralConfiguration(
            positions=final,
            multiplier=self.multiplier(positions=final, masses=masses),
            residual_norm=jnp.linalg.norm(self.residual(positions=final, masses=masses)),
        )

    def solve(self, *, positions: Array, masses: Array) -> CentralConfiguration:
        """Find the central configuration reached from one starting configuration.

        Args:
            positions: Starting positions of shape ``(body_count, 2)``.
            masses: Array of shape ``(body_count,)``.

        Returns:
            The configuration, centred and scaled to unit moment of inertia.
        """
        return self._solve_one(positions=positions, masses=masses)

    def solve_batch(self, *, positions: Array, masses: Array) -> CentralConfiguration:
        """Solve many problems at once with ``jax.vmap``.

        Args:
            positions: Starting positions of shape ``(batch, body_count, 2)``.
            masses: Masses of shape ``(batch, body_count)``.

        Returns:
            A batch of configurations with one leading axis.
        """
        return self._solve_many(positions=positions, masses=masses)
