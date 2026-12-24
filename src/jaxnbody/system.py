"""Hamiltonian point-mass systems, with forces obtained by automatic differentiation."""

from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxnbody.state import PhaseState


class HamiltonianSystem(ABC):
    """Point masses with kinetic energy ``sum |p_i|^2 / 2 m_i`` and a potential energy.

    A subclass supplies the potential energy. The force is minus its gradient, taken
    by reverse-mode automatic differentiation, so no force formula is written by hand.
    Masses are passed to each method instead of being stored, so that a caller can
    differentiate any quantity with respect to them.
    """

    @abstractmethod
    def potential_energy(self, *, positions: Array, masses: Array) -> Array:
        """Return the potential energy of a configuration.

        Args:
            positions: Array of shape ``(body_count, dimension)``.
            masses: Array of shape ``(body_count,)``.

        Returns:
            A scalar.
        """

    def kinetic_energy(self, *, momenta: Array, masses: Array) -> Array:
        """Return the kinetic energy for momenta of shape ``(body_count, dimension)``."""
        return 0.5 * jnp.sum(jnp.sum(momenta**2, axis=-1) / masses)

    def energy(self, *, state: PhaseState, masses: Array) -> Array:
        """Return the total energy, the Hamiltonian of the system."""
        kinetic: Array = self.kinetic_energy(momenta=state.momenta, masses=masses)
        return kinetic + self.potential_energy(positions=state.positions, masses=masses)

    def force(self, *, positions: Array, masses: Array) -> Array:
        """Return the force on each body as minus the gradient of the potential energy."""

        def potential(candidate: Array) -> Array:
            return self.potential_energy(positions=candidate, masses=masses)

        return -jax.grad(potential)(positions)

    def accelerations(self, *, positions: Array, masses: Array) -> Array:
        """Return the acceleration of each body."""
        return self.force(positions=positions, masses=masses) / masses[:, None]

    def angular_momentum(self, *, state: PhaseState) -> Array:
        """Return the total angular momentum of a planar state about the origin."""
        return jnp.sum(
            state.positions[..., 0] * state.momenta[..., 1]
            - state.positions[..., 1] * state.momenta[..., 0]
        )

    def centre_of_mass(self, *, positions: Array, masses: Array) -> Array:
        """Return the mass-weighted mean position."""
        return jnp.sum(masses[:, None] * positions, axis=0) / jnp.sum(masses)

    def moment_of_inertia(self, *, positions: Array, masses: Array) -> Array:
        """Return the sum of ``m_i |q_i - c|^2`` about the centre of mass ``c``."""
        centre: Array = self.centre_of_mass(positions=positions, masses=masses)
        return jnp.sum(masses * jnp.sum((positions - centre) ** 2, axis=-1))


class GravitationalSystem(HamiltonianSystem):
    """Newtonian N-body system in units set by its gravitational constant."""

    def __init__(self, *, gravitational_constant: float = 1.0) -> None:
        """Create the system.

        Args:
            gravitational_constant: Value of G in the chosen units.
        """
        self.gravitational_constant: float = gravitational_constant

    def mutual_potential(self, *, positions: Array, masses: Array) -> Array:
        """Return the sum of ``m_i m_j / r_ij`` over all pairs of bodies.

        Args:
            positions: Array of shape ``(body_count, dimension)``.
            masses: Array of shape ``(body_count,)``.

        Returns:
            A positive scalar. The potential energy is minus G times this value.
        """
        pairs: tuple[np.ndarray, np.ndarray] = np.triu_indices(n=positions.shape[0], k=1)
        separations: Array = positions[pairs[0]] - positions[pairs[1]]
        distances: Array = jnp.sqrt(jnp.sum(separations**2, axis=-1))
        return jnp.sum(masses[pairs[0]] * masses[pairs[1]] / distances)

    def potential_energy(self, *, positions: Array, masses: Array) -> Array:
        """Return the gravitational potential energy of a configuration."""
        return -self.gravitational_constant * self.mutual_potential(
            positions=positions, masses=masses
        )


class PowerLawSystem(HamiltonianSystem):
    """Point masses that attract with the force ``G m_i m_j / r^p``.

    Newtonian gravity is the case ``p = 2``. Other exponents show how a property
    of the Newtonian problem responds to a change in the force law.
    """

    def __init__(self, *, force_exponent: float, gravitational_constant: float = 1.0) -> None:
        """Create the system.

        Args:
            force_exponent: The exponent ``p`` of the force.
            gravitational_constant: Value of G in the chosen units.

        Raises:
            ValueError: If ``force_exponent`` is one, where the potential is logarithmic.
        """
        if force_exponent == 1.0:
            raise ValueError("force_exponent must differ from one")
        self.force_exponent: float = force_exponent
        self.gravitational_constant: float = gravitational_constant

    def potential_energy(self, *, positions: Array, masses: Array) -> Array:
        """Return the potential energy ``-G sum m_i m_j r^(1 - p) / (p - 1)``."""
        pairs: tuple[np.ndarray, np.ndarray] = np.triu_indices(n=positions.shape[0], k=1)
        separations: Array = positions[pairs[0]] - positions[pairs[1]]
        distances: Array = jnp.sqrt(jnp.sum(separations**2, axis=-1))
        power: float = self.force_exponent - 1.0
        return -self.gravitational_constant * jnp.sum(
            masses[pairs[0]] * masses[pairs[1]] / (power * distances**power)
        )
