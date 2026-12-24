"""Dynamics models whose force law is a neural network, at three levels of structure."""

from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from jaxnbody.integrators import (
    Integrator,
    RungeKuttaIntegrator,
    SymplecticIntegrator,
    VectorField,
)
from jaxnbody.networks import MultilayerPerceptron, Parameters
from jaxnbody.state import PhaseState
from jaxnbody.system import HamiltonianSystem


class PairwiseNeuralSystem(HamiltonianSystem):
    """Hamiltonian system whose potential is a sum of a learned function over pairs.

    The potential energy is ``sum m_i m_j phi(r_ij)``, where ``phi`` is a network of
    the logarithm of the distance. The form is invariant under translation, rotation
    and relabelling of the bodies, and it applies to any number of bodies. Newtonian
    gravity is the case ``phi(r) = -G / r``.
    """

    def __init__(self, *, network: MultilayerPerceptron, parameters: Parameters) -> None:
        """Create the system.

        Args:
            network: Network with one input and one output.
            parameters: Parameters of the network.
        """
        self.network: MultilayerPerceptron = network
        self.parameters: Parameters = parameters

    def pair_potential(self, *, distances: Array) -> Array:
        """Return ``phi`` at each distance, for an array of any shape."""
        inputs: Array = jnp.log(distances)[..., None]
        return self.network.apply(parameters=self.parameters, inputs=inputs)[..., 0]

    def attraction(self, *, distances: Array) -> Array:
        """Return the derivative of ``phi`` at each distance of a one-dimensional array.

        This is the attractive force between two unit masses. Under Newtonian gravity
        it equals ``G / r^2``.
        """

        def potential(distance: Array) -> Array:
            return self.pair_potential(distances=distance)

        return jax.vmap(jax.grad(potential))(distances)

    def potential_energy(self, *, positions: Array, masses: Array) -> Array:
        """Return the learned potential energy of a configuration."""
        pairs: tuple[np.ndarray, np.ndarray] = np.triu_indices(n=positions.shape[0], k=1)
        separations: Array = positions[pairs[0]] - positions[pairs[1]]
        distances: Array = jnp.sqrt(jnp.sum(separations**2, axis=-1))
        return jnp.sum(
            masses[pairs[0]] * masses[pairs[1]] * self.pair_potential(distances=distances)
        )


class ConfigurationNeuralSystem(HamiltonianSystem):
    """Hamiltonian system whose potential is a network of all the coordinates.

    The model keeps the Hamiltonian form and nothing else: the potential is not
    told that it is a sum over pairs or that it is unchanged by translation or
    rotation. It is tied to the number of bodies it was built for.
    """

    def __init__(self, *, network: MultilayerPerceptron, parameters: Parameters) -> None:
        """Create the system.

        Args:
            network: Network with ``body_count * dimension`` inputs and one output.
            parameters: Parameters of the network.
        """
        self.network: MultilayerPerceptron = network
        self.parameters: Parameters = parameters

    def potential_energy(self, *, positions: Array, masses: Array) -> Array:
        """Return the learned potential energy; the masses enter the kinetic energy only."""
        return self.network.apply(parameters=self.parameters, inputs=positions.ravel())[0]


class NeuralVectorField(VectorField):
    """Vector field given directly by a network of the flat phase-space state."""

    def __init__(self, *, network: MultilayerPerceptron, parameters: Parameters) -> None:
        """Create the field.

        Args:
            network: Network whose input and output sizes equal the length of the state.
            parameters: Parameters of the network.
        """
        self.network: MultilayerPerceptron = network
        self.parameters: Parameters = parameters

    def derivative(self, *, vector: Array, masses: Array) -> Array:
        """Return the learned time derivative of the flat state."""
        return self.network.apply(parameters=self.parameters, inputs=vector)


class DynamicsModel(ABC):
    """A trainable model of the dynamics: parameters and the integrator they define."""

    @abstractmethod
    def initialise(self, *, key: Array) -> Parameters:
        """Draw initial parameters from a pseudo-random key."""

    @abstractmethod
    def integrator(self, *, parameters: Parameters) -> Integrator:
        """Return the integrator that advances the model with the given parameters."""

    def rollout(
        self,
        *,
        parameters: Parameters,
        state: PhaseState,
        masses: Array,
        time_step: Array | float,
        step_count: int,
        substeps: int = 1,
    ) -> PhaseState:
        """Predict the states at ``step_count`` equally spaced times after ``state``.

        Args:
            parameters: Parameters of the model.
            state: Initial positions and momenta.
            masses: Array of shape ``(body_count,)``.
            time_step: Time between predicted states.
            step_count: Number of predicted states.
            substeps: Integration steps taken between two predicted states.

        Returns:
            A state whose arrays have shape ``(step_count, body_count, dimension)``.
            The initial state is not included.
        """
        path: PhaseState = self.integrator(parameters=parameters).trajectory(
            state=state,
            masses=masses,
            duration=jnp.asarray(time_step) * step_count,
            step_count=step_count * substeps,
        )
        return PhaseState(
            positions=path.positions[substeps::substeps], momenta=path.momenta[substeps::substeps]
        )


class PairwiseHamiltonianModel(DynamicsModel):
    """Learned pair potential inside the symplectic integrator."""

    def __init__(self, *, hidden_sizes: tuple[int, ...] = (32, 32), order: int = 4) -> None:
        """Create the model.

        Args:
            hidden_sizes: Widths of the hidden layers of the pair potential.
            order: Order of the symplectic integrator, 2 or 4.
        """
        self.network: MultilayerPerceptron = MultilayerPerceptron(layer_sizes=(1, *hidden_sizes, 1))
        self.order: int = order

    def initialise(self, *, key: Array) -> Parameters:
        """Draw initial parameters of the pair potential."""
        return self.network.initialise(key=key)

    def system(self, *, parameters: Parameters) -> PairwiseNeuralSystem:
        """Return the Hamiltonian system defined by the given parameters."""
        return PairwiseNeuralSystem(network=self.network, parameters=parameters)

    def integrator(self, *, parameters: Parameters) -> Integrator:
        """Return the symplectic integrator of the learned system."""
        return SymplecticIntegrator(system=self.system(parameters=parameters), order=self.order)


class ConfigurationHamiltonianModel(DynamicsModel):
    """Learned potential of the whole configuration inside the symplectic integrator."""

    def __init__(
        self,
        *,
        body_count: int,
        dimension: int = 2,
        hidden_sizes: tuple[int, ...] = (64, 64),
        order: int = 4,
    ) -> None:
        """Create the model.

        Args:
            body_count: Number of bodies the potential takes.
            dimension: Spatial dimension.
            hidden_sizes: Widths of the hidden layers of the potential.
            order: Order of the symplectic integrator, 2 or 4.
        """
        self.network: MultilayerPerceptron = MultilayerPerceptron(
            layer_sizes=(body_count * dimension, *hidden_sizes, 1)
        )
        self.order: int = order

    def initialise(self, *, key: Array) -> Parameters:
        """Draw initial parameters of the potential."""
        return self.network.initialise(key=key)

    def integrator(self, *, parameters: Parameters) -> Integrator:
        """Return the symplectic integrator of the learned system."""
        system: ConfigurationNeuralSystem = ConfigurationNeuralSystem(
            network=self.network, parameters=parameters
        )
        return SymplecticIntegrator(system=system, order=self.order)


class VectorFieldModel(DynamicsModel):
    """Learned vector field with no Hamiltonian structure, advanced by Runge-Kutta."""

    def __init__(
        self, *, body_count: int, dimension: int = 2, hidden_sizes: tuple[int, ...] = (64, 64)
    ) -> None:
        """Create the model.

        Args:
            body_count: Number of bodies in the state.
            dimension: Spatial dimension.
            hidden_sizes: Widths of the hidden layers of the vector field.
        """
        state_size: int = 2 * body_count * dimension
        self.network: MultilayerPerceptron = MultilayerPerceptron(
            layer_sizes=(state_size, *hidden_sizes, state_size)
        )

    def initialise(self, *, key: Array) -> Parameters:
        """Draw initial parameters of the vector field."""
        return self.network.initialise(key=key)

    def integrator(self, *, parameters: Parameters) -> Integrator:
        """Return the Runge-Kutta integrator of the learned field."""
        field: NeuralVectorField = NeuralVectorField(network=self.network, parameters=parameters)
        return RungeKuttaIntegrator(field=field)


class ReferenceModel(DynamicsModel):
    """A known Hamiltonian system presented as a model with no parameters.

    It gives the score that a perfect model would obtain, and it lets the evaluator
    be tested against the system that generated the data.
    """

    def __init__(self, *, system: HamiltonianSystem, order: int = 4) -> None:
        """Create the model.

        Args:
            system: The known system.
            order: Order of the symplectic integrator, 2 or 4.
        """
        self.system: HamiltonianSystem = system
        self.order: int = order

    def initialise(self, *, key: Array) -> Parameters:
        """Return an empty parameter tuple."""
        return ()

    def integrator(self, *, parameters: Parameters) -> Integrator:
        """Return the symplectic integrator of the known system."""
        return SymplecticIntegrator(system=self.system, order=self.order)
