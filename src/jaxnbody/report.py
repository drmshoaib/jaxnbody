"""The numerical experiments and the validated record of their results."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveFloat, PositiveInt

from jaxnbody.central import CentralConfiguration, CentralConfigurationSolver
from jaxnbody.inference import MassEstimate, MassEstimator
from jaxnbody.integrators import SymplecticIntegrator
from jaxnbody.learning import LearningReport, LearningSuite
from jaxnbody.library import OrbitSeed, ReferenceOrbits
from jaxnbody.periodic import PeriodicOrbit, PeriodicOrbitSolver
from jaxnbody.state import PhaseState
from jaxnbody.system import GravitationalSystem


class ExperimentSettings(BaseModel):
    """Sizes and tolerances of the experiments.

    Attributes:
        step_count: Integration steps per period of the figure-eight orbit.
        perturbation: Standard deviation of the noise added to the reference orbit.
        random_start_count: Random starting configurations for four equal masses.
        family_size: Number of mass ratios in the rhombus family.
        observation_step_count: Position samples used to recover the masses.
        observation_noise: Standard deviation of the noise added to those samples.
        convergence_threshold: Residual norm below which a configuration counts as central.
        seed: Seed of the pseudo-random number generator.
    """

    model_config = ConfigDict(frozen=True)

    step_count: PositiveInt = 2000
    perturbation: PositiveFloat = 1e-3
    random_start_count: PositiveInt = 1024
    family_size: PositiveInt = 41
    observation_step_count: PositiveInt = 600
    observation_noise: PositiveFloat = 1e-3
    convergence_threshold: PositiveFloat = 1e-9
    seed: NonNegativeInt = 0

    @classmethod
    def quick(cls) -> "ExperimentSettings":
        """Return small settings that run in seconds, for tests and smoke checks."""
        return cls(step_count=400, random_start_count=48, family_size=5, observation_step_count=200)


class FigureEightResult(BaseModel):
    """Refinement, conservation and stability of the figure-eight orbit."""

    residual_history: list[float]
    refined_residual: float
    energy: float
    relative_energy_drift: float
    symplectic_defect: float
    multiplier_modulus_deviation: float
    rotation_numbers: list[float]
    multipliers_real: list[float]
    multipliers_imaginary: list[float]
    orbit_x: list[float]
    orbit_y: list[float]
    start_x: list[float]
    start_y: list[float]


class RhombusFamilyResult(BaseModel):
    """Rhombus central configurations of masses (1, 1, m, m) over a range of m."""

    mass_ratios: list[float]
    diagonal_ratios: list[float]
    largest_relation_error: float
    largest_residual: float


class EqualMassShapesResult(BaseModel):
    """Distinct central configurations of four equal masses found from random starts."""

    start_count: int
    converged_count: int
    distinct_shape_count: int
    shapes: list[list[float]]
    counts: list[int]


class MassRecoveryResult(BaseModel):
    """Masses recovered from noisy positions, with their standard errors."""

    true_masses: list[float]
    estimated_masses: list[float]
    standard_errors: list[float]
    largest_absolute_error: float
    residual_rms: float
    noise_level: float


class Report(BaseModel):
    """Results of the experiments together with the settings that produced them.

    ``learning`` is absent when the learning experiments were not run.
    """

    settings: ExperimentSettings
    figure_eight: FigureEightResult
    rhombus_family: RhombusFamilyResult
    equal_mass_shapes: EqualMassShapesResult
    mass_recovery: MassRecoveryResult
    learning: LearningReport | None = None


class ExperimentSuite:
    """Run the experiments that exercise each differentiable component."""

    def __init__(
        self, *, settings: ExperimentSettings | None = None, learning: LearningSuite | None = None
    ) -> None:
        """Create the suite.

        Args:
            settings: Experiment sizes. Full-size defaults are used when omitted.
            learning: Suite of the learning experiments. They are left out when omitted.
        """
        self.settings: ExperimentSettings = settings or ExperimentSettings()
        self.learning: LearningSuite | None = learning
        self.system: GravitationalSystem = GravitationalSystem(gravitational_constant=1.0)
        self.integrator: SymplecticIntegrator = SymplecticIntegrator(system=self.system, order=4)
        self._keys: Array = jax.random.split(key=jax.random.PRNGKey(seed=self.settings.seed), num=3)

    def figure_eight(self) -> FigureEightResult:
        """Recover the figure-eight orbit from a perturbed start and test its stability."""
        seed: OrbitSeed = ReferenceOrbits.figure_eight()
        solver: PeriodicOrbitSolver = PeriodicOrbitSolver(
            integrator=self.integrator, masses=seed.masses, step_count=self.settings.step_count
        )
        noise: Array = self.settings.perturbation * jax.random.normal(
            key=self._keys[0], shape=(12,)
        )
        start: PhaseState = PhaseState.from_vector(
            vector=seed.state.to_vector() + noise, body_count=3, dimension=2
        )
        orbit: PeriodicOrbit = solver.refine(state=start, period=seed.period)
        monodromy: Array = solver.monodromy(state=orbit.state, period=orbit.period)
        multipliers: Array = jnp.linalg.eigvals(monodromy)
        path: PhaseState = self.integrator.trajectory(
            state=orbit.state,
            masses=seed.masses,
            duration=orbit.period,
            step_count=self.settings.step_count,
        )
        energies: Array = self._energies(path=path, masses=seed.masses)
        angles: Array = jnp.angle(multipliers) / (2.0 * jnp.pi)
        stride: int = max(1, self.settings.step_count // 400)
        return FigureEightResult(
            residual_history=list(orbit.residual_history),
            refined_residual=orbit.residual_history[-1],
            energy=float(energies[0]),
            relative_energy_drift=float(jnp.max(jnp.abs(energies / energies[0] - 1.0))),
            symplectic_defect=self._symplectic_defect(monodromy=monodromy),
            multiplier_modulus_deviation=float(jnp.max(jnp.abs(jnp.abs(multipliers) - 1.0))),
            rotation_numbers=sorted(float(angle) for angle in angles if float(angle) > 1e-3),
            multipliers_real=np.asarray(multipliers.real).tolist(),
            multipliers_imaginary=np.asarray(multipliers.imag).tolist(),
            orbit_x=np.asarray(path.positions[::stride, 0, 0]).tolist(),
            orbit_y=np.asarray(path.positions[::stride, 0, 1]).tolist(),
            start_x=np.asarray(orbit.state.positions[:, 0]).tolist(),
            start_y=np.asarray(orbit.state.positions[:, 1]).tolist(),
        )

    def _energies(self, *, path: PhaseState, masses: Array) -> Array:
        """Return the energy at every state of a trajectory."""

        def energy_at(positions: Array, momenta: Array) -> Array:
            return self.system.energy(
                state=PhaseState(positions=positions, momenta=momenta), masses=masses
            )

        return jax.vmap(energy_at)(path.positions, path.momenta)

    def _symplectic_defect(self, *, monodromy: Array) -> float:
        """Return the largest entry of ``M^T J M - J`` for the monodromy matrix ``M``."""
        half: int = monodromy.shape[0] // 2
        identity: Array = jnp.eye(half)
        zero: Array = jnp.zeros(shape=(half, half))
        form: Array = jnp.block([[zero, identity], [-identity, zero]])
        return float(jnp.max(jnp.abs(monodromy.T @ form @ monodromy - form)))

    def rhombus_family(self) -> RhombusFamilyResult:
        """Trace the rhombus configuration of masses (1, 1, m, m) and check its closed form."""
        size: int = self.settings.family_size
        mass_ratios: Array = jnp.geomspace(start=0.1, stop=10.0, num=size)
        square: Array = jnp.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
        masses: Array = jnp.stack(
            [jnp.ones(size), jnp.ones(size), mass_ratios, mass_ratios], axis=1
        )
        found: CentralConfiguration = CentralConfigurationSolver(system=self.system).solve_batch(
            positions=jnp.tile(square, reps=(size, 1, 1)), masses=masses
        )
        width: Array = jnp.linalg.norm(found.positions[:, 0], axis=-1)
        height: Array = jnp.linalg.norm(found.positions[:, 2], axis=-1)
        side_cubed: Array = (width**2 + height**2) ** 1.5
        predicted: Array = (height**3 * (8.0 * width**3 - side_cubed)) / (
            width**3 * (8.0 * height**3 - side_cubed)
        )
        return RhombusFamilyResult(
            mass_ratios=np.asarray(mass_ratios).tolist(),
            diagonal_ratios=np.asarray(height / width).tolist(),
            largest_relation_error=float(jnp.max(jnp.abs(predicted / mass_ratios - 1.0))),
            largest_residual=float(jnp.max(found.residual_norm)),
        )

    def equal_mass_shapes(self) -> EqualMassShapesResult:
        """Count the distinct central configurations of four equal masses from random starts."""
        count: int = self.settings.random_start_count
        starts: Array = jax.random.normal(key=self._keys[1], shape=(count, 4, 2))
        found: CentralConfiguration = CentralConfigurationSolver(system=self.system).solve_batch(
            positions=starts, masses=jnp.ones(shape=(count, 4))
        )
        converged: np.ndarray = (
            np.asarray(found.residual_norm) < self.settings.convergence_threshold
        )
        positions: np.ndarray = np.asarray(found.positions)[converged]
        separations: np.ndarray = positions[:, :, None, :] - positions[:, None, :, :]
        distances: np.ndarray = np.sqrt(np.sum(separations**2, axis=-1))
        pairs: tuple[np.ndarray, np.ndarray] = np.triu_indices(n=4, k=1)
        signatures: np.ndarray = np.round(np.sort(distances[:, pairs[0], pairs[1]], axis=1), 4)
        unique: tuple[np.ndarray, np.ndarray] = np.unique(signatures, axis=0, return_counts=True)
        return EqualMassShapesResult(
            start_count=count,
            converged_count=int(converged.sum()),
            distinct_shape_count=int(unique[0].shape[0]),
            shapes=unique[0].tolist(),
            counts=unique[1].tolist(),
        )

    def mass_recovery(self) -> MassRecoveryResult:
        """Recover three unequal masses from noisy positions."""
        seed: OrbitSeed = ReferenceOrbits.unequal_triple()
        estimator: MassEstimator = MassEstimator(
            integrator=self.integrator, step_count=self.settings.observation_step_count
        )
        velocities: Array = seed.state.momenta / seed.masses[:, None]
        clean: Array = estimator.predicted_positions(
            masses=seed.masses,
            initial_positions=seed.state.positions,
            initial_velocities=velocities,
            duration=seed.period,
        )
        noise: Array = jax.random.normal(key=self._keys[2], shape=clean.shape)
        estimate: MassEstimate = estimator.fit(
            observed_positions=clean + self.settings.observation_noise * noise,
            initial_positions=seed.state.positions,
            initial_velocities=velocities,
            duration=seed.period,
            initial_masses=jnp.ones(3),
        )
        return MassRecoveryResult(
            true_masses=np.asarray(seed.masses).tolist(),
            estimated_masses=np.asarray(estimate.masses).tolist(),
            standard_errors=np.asarray(estimate.standard_errors).tolist(),
            largest_absolute_error=float(jnp.max(jnp.abs(estimate.masses - seed.masses))),
            residual_rms=float(estimate.residual_rms),
            noise_level=self.settings.observation_noise,
        )

    def run(self) -> Report:
        """Run every experiment and return the combined report."""
        return Report(
            settings=self.settings,
            figure_eight=self.figure_eight(),
            rhombus_family=self.rhombus_family(),
            equal_mass_shapes=self.equal_mass_shapes(),
            mass_recovery=self.mass_recovery(),
            learning=None if self.learning is None else self.learning.run(),
        )
