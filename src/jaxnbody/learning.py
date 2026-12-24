"""Experiments on learning the force law from noisy trajectories."""

from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveFloat, PositiveInt

from jaxnbody.datasets import SamplerSettings, TrajectorySampler, TrajectorySet
from jaxnbody.evaluation import RolloutEvaluator, RolloutScore
from jaxnbody.integrators import Integrator, SymplecticIntegrator
from jaxnbody.learned import (
    ConfigurationHamiltonianModel,
    DynamicsModel,
    PairwiseHamiltonianModel,
    VectorFieldModel,
)
from jaxnbody.library import OrbitSeed, ReferenceOrbits
from jaxnbody.networks import Parameters
from jaxnbody.periodic import PeriodicOrbit, PeriodicOrbitSolver
from jaxnbody.state import PhaseState
from jaxnbody.system import GravitationalSystem
from jaxnbody.training import RolloutTrainer, TrainedModel, TrainingSettings


class LearningSettings(BaseModel):
    """Sizes of the learning experiments.

    Attributes:
        training_trajectory_count: Number of training trajectories.
        training_step_count: Time steps in each training trajectory.
        test_trajectory_count: Number of test trajectories of three bodies.
        test_step_count: Time steps in each test trajectory, the forecast horizon.
        test_extent: Coordinate beyond which a test trajectory is rejected.
        transfer_trajectory_count: Test trajectories for each other number of bodies.
        transfer_step_count: Time steps in each of those trajectories.
        transfer_body_counts: Numbers of bodies the pair potential is applied to.
        observation_noise: Standard deviation of the noise on the training data.
        ensemble_size: Number of independently trained pair potentials.
        sample_sizes: Numbers of training trajectories in the sample-size study.
        orbit_step_count: Integration steps per period of the figure-eight orbit.
        example_count: Training trajectories stored for the figure.
        grid_size: Number of distances at which the learned force is tabulated.
        training: Settings of the rollout training.
        sampling: Settings of the trajectory sampler.
        seed: Seed of the pseudo-random number generator.
    """

    model_config = ConfigDict(frozen=True)

    training_trajectory_count: PositiveInt = 512
    training_step_count: PositiveInt = 60
    test_trajectory_count: PositiveInt = 64
    test_step_count: PositiveInt = 400
    test_extent: PositiveFloat = 8.0
    transfer_trajectory_count: PositiveInt = 32
    transfer_step_count: PositiveInt = 100
    transfer_body_counts: tuple[PositiveInt, ...] = (3, 4, 5)
    observation_noise: PositiveFloat = 1e-3
    ensemble_size: PositiveInt = 3
    sample_sizes: tuple[PositiveInt, ...] = (8, 64, 512)
    orbit_step_count: PositiveInt = 800
    example_count: PositiveInt = 6
    grid_size: PositiveInt = 60
    training: TrainingSettings = TrainingSettings()
    sampling: SamplerSettings = SamplerSettings()
    seed: NonNegativeInt = 0

    @classmethod
    def quick(cls) -> "LearningSettings":
        """Return small settings that run in about a minute, for tests and smoke checks."""
        return cls(
            training_trajectory_count=24,
            training_step_count=30,
            test_trajectory_count=6,
            test_step_count=40,
            transfer_trajectory_count=3,
            transfer_step_count=20,
            transfer_body_counts=(3, 4),
            ensemble_size=2,
            sample_sizes=(8, 24),
            orbit_step_count=200,
            example_count=3,
            grid_size=12,
            training=TrainingSettings(iteration_count=80, batch_size=16, window_length=4),
            sampling=SamplerSettings(batch_size=64),
        )


class TrainingDataResult(BaseModel):
    """Size of the training data and a few of its trajectories."""

    trajectory_count: int
    step_count: int
    time_step: float
    noise_level: float
    distance_low: float
    distance_high: float
    example_x: list[list[list[float]]]
    example_y: list[list[list[float]]]


class ForceLawResult(BaseModel):
    """Attraction between two unit masses, learned by an ensemble, against Newton's law."""

    distances: list[float]
    newtonian: list[float]
    ensemble_mean: list[float]
    ensemble_low: list[float]
    ensemble_high: list[float]
    mean_relative_error: float
    largest_relative_error: float
    initial_loss: float
    final_loss: float


class ForecastResult(BaseModel):
    """Forecast errors of the three models on unseen trajectories of three bodies."""

    model_names: list[str]
    times: list[float]
    position_error: list[list[float]]
    energy_error: list[list[float]]
    valid_time: list[float]
    final_energy_error: list[float]
    horizon: float
    error_threshold: float


class SampleEfficiencyResult(BaseModel):
    """Median valid time of each model against the number of training trajectories."""

    model_names: list[str]
    trajectory_counts: list[int]
    valid_time: list[list[float]]


class LearnedOrbitResult(BaseModel):
    """The figure-eight orbit recomputed under the learned force law."""

    residual_history: list[float]
    multiplier_modulus_deviation: float
    rotation_numbers: list[float]
    newtonian_rotation_numbers: list[float]
    curve_distance: float
    orbit_x: list[float]
    orbit_y: list[float]
    newtonian_x: list[float]
    newtonian_y: list[float]


class TransferResult(BaseModel):
    """Forecasts of the pair potential for numbers of bodies it was not trained on."""

    body_counts: list[int]
    final_position_error: list[float]
    final_energy_error: list[float]
    valid_fraction: list[float]
    horizon: float


class LearningReport(BaseModel):
    """Results of the learning experiments with the settings that produced them."""

    settings: LearningSettings
    data: TrainingDataResult
    force_law: ForceLawResult
    forecast: ForecastResult
    sample_efficiency: SampleEfficiencyResult
    learned_orbit: LearnedOrbitResult
    transfer: TransferResult


class LearningSuite:
    """Learn the force law from trajectories and test what the learned law can do.

    Three models are trained on the same noisy trajectories of three unit masses,
    with the same optimiser and the same number of steps. They differ in how much
    of the structure of mechanics is built in: a pair potential inside a symplectic
    integrator, an unstructured potential inside the same integrator, and a plain
    vector field advanced by Runge-Kutta.
    """

    MODEL_NAMES: tuple[str, str, str] = (
        "pair potential",
        "configuration potential",
        "vector field",
    )
    ERROR_CAP: float = 1e3

    def __init__(self, *, settings: LearningSettings | None = None) -> None:
        """Create the suite.

        Args:
            settings: Experiment sizes. Full-size defaults are used when omitted.
        """
        self.settings: LearningSettings = settings or LearningSettings()
        self.system: GravitationalSystem = GravitationalSystem(gravitational_constant=1.0)
        self.integrator: SymplecticIntegrator = SymplecticIntegrator(system=self.system, order=4)
        self.pair_model: PairwiseHamiltonianModel = PairwiseHamiltonianModel()
        self.models: tuple[DynamicsModel, ...] = (
            self.pair_model,
            ConfigurationHamiltonianModel(body_count=3),
            VectorFieldModel(body_count=3),
        )
        self._keys: Array = jax.random.split(key=jax.random.PRNGKey(seed=self.settings.seed), num=6)

    def _sampler(self, *, maximum_extent: float) -> TrajectorySampler:
        """Return a sampler that rejects trajectories leaving the given extent."""
        return TrajectorySampler(
            integrator=self.integrator,
            settings=self.settings.sampling.model_copy(update={"maximum_extent": maximum_extent}),
        )

    @cached_property
    def training_data(self) -> TrajectorySet:
        """Noisy trajectories of three bodies that every model is trained on."""
        clean: TrajectorySet = self._sampler(
            maximum_extent=self.settings.sampling.maximum_extent
        ).sample(
            key=self._keys[0],
            trajectory_count=self.settings.training_trajectory_count,
            step_count=self.settings.training_step_count,
        )
        return clean.with_noise(key=self._keys[1], noise_level=self.settings.observation_noise)

    @cached_property
    def test_data(self) -> TrajectorySet:
        """Noise-free trajectories of three bodies over the forecast horizon."""
        return self._sampler(maximum_extent=self.settings.test_extent).sample(
            key=self._keys[2],
            trajectory_count=self.settings.test_trajectory_count,
            step_count=self.settings.test_step_count,
        )

    @cached_property
    def _support(self) -> tuple[float, float]:
        """First and ninety-ninth percentile of the distances in the training data."""
        quantiles: Array = jnp.quantile(
            self.training_data.pair_distances(), q=jnp.array([0.01, 0.99])
        )
        return float(quantiles[0]), float(quantiles[1])

    @cached_property
    def _fitted(self) -> tuple[TrainedModel, ...]:
        """Every model trained at every sample size, the pair potential also as an ensemble.

        Entry ``i`` belongs to model ``i``. Its leading axis runs over the sample
        sizes. For the pair potential the ensemble members follow, each trained on
        all the trajectories with its own key.
        """
        sizes: tuple[int, ...] = self.settings.sample_sizes
        fitted: list[TrainedModel] = []
        for index, model in enumerate(self.models):
            key: Array = jax.random.fold_in(self._keys[3], index)
            extra: int = self.settings.ensemble_size if index == 0 else 0
            keys: Array = jnp.concatenate(
                [
                    jnp.tile(key, reps=(len(sizes), 1)),
                    jax.random.split(key=jax.random.fold_in(key, 1), num=extra),
                ]
            )
            trainer: RolloutTrainer = RolloutTrainer(model=model, settings=self.settings.training)
            fitted.append(
                trainer.fit_batch(
                    keys=keys,
                    data=self.training_data,
                    trajectory_counts=sizes + (self.settings.training_trajectory_count,) * extra,
                )
            )
        return tuple(fitted)

    def _member(self, *, index: int) -> Parameters:
        """Return the parameters of one member of the pair-potential ensemble."""
        return RolloutTrainer.member(
            trained=self._fitted[0], index=len(self.settings.sample_sizes) + index
        )

    def _finite(self, *, values: Array) -> list[float]:
        """Return the values as a list, with anything not finite replaced by the cap."""
        capped: np.ndarray = np.nan_to_num(
            np.asarray(values, dtype=float),
            nan=self.ERROR_CAP,
            posinf=self.ERROR_CAP,
            neginf=-self.ERROR_CAP,
        )
        return np.clip(capped, a_min=-self.ERROR_CAP, a_max=self.ERROR_CAP).tolist()

    def data(self) -> TrainingDataResult:
        """Describe the training data and keep a few trajectories for the figure."""
        examples: Array = self.training_data.positions[: self.settings.example_count]
        return TrainingDataResult(
            trajectory_count=self.settings.training_trajectory_count,
            step_count=self.settings.training_step_count,
            time_step=self.training_data.time_step,
            noise_level=self.settings.observation_noise,
            distance_low=self._support[0],
            distance_high=self._support[1],
            example_x=np.asarray(jnp.moveaxis(examples[..., 0], 1, 2)).tolist(),
            example_y=np.asarray(jnp.moveaxis(examples[..., 1], 1, 2)).tolist(),
        )

    def force_law(self) -> ForceLawResult:
        """Compare the attraction learned by each ensemble member with Newton's law."""
        distances: Array = jnp.geomspace(
            start=0.6 * self._support[0], stop=1.6 * self._support[1], num=self.settings.grid_size
        )
        learned: Array = jnp.stack(
            [
                self.pair_model.system(parameters=self._member(index=index)).attraction(
                    distances=distances
                )
                for index in range(self.settings.ensemble_size)
            ]
        )
        mean: Array = jnp.mean(learned, axis=0)
        inside: Array = (distances >= self._support[0]) & (distances <= self._support[1])
        relative: Array = jnp.where(inside, jnp.abs(mean * distances**2 - 1.0), 0.0)
        losses: Array = self._fitted[0].loss_history[len(self.settings.sample_sizes) :]
        return ForceLawResult(
            distances=np.asarray(distances).tolist(),
            newtonian=np.asarray(1.0 / distances**2).tolist(),
            ensemble_mean=self._finite(values=mean),
            ensemble_low=self._finite(values=jnp.min(learned, axis=0)),
            ensemble_high=self._finite(values=jnp.max(learned, axis=0)),
            mean_relative_error=float(jnp.sum(relative) / jnp.sum(inside)),
            largest_relative_error=float(jnp.max(relative)),
            initial_loss=float(jnp.mean(losses[:, :10])),
            final_loss=float(jnp.mean(losses[:, -10:])),
        )

    @cached_property
    def _scores(self) -> tuple[tuple[RolloutScore, ...], ...]:
        """Score of every model at every sample size on the test trajectories."""
        scores: list[tuple[RolloutScore, ...]] = []
        for index, model in enumerate(self.models):
            evaluator: RolloutEvaluator = RolloutEvaluator(
                model=model, system=self.system, error_cap=self.ERROR_CAP
            )
            scores.append(
                tuple(
                    evaluator.score(
                        parameters=RolloutTrainer.member(trained=self._fitted[index], index=size),
                        data=self.test_data,
                    )
                    for size in range(len(self.settings.sample_sizes))
                )
            )
        return tuple(scores)

    def forecast(self) -> ForecastResult:
        """Compare long forecasts of the three models trained on the largest sample."""
        full: list[RolloutScore] = [scores[-1] for scores in self._scores]
        return ForecastResult(
            model_names=list(self.MODEL_NAMES),
            times=np.asarray(full[0].times).tolist(),
            position_error=[
                self._finite(values=jnp.median(score.position_errors, axis=0)) for score in full
            ],
            energy_error=[
                self._finite(values=jnp.median(score.energy_errors, axis=0)) for score in full
            ],
            valid_time=[float(jnp.median(score.valid_times)) for score in full],
            final_energy_error=[float(jnp.median(score.energy_errors[:, -1])) for score in full],
            horizon=float(full[0].times[-1]),
            error_threshold=0.1,
        )

    def sample_efficiency(self) -> SampleEfficiencyResult:
        """Report how the valid time of each model grows with the amount of data."""
        return SampleEfficiencyResult(
            model_names=list(self.MODEL_NAMES),
            trajectory_counts=list(self.settings.sample_sizes),
            valid_time=[
                [float(jnp.median(score.valid_times)) for score in scores]
                for scores in self._scores
            ],
        )

    def _figure_eight(self, *, integrator: Integrator) -> tuple[PeriodicOrbit, Array, Array]:
        """Refine the figure-eight under an integrator; return orbit, multipliers and path."""
        seed: OrbitSeed = ReferenceOrbits.figure_eight()
        solver: PeriodicOrbitSolver = PeriodicOrbitSolver(
            integrator=integrator, masses=seed.masses, step_count=self.settings.orbit_step_count
        )
        orbit: PeriodicOrbit = solver.refine(state=seed.state, period=seed.period)
        multipliers: Array = solver.floquet_multipliers(state=orbit.state, period=orbit.period)
        path: PhaseState = integrator.trajectory(
            state=orbit.state,
            masses=seed.masses,
            duration=orbit.period,
            step_count=self.settings.orbit_step_count,
        )
        return orbit, multipliers, path.positions[:, 0]

    def _rotation_numbers(self, *, multipliers: Array) -> list[float]:
        """Return the arguments of the multipliers in the upper half plane, in turns."""
        angles: np.ndarray = np.nan_to_num(np.angle(np.asarray(multipliers)) / (2.0 * np.pi))
        return sorted(float(angle) for angle in angles if angle > 1e-3)

    def learned_orbit(self) -> LearnedOrbitResult:
        """Recompute the figure-eight orbit and its stability under the learned law."""
        learned: tuple[PeriodicOrbit, Array, Array] = self._figure_eight(
            integrator=self.pair_model.integrator(parameters=self._member(index=0))
        )
        newtonian: tuple[PeriodicOrbit, Array, Array] = self._figure_eight(
            integrator=self.integrator
        )
        gaps: Array = jnp.linalg.norm(learned[2][:, None, :] - newtonian[2][None, :, :], axis=-1)
        return LearnedOrbitResult(
            residual_history=self._finite(values=jnp.asarray(learned[0].residual_history)),
            multiplier_modulus_deviation=self._finite(
                values=jnp.max(jnp.abs(jnp.abs(learned[1]) - 1.0))[None]
            )[0],
            rotation_numbers=self._rotation_numbers(multipliers=learned[1]),
            newtonian_rotation_numbers=self._rotation_numbers(multipliers=newtonian[1]),
            curve_distance=self._finite(values=jnp.max(jnp.min(gaps, axis=1))[None])[0],
            orbit_x=self._finite(values=learned[2][:, 0]),
            orbit_y=self._finite(values=learned[2][:, 1]),
            newtonian_x=np.asarray(newtonian[2][:, 0]).tolist(),
            newtonian_y=np.asarray(newtonian[2][:, 1]).tolist(),
        )

    def transfer(self) -> TransferResult:
        """Apply the pair potential, trained on three bodies, to other numbers of bodies."""
        evaluator: RolloutEvaluator = RolloutEvaluator(
            model=self.pair_model, system=self.system, error_cap=self.ERROR_CAP
        )
        sampler: TrajectorySampler = self._sampler(maximum_extent=self.settings.test_extent)
        scores: list[RolloutScore] = [
            evaluator.score(
                parameters=self._member(index=0),
                data=sampler.sample(
                    key=jax.random.fold_in(self._keys[4], body_count),
                    trajectory_count=self.settings.transfer_trajectory_count,
                    step_count=self.settings.transfer_step_count,
                    body_count=body_count,
                ),
            )
            for body_count in self.settings.transfer_body_counts
        ]
        horizon: float = float(scores[0].times[-1])
        return TransferResult(
            body_counts=list(self.settings.transfer_body_counts),
            final_position_error=[
                float(jnp.median(score.position_errors[:, -1])) for score in scores
            ],
            final_energy_error=[float(jnp.median(score.energy_errors[:, -1])) for score in scores],
            valid_fraction=[float(jnp.mean(score.valid_times >= horizon)) for score in scores],
            horizon=horizon,
        )

    def run(self) -> LearningReport:
        """Run every learning experiment and return the combined report."""
        return LearningReport(
            settings=self.settings,
            data=self.data(),
            force_law=self.force_law(),
            forecast=self.forecast(),
            sample_efficiency=self.sample_efficiency(),
            learned_orbit=self.learned_orbit(),
            transfer=self.transfer(),
        )
