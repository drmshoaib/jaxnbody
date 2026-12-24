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
from jaxnbody.refinement import GaussNewtonRefiner, RefinedModel, RefinementSettings
from jaxnbody.state import PhaseState
from jaxnbody.system import GravitationalSystem, PowerLawSystem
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
        exponent_shifts: Changes to the exponent of the force law at which the
            stability of the figure-eight orbit is recomputed. They should stay
            above -0.003: the first pair of multipliers reaches +1 near -0.0034.
        training: Settings of the rollout training.
        refinement: Settings of the Gauss-Newton refinement of the pair potential.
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
    exponent_shifts: tuple[float, ...] = (
        -0.002,
        -0.0015,
        -0.001,
        -0.0005,
        0.0,
        0.0005,
        0.001,
        0.0015,
        0.002,
        0.003,
        0.004,
        0.005,
        0.0075,
        0.01,
    )
    training: TrainingSettings = TrainingSettings()
    refinement: RefinementSettings = RefinementSettings()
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
            exponent_shifts=(-0.002, 0.0, 0.002),
            training=TrainingSettings(iteration_count=80, batch_size=16, window_length=4),
            refinement=RefinementSettings(iteration_count=1, chunk_size=200),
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
    """Attraction between two unit masses, learned by an ensemble, against Newton's law.

    The ensemble fields describe the members after Gauss-Newton refinement. The
    fields that start with ``first_stage`` describe them after Adam alone.
    """

    distances: list[float]
    newtonian: list[float]
    ensemble_mean: list[float]
    ensemble_low: list[float]
    ensemble_high: list[float]
    first_stage_mean: list[float]
    mean_relative_error: float
    largest_relative_error: float
    first_stage_mean_relative_error: float
    first_stage_largest_relative_error: float
    largest_member_spread: float
    fitted_exponent: float
    initial_loss: float
    first_stage_loss: float
    refined_loss: float


class ForecastResult(BaseModel):
    """Forecast errors of the three models on unseen trajectories of three bodies.

    The lists over models hold the three models after Adam, trained with the same
    budget. The ``refined`` fields hold the pair potential after refinement.
    """

    model_names: list[str]
    times: list[float]
    position_error: list[list[float]]
    energy_error: list[list[float]]
    valid_time: list[float]
    final_energy_error: list[float]
    refined_position_error: list[float]
    refined_energy_error: list[float]
    refined_valid_time: float
    refined_final_energy_error: float
    horizon: float
    error_threshold: float


class SampleEfficiencyResult(BaseModel):
    """Median valid time of each model against the number of training trajectories."""

    model_names: list[str]
    trajectory_counts: list[int]
    valid_time: list[list[float]]


class LearnedOrbitResult(BaseModel):
    """The figure-eight orbit recomputed under the learned force law.

    ``member_rotation_numbers`` holds one entry per refined ensemble member, and
    the other fields describe the first member. ``noise_free_rotation_numbers``
    comes from a control fit: the output layer of the first member refined on the
    same trajectories before noise was added.
    """

    residual_history: list[float]
    multiplier_modulus_deviation: float
    rotation_numbers: list[float]
    member_rotation_numbers: list[list[float]]
    first_stage_rotation_numbers: list[float]
    noise_free_rotation_numbers: list[float]
    newtonian_rotation_numbers: list[float]
    curve_distance: float
    orbit_x: list[float]
    orbit_y: list[float]
    newtonian_x: list[float]
    newtonian_y: list[float]


class SensitivityResult(BaseModel):
    """Stability of the figure-eight orbit when the exponent of the force is changed.

    Entry ``i`` belongs to the force ``1 / r^(2 + exponent_shifts[i])``. The slopes
    are least-squares fits of each rotation number against the exponent, in turns
    per unit of exponent.
    """

    exponent_shifts: list[float]
    first_rotation_number: list[float]
    second_rotation_number: list[float]
    multiplier_modulus_deviation: list[float]
    first_slope: float
    second_slope: float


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
    sensitivity: SensitivityResult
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
    def noise_free_data(self) -> TrajectorySet:
        """The training trajectories before observation noise is added."""
        return self._sampler(maximum_extent=self.settings.sampling.maximum_extent).sample(
            key=self._keys[0],
            trajectory_count=self.settings.training_trajectory_count,
            step_count=self.settings.training_step_count,
        )

    @cached_property
    def training_data(self) -> TrajectorySet:
        """Noisy trajectories of three bodies that every model is trained on."""
        return self.noise_free_data.with_noise(
            key=self._keys[1], noise_level=self.settings.observation_noise
        )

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
        """Return one member of the pair-potential ensemble after Adam alone."""
        return RolloutTrainer.member(
            trained=self._fitted[0], index=len(self.settings.sample_sizes) + index
        )

    @cached_property
    def _refiner(self) -> GaussNewtonRefiner:
        """Gauss-Newton refiner of the pair potential."""
        return GaussNewtonRefiner(
            trainer=RolloutTrainer(model=self.pair_model, settings=self.settings.training),
            settings=self.settings.refinement,
        )

    @cached_property
    def _refined(self) -> tuple[RefinedModel, ...]:
        """Every member of the pair-potential ensemble after Gauss-Newton refinement."""
        return tuple(
            self._refiner.refine(parameters=self._member(index=index), data=self.training_data)
            for index in range(self.settings.ensemble_size)
        )

    def _attraction(self, *, parameters: Parameters, distances: Array) -> Array:
        """Return the learned attraction between unit masses at the given distances."""
        return self.pair_model.system(parameters=parameters).attraction(distances=distances)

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
        """Compare the attraction learned by the ensemble with Newton's law."""
        members: range = range(self.settings.ensemble_size)
        distances: Array = jnp.geomspace(
            start=0.6 * self._support[0], stop=1.6 * self._support[1], num=self.settings.grid_size
        )
        refined: Array = jnp.stack(
            [
                self._attraction(parameters=self._refined[index].parameters, distances=distances)
                for index in members
            ]
        )
        first_stage: Array = jnp.mean(
            jnp.stack(
                [
                    self._attraction(parameters=self._member(index=index), distances=distances)
                    for index in members
                ]
            ),
            axis=0,
        )
        mean: Array = jnp.mean(refined, axis=0)
        inside: Array = (distances >= self._support[0]) & (distances <= self._support[1])

        def errors(attraction: Array) -> tuple[float, float]:
            relative: Array = jnp.where(inside, jnp.abs(attraction * distances**2 - 1.0), 0.0)
            return float(jnp.sum(relative) / jnp.sum(inside)), float(jnp.max(relative))

        spread: Array = (jnp.max(refined, axis=0) - jnp.min(refined, axis=0)) * distances**2
        slope: np.ndarray = np.polyfit(
            np.log(np.asarray(distances)[np.asarray(inside)]),
            np.log(np.abs(np.asarray(mean))[np.asarray(inside)]),
            deg=1,
        )
        losses: Array = self._fitted[0].loss_history[len(self.settings.sample_sizes) :]
        return ForceLawResult(
            distances=np.asarray(distances).tolist(),
            newtonian=np.asarray(1.0 / distances**2).tolist(),
            ensemble_mean=self._finite(values=mean),
            ensemble_low=self._finite(values=jnp.min(refined, axis=0)),
            ensemble_high=self._finite(values=jnp.max(refined, axis=0)),
            first_stage_mean=self._finite(values=first_stage),
            mean_relative_error=errors(mean)[0],
            largest_relative_error=errors(mean)[1],
            first_stage_mean_relative_error=errors(first_stage)[0],
            first_stage_largest_relative_error=errors(first_stage)[1],
            largest_member_spread=float(jnp.max(jnp.where(inside, spread, 0.0))),
            fitted_exponent=float(slope[0]),
            initial_loss=float(jnp.mean(losses[:, :10])),
            first_stage_loss=float(np.mean([model.loss_history[0] for model in self._refined])),
            refined_loss=float(np.mean([model.loss_history[-1] for model in self._refined])),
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
        refined: RolloutScore = RolloutEvaluator(
            model=self.pair_model, system=self.system, error_cap=self.ERROR_CAP
        ).score(parameters=self._refined[0].parameters, data=self.test_data)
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
            refined_position_error=self._finite(values=jnp.median(refined.position_errors, axis=0)),
            refined_energy_error=self._finite(values=jnp.median(refined.energy_errors, axis=0)),
            refined_valid_time=float(jnp.median(refined.valid_times)),
            refined_final_energy_error=float(jnp.median(refined.energy_errors[:, -1])),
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

    def _learned_figure_eight(
        self, *, parameters: Parameters
    ) -> tuple[PeriodicOrbit, Array, Array]:
        """Refine the figure-eight under the pair potential with the given parameters."""
        return self._figure_eight(integrator=self.pair_model.integrator(parameters=parameters))

    def learned_orbit(self) -> LearnedOrbitResult:
        """Recompute the figure-eight orbit and its stability under the learned law."""
        members: list[tuple[PeriodicOrbit, Array, Array]] = [
            self._learned_figure_eight(parameters=model.parameters) for model in self._refined
        ]
        learned: tuple[PeriodicOrbit, Array, Array] = members[0]
        first_stage: tuple[PeriodicOrbit, Array, Array] = self._learned_figure_eight(
            parameters=self._member(index=0)
        )
        control: RefinedModel = self._refiner.refine(
            parameters=self._member(index=0), data=self.noise_free_data
        )
        noise_free: tuple[PeriodicOrbit, Array, Array] = self._learned_figure_eight(
            parameters=control.parameters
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
            member_rotation_numbers=[
                self._rotation_numbers(multipliers=member[1]) for member in members
            ],
            first_stage_rotation_numbers=self._rotation_numbers(multipliers=first_stage[1]),
            noise_free_rotation_numbers=self._rotation_numbers(multipliers=noise_free[1]),
            newtonian_rotation_numbers=self._rotation_numbers(multipliers=newtonian[1]),
            curve_distance=self._finite(values=jnp.max(jnp.min(gaps, axis=1))[None])[0],
            orbit_x=self._finite(values=learned[2][:, 0]),
            orbit_y=self._finite(values=learned[2][:, 1]),
            newtonian_x=np.asarray(newtonian[2][:, 0]).tolist(),
            newtonian_y=np.asarray(newtonian[2][:, 1]).tolist(),
        )

    def sensitivity(self) -> SensitivityResult:
        """Recompute the stability of the figure-eight for nearby exponents of the force."""
        numbers: list[list[float]] = []
        deviations: list[float] = []
        for shift in self.settings.exponent_shifts:
            system: PowerLawSystem = PowerLawSystem(force_exponent=2.0 + shift)
            multipliers: Array = self._figure_eight(
                integrator=SymplecticIntegrator(system=system, order=4)
            )[1]
            numbers.append(self._rotation_numbers(multipliers=multipliers))
            deviations.append(float(jnp.max(jnp.abs(jnp.abs(multipliers) - 1.0))))
        first: list[float] = [pair[0] for pair in numbers]
        second: list[float] = [pair[-1] for pair in numbers]
        shifts: np.ndarray = np.asarray(self.settings.exponent_shifts)
        return SensitivityResult(
            exponent_shifts=list(self.settings.exponent_shifts),
            first_rotation_number=first,
            second_rotation_number=second,
            multiplier_modulus_deviation=deviations,
            first_slope=float(np.polyfit(shifts, np.asarray(first), deg=1)[0]),
            second_slope=float(np.polyfit(shifts, np.asarray(second), deg=1)[0]),
        )

    def transfer(self) -> TransferResult:
        """Apply the pair potential, trained on three bodies, to other numbers of bodies."""
        evaluator: RolloutEvaluator = RolloutEvaluator(
            model=self.pair_model, system=self.system, error_cap=self.ERROR_CAP
        )
        sampler: TrajectorySampler = self._sampler(maximum_extent=self.settings.test_extent)
        scores: list[RolloutScore] = [
            evaluator.score(
                parameters=self._refined[0].parameters,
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
            sensitivity=self.sensitivity(),
            transfer=self.transfer(),
        )
