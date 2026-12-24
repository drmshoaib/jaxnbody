"""Behaviour of the learning experiments at small problem sizes."""

import pytest

from jaxnbody.learning import LearningReport, LearningSettings
from tests.conftest import QuickRun

SETTINGS: LearningSettings = LearningSettings.quick()


@pytest.fixture(scope="module")
def learning(quick_run: QuickRun) -> LearningReport:
    """Return the learning part of the shared quick run."""
    assert quick_run.report.learning is not None
    return quick_run.report.learning


def test_report_records_the_settings_and_the_training_data(learning: LearningReport) -> None:
    assert learning.settings == SETTINGS
    assert learning.data.trajectory_count == SETTINGS.training_trajectory_count
    assert 0.3 < learning.data.distance_low < learning.data.distance_high < 8.0
    assert len(learning.data.example_x) == SETTINGS.example_count
    assert len(learning.data.example_x[0]) == 3
    assert len(learning.data.example_y[0][0]) == SETTINGS.training_step_count + 1


def test_training_lowers_the_loss_and_brackets_the_mean_force(learning: LearningReport) -> None:
    force = learning.force_law
    assert len(force.distances) == SETTINGS.grid_size
    assert force.first_stage_loss < 0.3 * force.initial_loss
    assert force.refined_loss <= force.first_stage_loss
    assert 0.0 < force.mean_relative_error <= force.largest_relative_error < 1.0
    assert force.mean_relative_error < force.first_stage_mean_relative_error
    assert len(force.first_stage_mean) == SETTINGS.grid_size
    assert force.largest_member_spread >= 0.0
    assert force.fitted_exponent < 0.0
    for low, mean, high in zip(
        force.ensemble_low, force.ensemble_mean, force.ensemble_high, strict=True
    ):
        assert low <= mean <= high


def test_every_model_is_scored_at_every_sample_size(learning: LearningReport) -> None:
    horizon: float = SETTINGS.test_step_count * SETTINGS.sampling.time_step
    assert learning.forecast.horizon == pytest.approx(horizon)
    assert len(learning.forecast.model_names) == 3
    assert len(learning.forecast.times) == SETTINGS.test_step_count
    assert learning.sample_efficiency.trajectory_counts == list(SETTINGS.sample_sizes)
    for valid_times in learning.sample_efficiency.valid_time:
        assert len(valid_times) == len(SETTINGS.sample_sizes)
        assert all(0.0 <= time <= horizon + 1e-9 for time in valid_times)
    refined_curves: list[list[float]] = [
        learning.forecast.refined_position_error,
        learning.forecast.refined_energy_error,
    ]
    for curve in learning.forecast.position_error + learning.forecast.energy_error + refined_curves:
        assert len(curve) == SETTINGS.test_step_count
        assert all(0.0 <= error <= 1e3 for error in curve)
    assert 0.0 <= learning.forecast.refined_valid_time <= horizon + 1e-9


def test_pair_potential_keeps_the_energy_better_than_the_vector_field(
    learning: LearningReport,
) -> None:
    assert learning.forecast.final_energy_error[0] < 0.5 * learning.forecast.final_energy_error[2]


def test_figure_eight_is_recomputed_under_both_laws(learning: LearningReport) -> None:
    orbit = learning.learned_orbit
    assert len(orbit.orbit_x) == len(orbit.newtonian_x) == SETTINGS.orbit_step_count + 1
    assert len(orbit.residual_history) >= 1
    assert orbit.newtonian_rotation_numbers == pytest.approx([0.0084, 0.2981], abs=5e-3)
    assert 0.0 <= orbit.curve_distance <= 1e3
    assert len(orbit.member_rotation_numbers) == SETTINGS.ensemble_size
    for numbers in (orbit.first_stage_rotation_numbers, orbit.noise_free_rotation_numbers):
        assert all(0.0 < number <= 0.5 for number in numbers)


def test_rotation_numbers_respond_to_the_exponent_of_the_force(learning: LearningReport) -> None:
    sensitivity = learning.sensitivity
    orbit = learning.learned_orbit
    assert sensitivity.exponent_shifts == list(SETTINGS.exponent_shifts)
    assert sensitivity.first_rotation_number[1] == pytest.approx(
        orbit.newtonian_rotation_numbers[0], abs=1e-9
    )
    assert sensitivity.second_rotation_number[1] == pytest.approx(
        orbit.newtonian_rotation_numbers[1], abs=1e-9
    )
    assert sensitivity.first_slope == pytest.approx(2.45, abs=0.1)
    assert sensitivity.second_slope == pytest.approx(-1.05, abs=0.1)
    assert all(deviation < 1e-4 for deviation in sensitivity.multiplier_modulus_deviation)


def test_pair_potential_is_applied_to_other_numbers_of_bodies(learning: LearningReport) -> None:
    transfer = learning.transfer
    assert transfer.body_counts == list(SETTINGS.transfer_body_counts)
    assert transfer.horizon == pytest.approx(
        SETTINGS.transfer_step_count * SETTINGS.sampling.time_step
    )
    assert all(0.0 <= error < 1e3 for error in transfer.final_position_error)
    assert all(0.0 <= fraction <= 1.0 for fraction in transfer.valid_fraction)
