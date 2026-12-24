"""Behaviour of the experiment report and its command-line entry point."""

import runpy
from pathlib import Path

import pytest

from jaxnbody import ExperimentSettings, Report
from tests.conftest import QuickRun

CLASSICAL_FIGURES: tuple[str, ...] = (
    "figure_eight.png",
    "floquet_multipliers.png",
    "rhombus_family.png",
    "mass_recovery.png",
)
LEARNING_FIGURES: tuple[str, ...] = (
    "training_data.png",
    "learned_force.png",
    "forecast_comparison.png",
    "sample_efficiency.png",
    "learned_figure_eight.png",
    "rotation_sensitivity.png",
)


def test_quick_suite_reproduces_the_headline_results(quick_run: QuickRun) -> None:
    settings: ExperimentSettings = ExperimentSettings.quick()
    report: Report = quick_run.report
    assert report.settings == settings
    assert report.figure_eight.refined_residual < 1e-9
    assert report.figure_eight.symplectic_defect < 1e-7
    assert report.figure_eight.multiplier_modulus_deviation < 1e-2
    assert report.rhombus_family.largest_relation_error < 1e-8
    assert 1 <= report.equal_mass_shapes.distinct_shape_count <= 4
    assert report.equal_mass_shapes.converged_count <= settings.random_start_count
    assert report.mass_recovery.largest_absolute_error < 2e-2


def test_command_line_writes_results_and_every_figure(quick_run: QuickRun) -> None:
    assert quick_run.exit_code == 0
    assert "Figure-eight residual" in quick_run.output
    assert "Valid forecast time" in quick_run.output
    for name in CLASSICAL_FIGURES + LEARNING_FIGURES:
        assert (quick_run.directory / name).stat().st_size > 1000


def test_learning_can_be_left_out_when_the_module_runs_as_a_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["jaxnbody", "--output-directory", str(tmp_path), "--quick", "--skip-learning"],
    )
    with pytest.raises(SystemExit) as finished:
        runpy.run_module(mod_name="jaxnbody", run_name="__main__")
    report: Report = Report.model_validate_json(
        json_data=(tmp_path / "results.json").read_text(encoding="utf-8")
    )
    assert finished.value.code == 0
    assert report.learning is None
    assert "Valid forecast time" not in capsys.readouterr().out
    assert sorted(path.name for path in tmp_path.glob("*.png")) == sorted(CLASSICAL_FIGURES)
