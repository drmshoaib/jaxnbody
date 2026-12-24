"""Behaviour of the experiment report and its command-line entry point."""

import runpy
from pathlib import Path

import pytest

from jaxnbody import ExperimentSettings, ExperimentSuite, Report
from jaxnbody.cli import main

FIGURES: tuple[str, ...] = (
    "figure_eight.png",
    "floquet_multipliers.png",
    "rhombus_family.png",
    "mass_recovery.png",
)


def test_quick_suite_reproduces_the_headline_results() -> None:
    settings: ExperimentSettings = ExperimentSettings.quick()
    report: Report = ExperimentSuite(settings=settings).run()
    assert report.figure_eight.refined_residual < 1e-9
    assert report.figure_eight.symplectic_defect < 1e-7
    assert report.figure_eight.multiplier_modulus_deviation < 1e-2
    assert report.rhombus_family.largest_relation_error < 1e-8
    assert 1 <= report.equal_mass_shapes.distinct_shape_count <= 4
    assert report.equal_mass_shapes.converged_count <= settings.random_start_count
    assert report.mass_recovery.largest_absolute_error < 2e-2


def test_command_line_writes_results_and_figures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code: int = main(arguments=["--output-directory", str(tmp_path), "--quick"])
    report: Report = Report.model_validate_json(
        json_data=(tmp_path / "results.json").read_text(encoding="utf-8")
    )
    assert exit_code == 0
    assert report.figure_eight.refined_residual < 1e-9
    assert "Figure-eight residual" in capsys.readouterr().out
    for name in FIGURES:
        assert (tmp_path / name).stat().st_size > 1000


def test_module_can_be_run_as_a_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["jaxnbody", "--output-directory", str(tmp_path), "--quick"])
    with pytest.raises(SystemExit) as finished:
        runpy.run_module(mod_name="jaxnbody", run_name="__main__")
    assert finished.value.code == 0
    assert (tmp_path / "results.json").exists()
