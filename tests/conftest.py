"""Shared fixtures for the behavioural tests."""

import contextlib
import io
from pathlib import Path
from typing import NamedTuple

import pytest

from jaxnbody import GravitationalSystem, Report, SymplecticIntegrator
from jaxnbody.cli import main


class QuickRun(NamedTuple):
    """Outcome of one run of the command line with small problem sizes."""

    exit_code: int
    directory: Path
    output: str
    report: Report


@pytest.fixture
def system() -> GravitationalSystem:
    """Return a gravitational system in units where the constant is one."""
    return GravitationalSystem(gravitational_constant=1.0)


@pytest.fixture
def integrator(system: GravitationalSystem) -> SymplecticIntegrator:
    """Return the fourth-order symplectic integrator used by most tests."""
    return SymplecticIntegrator(system=system, order=4)


@pytest.fixture(scope="session")
def quick_run(tmp_path_factory: pytest.TempPathFactory) -> QuickRun:
    """Run every experiment once through the command line and share the outcome."""
    directory: Path = tmp_path_factory.mktemp(basename="quick")
    captured: io.StringIO = io.StringIO()
    with contextlib.redirect_stdout(new_target=captured):
        exit_code: int = main(arguments=["--output-directory", str(directory), "--quick"])
    report: Report = Report.model_validate_json(
        json_data=(directory / "results.json").read_text(encoding="utf-8")
    )
    return QuickRun(
        exit_code=exit_code, directory=directory, output=captured.getvalue(), report=report
    )
