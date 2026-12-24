"""Command-line entry point that runs the experiments and writes their outputs."""

import argparse
from pathlib import Path

from jaxnbody.figures import FigureWriter
from jaxnbody.learning import LearningReport, LearningSettings, LearningSuite
from jaxnbody.report import ExperimentSettings, ExperimentSuite, Report


class CommandLine:
    """Parse arguments, run the experiment suite and write results to disk."""

    def __init__(self) -> None:
        """Build the argument parser."""
        self.parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="jaxnbody",
            description="Run the differentiable N-body experiments and write their results.",
        )
        self.parser.add_argument(
            "--output-directory",
            type=Path,
            default=Path("results"),
            help="Directory that receives results.json and the figures.",
        )
        self.parser.add_argument(
            "--quick",
            action="store_true",
            help="Use small problem sizes that run in about a minute.",
        )
        self.parser.add_argument(
            "--skip-learning",
            action="store_true",
            help="Leave out the experiments that train neural networks.",
        )

    def summary(self, *, report: Report) -> str:
        """Return the headline numbers of a report as plain text."""
        lines: list[str] = [
            f"Figure-eight residual: {report.figure_eight.refined_residual:.2e}",
            f"Relative energy drift: {report.figure_eight.relative_energy_drift:.2e}",
            f"Symplectic defect: {report.figure_eight.symplectic_defect:.2e}",
            f"Rotation numbers: {report.figure_eight.rotation_numbers}",
            f"Rhombus relation error: {report.rhombus_family.largest_relation_error:.2e}",
            f"Equal-mass shapes found: {report.equal_mass_shapes.distinct_shape_count}",
            f"Largest mass error: {report.mass_recovery.largest_absolute_error:.2e}",
        ]
        if report.learning is not None:
            lines.extend(self.learning_summary(report=report.learning))
        return "\n".join(lines)

    def learning_summary(self, *, report: LearningReport) -> list[str]:
        """Return the headline numbers of the learning experiments as lines of text."""
        valid: str = ", ".join(
            f"{name} {time:.2f}"
            for name, time in zip(
                report.forecast.model_names, report.forecast.valid_time, strict=True
            )
        )
        return [
            "Learned force error after Adam, mean and largest: "
            f"{report.force_law.first_stage_mean_relative_error:.2e}, "
            f"{report.force_law.first_stage_largest_relative_error:.2e}",
            "Learned force error after Gauss-Newton, mean and largest: "
            f"{report.force_law.mean_relative_error:.2e}, "
            f"{report.force_law.largest_relative_error:.2e}",
            f"Valid forecast time: {valid}",
            f"Valid forecast time of the refined pair potential: "
            f"{report.forecast.refined_valid_time:.2f}",
            "Rotation numbers under the learned law after Adam: "
            f"{report.learned_orbit.first_stage_rotation_numbers}",
            "Rotation numbers under the learned law after Gauss-Newton: "
            f"{report.learned_orbit.rotation_numbers}",
            "Rotation numbers from the noise-free control: "
            f"{report.learned_orbit.noise_free_rotation_numbers}",
            f"Newtonian rotation numbers: {report.learned_orbit.newtonian_rotation_numbers}",
            f"Position error by number of bodies: {report.transfer.final_position_error}",
        ]

    def run(self, *, arguments: list[str] | None) -> int:
        """Run the suite and write ``results.json`` and the figures.

        Args:
            arguments: Command-line arguments, or ``None`` to read ``sys.argv``.

        Returns:
            The process exit code, zero on success.
        """
        options: argparse.Namespace = self.parser.parse_args(args=arguments)
        settings: ExperimentSettings = (
            ExperimentSettings.quick() if options.quick else ExperimentSettings()
        )
        learning_settings: LearningSettings = (
            LearningSettings.quick() if options.quick else LearningSettings()
        )
        learning: LearningSuite | None = (
            None if options.skip_learning else LearningSuite(settings=learning_settings)
        )
        report: Report = ExperimentSuite(settings=settings, learning=learning).run()
        directory: Path = options.output_directory
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "results.json").write_text(
            data=report.model_dump_json(indent=2), encoding="utf-8"
        )
        FigureWriter(output_directory=directory).write_all(report=report)
        print(self.summary(report=report))
        return 0


def main(*, arguments: list[str] | None = None) -> int:
    """Run the command-line interface and return its exit code."""
    return CommandLine().run(arguments=arguments)
