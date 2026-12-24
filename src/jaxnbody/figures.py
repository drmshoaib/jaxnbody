"""Static figures for the experiment report."""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from jaxnbody.learning import (
    ForceLawResult,
    ForecastResult,
    LearnedOrbitResult,
    LearningReport,
    SampleEfficiencyResult,
    SensitivityResult,
    TrainingDataResult,
)
from jaxnbody.report import (
    FigureEightResult,
    MassRecoveryResult,
    Report,
    RhombusFamilyResult,
)


class FigureWriter:
    """Write one PNG figure per experiment into a directory.

    A single series is blue. Where the three learned models appear together they
    keep one colour each in every figure: blue for the pair potential, orange for
    the configuration potential and aqua for the vector field.
    """

    _SERIES: str = "#257de0"
    _MODEL_COLOURS: tuple[str, str, str] = ("#257de0", "#f47230", "#00b894")
    _REFERENCE: str = "#9a9a9a"
    _BAND: str = "#f3f3f3"
    _INK: str = "#191919"
    _SECONDARY_INK: str = "#666666"
    _GRID: str = "#e7e7e7"
    _AXIS: str = "#c2c2c2"
    _SURFACE: str = "#ffffff"

    def __init__(self, *, output_directory: Path) -> None:
        """Create the writer.

        Args:
            output_directory: Existing directory that receives the figures.
        """
        self.output_directory: Path = output_directory

    def _style(self, *, axes: Axes, title: str, x_label: str, y_label: str) -> None:
        """Apply the shared recessive styling to one set of axes."""
        axes.set_title(label=title, loc="left", color=self._INK, fontsize=11, pad=12)
        axes.set_xlabel(xlabel=x_label, color=self._SECONDARY_INK, fontsize=9)
        axes.set_ylabel(ylabel=y_label, color=self._SECONDARY_INK, fontsize=9)
        axes.tick_params(which="both", colors=self._SECONDARY_INK, labelsize=8, length=0)
        axes.grid(visible=True, color=self._GRID, linewidth=0.6)
        axes.set_axisbelow(b=True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(b=False)
        for side in ("left", "bottom"):
            axes.spines[side].set_color(c=self._AXIS)

    def _panel(self, *, title: str, x_label: str, y_label: str) -> tuple[Figure, Axes]:
        """Return a figure with one set of styled axes."""
        figure: Figure = Figure(figsize=(6.4, 4.4), dpi=160, facecolor=self._SURFACE)
        axes: Axes = figure.add_subplot()
        self._style(axes=axes, title=title, x_label=x_label, y_label=y_label)
        return figure, axes

    def _end_labels(
        self, *, axes: Axes, x: float, heights: list[float], names: list[str], gap: float
    ) -> None:
        """Name each line at its right-hand end, on a logarithmic or linear axis.

        Labels that would overlap are moved apart, in the order of their heights, so
        that each keeps at least ``gap`` of the axis height to itself.
        """
        logarithmic: bool = axes.get_yscale() == "log"
        limits: tuple[float, float] = axes.get_ylim()
        scale = np.log10 if logarithmic else np.asarray
        low: float = float(scale(limits[0]))
        span: float = float(scale(limits[1])) - low
        fractions: np.ndarray = (scale(np.clip(heights, limits[0], limits[1])) - low) / span
        order: np.ndarray = np.argsort(fractions)
        placed: np.ndarray = fractions.copy()
        for rank in range(1, len(order)):
            placed[order[rank]] = max(placed[order[rank]], placed[order[rank - 1]] + gap)
        for index, name in enumerate(names):
            height: float = low + float(placed[index]) * span
            axes.annotate(
                text=name,
                xy=(x, 10.0**height if logarithmic else height),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                color=self._SECONDARY_INK,
                fontsize=8,
                annotation_clip=False,
            )

    def _save(self, *, figure: Figure, name: str) -> Path:
        """Save a figure under the given file name and return its path."""
        path: Path = self.output_directory / name
        figure.savefig(fname=path, bbox_inches="tight", facecolor=self._SURFACE)
        return path

    def write_figure_eight(self, *, result: FigureEightResult) -> Path:
        """Draw the refined orbit, which all three bodies share."""
        panel: tuple[Figure, Axes] = self._panel(
            title="Figure-eight orbit recovered by Newton iteration", x_label="x", y_label="y"
        )
        panel[1].plot(result.orbit_x, result.orbit_y, color=self._SERIES, linewidth=2.0)
        panel[1].scatter(
            result.start_x,
            result.start_y,
            s=70,
            color=self._SERIES,
            edgecolors=self._SURFACE,
            linewidths=2.0,
            zorder=3,
        )
        panel[1].annotate(
            text="three equal masses follow one path",
            xy=(0.0, 0.42),
            ha="center",
            color=self._SECONDARY_INK,
            fontsize=9,
        )
        panel[1].set_aspect(aspect="equal")
        panel[1].set_ylim(bottom=-0.5, top=0.55)
        return self._save(figure=panel[0], name="figure_eight.png")

    def write_floquet_multipliers(self, *, result: FigureEightResult) -> Path:
        """Draw the Floquet multipliers against the unit circle."""
        panel: tuple[Figure, Axes] = self._panel(
            title="Floquet multipliers of the figure-eight lie on the unit circle",
            x_label="real part",
            y_label="imaginary part",
        )
        angles: np.ndarray = np.linspace(start=0.0, stop=2.0 * np.pi, num=400)
        panel[1].plot(np.cos(angles), np.sin(angles), color=self._AXIS, linewidth=1.0)
        panel[1].scatter(
            result.multipliers_real,
            result.multipliers_imaginary,
            s=70,
            color=self._SERIES,
            edgecolors=self._SURFACE,
            linewidths=2.0,
            zorder=3,
        )
        panel[1].annotate(
            text="eight multipliers at +1\nfrom the symmetries and integrals",
            xy=(0.9, -0.35),
            ha="right",
            color=self._SECONDARY_INK,
            fontsize=8,
        )
        panel[1].set_aspect(aspect="equal")
        return self._save(figure=panel[0], name="floquet_multipliers.png")

    def write_rhombus_family(self, *, result: RhombusFamilyResult) -> Path:
        """Draw the diagonal ratio of the rhombus against the mass ratio."""
        panel: tuple[Figure, Axes] = self._panel(
            title="Rhombus central configurations of masses (1, 1, m, m)",
            x_label="mass ratio m",
            y_label="diagonal ratio",
        )
        for bound, label in ((3.0**0.5, "upper bound √3"), (3.0**-0.5, "lower bound 1/√3")):
            panel[1].axhline(y=bound, color=self._AXIS, linewidth=1.0, linestyle="--")
            panel[1].annotate(
                text=label,
                xy=(result.mass_ratios[0], bound),
                xytext=(0, 4),
                textcoords="offset points",
                color=self._SECONDARY_INK,
                fontsize=8,
            )
        panel[1].plot(result.mass_ratios, result.diagonal_ratios, color=self._SERIES, linewidth=2.0)
        panel[1].set_xscale(value="log")
        return self._save(figure=panel[0], name="rhombus_family.png")

    def write_mass_recovery(self, *, result: MassRecoveryResult) -> Path:
        """Draw the error of each recovered mass with a band of two standard errors."""
        panel: tuple[Figure, Axes] = self._panel(
            title="Recovered masses agree with the truth within two standard errors",
            x_label="",
            y_label="estimate minus true mass",
        )
        indices: np.ndarray = np.arange(len(result.true_masses))
        errors: np.ndarray = np.asarray(result.estimated_masses) - np.asarray(result.true_masses)
        panel[1].axhline(y=0.0, color=self._AXIS, linewidth=1.0)
        panel[1].errorbar(
            x=indices,
            y=errors,
            yerr=2.0 * np.asarray(result.standard_errors),
            fmt="o",
            color=self._SERIES,
            markersize=8,
            markeredgecolor=self._SURFACE,
            markeredgewidth=2.0,
            elinewidth=2.0,
            capsize=0,
        )
        panel[1].set_xticks(
            ticks=indices,
            labels=[
                f"body {index + 1}\ntrue mass {mass:g}"
                for index, mass in enumerate(result.true_masses)
            ],
        )
        panel[1].set_xlim(left=-0.6, right=len(result.true_masses) - 0.4)
        panel[1].grid(visible=False, axis="x")
        return self._save(figure=panel[0], name="mass_recovery.png")

    def write_training_data(self, *, result: TrainingDataResult) -> Path:
        """Draw a few of the training trajectories, one small panel each."""
        count: int = len(result.example_x)
        figure: Figure = Figure(figsize=(6.4, 1.75), dpi=160, facecolor=self._SURFACE)
        figure.suptitle(
            t=f"{count} of the {result.trajectory_count} training trajectories of three bodies",
            x=0.02,
            ha="left",
            color=self._INK,
            fontsize=11,
        )
        for index in range(count):
            axes: Axes = figure.add_subplot(1, count, index + 1)
            for body_x, body_y in zip(
                result.example_x[index], result.example_y[index], strict=True
            ):
                axes.plot(body_x, body_y, color=self._SERIES, linewidth=1.2)
                axes.scatter(
                    body_x[:1],
                    body_y[:1],
                    s=22,
                    color=self._SERIES,
                    edgecolors=self._SURFACE,
                    linewidths=1.0,
                    zorder=3,
                )
            axes.set_aspect(aspect="equal", adjustable="datalim")
            axes.set_box_aspect(aspect=1.0)
            axes.set_xticks(ticks=[])
            axes.set_yticks(ticks=[])
            for side in ("top", "right", "left", "bottom"):
                axes.spines[side].set_color(c=self._GRID)
        figure.text(
            x=0.02,
            y=0.03,
            s="dots mark the starting positions",
            color=self._SECONDARY_INK,
            fontsize=8,
        )
        figure.subplots_adjust(left=0.02, right=0.98, top=0.8, bottom=0.16, wspace=0.08)
        return self._save(figure=figure, name="training_data.png")

    def write_force_law(self, *, result: ForceLawResult, data: TrainingDataResult) -> Path:
        """Draw the learned attraction against the inverse-square law, and their ratio."""
        figure: Figure = Figure(figsize=(6.4, 5.6), dpi=160, facecolor=self._SURFACE)
        grid = figure.add_gridspec(nrows=2, ncols=1, height_ratios=(3, 2), hspace=0.12)
        upper: Axes = figure.add_subplot(grid[0])
        lower: Axes = figure.add_subplot(grid[1], sharex=upper)
        self._style(
            axes=upper,
            title="The learned force law matches the inverse-square law",
            x_label="",
            y_label="attraction between unit masses",
        )
        self._style(
            axes=lower, title="", x_label="distance r", y_label="relative error of the force"
        )
        distances: np.ndarray = np.asarray(result.distances)
        newtonian: np.ndarray = np.asarray(result.newtonian)
        for axes in (upper, lower):
            axes.axvspan(xmin=data.distance_low, xmax=data.distance_high, color=self._BAND)
        upper.plot(
            distances, newtonian, color=self._REFERENCE, linewidth=5.0, solid_capstyle="round"
        )
        upper.plot(distances, result.ensemble_mean, color=self._SERIES, linewidth=2.0)
        upper.set_xscale(value="log")
        upper.set_yscale(value="log")
        ticks: list[float] = [
            tick
            for tick in (0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0)
            if distances[0] <= tick <= distances[-1]
        ]
        upper.set_xticks(ticks=ticks, labels=[f"{tick:g}" for tick in ticks])
        upper.minorticks_off()
        upper.tick_params(which="both", labelbottom=False)
        upper.annotate(
            text="Newton, 1/r² (grey)\nlearned, after Gauss-Newton (blue)",
            xy=(0.97, 0.93),
            xycoords="axes fraction",
            ha="right",
            va="top",
            color=self._SECONDARY_INK,
            fontsize=8,
        )
        upper.annotate(
            text="distances present in the data",
            xy=((data.distance_low * data.distance_high) ** 0.5, 0.05),
            xycoords=("data", "axes fraction"),
            ha="center",
            color=self._SECONDARY_INK,
            fontsize=8,
        )
        errors: np.ndarray = np.clip(
            np.abs(np.asarray([result.first_stage_mean, result.ensemble_mean]) / newtonian - 1.0),
            a_min=1e-6,
            a_max=1.0,
        )
        for curve, colour in zip(errors, (self._MODEL_COLOURS[1], self._SERIES), strict=True):
            lower.plot(distances, curve, color=colour, linewidth=2.0)
        lower.set_yscale(value="log")
        lower.set_ylim(bottom=1e-6, top=1.0)
        lower.set_xlim(left=distances[0], right=distances[-1])
        self._end_labels(
            axes=lower,
            x=distances[-1],
            heights=errors[:, -1].tolist(),
            names=["after Adam", "after Gauss-Newton"],
            gap=0.16,
        )
        figure.subplots_adjust(left=0.13, right=0.8, top=0.93, bottom=0.1)
        return self._save(figure=figure, name="learned_force.png")

    def write_forecast(self, *, result: ForecastResult) -> Path:
        """Draw the growth of position and energy errors of the three models."""
        figure: Figure = Figure(figsize=(8.6, 4.2), dpi=160, facecolor=self._SURFACE)
        panels: tuple[Axes, Axes] = (figure.add_subplot(1, 2, 1), figure.add_subplot(1, 2, 2))
        self._style(
            axes=panels[0],
            title="Forecast error on unseen trajectories",
            x_label="forecast time",
            y_label="median position error",
        )
        self._style(
            axes=panels[1],
            title="Error in the conserved energy",
            x_label="forecast time",
            y_label="median relative energy error",
        )
        for axes, curves, floor, ceiling in (
            (panels[0], result.position_error, 1e-4, 1e2),
            (panels[1], result.energy_error, 1e-6, 1e3),
        ):
            clipped: np.ndarray = np.clip(np.asarray(curves), a_min=floor, a_max=ceiling)
            for curve, colour in zip(clipped, self._MODEL_COLOURS, strict=True):
                axes.plot(result.times, curve, color=colour, linewidth=2.0)
            axes.set_yscale(value="log")
            axes.set_ylim(bottom=floor, top=ceiling)
            axes.set_xlim(left=0.0, right=result.horizon)
            self._end_labels(
                axes=axes,
                x=result.horizon,
                heights=clipped[:, -1].tolist(),
                names=result.model_names,
                gap=0.07,
            )
        panels[0].axhline(y=result.error_threshold, color=self._AXIS, linewidth=1.0, linestyle="--")
        panels[0].annotate(
            text="threshold for a valid forecast",
            xy=(0.3, result.error_threshold),
            xytext=(0, 4),
            textcoords="offset points",
            color=self._SECONDARY_INK,
            fontsize=8,
        )
        figure.subplots_adjust(left=0.08, right=0.86, wspace=0.75, bottom=0.14, top=0.88)
        return self._save(figure=figure, name="forecast_comparison.png")

    def write_sample_efficiency(self, *, result: SampleEfficiencyResult, horizon: float) -> Path:
        """Draw the valid forecast time of each model against the amount of data."""
        panel: tuple[Figure, Axes] = self._panel(
            title="Valid forecast time against the amount of training data",
            x_label="training trajectories",
            y_label="median valid forecast time",
        )
        for curve, colour in zip(result.valid_time, self._MODEL_COLOURS, strict=True):
            panel[1].plot(
                result.trajectory_counts,
                curve,
                color=colour,
                linewidth=2.0,
                marker="o",
                markersize=8,
                markeredgecolor=self._SURFACE,
                markeredgewidth=2.0,
            )
        panel[1].axhline(y=horizon, color=self._AXIS, linewidth=1.0, linestyle="--")
        panel[1].annotate(
            text="forecast horizon",
            xy=(result.trajectory_counts[0], horizon),
            xytext=(0, 4),
            textcoords="offset points",
            color=self._SECONDARY_INK,
            fontsize=8,
        )
        panel[1].set_xscale(value="log")
        panel[1].set_xticks(
            ticks=result.trajectory_counts,
            labels=[str(count) for count in result.trajectory_counts],
        )
        panel[1].minorticks_off()
        panel[1].set_ylim(bottom=0.0, top=1.12 * horizon)
        self._end_labels(
            axes=panel[1],
            x=result.trajectory_counts[-1],
            heights=[curve[-1] for curve in result.valid_time],
            names=result.model_names,
            gap=0.06,
        )
        panel[0].subplots_adjust(right=0.74)
        return self._save(figure=panel[0], name="sample_efficiency.png")

    def write_learned_orbit(self, *, result: LearnedOrbitResult) -> Path:
        """Draw the figure-eight orbit of the learned law over the Newtonian one."""
        panel: tuple[Figure, Axes] = self._panel(
            title="The learned law has its own figure-eight orbit", x_label="x", y_label="y"
        )
        panel[1].plot(
            result.newtonian_x,
            result.newtonian_y,
            color=self._REFERENCE,
            linewidth=5.0,
            solid_capstyle="round",
        )
        panel[1].plot(result.orbit_x, result.orbit_y, color=self._SERIES, linewidth=1.8)
        panel[1].annotate(
            text="Newtonian orbit (grey), orbit under the learned law (blue)",
            xy=(0.0, 0.47),
            ha="center",
            color=self._SECONDARY_INK,
            fontsize=8,
        )
        panel[1].set_aspect(aspect="equal")
        panel[1].set_xlim(left=-1.25, right=1.25)
        panel[1].set_ylim(bottom=-0.5, top=0.58)
        return self._save(figure=panel[0], name="learned_figure_eight.png")

    def write_sensitivity(self, *, result: SensitivityResult, orbit: LearnedOrbitResult) -> Path:
        """Draw both rotation numbers of the figure-eight against the force exponent."""
        figure: Figure = Figure(figsize=(9.6, 4.2), dpi=160, facecolor=self._SURFACE)
        panels: tuple[Axes, Axes] = (figure.add_subplot(1, 2, 1), figure.add_subplot(1, 2, 2))
        exponents: np.ndarray = 2.0 + np.asarray(result.exponent_shifts)
        curves: tuple[list[float], list[float]] = (
            result.first_rotation_number,
            result.second_rotation_number,
        )
        learned: tuple[list[float], ...] = (
            orbit.first_stage_rotation_numbers,
            orbit.rotation_numbers,
            orbit.noise_free_rotation_numbers,
        )
        colours: tuple[str, ...] = (*self._MODEL_COLOURS[1::-1], self._MODEL_COLOURS[2])
        for index, (axes, title) in enumerate(
            zip(panels, ("First rotation number", "Second rotation number"), strict=True)
        ):
            self._style(axes=axes, title=title, x_label="exponent p of the force 1/r^p", y_label="")
            axes.plot(exponents, curves[index], color=self._REFERENCE, linewidth=2.0)
            axes.plot(
                [2.0],
                [orbit.newtonian_rotation_numbers[index]],
                marker="o",
                markersize=7,
                color=self._INK,
                markeredgecolor=self._SURFACE,
                markeredgewidth=1.5,
            )
            levels: list[float] = [
                numbers[index] if len(numbers) == 2 else float("nan") for numbers in learned
            ]
            for level, colour in zip(levels, colours, strict=True):
                axes.axhline(y=level, color=colour, linewidth=1.6)
            axes.set_xlim(left=exponents[0], right=exponents[-1])
            self._end_labels(
                axes=axes,
                x=exponents[-1],
                heights=np.nan_to_num(np.asarray(levels), nan=axes.get_ylim()[0]).tolist(),
                names=["after Adam", "after Gauss-Newton", "noise-free control"],
                gap=0.08,
            )
            axes.ticklabel_format(axis="x", useOffset=False)
        panels[0].annotate(
            text="exact power laws (grey line)\nNewton, p = 2 (dot)\nlearned laws (level lines)",
            xy=(0.04, 0.95),
            xycoords="axes fraction",
            ha="left",
            va="top",
            color=self._SECONDARY_INK,
            fontsize=8,
        )
        figure.subplots_adjust(left=0.07, right=0.84, wspace=0.8, bottom=0.14, top=0.88)
        return self._save(figure=figure, name="rotation_sensitivity.png")

    def write_learning(self, *, report: LearningReport) -> list[Path]:
        """Write the six figures of the learning experiments and return their paths."""
        return [
            self.write_training_data(result=report.data),
            self.write_force_law(result=report.force_law, data=report.data),
            self.write_forecast(result=report.forecast),
            self.write_sample_efficiency(
                result=report.sample_efficiency, horizon=report.forecast.horizon
            ),
            self.write_learned_orbit(result=report.learned_orbit),
            self.write_sensitivity(result=report.sensitivity, orbit=report.learned_orbit),
        ]

    def write_all(self, *, report: Report) -> list[Path]:
        """Write every figure the report has results for and return their paths."""
        paths: list[Path] = [
            self.write_figure_eight(result=report.figure_eight),
            self.write_floquet_multipliers(result=report.figure_eight),
            self.write_rhombus_family(result=report.rhombus_family),
            self.write_mass_recovery(result=report.mass_recovery),
        ]
        if report.learning is not None:
            paths.extend(self.write_learning(report=report.learning))
        return paths
