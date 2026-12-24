"""Static figures for the experiment report."""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from jaxnbody.report import (
    FigureEightResult,
    MassRecoveryResult,
    Report,
    RhombusFamilyResult,
)


class FigureWriter:
    """Write one PNG figure per experiment into a directory."""

    _SERIES: str = "#257de0"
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

    def _panel(self, *, title: str, x_label: str, y_label: str) -> tuple[Figure, Axes]:
        """Return a figure and axes with the shared recessive styling applied."""
        figure: Figure = Figure(figsize=(6.4, 4.4), dpi=160, facecolor=self._SURFACE)
        axes: Axes = figure.add_subplot()
        axes.set_title(label=title, loc="left", color=self._INK, fontsize=11, pad=12)
        axes.set_xlabel(xlabel=x_label, color=self._SECONDARY_INK, fontsize=9)
        axes.set_ylabel(ylabel=y_label, color=self._SECONDARY_INK, fontsize=9)
        axes.tick_params(colors=self._SECONDARY_INK, labelsize=8, length=0)
        axes.grid(visible=True, color=self._GRID, linewidth=0.6)
        axes.set_axisbelow(b=True)
        for side in ("top", "right"):
            axes.spines[side].set_visible(b=False)
        for side in ("left", "bottom"):
            axes.spines[side].set_color(c=self._AXIS)
        return figure, axes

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

    def write_all(self, *, report: Report) -> list[Path]:
        """Write the four figures and return their paths."""
        return [
            self.write_figure_eight(result=report.figure_eight),
            self.write_floquet_multipliers(result=report.figure_eight),
            self.write_rhombus_family(result=report.rhombus_family),
            self.write_mass_recovery(result=report.mass_recovery),
        ]
