# Copyright 2026 Qilimanjaro Quantum Tech
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import operator
import re
from typing import TYPE_CHECKING, Any, Final, cast

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from matplotlib.colors import LinearSegmentedColormap, same_color
from matplotlib.figure import Figure
from matplotlib.layout_engine import LayoutEngine
from matplotlib.offsetbox import HPacker, TextArea, VPacker
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox

from qilisdk.utils.visualization.decorations import contrast_color, decorate_title
from qilisdk.utils.visualization.style import NoiseModelStyle

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.legend import Legend


# Gap (points) between the title and the subtitle
_SUBTITLE_GAP: Final = 6.0
# Opacity of the subtitle and of the parameters in the legend, which are quieter than the text above them
_SUBTITLE_ALPHA: Final = 0.7
# A label made by NoiseModel.error_budget: a noise's name, its parameters in brackets, and where it is attached
_LABEL_PATTERN: Final = re.compile(r"(?P<name>\w+)\((?P<parameters>.*)\)(?P<place>[^()]*)")


# Half the width of the axes, in pie radii, leaving room for the outline of the slices
_PIE_LIMIT: Final = 1.02


class _PieLayoutEngine(LayoutEngine):
    """Layout engine running a layout function at every draw, such as when the window is resized."""

    _adjust_compatible = False
    _colorbar_gridspec = False

    def __init__(self, layout: Callable[[RendererBase], None]) -> None:
        """
        Args:
            layout (Callable[[RendererBase], None]): Places the figure's artists, given the renderer to measure them.
        """
        super().__init__()
        self._layout = layout

    def execute(self, fig: Figure) -> None:
        """Lay the figure out.

        Args:
            fig (Figure): The figure being drawn.
        """
        # Matplotlib's own layout engines get their renderer the same way
        self._layout(fig._get_renderer())  # ruff: ignore[private-member-access]  # ty: ignore[missing-attribute]


class MatplotlibNoiseModelRenderer:
    """Render the error budget of a :class:`~qilisdk.noise.NoiseModel` as a pie chart using *matplotlib*."""

    def __init__(
        self,
        fidelity: float,
        contributions: dict[str, float],
        ax: Axes | None = None,
        *,
        subtitle: str | None = None,
        style: NoiseModelStyle | None = None,
    ) -> None:
        """
        Args:
            fidelity (float): Average fidelity under the full noise model, shown when no element lowers it.
            contributions (dict[str, float]): Fidelity gained by removing each element of the model, keyed by label,
                as returned by :meth:`~qilisdk.noise.NoiseModel.error_budget`.
            ax (Axes | None): Axes to draw on. If ``None``, a new figure is created.
            subtitle (str | None): Line drawn under the title, such as the circuits the contributions were computed on.
                The style's ``subtitle`` takes precedence. If both are ``None``, there is no subtitle.
            style (NoiseModelStyle | None): Visual style configuration. Defaults to :class:`NoiseModelStyle`.
        """
        self.fidelity = fidelity
        self.contributions = contributions
        self.subtitle = subtitle
        self.style = style or NoiseModelStyle()
        self._owns_figure = ax is None
        self.ax = ax or self._make_axes(self.style)

    def plot(self) -> None:
        """Draw the pie chart, one slice per element that lowers the fidelity, largest first.

        Elements whose removal does not raise the fidelity have no slice, and are logged. Beyond ``max_slices``, the
        smallest elements are merged into a single slice.
        """
        style = self.style
        theme = style.theme
        ax = self.ax
        ax.set_facecolor(theme.background)
        if isinstance(ax.figure, Figure):
            ax.figure.set_facecolor(theme.background)

        not_lowering = [label for label, value in self.contributions.items() if value <= 0]
        if not_lowering:
            logger.warning(
                "[NoiseModelRenderer] Removing {} does not raise the fidelity, so it has no slice.",
                ", ".join(not_lowering),
            )
        slices = sorted(
            ((label, value) for label, value in self.contributions.items() if value > 0),
            key=operator.itemgetter(1),
            reverse=True,
        )
        if len(slices) > style.max_slices:
            rest = slices[style.max_slices - 1 :]
            slices = [*slices[: style.max_slices - 1], (f"other ({len(rest)} elements)", sum(v for _, v in rest))]
            merged = True
        else:
            merged = False
        logger.debug("[NoiseModelRenderer] Drawing {} slices", len(slices))

        if style.colormap is not None:
            cmap = plt.get_cmap(style.colormap)
        else:
            # A stop matching the background, such as the snow ending the Christmas colormap, would hide its slice
            stops = [stop for stop in theme.colormap if not same_color(stop, theme.background)]
            stops = stops if len(stops) > 1 else [theme.primary, theme.accent]
            cmap = LinearSegmentedColormap.from_list("qilisdk_noise_model", stops)
        colors: list[Any] = [cmap(x) for x in np.linspace(0.0, 1.0, len(slices))]
        if merged:
            colors[-1] = theme.border

        title_kwargs: dict[str, Any] = {"color": theme.on_background, "fontproperties": style.font}
        title_text = style.title or "Noise Model Error Budget"
        subtitle_text = style.subtitle or self.subtitle
        subtitle_kwargs: dict[str, Any] = {**title_kwargs, "alpha": _SUBTITLE_ALPHA}
        subtitle: Text | None = None
        # The titles the layout engine places, on a figure made here
        placed: list[Annotation] = []
        if self._owns_figure:
            # Placed by the layout engine at every draw, so the titles follow the pie when the window is resized
            title = Annotation(
                title_text,
                xy=(0, 0),
                xycoords="figure pixels",
                xytext=(0, 0 if subtitle_text is None else _SUBTITLE_GAP / 2),
                textcoords="offset points",
                ha="center",
                va="center" if subtitle_text is None else "bottom",
                **title_kwargs,
            )
            ax.figure.add_artist(title)
            placed.append(title)
            if subtitle_text is not None:
                subtitle = Annotation(
                    subtitle_text,
                    xy=(0, 0),
                    xycoords="figure pixels",
                    xytext=(0, -_SUBTITLE_GAP / 2),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    multialignment="center",
                    **subtitle_kwargs,
                )
                subtitle.set_fontsize(style.subtitle_fontsize)
                ax.figure.add_artist(subtitle)
                placed.append(subtitle)
        else:
            # On axes passed in the subtitle sits just above them, and the title is lifted clear of it
            pad = (
                6.0
                if subtitle_text is None
                else 6.0 + _SUBTITLE_GAP + 1.4 * style.subtitle_fontsize * (subtitle_text.count("\n") + 1)
            )
            title: Text = ax.set_title(title_text, pad=pad, **title_kwargs)
            if subtitle_text is not None:
                ax.annotate(
                    subtitle_text,
                    xy=(0.5, 1.0),
                    xycoords="axes fraction",
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    multialignment="center",
                    **subtitle_kwargs,
                ).set_fontsize(style.subtitle_fontsize)
        title.set_fontsize(style.title_fontsize)
        decorate_title(ax, title, theme)
        ax.set_aspect("equal")
        legend: Legend | None = None

        if not slices:
            ax.set_axis_off()
            ax.text(
                0.5,
                0.5,
                f"No element lowers the fidelity\n(average fidelity {self.fidelity:.4f})",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color=theme.on_background,
                fontproperties=style.font,
            )

        else:
            wedges, _, percentages = ax.pie(
                [value for _, value in slices],
                colors=colors,
                startangle=90,
                counterclock=False,
                autopct=lambda pct: f"{pct:.1f}%" if pct >= style.min_percentage else "",
                pctdistance=0.7,
                wedgeprops={"edgecolor": theme.background, "linewidth": style.wedge_linewidth},
            )
            # Limits hugging the pie, so the legend sits a fixed gap from its edge
            ax.set(xlim=(-_PIE_LIMIT, _PIE_LIMIT), ylim=(-_PIE_LIMIT, _PIE_LIMIT))
            for wedge, text in zip(wedges, percentages):
                text.set_fontproperties(style.font)
                text.set_fontsize(style.percentage_fontsize)
                text.set_color(contrast_color(wedge.get_facecolor()))

            if style.show_legend:
                total = sum(value for _, value in slices)
                legend_font = style.font
                legend_font.set_size(style.legend_fontsize)
                legend_kwargs: dict[str, Any] = {
                    "frameon": style.legend_frame,
                    "facecolor": theme.surface,
                    "edgecolor": theme.border,
                    "prop": legend_font,
                    "labelspacing": style.legend_labelspacing,
                    "borderaxespad": style.legend_padding,
                }
                # A label such as "PauliChannel(pX=0.02) on CNOT" is split into its name and place, and its parameters
                entries = [(_LABEL_PATTERN.fullmatch(label), label, value) for label, value in slices]
                names = [f"{match['name']}{match['place']}" if match else label for match, label, _ in entries]
                labels = [f"{name} · {100 * value / total:.1f}%" for name, (_, _, value) in zip(names, entries)]
                # Attached to the right of the pie, with a gap of borderaxespad between them
                legend = ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), **legend_kwargs)
                for text in legend.get_texts():
                    text.set_fontproperties(style.font)
                    text.set_color(theme.on_surface)
                    text.set_fontsize(style.legend_fontsize)
                # The parameters go on a quieter line below each entry, packed into the legend so that it is measured whole
                details_font = style.font
                details_font.set_size(style.legend_details_fontsize)
                # A legend holds its title above its entries, which are packed in columns of rows of swatch and label
                _, entry_box = legend.get_children()[0].get_children()
                rows = cast(
                    "list[HPacker]", [row for column in entry_box.get_children() for row in column.get_children()]
                )
                for row, (match, _, _) in zip(rows, entries):
                    if match is None or not match["parameters"]:
                        continue
                    handle, label_box = row.get_children()
                    details = TextArea(
                        match["parameters"],
                        textprops={"color": theme.on_surface, "alpha": _SUBTITLE_ALPHA, "fontproperties": details_font},
                    )
                    entry = VPacker(children=[label_box, details], align="left", pad=0, sep=2)
                    entry.set_figure(cast("Figure", legend.get_figure(root=False)))
                    row.get_children()[:] = [handle, entry]
                    # The swatch lines up with the first line rather than the middle of the entry
                    row.align = "top"

        if self._owns_figure:
            figure = cast("Figure", ax.figure)

            def layout(renderer: RendererBase) -> None:
                # Sizes the pie to fit beside the legend and under the titles, then centres the pie and legend together
                width, height = figure.bbox.width, figure.bbox.height
                points = figure.dpi / 72
                margin = style.padding * figure.dpi
                spacing = style.subtitle_spacing * points
                title_height = title.get_window_extent(renderer).height
                if subtitle is None:
                    gap, subtitle_height = 0.0, 0.0
                    above, below = title_height / 2, title_height / 2
                else:
                    gap, subtitle_height = _SUBTITLE_GAP * points, subtitle.get_window_extent(renderer).height
                    above, below = gap / 2 + title_height, gap / 2 + subtitle_height
                legend_box = legend.get_window_extent(renderer) if legend is not None else Bbox.from_bounds(0, 0, 0, 0)
                legend_gap = style.legend_padding * style.legend_fontsize * points if legend is not None else 0.0
                available_height = max(height - 2 * margin - title_height - gap - subtitle_height - spacing, 1.0)
                diameter = max(min(available_height, width - 2 * margin - legend_gap - legend_box.width), 1.0)
                left = (width - diameter - legend_gap - legend_box.width) / 2
                centre = margin + available_height / 2
                ax.set_position((left / width, (centre - diameter / 2) / height, diameter / width, diameter / height))
                content_top = centre + max(diameter, legend_box.height) / 2
                y = height - style.title_position * (height - content_top)
                # Kept clear of the pie and legend, and failing that, on the figure
                y = min(max(y, content_top + below + spacing), height - margin - above)
                for text in placed:
                    text.xy = (width / 2, y)

            figure.set_layout_engine(_PieLayoutEngine(layout))

        # A figure with a layout engine, such as the constrained one of a figure made here, keeps re-laying itself out
        if style.tight_layout and isinstance(ax.figure, Figure) and ax.figure.get_layout_engine() is None:
            ax.figure.tight_layout()

    def save(self, filename: str) -> None:
        """Save the current figure to disk.

        Args:
            filename (str): Path to save the figure to (e.g. ``'noise_model.png'``).
        """
        logger.debug("[NoiseModelRenderer] Saving figure to {}", filename)
        if isinstance(self.ax.figure, Figure):
            self.ax.figure.savefig(filename, bbox_inches="tight", facecolor=self.style.theme.background)

    def show(self) -> None:  # ruff: ignore[no-self-use]
        """Show the current figure."""
        plt.show()

    @staticmethod
    def _make_axes(style: NoiseModelStyle) -> Axes:
        """Create a new figure and axes for the pie chart.

        Args:
            style (NoiseModelStyle): The style giving the figure size, DPI and background.

        Returns:
            Axes: The new axes.
        """
        _, ax = plt.subplots(figsize=style.figsize, dpi=style.dpi, facecolor=style.theme.background)
        return ax
