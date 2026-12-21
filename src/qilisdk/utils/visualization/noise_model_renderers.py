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
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox

from qilisdk.utils.visualization.decorations import contrast_color, decorate_title
from qilisdk.utils.visualization.style import NoiseModelStyle

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.legend import Legend


# Coordinates of an annotation's offset from the point it annotates
_OFFSET_POINTS: Final = "offset points"
# Gap (points) between the title and the subtitle
_SUBTITLE_GAP: Final = 6.0
# Opacity of the subtitle and of the parameters in the legend, which are quieter than the text above them
_SUBTITLE_ALPHA: Final = 0.7
# A label made by NoiseModel.error_budget: a noise's name, its parameters in brackets, and where it is attached. Any
# other label, such as that of the merged slice, matches as a place alone
_LABEL_PATTERN: Final = re.compile(r"(?:(?P<name>\w++)\((?P<parameters>.*)\))?(?P<place>.*+)")


# Fewest colours a colormap can run between
_MIN_COLORMAP_STOPS: Final = 2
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
        merged = len(slices) > style.max_slices
        if merged:
            rest = slices[style.max_slices - 1 :]
            slices = [*slices[: style.max_slices - 1], (f"other ({len(rest)} elements)", sum(v for _, v in rest))]
        logger.debug("[NoiseModelRenderer] Drawing {} slices", len(slices))

        # A stop matching the background, such as the snow ending the Christmas colormap, would hide its slice
        stops = [stop for stop in theme.colormap if not same_color(stop, theme.background)]
        if len(stops) < _MIN_COLORMAP_STOPS:
            stops = [theme.primary, theme.accent]
        cmap = (
            plt.get_cmap(style.colormap)
            if style.colormap is not None
            else LinearSegmentedColormap.from_list("qilisdk_noise_model", stops)
        )
        # A merged slice of the smallest elements is drawn in the neutral border colour
        colors: list[Any] = [cmap(x) for x in np.linspace(0.0, 1.0, len(slices) - merged)] + [theme.border] * merged

        # The subtitle sits on an anchor and the title on the subtitle: above the axes passed in, or wherever the
        # layout engine of a figure made here puts the anchor at every draw, so the titles follow a resized window
        title_kwargs: dict[str, Any] = {"color": theme.on_background, "fontproperties": style.font}
        subtitle_text = style.subtitle or self.subtitle
        anchor: dict[str, Any] = {
            "xy": (0.5, 1.0),
            "xycoords": "figure pixels" if self._owns_figure else "axes fraction",
            "xytext": (0.0, 0.0),
            "textcoords": _OFFSET_POINTS,
            "ha": "center",
            "va": "bottom",
            "multialignment": "center",
            # Axes clip what is added to them to the axes, which the titles above them are outside of
            "clip_on": False,
        }
        parent = ax.figure if self._owns_figure else ax
        self._title = Annotation(style.title or "Noise Model Error Budget", **anchor, **title_kwargs)
        self._title.set_fontsize(style.title_fontsize)
        parent.add_artist(self._title)
        self._subtitle: Annotation | None = None
        if subtitle_text is not None:
            self._subtitle = Annotation(subtitle_text, **anchor, **title_kwargs, alpha=_SUBTITLE_ALPHA)
            self._subtitle.set_fontsize(style.subtitle_fontsize)
            parent.add_artist(self._subtitle)
        decorate_title(ax, self._title, theme)
        ax.set_aspect("equal")
        self._legend: Legend | None = None
        if self._owns_figure:
            cast("Figure", ax.figure).set_layout_engine(_PieLayoutEngine(self._layout))
        else:
            # Estimated from the font size, as the axes passed in are laid out once, by tight_layout or their owner
            self._stack_titles(6.0, 1.4 * style.subtitle_fontsize * ((subtitle_text or "").count("\n") + 1))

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
            total = sum(value for _, value in slices)
            wedges, _, percentages = ax.pie(
                [value for _, value in slices],
                colors=colors,
                startangle=90,
                counterclock=False,
                autopct="%.1f%%",
                pctdistance=0.7,
                wedgeprops={"edgecolor": theme.background, "linewidth": style.wedge_linewidth},
            )
            # Limits hugging the pie, so the legend sits a fixed gap from its edge
            ax.set(xlim=(-_PIE_LIMIT, _PIE_LIMIT), ylim=(-_PIE_LIMIT, _PIE_LIMIT))
            for wedge, text, (_, value) in zip(wedges, percentages, slices):
                text.set_visible(100 * value / total >= style.min_percentage)
                text.set_fontproperties(style.font)
                text.set_fontsize(style.percentage_fontsize)
                text.set_color(contrast_color(wedge.get_facecolor()))

            if style.show_legend:
                legend_font = style.font
                legend_font.set_size(style.legend_fontsize)
                # A label such as "PauliChannel(pX=0.02) on CNOT" is split into its name and place, and its parameters
                matches = [cast("re.Match[str]", _LABEL_PATTERN.fullmatch(label)) for label, _ in slices]
                names = [f"{match['name'] or ''}{match['place']}" for match in matches]
                labels = [f"{name} · {100 * value / total:.1f}%" for name, (_, value) in zip(names, slices)]
                # Attached to the right of the pie, with a gap of borderaxespad between them
                self._legend = ax.legend(
                    wedges,
                    labels,
                    loc="center left",
                    bbox_to_anchor=(1.0, 0.5),
                    frameon=style.legend_frame,
                    facecolor=theme.surface,
                    edgecolor=theme.border,
                    prop=legend_font,
                    labelcolor=theme.on_surface,
                    labelspacing=style.legend_labelspacing,
                    borderaxespad=style.legend_padding,
                )
                # The parameters go on a quieter line below each entry, packed into the legend so it is measured whole
                details_font = style.font
                details_font.set_size(style.legend_details_fontsize)
                # A legend holds its title above its entries, which are packed in columns of rows of swatch and label
                _, entry_box = self._legend.get_children()[0].get_children()
                rows = cast(
                    "list[HPacker]", [row for column in entry_box.get_children() for row in column.get_children()]
                )
                for row, parameters in [
                    (row, match["parameters"]) for row, match in zip(rows, matches) if match["parameters"]
                ]:
                    handle, label_box = row.get_children()
                    details = TextArea(
                        parameters,
                        textprops={"color": theme.on_surface, "alpha": _SUBTITLE_ALPHA, "fontproperties": details_font},
                    )
                    entry = VPacker(children=[label_box, details], align="left", pad=0, sep=2)
                    entry.set_figure(cast("Figure", self._legend.get_figure(root=False)))
                    row.get_children()[:] = [handle, entry]
                    # The swatch lines up with the first line rather than the middle of the entry
                    row.align = "top"

        # A figure with a layout engine, such as the one of a figure made here, keeps re-laying itself out
        if style.tight_layout and isinstance(ax.figure, Figure) and ax.figure.get_layout_engine() is None:
            ax.figure.tight_layout()

    def _stack_titles(self, bottom: float, subtitle_height: float) -> None:
        """Stack the subtitle on the anchor of the titles, and the title on the subtitle.

        Args:
            bottom (float): Height (points) of the bottom of the titles above their anchor.
            subtitle_height (float): Height (points) of the subtitle, ignored without one.
        """
        if self._subtitle is None:
            self._title.xyann = (0.0, bottom)
            return
        self._subtitle.xyann = (0.0, bottom)
        self._title.xyann = (0.0, bottom + subtitle_height + _SUBTITLE_GAP)

    def _layout(self, renderer: RendererBase) -> None:
        """Size the pie to fit beside the legend and under the titles, then centre the pie and legend together.

        The titles are placed ``title_position`` of the way from the top of the figure to the top of the pie or legend,
        the gap between the title and the subtitle (or the middle of the title) at that point, but kept
        ``subtitle_spacing`` clear of the pie and legend and, failing that, on the figure.

        Args:
            renderer (RendererBase): The renderer measuring the titles and the legend.
        """
        style = self.style
        figure = cast("Figure", self.ax.figure)
        width, height = figure.bbox.width, figure.bbox.height
        points = figure.dpi / 72
        margin = style.padding * figure.dpi
        spacing = style.subtitle_spacing * points
        title_height = self._title.get_window_extent(renderer).height
        subtitle_height = self._subtitle.get_window_extent(renderer).height if self._subtitle is not None else 0.0
        gap = _SUBTITLE_GAP * points if self._subtitle is not None else 0.0
        # Heights of the titles above and below the point they are placed at
        above = gap / 2 + title_height if self._subtitle is not None else title_height / 2
        below = title_height + gap + subtitle_height - above
        legend_box = (
            self._legend.get_window_extent(renderer) if self._legend is not None else Bbox.from_bounds(0, 0, 0, 0)
        )
        legend_gap = style.legend_padding * style.legend_fontsize * points if self._legend is not None else 0.0

        available_height = max(height - 2 * margin - title_height - gap - subtitle_height - spacing, 1.0)
        diameter = max(min(available_height, width - 2 * margin - legend_gap - legend_box.width), 1.0)
        left = (width - diameter - legend_gap - legend_box.width) / 2
        centre = margin + available_height / 2
        self.ax.set_position((left / width, (centre - diameter / 2) / height, diameter / width, diameter / height))

        content_top = centre + max(diameter, legend_box.height) / 2
        y = height - style.title_position * (height - content_top)
        y = min(max(y, content_top + below + spacing), height - margin - above)
        for text in (self._title, self._subtitle):
            if text is not None:
                text.xy = (width / 2, y - below)
        self._stack_titles(0.0, subtitle_height / points)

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
