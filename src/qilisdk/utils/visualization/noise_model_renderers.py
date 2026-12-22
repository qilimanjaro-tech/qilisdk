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

from qilisdk.utils.visualization.decorations import contrast_color, decorate_title
from qilisdk.utils.visualization.style import NoiseModelStyle

if TYPE_CHECKING:
    from collections.abc import Callable

    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase
    from matplotlib.legend import Legend
    from matplotlib.patches import Rectangle


# Coordinates of an annotation's offset from the point it annotates
_OFFSET_POINTS: Final = "offset points"
# Gap (points) between the title and the subtitle
_SUBTITLE_GAP: Final = 6.0
# Opacity of the subtitle and of the parameters in the legend, which are quieter than the text above them
_SUBTITLE_ALPHA: Final = 0.7
# A label made by NoiseModel._error_budget: a noise's name, its parameters in brackets, and where it is attached. Any
# other label, such as that of the merged segment, matches as a place alone
_LABEL_PATTERN: Final = re.compile(r"(?:(?P<name>\w++)\((?P<parameters>.*)\))?(?P<place>.*+)", re.DOTALL)


# Fewest colours a colormap can run between
_MIN_COLORMAP_STOPS: Final = 2
# Height of the bar over its width, on axes passed to the renderer
_BAR_ASPECT: Final = 4.0


class _BarLayoutEngine(LayoutEngine):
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
    """Render the error budget of a :class:`~qilisdk.noise.NoiseModel` as a stacked bar using *matplotlib*."""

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
            contributions (dict[str, float]): Fidelity gained by removing each element of the model, keyed by label.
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
        """Draw a vertical bar, stacked from one segment per element that lowers the fidelity, the largest at the top.

        Elements whose removal does not raise the fidelity have no segment, and are logged. Beyond ``max_segments``, the
        smallest elements are merged into a single segment.
        """
        style = self.style
        theme = style.theme
        ax = self.ax
        ax.set_facecolor(theme.background)
        ax.figure.set_facecolor(theme.background)

        not_lowering = [label for label, value in self.contributions.items() if value <= 0]
        if not_lowering:
            logger.warning(
                "[NoiseModelRenderer] Removing {} does not raise the fidelity, so it has no segment.",
                ", ".join(not_lowering),
            )
        segments = sorted(
            ((label, value) for label, value in self.contributions.items() if value > 0),
            key=operator.itemgetter(1),
            reverse=True,
        )
        merged = len(segments) > style.max_segments
        if merged:
            rest = segments[style.max_segments - 1 :]
            segments = [*segments[: style.max_segments - 1], (f"other ({len(rest)} elements)", sum(v for _, v in rest))]
        logger.debug("[NoiseModelRenderer] Drawing {} segments", len(segments))

        # A stop matching the background, such as the snow ending the Christmas colormap, would hide its segment
        stops = [stop for stop in theme.colormap if not same_color(stop, theme.background)]
        if len(stops) < _MIN_COLORMAP_STOPS:
            stops = [theme.primary, theme.accent]
        cmap = (
            plt.get_cmap(style.colormap)
            if style.colormap is not None
            else LinearSegmentedColormap.from_list("qilisdk_noise_model", stops)
        )
        # A merged segment of the smallest elements is drawn in the neutral border colour
        colors: list[Any] = [cmap(x) for x in np.linspace(0.0, 1.0, len(segments) - merged)] + [theme.border] * merged

        # The subtitle sits on an anchor and the title on the subtitle: above the axes passed in, or wherever the
        # layout engine of a figure made here puts the anchor at every draw, so the titles follow a resized window. The
        # anchor uses the figure's own transform, which keeps it in place when saving crops the figure
        title_kwargs: dict[str, Any] = {"color": theme.on_background, "fontproperties": style.font}
        subtitle_text = style.subtitle or self.subtitle
        anchor: dict[str, Any] = {
            "xy": (0.5, 1.0),
            "xycoords": ax.figure.transFigure if self._owns_figure else "axes fraction",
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
        self._legend: Legend | None = None
        if self._owns_figure:
            cast("Figure", ax.figure).set_layout_engine(_BarLayoutEngine(self._layout))
        else:
            ax.set_box_aspect(_BAR_ASPECT)
            # Estimated from the font size, as the axes passed in are laid out once, by tight_layout or their owner
            self._stack_titles(6.0, 1.4 * style.subtitle_fontsize * ((subtitle_text or "").count("\n") + 1))

        if not segments:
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
            total = sum(value for _, value in segments)
            bars: list[Rectangle] = []
            top = total
            for (_, value), color in zip(segments, colors):
                # Stacked downwards, so that the segments are in the order of the legend
                (bar,) = ax.bar(
                    0, value, 1, top - value, color=color, edgecolor=theme.background, linewidth=style.segment_linewidth
                )
                bars.append(bar)
                if 100 * value / total >= style.min_percentage:
                    ax.text(
                        0,
                        top - value / 2,
                        f"{100 * value / total:.1f}%",
                        ha="center",
                        va="center",
                        color=contrast_color(bar.get_facecolor()),
                        fontproperties=style.font,
                        fontsize=style.percentage_fontsize,
                    )
                top -= value
            # Limits hugging the bar, so the axis and the legend sit against its edges
            ax.set(xlim=(-0.5, 0.5), ylim=(0.0, total), xticks=[])
            ax.set_ylabel(
                "Fidelity regained",
                color=theme.on_background,
                fontproperties=style.font,
                fontsize=style.axis_fontsize,
            )
            ax.tick_params(axis="y", color=theme.border, labelcolor=theme.on_background, labelsize=style.axis_fontsize)
            ax.spines[:].set_visible(False)

            if style.show_legend:
                legend_font = style.font
                legend_font.set_size(style.legend_fontsize)
                # A label such as "PauliChannel(pX=0.02) on CNOT" is split into its name and place, and its parameters
                matches = [cast("re.Match[str]", _LABEL_PATTERN.fullmatch(label)) for label, _ in segments]
                names = [f"{match['name'] or ''}{match['place']}" for match in matches]
                labels = [f"{name} · {100 * value / total:.1f}%" for name, (_, value) in zip(names, segments)]
                # Attached to the right of the bar, with a gap of borderaxespad between them
                self._legend = ax.legend(
                    bars,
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
        """Place the titles at the top of the figure and the bar below them, centred together with its axis and legend.

        Args:
            renderer (RendererBase): The renderer measuring the titles, the axis and the legend.
        """
        style = self.style
        ax = self.ax
        figure = cast("Figure", ax.figure)
        width, height = figure.bbox.width, figure.bbox.height
        points = figure.dpi / 72
        margin = style.padding * figure.dpi
        titles_height = self._title.get_window_extent(renderer).height
        subtitle_height = 0.0
        if self._subtitle is not None:
            subtitle_height = self._subtitle.get_window_extent(renderer).height
            titles_height += _SUBTITLE_GAP * points + subtitle_height
        titles_bottom = height - margin - titles_height
        for text in (self._title, self._subtitle):
            if text is not None:
                text.xy = (0.5, titles_bottom / height)
        self._stack_titles(0.0, subtitle_height / points)

        bar_height = max(titles_bottom - style.subtitle_spacing * points - margin, 1.0)
        # The ticks, and so the width of the axis, depend on the height of the bar
        ax.set_position((0.0, margin / height, style.bar_width * figure.dpi / width, bar_height / height))
        axis_box = ax.yaxis.get_tightbbox(renderer) if ax.axison else None
        axis_width = ax.bbox.x0 - axis_box.x0 if axis_box is not None else 0.0
        legend_width = 0.0
        if self._legend is not None:
            legend_width = (
                self._legend.get_window_extent(renderer).width + style.legend_padding * style.legend_fontsize * points
            )
        bar_width = max(min(style.bar_width * figure.dpi, width - 2 * margin - axis_width - legend_width), 1.0)
        left = (width - axis_width - bar_width - legend_width) / 2 + axis_width
        ax.set_position((left / width, margin / height, bar_width / width, bar_height / height))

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
        """Create a new figure and axes for the bar.

        Args:
            style (NoiseModelStyle): The style giving the figure size, DPI and background.

        Returns:
            Axes: The new axes.
        """
        _, ax = plt.subplots(figsize=style.figsize, dpi=style.dpi, facecolor=style.theme.background)
        return ax
