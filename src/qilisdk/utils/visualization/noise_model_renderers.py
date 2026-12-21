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
from typing import TYPE_CHECKING, Any, Final, cast

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from matplotlib.colors import LinearSegmentedColormap, same_color
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox

from qilisdk.utils.visualization.decorations import contrast_color, decorate_title
from qilisdk.utils.visualization.style import NoiseModelStyle

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import RendererBase


# Gap (points) between the title and the subtitle
_SUBTITLE_GAP: Final = 6.0
# Opacity of the subtitle, which is quieter than the title
_SUBTITLE_ALPHA: Final = 0.7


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
        # Artists whose top the title is placed above, filled in once they are drawn
        content: list[Artist] = []
        if self._owns_figure:
            figure = cast("Figure", ax.figure)

            def title_anchor(renderer: RendererBase) -> Bbox:
                # Worked out at every draw, so the title follows the pie and legend when the window is resized
                content_top = max(
                    (artist.get_window_extent(renderer).y1 for artist in content),
                    default=ax.get_window_extent(renderer).y1,
                )
                # Heights come from unplaced copies of the texts, as measuring the placed ones would call this again
                gap = _SUBTITLE_GAP * figure.dpi / 72
                title_height = Text(0, 0, title_text, figure=figure, **title_kwargs)
                title_height.set_fontsize(style.title_fontsize)
                height = title_height.get_window_extent(renderer).height
                if subtitle_text is None:
                    above, below = height / 2, height / 2
                else:
                    subtitle_height = Text(0, 0, subtitle_text, figure=figure, **subtitle_kwargs)
                    subtitle_height.set_fontsize(style.subtitle_fontsize)
                    above, below = gap / 2 + height, gap / 2 + subtitle_height.get_window_extent(renderer).height
                y = figure.bbox.y1 - style.title_position * (figure.bbox.y1 - content_top)
                # Kept clear of the pie and legend, and failing that, on the figure
                y = min(max(y, content_top + below + gap), figure.bbox.y1 - above)
                return Bbox.from_extents(figure.bbox.x0, y, figure.bbox.x1, y)

            # An invisible figure title keeps room for the titles at the top, so they never overlap a pie filling the height
            reserved = title_text if subtitle_text is None else f"{title_text}\n{subtitle_text}"
            figure.suptitle(reserved, alpha=0.0, **title_kwargs).set_fontsize(style.title_fontsize)
            # With a subtitle, the gap between the title and the subtitle sits at the anchor
            title: Text = Annotation(
                title_text,
                xy=(0.5, 0.5),
                xycoords=title_anchor,
                xytext=(0, 0 if subtitle_text is None else _SUBTITLE_GAP / 2),
                textcoords="offset points",
                ha="center",
                va="center" if subtitle_text is None else "bottom",
                **title_kwargs,
            )
            figure.add_artist(title)
            if subtitle_text is not None:
                subtitle = Annotation(
                    subtitle_text,
                    xy=(0.5, 0.5),
                    xycoords=title_anchor,
                    xytext=(0, -_SUBTITLE_GAP / 2),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    multialignment="center",
                    **subtitle_kwargs,
                )
                subtitle.set_fontsize(style.subtitle_fontsize)
                figure.add_artist(subtitle)
        else:
            # On axes passed in the subtitle sits just above them, and the title is lifted clear of it
            pad = (
                6.0
                if subtitle_text is None
                else 6.0 + _SUBTITLE_GAP + 1.4 * style.subtitle_fontsize * (subtitle_text.count("\n") + 1)
            )
            title = ax.set_title(title_text, pad=pad, **title_kwargs)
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
        # Decorations flank the title alone, so anything already on the axes, such as a subtitle, is left in the layout
        undecorated = set(ax.texts)
        decorate_title(ax, title, theme)
        # The decorations sit beside a figure title, far above the axes, so counting them would shrink the pie
        if self._owns_figure:
            for decoration in set(ax.texts) - undecorated:
                decoration.set_in_layout(False)
        ax.set_aspect("equal")

        if not slices:
            ax.set_axis_off()
            note = ax.text(
                0.5,
                0.5,
                f"No element lowers the fidelity\n(average fidelity {self.fidelity:.4f})",
                ha="center",
                va="center",
                transform=ax.transAxes,
                color=theme.on_background,
                fontproperties=style.font,
            )
            content.append(note)
            return

        wedges, _, percentages = ax.pie(
            [value for _, value in slices],
            colors=colors,
            startangle=90,
            counterclock=False,
            autopct=lambda pct: f"{pct:.1f}%" if pct >= style.min_percentage else "",
            pctdistance=0.7,
            wedgeprops={"edgecolor": theme.background, "linewidth": style.wedge_linewidth},
        )
        content.extend(wedges)
        for wedge, text in zip(wedges, percentages):
            text.set_fontproperties(style.font)
            text.set_fontsize(style.percentage_fontsize)
            text.set_color(contrast_color(wedge.get_facecolor()))

        if style.show_legend:
            total = sum(value for _, value in slices)
            legend_kwargs: dict[str, Any] = {
                "frameon": style.legend_frame,
                "facecolor": theme.surface,
                "edgecolor": theme.border,
                "prop": style.font,
                "labelspacing": style.legend_labelspacing,
                "borderaxespad": style.legend_padding,
            }
            labels = [f"{label} ({100 * value / total:.1f}%)" for label, value in slices]
            # Constrained layout reserves room for an outside figure legend in one pass, so resizing never cuts it off
            legend = (
                ax.figure.legend(wedges, labels, loc="outside right center", **legend_kwargs)
                if self._owns_figure
                else ax.legend(wedges, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), **legend_kwargs)
            )
            content.append(legend)
            for text in legend.get_texts():
                text.set_fontproperties(style.font)
                text.set_color(theme.on_surface)
                text.set_fontsize(style.legend_fontsize)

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
        # Constrained layout is redone on every draw, so the legend keeps its room when the window is resized
        _, ax = plt.subplots(
            figsize=style.figsize,
            dpi=style.dpi,
            facecolor=style.theme.background,
            layout=ConstrainedLayoutEngine(h_pad=style.title_padding),
        )
        return ax
