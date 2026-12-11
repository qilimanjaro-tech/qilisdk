# Copyright 2025 Qilimanjaro Quantum Tech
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

from typing import TYPE_CHECKING, Final

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from matplotlib import patheffects
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from mpl_toolkits import mplot3d

from qilisdk.utils.visualization.decorations import decorate_title
from qilisdk.utils.visualization.style import QTensorStyle

if TYPE_CHECKING:
    from qilisdk.core import QTensor


###############################################################################
# Matplotlib implementation
###############################################################################

# the type of axes is a 3d axes:
AXIS_TYPE = mplot3d.axes3d.Axes3D


class MatplotlibQTensorRenderer:
    """Render a :class:`~qilisdk.core.QTensor` using *matplotlib*."""

    # Colour of a plain Bloch sphere, its arrow and its centre circle, unless the style picks others
    _PLAIN_COLOR: Final = "#1f77b4"
    # Colour of a bauble's cap and bands
    _GOLD: Final = "#D4AF37"
    # Where a bauble is lit from, roughly over the viewer's left shoulder
    _LIGHT: Final = (-0.2, -0.75, 0.65)
    # Height (in Bloch sphere radii) the string of a bauble rises to
    _STRING_TOP: Final = 1.6

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, qtensor: QTensor, ax: AXIS_TYPE | None = None, *, style: QTensorStyle | None = None) -> None:
        self.qtensor = qtensor
        self.style = style or QTensorStyle()
        self._owns_axes = ax is None
        self._ax = ax or self._make_axes(self.style.dpi)

    @property
    def axes(self) -> AXIS_TYPE:
        return self._ax

    def plot(self) -> None:
        """
        Render the QTensor on the current axes.

        State vectors (kets and bras) are converted to their density matrix before being drawn, so that pure and
        mixed states follow the same code path. Mixed states, such as those obtained from
        :meth:`~qilisdk.core.qtensor.QTensor.partial_trace`, sit strictly inside the Bloch sphere.

        A theme that draws the sphere as a bauble draws it opaque. On axes the renderer made itself, the arrow and
        labels are kept in front of it. On axes passed in, which the renderer leaves as they are, set
        ``ax.computed_zorder = False`` for the same effect.

        Raises:
            ValueError: If the QTensor does not represent a single qubit.
            ValueError: If the QTensor is neither a state vector (ket or bra) nor a density matrix.
        """

        if self.qtensor.nqubits != 1:
            raise ValueError(
                "Drawing is only supported for single-qubit states: consider using .partial_trace({i}) to reduce to a single qubit i"
            )

        if not self.qtensor.is_ket() and not self.qtensor.is_bra() and not self.qtensor.is_density_matrix():
            raise ValueError("Drawing is only supported for state vectors (kets or bras) and density matrices")

        # State vectors are turned into their density matrix so that both cases share the same Bloch vector formula
        rho = self.qtensor.as_density_matrix().dense()

        logger.debug("[QTensorRenderer] Rendering single-qubit state on Bloch sphere")

        # Get the values from the style
        bauble = self.style.theme.bauble
        sphere_color = self.style.sphere_color or (self.style.theme.primary if bauble else self._PLAIN_COLOR)
        arrow_color = self.style.arrow_color or (self.style.theme.accent if bauble else self._PLAIN_COLOR)
        arrow_length_ratio = self.style.arrow_length_ratio
        reference_point_distance = self.style.reference_point_distance
        draw_reference_points = self.style.draw_reference_points
        font_size = self.style.fontsize
        rotation_style = self.style.rotation_style
        figure_title = self.style.title or "Bloch Sphere Visualization"
        centre_circle_color = self.style.centre_circle_color or (self._GOLD if bauble else self._PLAIN_COLOR)
        band_color = centre_circle_color if self.style.draw_center_circle else None
        theme = self.style.theme
        font = self.style.font

        # Better mouse rotation style
        mpl.rcParams["axes3d.mouserotationstyle"] = rotation_style

        # Set up the plot
        ax = self.axes

        # Paint the canvas with the theme before drawing on it
        ax.set_facecolor(theme.background)
        if isinstance(ax.figure, Figure):
            ax.figure.set_facecolor(theme.background)

        draw_sphere = self._draw_bauble if bauble else self._draw_sphere
        draw_sphere(ax, sphere_color, band_color)
        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        # A bauble's string rises above the sphere
        ax.set_zlim([-1, self._STRING_TOP if bauble else 1])
        ax.set_xlabel("X", color=theme.on_background, fontproperties=font)
        ax.set_ylabel("Y", color=theme.on_background, fontproperties=font)
        ax.set_zlabel("Z", color=theme.on_background, fontproperties=font)
        decorate_title(ax, ax.set_title(figure_title, color=theme.on_background, fontproperties=font), theme)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5))
        ax.zaxis.set_major_locator(plt.MaxNLocator(5))

        # Fix the aspect ratio to be equal
        ax.set_box_aspect([2, 2, 1 + self._STRING_TOP] if bauble else [1, 1, 1])

        # Draw the arrow, the Bloch vector being (tr(rho X), tr(rho Y), tr(rho Z))
        x = 2 * np.real(rho[0, 1])
        y = 2 * np.imag(rho[1, 0])
        z = np.real(rho[0, 0] - rho[1, 1])
        if bauble:
            # A star tops the arrow in place of its head
            # Over the bands and labels, to stand out against them and the ball
            ax.quiver(0, 0, 0, x, y, z, color=arrow_color, arrow_length_ratio=0, linewidth=2, zorder=10)
            ax.scatter([x], [y], [z], marker="*", s=450, color=arrow_color, depthshade=False, zorder=11)
        else:
            ax.quiver(0, 0, 0, x, y, z, color=arrow_color, arrow_length_ratio=arrow_length_ratio)

        # Draw some key points for reference
        if draw_reference_points:
            d = reference_point_distance
            # A bauble's cap stands where |0⟩ would, so the label moves beside it
            zero = (0.35, 0, d) if bauble else (0, 0, d)
            # Outlined, so they read over a bauble as well as the background
            outline = [patheffects.withStroke(linewidth=3, foreground=theme.background)] if bauble else None
            for x_ref, y_ref, z_ref, label in (
                (*zero, "|0⟩"),
                (0, 0, -d, "|1⟩"),
                (d, 0, 0, "|+⟩"),
                (-d, 0, 0, "|-⟩"),
                (0, d, 0, "|+i⟩"),
                (0, -d, 0, "|-i⟩"),
            ):
                ax.text(
                    x_ref,
                    y_ref,
                    z_ref,
                    label,
                    fontsize=font_size,
                    ha="center",
                    color=theme.on_background,
                    path_effects=outline,
                )

        # Hide the axes
        ax.set_axis_off()

        # Draw the plot
        plt.draw()

    def _draw_sphere(self, ax: AXIS_TYPE, color: str, band_color: str | None) -> None:
        """
        Draw the Bloch sphere as a plain translucent sphere.

        Args:
            ax: The axes to draw on.
            color: Colour of the sphere.
            band_color: Colour of the dashed circle around its middle, or None to draw none.
        """
        u = np.linspace(0, 2 * np.pi, self.style.sphere_points)
        v = np.linspace(0, np.pi, self.style.sphere_points)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones(np.size(u)), np.cos(v))
        ax.plot_surface(x, y, z, color=color, alpha=0.1)
        # Draw a circle around the centre
        if band_color is not None:
            ax.plot(np.cos(u), np.sin(u), np.zeros_like(u), color=band_color, linestyle="--", alpha=0.5)

    def _draw_bauble(self, ax: AXIS_TYPE, color: str, band_color: str | None) -> None:
        """
        Draw the Bloch sphere as a shiny bauble, with bands around it and the gold cap, loop and string it hangs from.

        Args:
            ax: The axes to draw on.
            color: Colour of the bauble.
            band_color: Colour of the bands around its middle, or None to draw none.
        """
        # Its surface is drawn under the bands, arrow and labels rather than over them, on axes of the renderer's own
        if self._owns_axes:
            ax.computed_zorder = False
        # A finer mesh than a plain sphere's, so its highlight is smooth
        u = np.linspace(0, 2 * np.pi, max(self.style.sphere_points, 120))
        v = np.linspace(0, np.pi, u.size)
        x = np.outer(np.cos(u), np.sin(v))
        y = np.outer(np.sin(u), np.sin(v))
        z = np.outer(np.ones(u.size), np.cos(v))
        # Lit like glass: shaded by the light falling on it, with a white highlight where it reflects to the viewer
        light = np.array(self._LIGHT) / np.linalg.norm(self._LIGHT)
        elev, azim = np.radians(ax.elev), np.radians(ax.azim)
        viewer = np.array([np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)])
        halfway = (light + viewer) / np.linalg.norm(light + viewer)
        normals = np.stack([x, y, z], axis=-1)
        diffuse = np.clip(normals @ light, 0, 1)[..., None]
        highlight = np.clip(normals @ halfway, 0, 1)[..., None] ** 40
        rgb = np.clip(np.array(to_rgb(color)) * (0.35 + 0.65 * diffuse) + highlight, 0, 1)
        # Opaque, as the bands, arrow and labels are drawn over it
        colors = np.concatenate([rgb, np.ones_like(diffuse)], axis=-1)
        # Without antialiasing, no seams show between its patches
        ax.plot_surface(
            x, y, z, facecolors=colors, shade=False, rstride=1, cstride=1, linewidth=0, antialiased=False, zorder=0
        )

        # A solid band around its middle, with a thinner one at 30 degrees either side of it
        if band_color is not None:
            ax.plot(np.cos(u), np.sin(u), np.zeros_like(u), color=band_color, linewidth=3)
            for height in (-0.5, 0.5):
                ring = np.sqrt(1 - height**2)
                ax.plot(ring * np.cos(u), ring * np.sin(u), np.full_like(u, height), color=band_color, linewidth=1.5)

        around = np.linspace(0, 2 * np.pi, 30)
        heights = np.array([0.96, 1.1])
        ax.plot_surface(
            0.15 * np.outer(np.cos(around), np.ones_like(heights)),
            0.15 * np.outer(np.sin(around), np.ones_like(heights)),
            np.outer(np.ones_like(around), heights),
            color=self._GOLD,
            shade=False,
            zorder=1,
        )
        ax.plot(
            0.06 * np.cos(around), np.zeros_like(around), 1.16 + 0.06 * np.sin(around), color=self._GOLD, linewidth=2
        )
        ax.plot([0, 0], [0, 0], [1.22, self._STRING_TOP], color=self.style.theme.on_background, linewidth=1)

    def save(self, filename: str) -> None:
        """Save current figure to disk.

        Args:
            filename: Path to save the figure (e.g., 'circuit.png').
        """
        logger.debug("[QTensorRenderer] Saving figure to {}", filename)
        if isinstance(self.axes.figure, Figure):
            self.axes.figure.savefig(filename, bbox_inches="tight")

    def show(self) -> None:  # ruff: ignore[no-self-use]
        """Show the current figure."""
        plt.show()

    @staticmethod
    def _make_axes(dpi: int) -> AXIS_TYPE:
        """
        Create a new figure and axes with the given DPI.

        Args:
            dpi (int): The DPI of the figure

        Returns:
            A newly created Matplotlib Axes.

        Raises:
            TypeError: If the created axes is not of the expected type.
        """
        _, ax = plt.subplots(dpi=dpi, constrained_layout=True, subplot_kw={"projection": "3d"})
        if not isinstance(ax, AXIS_TYPE):
            raise TypeError(f"Expected axes of type {AXIS_TYPE}, but got {type(ax)}")
        return ax
