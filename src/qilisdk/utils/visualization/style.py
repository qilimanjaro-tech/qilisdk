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

from pathlib import Path
from typing import Annotated, Any, Literal, Optional

import matplotlib.font_manager as fm
from pydantic import BaseModel, Field

from qilisdk.settings import get_settings

from .themes import THEMES, Theme

_DEFAULT_FONT_PATH = Path(__file__).parent / "PlusJakartaSans-SemiBold.ttf"

# Descriptions of the fields shared by several of the styles below
_FIGSIZE_DESCRIPTION = "Figure size in inches (width, height)."
_TIGHT_LAYOUT_DESCRIPTION = "Whether to use matplotlib's tight_layout for figure spacing."
_TITLE_FONTSIZE_DESCRIPTION = "Font size for the plot title."
_LEGEND_FONTSIZE_DESCRIPTION = "Font size for legend text."
_LEGEND_FRAME_DESCRIPTION = "Whether to draw a frame around the legend."


class Style(BaseModel):
    # --- FontProperties-mapped fields (mirror matplotlib.font_manager.FontProperties) ---
    # If `fontfname` exists, it takes precedence and loads the exact TTF.
    theme: Theme = Field(
        default_factory=lambda: THEMES[get_settings().theme],
        description="Colour theme. Defaults to the one named by the `theme` setting.",
    )
    fontfamily: str | list[str] | None = Field(
        default=None, description="Font family name(s), e.g. 'Outfit' or ['Outfit', 'DejaVu Sans']."
    )
    fontstyle: Literal["normal", "italic", "oblique"] = Field(
        default="normal", description="Font style: 'normal', 'italic', or 'oblique'."
    )
    fontvariant: Literal["normal", "small-caps"] = Field(
        default="normal", description="Font variant: typically 'normal' or 'small-caps'."
    )
    fontweight: str | int = Field(
        default="normal", description="Font weight: 'normal', 'bold', 'light', or numeric (100-900)."
    )
    fontstretch: str | int = Field(
        default="normal", description="Width/condensation: 'ultra-condensed'..'ultra-expanded' or numeric."
    )
    fontsize: float | str = Field(
        default=10, description="Font size in pt or keywords like 'small', 'medium', 'large'."
    )
    fontfname: str | None = Field(
        default=str(_DEFAULT_FONT_PATH), description="Absolute path to the TTF/OTF file. If present, overrides family."
    )
    math_fontfamily: str | None = Field(default=None, description="Math text family, e.g. 'dejavusans', 'cm', or None.")
    dpi: int = Field(default=150, description="Figure DPI.")
    title: str | None = Field(default=None, description="Figure title.")

    @property
    def font(self) -> fm.FontProperties:
        """
        Construct a Matplotlib FontProperties from the configured fields.
        If `fontfname` points to a real file, it is used (and overrides family).
        """
        return fm.FontProperties(
            family=self.fontfamily,
            style=self.fontstyle,
            variant=self.fontvariant,
            weight=self.fontweight,
            stretch=self.fontstretch,
            size=self.fontsize,
            fname=self.fontfname,
            math_fontfamily=self.math_fontfamily,
        )


class QTensorStyle(Style):
    """All visual parameters controlling the appearance of a QTensor plot."""

    sphere_points: int = Field(
        default=50, description="Number of points to use when plotting the Bloch sphere surface."
    )
    sphere_color: str | None = Field(
        default=None,
        description="Color for the Bloch sphere surface (hex or named color). None picks one to suit the theme.",
    )

    arrow_color: str | None = Field(
        default=None,
        description="Color for the state vector arrow (hex or named color). None picks one to suit the theme.",
    )
    arrow_length_ratio: float = Field(
        default=0.1,
        description="Length of the arrow head as a fraction of the arrow length (e.g. 0.1 means the head is 10% of the total arrow length).",
    )

    draw_center_circle: bool = Field(
        default=True,
        description="Whether to draw a circle around the centre of the Bloch sphere for reference.",
    )
    centre_circle_color: str | None = Field(
        default=None,
        description="Color for a circle drawn around the centre of the Bloch sphere for reference (hex or named color). None picks one to suit the theme.",
    )

    draw_reference_points: bool = Field(
        default=True,
        description="Whether to draw reference points (|0⟩, |1⟩, |+⟩, |-⟩, |+i⟩, |-i⟩) on the Bloch sphere for orientation.",
    )
    reference_point_distance: float = Field(
        default=1.2,
        description="Distance from the origin to place the reference point labels (|0⟩, |1⟩, etc.) on the Bloch sphere.",
    )

    rotation_style: Literal["azel", "trackball", "sphere", "arcball"] = Field(
        default="azel",
        description="Mouse rotation style for 3D plots.",
    )


class CircuitStyle(Style):
    """All visual parameters controlling the appearance of a circuit plot."""

    end_wire_ext: int = Field(default=2, description="Extra space after last layer.")
    padding: float = Field(default=0.3, description="Padding around drawing (inches).")
    gate_margin: float = Field(default=0.15, description="Left/right margin per gate.")
    wire_sep: float = Field(default=0.5, description="Vertical separation of wires.")
    layer_sep: float = Field(default=0.5, description="Horizontal separation of layers.")
    gate_pad: float = Field(default=0.05, description="Padding around gate text.")
    label_pad: float = Field(default=0.1, description="Padding before wire label.")
    bulge: str = Field(default="round", description="Box-style for gate rectangles.")
    align_layer: bool = Field(default=True, description="Align layers across wires.")

    wire_label: list[Any] | None = Field(default=None, description="Custom wire labels.")
    start_pad: float = Field(
        default=0.1, description="Minimum spacing (inches) before the first layer so wire labels fit."
    )
    min_gate_h: float = Field(default=0.2, description="Minimum gate box height (inches).")
    min_gate_w: float = Field(default=0.2, description="Minimum gate box width (inches).")
    connector_r: float = Field(
        default=0.01, description="Radius (inches) of small connector dots on multi-target gates."
    )
    target_r: float = Field(default=0.12, description="Radius (inches) of ⊕ target circle and SWAP half-width.")
    control_r: float = Field(default=0.05, description="Radius (inches) of a filled control dot.")

    layout: Literal["normal", "compact"] = Field(
        default="normal",
        description="If 'compact' minimizes the layers to highlight circuit depth, if 'normal' conserves the order of the circuit",
    )

    fold: Annotated[int, Field(gt=0)] | Literal["auto"] | None = Field(
        default="auto",
        description="How deep circuits are wrapped onto several rows. 'auto' starts a new row whenever the current one would grow past `max_row_width`, an integer puts exactly that many layers on each row, and None draws the whole circuit on a single row.",
    )
    max_row_width: float = Field(
        default=12.0, description="Maximum width (inches) of a row of the circuit when `fold` is 'auto'.", gt=0.0
    )
    row_separation: float = Field(default=1.0, description="Vertical separation (inches) between wrapped rows.", gt=0.0)
    fold_edges: Literal["dashed", "closed", "open"] = Field(
        default="dashed",
        description="How the wires are drawn where a folded circuit breaks off and picks up again. 'dashed' trails them off in dashes, 'closed' joins them with a vertical line, and 'open' leaves them as bare wire ends.",
    )
    fold_dash: float = Field(
        default=0.25,
        description="Length (inches) of the dashed wire drawn at a fold when `fold_edges` is 'dashed'.",
        gt=0.0,
    )
    max_view_height: Annotated[float, Field(gt=0.0)] | None = Field(
        default=7.0,
        description="Height (inches) of the circuit shown when the figure first opens in a window. A taller circuit opens on its first rows and can be panned or zoomed out to reach the rest; a figure saved to file always holds the whole circuit. None opens on the whole circuit.",
    )


class HamiltonianStyle(Style):
    """All visual parameters controlling the appearance of a Hamiltonian interaction graph."""

    # Figure
    figsize: Optional[tuple] = Field(default=(7, 6), description=_FIGSIZE_DESCRIPTION)
    tight_layout: bool = Field(default=True, description=_TIGHT_LAYOUT_DESCRIPTION)
    title_fontsize: int = Field(default=16, description=_TITLE_FONTSIZE_DESCRIPTION)

    # Graph layout
    layout: Literal["spring", "circular", "shell", "spiral", "random"] = Field(
        default="spring",
        description="Rustworkx layout algorithm used to position the qubit nodes.",
    )
    layout_seed: int = Field(default=42, description="Seed for the randomized layouts ('spring' and 'random').")
    positions: Optional[dict[int, tuple[float, float]]] = Field(
        default=None,
        description="Explicit qubit positions, keyed by qubit index. Overrides `layout` when provided.",
    )

    # Nodes
    node_radius: float = Field(
        default=0.3,
        description="Node radius as a fraction of the smallest distance between two nodes in the layout.",
    )
    min_node_radius: float = Field(
        default=0.05, description="Lower bound on the node radius, in normalized layout units."
    )
    show_qubit_labels: bool = Field(default=True, description="Whether to label each node with its qubit index.")
    qubit_label_fontsize: int = Field(default=11, description="Font size for the qubit index labels.")
    show_field_labels: bool = Field(
        default=True, description="Whether to write the Pauli type inside each local-field slice of a node."
    )
    field_label_fontsize: int = Field(default=10, description="Font size for the local-field labels inside the nodes.")

    # Couplings
    coupling_linewidth: float = Field(default=2.5, description="Line width of the coupling edges.")
    coupling_curvature: float = Field(
        default=0.3,
        description="Curvature offset between parallel edges when several coupling types share the same qubit pair.",
    )
    coupling_line_styles: dict[str, Any] = Field(
        default_factory=lambda: {"ZZ": "-", "XX": "--", "YY": "-.", "XZ": ":", "ZX": ":"},
        description="Matplotlib line style per coupling type. Types not listed cycle through the remaining styles.",
    )
    default_coupling_line_styles: list[Any] = Field(
        default_factory=lambda: ["-", "--", "-.", ":", (0, (3, 1, 1, 1, 1, 1))],
        description="Line styles cycled through for coupling types missing from `coupling_line_styles`.",
    )
    show_coupling_labels: bool = Field(
        default=False,
        description="Whether to annotate each coupling edge with its Pauli type. Off by default, since the legend already maps line styles to coupling types.",
    )
    coupling_label_fontsize: int = Field(default=9, description="Font size for the coupling type labels.")
    show_multi_body: bool = Field(
        default=True,
        description="Whether to draw terms acting on three or more qubits as a star-shaped hyperedge.",
    )

    # Colour scale
    colormap: str | None = Field(
        default=None,
        description="Name of a matplotlib colormap for the coefficient strengths. Defaults to a theme gradient.",
    )
    show_colorbar: bool = Field(default=True, description="Whether to draw the coefficient strength colour bar.")
    colorbar_shrink: float = Field(default=0.75, description="Fraction of the axes height taken up by the colour bar.")
    colorbar_label: str | None = Field(
        default=None, description="Label of the colour bar. Defaults to 'coefficient' (or '|coefficient|')."
    )
    separate_color_scales: bool = Field(
        default=False,
        description="Whether local fields and couplings get their own colour scale (and colour bar) instead of a shared one.",
    )

    # Legend
    show_legend: bool = Field(
        default=True, description="Whether to draw a legend mapping coupling types to their line style."
    )
    legend_loc: str = Field(default="upper right", description="Location of the coupling type legend.")
    legend_fontsize: int = Field(default=10, description=_LEGEND_FONTSIZE_DESCRIPTION)
    legend_frame: bool = Field(default=True, description=_LEGEND_FRAME_DESCRIPTION)

    # Misc
    show_identity_offset: bool = Field(
        default=True, description="Whether to annotate the constant (identity) energy offset of the Hamiltonian."
    )


class ScheduleStyle(Style):
    """
    Customization options for matplotlib schedule plots, with theme support.
    """

    # Figure and axes
    figsize: Optional[tuple] = Field(default=(8, 5), description=_FIGSIZE_DESCRIPTION)
    grid: bool = Field(default=True, description="Whether to show grid lines on the plot.")
    grid_style: dict[str, Any] = Field(
        default_factory=lambda: {"linestyle": "--", "alpha": 0.7},
        description="Style dictionary for grid lines (linestyle, color, alpha, etc.). Without a color, the theme picks one.",
    )

    # Title and labels
    title_fontsize: int = Field(default=16, description=_TITLE_FONTSIZE_DESCRIPTION)
    xlabel: str = Field(default="time", description="Label for the x-axis.")
    ylabel: str = Field(default="coefficient value", description="Label for the y-axis.")
    label_fontsize: int = Field(default=14, description="Font size for axis labels.")

    # Legend
    legend_loc: str = Field(
        default="best", description="Location of the legend (matplotlib string, e.g. 'best', 'upper right')."
    )
    legend_fontsize: int = Field(default=12, description=_LEGEND_FONTSIZE_DESCRIPTION)
    legend_frame: bool = Field(default=True, description=_LEGEND_FRAME_DESCRIPTION)

    # Line style
    line_styles: dict[str, dict[str, Any]] = Field(
        default_factory=dict,
        description="Custom line style dictionary for each Hamiltonian (e.g. {label: {color, linestyle, linewidth}}).",
    )
    default_line_style: dict[str, Any] = Field(
        default_factory=lambda: {"linestyle": "-", "linewidth": 2},
        description="Default line style for Hamiltonians not in line_styles.",
    )

    # Marker style
    marker: Optional[str] = Field(
        default=None, description="Matplotlib marker style for data points (e.g. 'o', 's', None for no marker)."
    )
    marker_size: int = Field(default=6, description="Size of markers if used.")

    # Ticks
    xtick_fontsize: int = Field(default=12, description="Font size for x-axis tick labels.")
    ytick_fontsize: int = Field(default=12, description="Font size for y-axis tick labels.")
    tick_color: Optional[str] = Field(
        default=None, description="Color for tick labels (None uses theme.on_background)."
    )

    # Misc
    tight_layout: bool = Field(default=True, description=_TIGHT_LAYOUT_DESCRIPTION)


class DatasetStyle(Style):
    """
    Customization options for matplotlib dataset plots, with theme support.

    Controls only the *appearance* of a dataset plot (theme, fonts, colours,
    grid, markers, ...). The *kind* of plot (``"1d"``, ``"2d"`` or ``"3d"``) is
    selected separately via the ``style`` argument of :meth:`Dataset.draw`.
    """

    # Figure and axes
    figsize: Optional[tuple] = Field(default=(8, 5), description=_FIGSIZE_DESCRIPTION)
    grid: bool = Field(default=True, description="Whether to show grid lines on the plot.")
    grid_style: dict[str, Any] = Field(
        default_factory=lambda: {"linestyle": "--", "alpha": 0.7},
        description="Style dictionary for grid lines (linestyle, color, alpha, etc.). Without a color, the theme picks one.",
    )

    # Title and labels
    title_fontsize: int = Field(default=16, description=_TITLE_FONTSIZE_DESCRIPTION)
    label_fontsize: int = Field(default=14, description="Font size for axis labels.")
    xlabel: Optional[str] = Field(
        default=None, description="Override for the x-axis label (None uses a sensible default)."
    )
    ylabel: Optional[str] = Field(
        default=None, description="Override for the y-axis label (None uses a sensible default)."
    )
    zlabel: Optional[str] = Field(
        default=None, description="Override for the z-axis label (None uses a sensible default)."
    )

    # Legend
    legend_loc: str = Field(
        default="best", description="Location of the legend (matplotlib string, e.g. 'best', 'upper right')."
    )
    legend_fontsize: int = Field(default=12, description=_LEGEND_FONTSIZE_DESCRIPTION)
    legend_frame: bool = Field(default=True, description=_LEGEND_FRAME_DESCRIPTION)

    # Trajectory rendering
    trajectory_style: Literal["scatter", "line"] = Field(
        default="scatter",
        description="How to render 2-D/3-D phase portraits: 'scatter' (points coloured by time) or 'line'.",
    )
    line_style: dict[str, Any] = Field(
        default_factory=lambda: {"linestyle": "-", "linewidth": 1.5},
        description="Line style used for 1-D series and 'line' trajectories.",
    )
    marker: Optional[str] = Field(
        default=None, description="Matplotlib marker for 1-D series data points (e.g. 'o', None for no marker)."
    )
    marker_size: float = Field(default=6, description="Marker size for 1-D series markers.")
    point_size: float = Field(default=6, description="Point size (area) for scatter trajectories.")
    color_by_time: bool = Field(
        default=True, description="Colour 2-D/3-D scatter trajectories by time index using a theme gradient."
    )
    colorbar: bool = Field(default=True, description="Show a colour bar for time when colouring trajectories by time.")

    # Delay embedding
    delay: int = Field(
        default=1,
        description="Delay (in samples) used to embed lower-dimensional series into a 2-D/3-D phase portrait.",
    )

    # Ticks
    xtick_fontsize: int = Field(default=12, description="Font size for x-axis tick labels.")
    ytick_fontsize: int = Field(default=12, description="Font size for y-axis tick labels.")

    # Misc
    tight_layout: bool = Field(default=True, description=_TIGHT_LAYOUT_DESCRIPTION)


class NoiseModelStyle(Style):
    """All visual parameters controlling the appearance of a noise model's error budget pie chart."""

    # Figure
    figsize: Optional[tuple] = Field(default=(8, 5), description=_FIGSIZE_DESCRIPTION)
    tight_layout: bool = Field(
        default=True,
        description="Whether to use matplotlib's tight_layout on axes passed to the renderer whose figure has no layout engine. A figure the renderer makes itself is laid out again at every draw, keeping the legend beside the pie when the window is resized.",
    )
    title_fontsize: int = Field(default=16, description=_TITLE_FONTSIZE_DESCRIPTION)
    subtitle: str | None = Field(
        default=None,
        description="Line drawn under the title. None lets NoiseModel.draw describe what the chart shows and the circuits it was computed on.",
    )
    subtitle_fontsize: int = Field(default=11, description="Font size for the subtitle.")
    subtitle_spacing: float = Field(
        default=18.0,
        ge=0.0,
        description="Smallest space (points) between the subtitle, or the title without one, and the pie or legend, on a figure the renderer makes itself.",
    )
    padding: float = Field(
        default=0.15,
        ge=0.0,
        description="Space (inches) kept clear around the edges of a figure the renderer makes itself.",
    )
    title_position: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Where the title is placed on a figure the renderer makes itself, as a fraction of the way from the top of the figure (0) to the top of the pie or legend (1). The title is centred there, or with a subtitle, the gap between them is.",
    )

    # Slices
    colormap: str | None = Field(
        default=None,
        description="Name of a matplotlib colormap the slices are coloured from, largest first. Defaults to the theme's colours.",
    )
    percentage_fontsize: int = Field(default=10, description="Font size for the percentages written on the slices.")
    min_percentage: float = Field(
        default=5.0,
        description="Smallest share (in percent) of a slice that still has its percentage written on it. Every share is listed in the legend.",
    )
    max_slices: int = Field(
        default=8,
        gt=1,
        description="Largest number of slices drawn. The smallest elements beyond it are merged into a single 'other' slice.",
    )
    wedge_linewidth: float = Field(
        default=1.5, description="Width of the background-coloured lines separating the slices."
    )

    # Legend
    show_legend: bool = Field(default=True, description="Whether to draw a legend naming the element of each slice.")
    legend_fontsize: int = Field(
        default=9, description="Font size for the first line of each legend entry, naming the noise and its share."
    )
    legend_details_fontsize: int = Field(
        default=8, description="Font size for the second line of each legend entry, giving the noise's parameters."
    )
    legend_labelspacing: float = Field(
        default=0.9, ge=0.0, description="Vertical space between legend entries, as a fraction of the font size."
    )
    legend_padding: float = Field(
        default=1.5,
        ge=0.0,
        description="Space between the pie and the legend to its right, as a fraction of the legend's font size.",
    )
    legend_frame: bool = Field(
        default=False,
        description="Whether to draw a frame around the legend. Off by default, as nothing can overlap the legend.",
    )
