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

from fractions import Fraction
from itertools import pairwise
from math import inf, isclose
from typing import TYPE_CHECKING, Any, Final

import matplotlib.pyplot as plt
import numpy as np
from loguru import logger
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Arc, Circle, FancyArrow, FancyBboxPatch, Polygon
from matplotlib.text import Text

from qilisdk.digital.gates import Barrier, ClassicallyConditioned, Controlled, Gate, M, Reset, X
from qilisdk.utils.visualization.decorations import emoji_image
from qilisdk.utils.visualization.style import CircuitStyle

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes

    from qilisdk.digital import Circuit

###############################################################################
# Matplotlib implementation
###############################################################################


class MatplotlibCircuitRenderer:
    """Render a :class:`~qilisdk.digital.Circuit` using *matplotlib*."""

    # Largest canvas the Agg renderer can allocate: 2**16 px per side, and a
    # total area we keep well below it so a huge figure does not exhaust memory
    _MAX_CANVAS_SIDE: Final = 2**16 - 1
    _MAX_CANVAS_PIXELS: Final = 2**25

    # Half the distance (inches) between the two lines of a classical wire
    _CLASSICAL_GAP: Final = 0.02

    # Z-order groups -------------------------------------------------------
    _Z: Final = {
        "wire": 1,
        "wire_label": 1,
        "gate": 3,
        "node": 3,
        "control_disc": 1.5,
        "bridge": 2,
        "barrier": 2,
        "connector": 4,
        "gate_label": 4,
    }

    # Length (inches) of the line between the end of a wire and the theme's emoji there
    _WIRE_END_GAP: Final = 0.4
    # Heights (in wire separations) of the theme's emoji at the ends of the wires and before them
    _WIRE_END_HEIGHT: Final = 0.85
    _CIRCUIT_START_HEIGHT: Final = 1.0

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        circuit: Circuit,
        ax: Axes | None = None,
        *,
        style: CircuitStyle | None = None,
        force_classical_registers: bool = False,
    ) -> None:
        self.circuit = circuit
        self.style = style or CircuitStyle()
        self._owns_figure = ax is None
        self._ax = ax or self._make_axes(self.style.dpi)
        # The classical bits get their own wires below the qubits, unless every measurement uses its qubit's bit
        self._nqubits = circuit.nqubits
        explicit_bits = force_classical_registers or any(
            (isinstance(gate, M) and not gate.uses_default_bits) or isinstance(gate, ClassicallyConditioned)
            for gate in circuit.gates
        )
        registers = (circuit.classical_registers or (circuit.get_classical_register(),)) if explicit_bits else ()
        self._bits = [bit for register in registers for bit in register]
        self._nbits = len(self._bits)
        self._wires = circuit.nqubits + self._nbits
        # Classical wires are drawn as a double line
        self._wire_offsets = [(0.0,)] * self._nqubits + [(-self._CLASSICAL_GAP, self._CLASSICAL_GAP)] * self._nbits
        # Index of the row currently being drawn
        self._row = 0
        self._text_sizes: dict[str, tuple[float, float]] = {}
        # Every label, with the font size it was drawn at
        self._texts: dict[Text, float] = {}
        # How much bigger than its drawn size the circuit is currently displayed
        self._view_scale = 1.0

    @property
    def axes(self) -> Axes:
        return self._ax

    def plot(self) -> None:
        """
        Render the circuit on the current axes and show the figure.

        Measures the circuit, splits it into rows of bounded width, then draws
        every layer on its row, deferring final-column measurements as needed,
        draws wires and finalizes the figure.
        """
        logger.debug("[CircuitRenderer] Rendering circuit with {} qubits", self.circuit.nqubits)
        self._generate_layer_gate_mapping()
        self._compute_layout()
        self._fit_canvas()
        self._draw_wire_labels()

        for layer in sorted(self._layer_gate_mapping):
            self._row = self._layer_row[layer]
            inline_qubits = self._inline_measures.get(layer)
            if inline_qubits:
                self._draw_inline_measure(inline_qubits, layer=layer)
            for gate in self._layer_gate_mapping[layer].values():
                if isinstance(gate, M):
                    continue

                if isinstance(gate, Barrier):
                    self._draw_barrier(gate, layer=layer)
                    continue

                if isinstance(gate, ClassicallyConditioned):
                    x_anchor = self._draw_unitary_gate(gate.gate, layer=layer)
                    self._draw_condition(gate, x_anchor)
                    continue

                self._draw_unitary_gate(gate, layer=layer)

        # Deferred (final-column) measurements ------------------------------
        if self._deferred_qubits:
            self._row = self._layer_row[self._measure_layer]
            self._draw_concurrent_measures(sorted(self._deferred_qubits))

        self._draw_wires()
        self._draw_wire_ends()
        self._draw_circuit_start()
        self._draw_decorations()
        self.axes.callbacks.connect("xlim_changed", self._on_view_changed)
        self.axes.callbacks.connect("ylim_changed", self._on_view_changed)
        self.axes.figure.canvas.mpl_connect("resize_event", self._on_view_changed)
        self._finalise_figure()
        plt.show()

    # thin wrapper
    def save(self, filename: str) -> None:
        """Save current figure to disk.

        Args:
            filename: Path to save the figure (e.g., 'circuit.png').
        """
        logger.debug("[CircuitRenderer] Saving figure to {}", filename)
        if isinstance(self.axes.figure, Figure):
            self._show_view(*self._drawing_size())
            self.axes.figure.savefig(filename, bbox_inches="tight")

    # ------------------------------------------------------------------
    # Low-level drawing helpers (private)
    # ------------------------------------------------------------------
    def _generate_layer_gate_mapping(self) -> None:
        self._layer_gate_mapping: dict[int, dict[int, Gate]] = {}
        gate_mapping: dict[int, list[Gate]] = {}
        for qubit in range(self.circuit.nqubits):
            gate_mapping[qubit] = []
        # Measurements into bits are split per qubit and block every wire below them, so each one gets its own
        # column and its connector down to the classical wires crosses no other gate
        gates: list[Gate] = []
        spans: dict[int, tuple[int, ...]] = {}
        bit_wires = {bit: i for i, bit in enumerate(self._bits)}
        # The classical wire that each of the split measurements stores into
        self._measure_bits: dict[int, int] = {}
        for gate in self.circuit.gates:
            if isinstance(gate, M) and self._nbits:
                for q, bit in zip(gate.target_qubits, gate.bits):
                    gates.append(M(q, onto=bit, collapse=gate.collapse))
                    spans[id(gates[-1])] = tuple(range(q, self.circuit.nqubits))
                    self._measure_bits[id(gates[-1])] = bit_wires[bit]
                continue
            if isinstance(gate, Reset) and len(gate.qubits) > 1:
                # Every qubit gets its own box, as one box would also cover the wires between them
                for q in gate.qubits:
                    gates.append(Reset(q))
                    spans[id(gates[-1])] = (q,)
                continue
            gates.append(gate)
            qubits = gate.qubits
            if isinstance(gate, ClassicallyConditioned):
                # Like a measurement, it blocks every wire below it so its line to the classical wires crosses no gate
                spans[id(gate)] = tuple(range(min(qubits), self.circuit.nqubits))
            elif self.style.layout == "normal" and len(qubits) > 1:
                spans[id(gate)] = tuple(range(min(qubits), max(qubits) + 1))
            else:
                spans[id(gate)] = qubits
        for gate in gates:
            for qubit in spans[id(gate)]:
                gate_mapping[qubit].append(gate)

        layer: int = 0
        waiting_list: dict[int, Gate] = {}
        completed = [False] * self.circuit.nqubits
        for q, l in gate_mapping.items():
            completed[q] = not bool(l)
        ignore_q: list[int] = []
        self.last_idx: dict[int, int] = {}
        while not all(completed):
            if layer not in self._layer_gate_mapping:
                self._layer_gate_mapping[layer] = {}
            for q in range(self.circuit.nqubits):
                if q in ignore_q:
                    ignore_q.remove(q)
                    continue
                if len(gate_mapping[q]) == 0 and not completed[q]:
                    completed[q] = True
                    self.last_idx[q] = layer - 1
                if q in waiting_list or completed[q]:
                    continue
                gate = gate_mapping[q][0]
                con_qubits = spans[id(gate)]
                if len(con_qubits) == 1:
                    self._layer_gate_mapping[layer][q] = gate
                    gate_mapping[q].pop(0)
                else:
                    waiting_list[q] = gate
                    qubits = gate.qubits
                    if all(key in waiting_list for key in con_qubits) and all(
                        waiting_list[qr] == gate for qr in con_qubits
                    ):
                        self._layer_gate_mapping[layer][q] = gate
                        for c_qubit in con_qubits:
                            gate_mapping[c_qubit].pop(0)
                            del waiting_list[c_qubit]

                        if self.style.layout == "compact":
                            for m_qubit in range(min(qubits), q):
                                if m_qubit not in qubits and m_qubit in self._layer_gate_mapping[layer]:
                                    ignore_q.append(m_qubit)
                                    if layer + 1 not in self._layer_gate_mapping:
                                        self._layer_gate_mapping[layer + 1] = {}
                                    self._layer_gate_mapping[layer + 1][m_qubit] = self._layer_gate_mapping[layer][
                                        m_qubit
                                    ]
                                    del self._layer_gate_mapping[layer][m_qubit]
                        ignore_q += [*range(q + 1, max(con_qubits) + 1)]
                if len(gate_mapping[q]) == 0 and not completed[q]:
                    completed[q] = True
                    self.last_idx[q] = layer
            layer += 1

    @property
    def _fold_dash(self) -> float:
        """Length (inches) of wire each row keeps for its dashes, 0 for the other fold edges."""
        return self.style.fold_dash if self.style.fold_edges == "dashed" else 0.0

    @property
    def _row_height(self) -> float:
        """Vertical distance (inches) between the top wires of two consecutive rows."""
        return (self._wires - 1) * self.style.wire_sep + self.style.row_separation

    def _compute_layout(self) -> None:
        """
        Measure every layer and assign the layers to rows.

        Layer widths have to be known before anything is drawn so that deep
        circuits can be split into several rows instead of being rendered as one
        extremely wide figure that matplotlib cannot allocate a canvas for. The
        pass also decides which measurements are drawn inline and which ones are
        deferred to a shared final column.
        """
        self._deferred_qubits: set[int] = set()
        self._inline_measures: dict[int, list[tuple[int, int | None]]] = {}
        # Width of the content of every layer, which barriers are centred on
        self._content_widths: list[float] = []
        widths: list[float] = []
        for layer in sorted(self._layer_gate_mapping):
            width = 0.0
            layer_gates = self._layer_gate_mapping[layer].values()
            has_barrier = any(isinstance(gate, Barrier) for gate in layer_gates)
            for gate in [gate for gate in layer_gates if not isinstance(gate, Barrier)]:
                if isinstance(gate, M) and self._nbits:
                    self._inline_measures.setdefault(layer, []).append(
                        (gate.target_qubits[0], self._measure_bits[id(gate)])
                    )
                    width = max(width, self.style.min_gate_w)
                    continue
                if isinstance(gate, M):
                    inline = [(q, None) for q in gate.target_qubits if self.last_idx.get(q) != layer]
                    self._deferred_qubits.update(q for q in gate.target_qubits if self.last_idx.get(q) == layer)
                    if inline:
                        self._inline_measures.setdefault(layer, []).extend(inline)
                        width = max(width, self.style.min_gate_w)
                    continue
                width = max(width, self._gate_width(gate))
            self._content_widths.append(width)
            # A barrier is a line with no width, but its layer still needs its margins
            widths.append(width + self.style.gate_margin * 2 if width or has_barrier else 0.0)

        # The deferred measurements share one extra column after the last layer
        self._measure_layer = len(widths)
        if self._deferred_qubits:
            widths.append(self.style.min_gate_w + self.style.gate_margin * 2)

        self._assign_rows(widths)

        labels = self._wire_labels()
        self._max_label_width = max((self._text_width(lbl) for lbl in labels), default=0.0)

        self._row_artists: list[list[Artist]] = [[] for _ in self._row_widths]
        self._row_shown = [True for _ in self._row_widths]

        self._title_band = self._text_size(self.style.title)[1] + self.style.padding if self.style.title else 0.0
        # Room around the drawing for the theme's border of decorations
        self._decoration_band = (
            2 * self._decoration_font.get_size_in_points() / 72 if self.style.theme.decorations else 0.0
        )
        theme = self.style.theme
        self._circuit_start_image = emoji_image(theme.circuit_start_emoji) if theme.circuit_start_emoji else None
        end_image = emoji_image(theme.wire_end_emoji) if theme.wire_end_emoji else None
        # Emoji animals face left, so those at the ends of the wires are turned to lead them on
        self._wire_end_image = None if end_image is None else end_image[:, ::-1]
        # Room after the last row for the wire end emoji and the lines joining them on
        self._wire_end_width = (
            self._WIRE_END_GAP + self._emoji_size(self._wire_end_image, self._WIRE_END_HEIGHT)[0]
            if self._wire_end_image is not None
            else 0.0
        )
        # Room before the wire labels for the start emoji, a label's gap on either side of it taking the place of the padding
        self._circuit_start_width = (
            self._emoji_size(self._circuit_start_image, self._CIRCUIT_START_HEIGHT)[0]
            + 2 * self.style.label_pad
            - self.style.padding
            if self._circuit_start_image is not None
            else 0.0
        )

    def _assign_rows(self, widths: list[float]) -> None:
        """
        Place each layer on a row, wrapping according to ``style.fold``.

        Args:
            widths: Width (inches) of every layer, including its gate margins.
        """
        max_layers = self.style.fold if isinstance(self.style.fold, int) else inf
        max_width = self.style.max_row_width if self.style.fold == "auto" else inf

        self._layer_row: list[int] = []
        self._layer_x: list[float] = []
        self._row_widths: list[float] = []
        dash = self._fold_dash
        row = 0
        x = self.style.start_pad + dash
        layers_in_row = 0
        for width in widths:
            # A layer wider than a whole row still gets drawn, on a row of its own
            if width and layers_in_row and (layers_in_row >= max_layers or x + width + dash > max_width):
                self._row_widths.append(x + dash)
                row += 1
                x = self.style.start_pad + dash
                layers_in_row = 0
            self._layer_row.append(row)
            self._layer_x.append(x)
            x += width
            # An empty layer takes up no room, so it never fills or wraps a row
            if width:
                layers_in_row += 1
        self._row_widths.append(x + dash)

        # A circuit that is never folded has no dashes, so it needs no room for them
        if len(self._row_widths) == 1:
            self._layer_x = [layer_x - dash for layer_x in self._layer_x]
            self._row_widths = [self._row_widths[0] - dash * 2]
        logger.debug("[CircuitRenderer] Laid out {} layers on {} rows", len(widths), len(self._row_widths))

    def _record(self, artist: Artist) -> None:
        """
        File an artist under the row being drawn, so that row can be hidden later.

        Args:
            artist: The artist that was just added to the axes.
        """
        self._row_artists[self._row].append(artist)
        if isinstance(artist, Text):
            self._texts[artist] = artist.get_fontproperties().get_size_in_points()

    def _on_view_changed(self, _: object) -> None:
        """
        Hide offscreen elements for performance, ensuring that only the visible rows are rendered.

        Also, scale the text labels to maintain their proportion relative to the gates.

        Args:
            _: The axes or event that reported the change, which is not needed.
        """
        self._hide_offscreen_rows()
        self._scale_text()

    def _scale_text(self) -> None:
        """
        Keep the labels in proportion with their gates.
        """
        # What an equal aspect ratio with adjustable="box" will make of the axes
        position = self.axes.get_position(original=True)
        figure_width, figure_height = self.axes.figure.get_size_inches()  # ty:ignore[missing-union-attribute]
        scale = min(
            position.width * figure_width / self.axes.viewLim.width,
            position.height * figure_height / self.axes.viewLim.height,
        )
        if isclose(scale, self._view_scale, rel_tol=1e-3):
            return
        self._view_scale = scale
        # From the size each was drawn at, as matplotlib will not shrink text below 1 pt
        for text, fontsize in self._texts.items():
            text.set_fontsize(fontsize * scale)

    def _hide_offscreen_rows(self) -> None:
        """
        Hide the rows that have scrolled out of view, for performance.
        """
        bottom, top = self.axes.get_ylim()
        for row, artists in enumerate(self._row_artists):
            offset = row * self._row_height
            shown = -offset - self.style.padding <= top and (self._wires - 1) * self.style.wire_sep - offset >= bottom
            if shown != self._row_shown[row]:
                self._row_shown[row] = shown
                for artist in artists:
                    artist.set_visible(shown)

    def _place(self, layer: int) -> float:
        """
        Compute the x where the content of a column starts, inside its margins.

        Args:
            layer: Column index.

        Returns:
            The x-coordinate (inches) of the left edge of this column's content.
        """
        return self._layer_x[layer] + self.style.gate_margin

    def _box_width(self, label: str) -> float:
        """
        Compute the width of a gate box holding ``label``.

        Args:
            label: Text label shown inside the box.

        Returns:
            The box width in inches.
        """
        return max(self._text_width(label) + self.style.gate_pad * 2, self.style.min_gate_w)

    def _gate_width(self, gate: Gate) -> float:
        """
        Compute the width a gate occupies, mirroring the glyph its drawing helper picks.

        Args:
            gate: Gate to measure.

        Returns:
            The content width in inches, excluding the gate margins.
        """
        if isinstance(gate, ClassicallyConditioned):
            gate = gate.gate
        if isinstance(gate, Controlled):
            if gate.is_modified_from(X) or getattr(gate.basic_gate, "name", "") == "SWAP":
                return self.style.target_r * 2
            return max(self.style.target_r * 2, self._box_width(self._gate_label(gate.basic_gate)))
        if gate.name == "SWAP":
            return self.style.target_r * 2
        return self._box_width(self._gate_label(gate))

    def _text_width(self, text: str) -> float:
        """
        Measure rendered text width in inches for current DPI/style.

        Args:
            text: Text to measure (mathtext is supported).

        Returns:
            The rendered width in inches.
        """
        return self._text_size(text)[0]

    def _text_size(self, text: str) -> tuple[float, float]:
        """
        Measure rendered text in inches for current DPI/style.

        Results are cached because deep circuits repeat the same few labels
        thousands of times and measuring is the bulk of the rendering cost.

        Args:
            text: Text to measure (mathtext is supported).

        Returns:
            The rendered ``(width, height)`` in inches.
        """
        if text in self._text_sizes:
            return self._text_sizes[text]

        t = plt.Text(
            0,
            0,
            text,
            fontproperties=self.style.font,
        )
        self.axes.add_artist(t)
        renderer = self.axes.figure.canvas.get_renderer()  # ty:ignore[missing-attribute]
        extent = t.get_window_extent(renderer=renderer)
        dpi = self.axes.figure.dpi
        t.remove()
        self._text_sizes[text] = (extent.width / dpi, extent.height / dpi)
        return self._text_sizes[text]

    # Basic primitives ----------------------------------------------------

    def _draw_targets_gate(
        self,
        *,
        label: str,
        targets: list[int] | None,
        layer: int,
        color: str | None = None,
    ) -> tuple[float, float]:
        """
        Draw a box gate that touches only *targets* (no controls).

        Args:
            label: Text label to show inside the box.
            targets: Target qubit indices. If None, defaults to all wires.
            layer: Column index the gate belongs to.
            color: Optional box fill/edge color.

        Returns:
            A tuple ``(x, width)`` where:
                - x: Left x used for this column.
                - width: Content width (inches) of the box.
        """
        targets = list(targets or range(self._nqubits))
        t_sorted = sorted(targets)
        a, b = t_sorted[0], t_sorted[-1]

        x = self._place(layer)
        width = self._box_width(label)

        # Geometry
        y_a = self._ypos(a, n_qubits=self._wires, sep=self.style.wire_sep)
        y_b = self._ypos(b, n_qubits=self._wires, sep=self.style.wire_sep)
        y_bottom = min(y_a, y_b) - self.style.min_gate_h / 2
        height = abs(y_b - y_a) + self.style.min_gate_h
        y_center = (y_a + y_b) / 2.0

        gate_color = color or self.style.theme.primary

        # Box
        self._record(
            self.axes.add_patch(
                FancyBboxPatch(
                    (x, y_bottom),
                    width,
                    height,
                    boxstyle=self.style.bulge,
                    mutation_scale=0.3,
                    facecolor=gate_color,
                    edgecolor=gate_color,
                    zorder=self._Z["gate"],
                )
            )
        )

        # Label
        self._record(
            self.axes.text(
                x + width / 2,
                y_center,
                label,
                ha="center",
                va="center",
                color=self.style.theme.on_accent
                if gate_color == self.style.theme.accent
                else self.style.theme.on_primary,
                fontproperties=self.style.font,
                zorder=self._Z["gate_label"],
            )
        )

        # Visual connectors for multi-targets
        if len(t_sorted) > 1:
            for t in t_sorted:
                y_t = self._ypos(t, n_qubits=self._wires, sep=self.style.wire_sep)
                self._record(
                    self.axes.add_patch(
                        Circle(
                            (x + self.style.connector_r, y_t),
                            self.style.connector_r,
                            color=self.style.theme.background,
                            zorder=self._Z["connector"],
                        )
                    )
                )
                self._record(
                    self.axes.add_patch(
                        Circle(
                            (x + width - self.style.connector_r, y_t),
                            self.style.connector_r,
                            color=self.style.theme.background,
                            zorder=self._Z["connector"],
                        )
                    )
                )

        return x, width

    def _draw_control_dot(self, wire: int, x: float) -> None:
        """
        Draw a filled control dot at the given wire/x, or the theme's control symbol if it has one.

        Args:
            wire: Qubit index.
            x: Column anchor x coordinate.
        """
        y = self._ypos(wire, n_qubits=self._wires, sep=self.style.wire_sep)
        if self.style.theme.control_symbol:
            # Hide the wire behind it, but not the line to the gate it controls
            self._record(
                self.axes.add_patch(
                    Circle(
                        (x, y), self.style.target_r, color=self.style.theme.background, zorder=self._Z["control_disc"]
                    )
                )
            )
            self._record(
                self.axes.text(
                    x,
                    y,
                    self.style.theme.control_symbol,
                    ha="center",
                    va="center_baseline",
                    # As wide as the target of a CNOT
                    fontproperties=FontProperties(family="DejaVu Sans", size=2 * self.style.target_r * 72),
                    color=self.style.theme.accent,
                    zorder=self._Z["node"],
                )
            )
            return
        self._record(
            self.axes.add_patch(
                Circle((x, y), self.style.control_r, color=self.style.theme.accent, zorder=self._Z["node"])
            )
        )

    def _draw_plus_sign(self, wire: int, x: float) -> None:
        """
        Draw a target ⊕ marker at the given wire/x.

        Args:
            wire: Qubit index.
            x: Column anchor x coordinate.
        """
        y = self._ypos(wire, n_qubits=self._wires, sep=self.style.wire_sep)
        self._record(
            self.axes.add_patch(
                Circle((x, y), self.style.target_r, color=self.style.theme.accent, zorder=self._Z["node"])
            )
        )
        self._record(
            self.axes.add_line(
                plt.Line2D(
                    (x, x),
                    (y - self.style.target_r / 2, y + self.style.target_r / 2),
                    lw=1.5,
                    color=self.style.theme.background,
                    zorder=self._Z["gate_label"],
                )
            )
        )
        self._record(
            self.axes.add_line(
                plt.Line2D(
                    (x - self.style.target_r / 2, x + self.style.target_r / 2),
                    (y, y),
                    lw=1.5,
                    color=self.style.theme.background,
                    zorder=self._Z["gate_label"],
                )
            )
        )

    def _draw_bridge(self, wire_a: int, wire_b: int, x: float) -> None:
        """
        Draw a vertical bridge line between two wires at x.

        Args:
            wire_a: First wire.
            wire_b: Second wire.
            x: Column x coordinate where the bridge is drawn.
        """
        y1, y2 = (
            self._ypos(wire_a, n_qubits=self._wires, sep=self.style.wire_sep),
            self._ypos(wire_b, n_qubits=self._wires, sep=self.style.wire_sep),
        )
        self._record(
            self.axes.add_line(plt.Line2D([x, x], [y1, y2], color=self.style.theme.accent, zorder=self._Z["bridge"]))
        )

    def _draw_swap_mark(self, wire: int, x: float) -> None:
        """
        Draw one X of a SWAP marker on a given wire at x.

        Args:
            wire: Qubit index.
            x: Column anchor x coordinate.
        """
        y = self._ypos(wire, n_qubits=self._wires, sep=self.style.wire_sep)
        offset = self.style.min_gate_w / 3
        color = self.style.theme.accent
        for xs, ys in (
            ([x + offset, x - offset], [y + self.style.min_gate_h / 4, y - self.style.min_gate_h / 4]),
            ([x - offset, x + offset], [y + self.style.min_gate_h / 4, y - self.style.min_gate_h / 4]),
        ):
            self._record(self.axes.add_line(plt.Line2D(xs, ys, color=color, linewidth=2, zorder=self._Z["gate"])))

    def _draw_swap_gate(self, targets: list[int], layer: int) -> float:
        """
        Draw a SWAP between two target wires.

        Args:
            targets: Exactly two wires to swap.
            layer: Column index the gate belongs to.

        Returns:
            The anchor x within the column where the swap glyph is centered.
        """
        t_sorted = sorted(targets)
        x_anchor = self._place(layer) + self.style.gate_pad

        for t in t_sorted:
            self._draw_swap_mark(t, x_anchor)
        # vertical bridge between the two targets
        self._draw_bridge(t_sorted[0], t_sorted[1], x_anchor)
        return x_anchor

    def _draw_unitary_gate(self, gate: Gate, layer: int) -> float:
        """
        Draw a gate that is neither a measurement, a barrier nor classically conditioned.

        Args:
            gate: Gate to draw.
            layer: Column index the gate belongs to.

        Returns:
            The x at which the gate's glyph is centered.
        """
        if isinstance(gate, Controlled):
            return self._draw_controlled_gate(gate, layer=layer)
        if gate.name == "SWAP":
            return self._draw_swap_gate(list(gate.target_qubits), layer=layer)
        # Targets-only (single or multi-qubit) box
        x, width = self._draw_targets_gate(label=self._gate_label(gate), targets=list(gate.target_qubits), layer=layer)
        return x + width / 2

    def _draw_controlled_gate(self, gate: Controlled, layer: int) -> float:
        """
        Draw a controlled gate (controls + targets).

        Handles:
          - MCX family as control dots + ⊕ (no box),
          - Controlled-SWAP by reusing swap glyphs,
          - Generic controlled gates as a box over targets with control stems.

        Args:
            gate: Controlled gate instance.
            layer: Column index the gate belongs to.

        Returns:
            The x at which the gate's glyph is centered.
        """
        targets = list(gate.target_qubits or range(self._nqubits))
        controls = list(gate.control_qubits or [])

        # Controlled-X family (CNOT / multi-controlled X): target glyph, not a box
        if gate.is_modified_from(X):
            x_anchor = self._place(layer) + self.style.gate_pad
            for c in controls:
                self._draw_control_dot(c, x_anchor)
                self._draw_bridge(c, targets[0], x_anchor)
            self._draw_plus_sign(targets[0], x_anchor)
            return x_anchor

        # Controlled SWAP (Fredkin): reuse the SWAP primitive, then add controls
        if getattr(gate.basic_gate, "name", "") == "SWAP":
            x_anchor = self._draw_swap_gate(targets, layer=layer)
            for c in controls:
                self._draw_control_dot(c, x_anchor)
                self._draw_bridge(c, targets[0], x_anchor)
            return x_anchor

        # Generic controlled gate: draw the target box at this same column,
        # then add control stems to the center of the box.
        label = self._gate_label(gate.basic_gate)
        gate_color = self.style.theme.accent
        x_box, width = self._draw_targets_gate(label=label, targets=targets, layer=layer, color=gate_color)

        x_center = x_box + width / 2.0
        for c in controls:
            self._draw_control_dot(c, x_center)
            self._draw_bridge(c, targets[0], x_center)
        return x_center

    def _draw_condition(self, gate: ClassicallyConditioned, x: float) -> None:
        """
        Draw the double line from a classically conditioned gate down to the bits it reads.

        Each bit gets a dot on its wire, filled if the gate needs it to be 1 and hollow if it needs it to be 0.

        Args:
            gate: The classically conditioned gate, already drawn.
            x: The x at which the gate's glyph is centered.
        """
        bit_wires = {bit: i for i, bit in enumerate(self._bits)}
        wires = [self._nqubits + bit_wires[bit] for bit in gate.bits]
        y_top = self._ypos(max(gate.qubits), n_qubits=self._wires, sep=self.style.wire_sep) - self.style.min_gate_h / 2
        y_bottom = self._ypos(max(wires), n_qubits=self._wires, sep=self.style.wire_sep)
        for dx in (-self._CLASSICAL_GAP, self._CLASSICAL_GAP):
            self._record(
                self.axes.add_line(
                    plt.Line2D(
                        [x + dx, x + dx],
                        [y_top, y_bottom],
                        lw=1,
                        color=self.style.theme.on_background,
                        zorder=self._Z["bridge"],
                    )
                )
            )
        nbits = len(gate.bits)
        for j, wire in enumerate(wires):
            # The first bit is the most significant one, as in the samples
            needs_one = (gate.value >> (nbits - 1 - j)) & 1
            self._record(
                self.axes.add_patch(
                    Circle(
                        (x, self._ypos(wire, n_qubits=self._wires, sep=self.style.wire_sep)),
                        self.style.control_r,
                        facecolor=self.style.theme.on_background if needs_one else self.style.theme.background,
                        edgecolor=self.style.theme.on_background,
                        linewidth=1,
                        zorder=self._Z["connector"],
                    )
                )
            )

    def _draw_barrier(self, gate: Barrier, layer: int) -> None:
        """
        Draw a barrier as a dashed vertical line across its qubits.

        The line is broken wherever the barrier skips a qubit, so it never seems to
        cover a wire it does not act on.

        Args:
            gate: The barrier to draw.
            layer: Column index the barrier belongs to.
        """
        x = self._place(layer) + self._content_widths[layer] / 2
        overhang = self.style.wire_sep * 0.4
        qubits = sorted(gate.qubits)
        runs: list[list[int]] = []
        for q in qubits:
            if runs and q == runs[-1][-1] + 1:
                runs[-1].append(q)
            else:
                runs.append([q])
        for run in runs:
            y_top = self._ypos(run[0], n_qubits=self._wires, sep=self.style.wire_sep) + overhang
            y_bottom = self._ypos(run[-1], n_qubits=self._wires, sep=self.style.wire_sep) - overhang
            self._record(
                self.axes.add_line(
                    plt.Line2D(
                        [x, x],
                        [y_bottom, y_top],
                        lw=1.25,
                        ls=(0, (4, 3)),
                        color=self.style.theme.on_background,
                        zorder=self._Z["barrier"],
                    )
                )
            )

    # Measurements --------------------------------------------------------

    def _draw_inline_measure(self, measures: list[tuple[int, int | None]], layer: int) -> None:
        """
        Draw measurement boxes interleaved with gates (same column).

        Args:
            measures: ``(qubit, bit)`` pairs to measure in this column, where ``bit`` is the classical bit
                the outcome is stored in, or None.
        """
        x = self._place(layer)
        for q, bit in measures:
            self._draw_measure_symbol(q, x)
            if bit is not None:
                self._draw_classical_connector(q, bit, x + self.style.min_gate_w / 2)

    def _draw_concurrent_measures(self, qubits: list[int]) -> None:
        """
        Draw a final column of measurements (one shared column).

        Args:
            qubits: Wires to measure concurrently.
        """
        x = self._place(self._measure_layer)
        for q in qubits:
            self._draw_measure_symbol(q, x)

    def _draw_measure_symbol(self, wire: int, x: float) -> None:
        """
        Draw a measurement glyph at the given wire/x.

        Args:
            wire: Qubit index.
            x: Shared left x for this measurement column.
        """
        y = self._ypos(wire, n_qubits=self._wires, sep=self.style.wire_sep)
        self._record(
            self.axes.add_patch(
                FancyBboxPatch(
                    (x, y - self.style.min_gate_h / 2),
                    self.style.min_gate_w,
                    self.style.min_gate_h,
                    boxstyle=self.style.bulge,
                    mutation_scale=0.3,
                    facecolor=self.style.theme.background,
                    edgecolor=self.style.theme.on_background,
                    linewidth=1.25,
                    zorder=self._Z["gate"],
                )
            )
        )
        self._record(
            self.axes.add_patch(
                Arc(
                    (x + self.style.min_gate_w / 2, y - self.style.min_gate_h / 2),
                    self.style.min_gate_w * 1.5,
                    self.style.min_gate_h,
                    theta1=0,
                    theta2=180,
                    linewidth=1.25,
                    color=self.style.theme.on_background,
                    zorder=self._Z["gate_label"],
                )
            )
        )
        self._record(
            self.axes.add_patch(
                FancyArrow(
                    x + self.style.min_gate_w / 2,
                    y - self.style.min_gate_h / 2,
                    dx=self.style.min_gate_w * 0.7,
                    dy=self.style.min_gate_h * 0.7,
                    length_includes_head=True,
                    width=0,
                    color=self.style.theme.on_background,
                    linewidth=1.25,
                    zorder=self._Z["gate_label"],
                )
            )
        )

    def _draw_classical_connector(self, qubit: int, bit: int, x: float) -> None:
        """
        Draw the double line taking a measurement outcome down to its classical bit's wire.

        Args:
            qubit: Measured qubit index.
            bit: Classical bit index the outcome is stored in.
            x: Center x of the measurement box.
        """
        y_top = self._ypos(qubit, n_qubits=self._wires, sep=self.style.wire_sep) - self.style.min_gate_h / 2
        y_bit = self._ypos(self._nqubits + bit, n_qubits=self._wires, sep=self.style.wire_sep)
        head = self.style.min_gate_h / 3
        for dx in (-self._CLASSICAL_GAP, self._CLASSICAL_GAP):
            self._record(
                self.axes.add_line(
                    plt.Line2D(
                        [x + dx, x + dx],
                        [y_top, y_bit + head],
                        lw=1,
                        color=self.style.theme.on_background,
                        zorder=self._Z["bridge"],
                    )
                )
            )
        self._record(
            self.axes.add_patch(
                Polygon(
                    [(x - head / 2, y_bit + head), (x + head / 2, y_bit + head), (x, y_bit)],
                    closed=True,
                    color=self.style.theme.on_background,
                    zorder=self._Z["connector"],
                )
            )
        )

    # Final decoration ----------------------------------------------------

    def _draw_wires(self) -> None:
        """
        Draw the horizontal wires of every row, up to the last occupied x of that row.

        Where the circuit is folded, ``style.fold_edges`` decides how a row ends and
        how the next one picks up: trailing off in dashes, closed off with a vertical
        line, or left as bare wire ends. Only the very start and the very end of the
        circuit are drawn open.
        """
        last_row = len(self._row_widths) - 1
        closed = self.style.fold_edges == "closed" and self._wires > 1
        for row, x_end in enumerate(self._row_widths):
            self._row = row
            wire_ys = [
                self._ypos(q, n_qubits=self._wires, sep=self.style.wire_sep) + offset
                for q in range(self._wires)
                for offset in self._wire_offsets[q]
            ]
            top = self._ypos(0, n_qubits=self._wires, sep=self.style.wire_sep)
            bottom = self._ypos(self._wires - 1, n_qubits=self._wires, sep=self.style.wire_sep)
            lead = self._fold_dash if row else 0.0
            trail = self._fold_dash if row != last_row else 0.0
            dashed = ((0.0, lead), (x_end - trail, x_end))
            spans = [(lead, x_end - trail, "solid")] + [(a, b, "dashed") for a, b in dashed if b > a]
            lines = [([x_start, x_stop], [y, y], linestyle) for y in wire_ys for x_start, x_stop, linestyle in spans]
            # Closed fold edges are vertical lines across every wire wherever the row is cut
            fold_xs = [x for x, cut in ((0.0, row != 0), (x_end, row != last_row)) if closed and cut]
            lines += [([x, x], [bottom, top], "solid") for x in fold_xs]
            for xs, ys, linestyle in lines:
                self._record(
                    self.axes.add_line(
                        plt.Line2D(xs, ys, lw=1, ls=linestyle, color=self.style.theme.border, zorder=self._Z["wire"])
                    )
                )

    def _wire_labels(self) -> list[Any]:
        """
        Labels of every wire, the qubits' first and then the classical bits'.

        Returns:
            The custom ``style.wire_label`` labels, with default labels for any qubits or bits they omit.
        """
        labels = list(self.style.wire_label or [])
        labels += [rf"$q_{{{i}}}$" for i in range(len(labels), self._nqubits)]
        for bit in self._bits[len(labels) - self._nqubits :]:
            name = bit.register.name.replace("_", r"\_")
            labels.append(rf"$\mathrm{{{name}}}_{{{bit.index}}}$")
        return labels

    def _draw_wire_labels(self) -> None:
        """Draw wire labels to the left of every row."""
        labels = self._wire_labels()
        for row in range(len(self._row_widths)):
            self._row = row
            for i, label in enumerate(labels):
                y = self._ypos(i, n_qubits=self._wires, sep=self.style.wire_sep)
                self._record(
                    self.axes.text(
                        -self.style.label_pad,
                        y,
                        label,
                        ha="right",
                        va="center",
                        fontproperties=self.style.font,
                        color=self.style.theme.on_background,
                        zorder=self._Z["wire_label"],
                    )
                )

    def _draw_decorations(self) -> None:
        """Draw the theme's decorations as a border around the drawing, one in each corner."""
        decorations = self.style.theme.decorations
        if not decorations:
            return
        width, height = self._drawing_size()
        inset = self._decoration_band / 2
        left, right = self._x_left + inset, self._x_left + width - inset
        top, bottom = self._y_top - inset, self._y_top - height + inset
        colors = (self.style.theme.primary, self.style.theme.accent)
        # Just over a symbol apart, so the border reads as one band
        spacing = 1.25 * self._decoration_font.get_size_in_points() / 72
        # Clockwise from the top-left corner
        corners = [(left, top), (right, top), (right, bottom), (left, bottom), (left, top)]
        index = 0
        for (x0, y0), (x1, y1) in pairwise(corners):
            steps = max(round(np.hypot(x1 - x0, y1 - y0) / spacing), 1)
            for step in range(steps):
                text = self.axes.text(
                    x0 + (x1 - x0) * step / steps,
                    y0 + (y1 - y0) * step / steps,
                    decorations[index % len(decorations)],
                    ha="center",
                    va="center",
                    fontproperties=self._decoration_font,
                    color=colors[index % len(colors)],
                    zorder=self._Z["wire_label"],
                )
                self._texts[text] = text.get_fontproperties().get_size_in_points()
                index += 1

    def _draw_wire_ends(self) -> None:
        """Draw the theme's wire end emoji after every wire of the last row, each joined to its wire by a line."""
        image = self._wire_end_image
        if image is None:
            return
        self._row = len(self._row_widths) - 1
        x_end = self._row_widths[-1]
        left = x_end + self._WIRE_END_GAP
        width, height = self._emoji_size(image, self._WIRE_END_HEIGHT)
        for q in range(self._wires):
            y = self._ypos(q, n_qubits=self._wires, sep=self.style.wire_sep)
            # The wire meets the emoji just below its middle
            top = y + 0.55 * height
            self._record(
                self.axes.imshow(
                    image,
                    extent=(left, left + width, top - height, top),
                    interpolation="antialiased",
                    zorder=self._Z["gate"],
                )
            )
            for offset in self._wire_offsets[q]:
                line = plt.Line2D(
                    [x_end, left + width / 2],
                    [y + offset, y + offset],
                    lw=1,
                    color=self.style.theme.border,
                    zorder=self._Z["wire"],
                )
                self._record(self.axes.add_line(line))

    def _draw_circuit_start(self) -> None:
        """Draw the theme's circuit start emoji before the wire labels of the first row, centred on its height."""
        image = self._circuit_start_image
        if image is None:
            return
        width, height = self._emoji_size(image, self._CIRCUIT_START_HEIGHT)
        right = -2 * self.style.label_pad - self._max_label_width
        centre = (self._wires - 1) * self.style.wire_sep / 2
        self._row = 0
        self._record(
            self.axes.imshow(
                image,
                extent=(right - width, right, centre - height / 2, centre + height / 2),
                interpolation="antialiased",
                zorder=self._Z["gate"],
            )
        )

    def _emoji_size(self, image: np.ndarray, height: float) -> tuple[float, float]:
        """
        Size an emoji to a height, keeping its aspect ratio.

        Args:
            image: The emoji's image.
            height: Height (in wire separations) to draw it at.

        Returns:
            The emoji's ``(width, height)`` in inches.
        """
        rows, columns = image.shape[:2]
        height *= self.style.wire_sep
        return height * columns / rows, height

    @property
    def _decoration_font(self) -> FontProperties:
        """The font of the theme's decorations: the style's font rarely has these symbols, but DejaVu Sans ships with matplotlib."""
        return FontProperties(family="DejaVu Sans", size=1.6 * self.style.font.get_size_in_points())

    @property
    def _x_left(self) -> float:
        """The left edge (inches) of the drawing."""
        return (
            -self.style.padding
            - self._decoration_band
            - self._circuit_start_width
            - self._max_label_width
            - self.style.label_pad
        )

    @property
    def _y_top(self) -> float:
        """The top edge (inches) of the drawing."""
        return self.style.padding + self._decoration_band + (self._wires - 1) * self.style.wire_sep

    def _drawing_size(self) -> tuple[float, float]:
        """
        Compute the extent of the whole drawing, every row included.

        Returns:
            The drawing ``(width, height)`` in inches.
        """
        width = (
            self.style.padding * 2
            + self._decoration_band * 2
            + self._circuit_start_width
            + self._max_label_width
            + self.style.label_pad
            + max([*self._row_widths[:-1], self._row_widths[-1] + self._wire_end_width])
        )
        height = (
            self.style.padding * 2
            + self._decoration_band * 2
            + (self._wires - 1) * self.style.wire_sep
            + (len(self._row_widths) - 1) * self._row_height
        )
        return width, height

    def _show_view(self, width: float, height: float) -> None:
        """
        Point the axes at the top-left ``width`` x ``height`` inches of the drawing.

        Whatever falls outside is still drawn, only out of sight until the figure is
        panned or zoomed out. The figure is fitted around the view, so that the axes
        needs no layout engine and an equal aspect ratio never shrinks the drawing.

        Args:
            width: Width (inches) of the drawing to show.
            height: Height (inches) of the drawing to show.
        """
        self.axes.set_xlim(self._x_left, self._x_left + width)
        self.axes.set_ylim(self._y_top - height, self._y_top)

        # The axes fills the figure, bar the band left on top for the title
        figure = self.axes.figure
        figure.set_size_inches(width, height + self._title_band, forward=True)  # ty:ignore[missing-union-attribute]
        self.axes.set_position((0.0, 0.0, 1.0, height / (height + self._title_band)))

        # The limits above were set against the previous figure size, so the labels are
        # only in proportion once the figure has caught up
        self._scale_text()

    def _fit_canvas(self) -> None:
        """
        Lower the figure DPI if the circuit needs a canvas too large to render.

        Even once folded, a circuit with thousands of gates can ask for a canvas
        that matplotlib cannot allocate; rendering it smaller is friendlier than
        failing with ``MemoryError: std::bad_alloc``. The figure is rebuilt here,
        before anything is drawn, because matplotlib saves and shows a figure at
        the DPI it was created with.

        Raises:
            ValueError: If the circuit cannot be drawn at any usable DPI.
        """
        width, height = self._drawing_size()
        height += self._title_band
        dpi = min(
            self.style.dpi,
            int(self._MAX_CANVAS_SIDE / max(width, height)),
            int((self._MAX_CANVAS_PIXELS / (width * height)) ** 0.5),
        )
        if dpi >= self.style.dpi:
            return
        if dpi < 1:
            raise ValueError(
                f"This circuit is too large to draw: it needs a figure of {width:.0f}x{height:.0f} inches. "
                "Draw fewer gates, or lower 'max_row_width' in the style so the circuit wraps more tightly."
            )
        logger.warning(
            "[CircuitRenderer] Circuit needs a {:.0f}x{:.0f} inch figure; lowering the DPI from {} to {} so it fits.",
            width,
            height,
            self.style.dpi,
            dpi,
        )
        if self._owns_figure:
            plt.close(self.axes.get_figure(root=True))
            self._ax = self._make_axes(dpi)
        else:
            self.axes.figure.set_dpi(dpi)

    def _finalise_figure(self) -> None:
        """Finalize axes limits, aspect, background, and title."""
        fig = self.axes.figure
        fig.set_facecolor(self.style.theme.background)

        if self.style.title:
            self.axes.set_title(
                self.style.title,
                pad=self.style.padding * 72,
                color=self.style.theme.on_background,
                fontproperties=self.style.font,
            )

        width, height = self._drawing_size()
        try:
            get_ipython()  # type: ignore
        except NameError:
            # A window cannot grow past the screen, so showing a tall circuit whole would
            # shrink it until it is unreadable; open on its first rows instead, and let
            # the figure be panned or zoomed out to reach the rest
            if self.style.max_view_height is not None:
                height = min(height, self.style.max_view_height)
        self._show_view(width, height)

        self.axes.set_aspect("equal", adjustable="box")
        self.axes.axis("off")

    # ------------------------------------------------------------------
    # Helpers - human-readable gate labels & π-fractions
    # ------------------------------------------------------------------

    def _ypos(self, index: int, *, n_qubits: int, sep: float) -> float:
        return (n_qubits - 1 - index) * sep - self._row * self._row_height

    @staticmethod
    def _pi_fraction(value: float, /, tol: float = 1e-2) -> str:
        """
        Format a float as a π-fraction (mathtext) when close to a rational.

        Args:
            value: Angle value (radians).
            tol: Tolerance for accepting the rational approximation.

        Returns:
            Mathtext string like ``"\\pi/5"`` or fallback decimal.
        """
        coeff = value / np.pi
        frac = Fraction(coeff).limit_denominator(32)
        n, d = frac.numerator, frac.denominator
        if abs(frac - coeff) < tol:
            if n == 0:
                return "0"
            if d == 1:
                return r"\pi" if n == 1 else rf"{n}\pi"
            return rf"\pi/{d}" if n == 1 else rf"{n}\pi/{d}"
        return f"{value:.2f}"

    @staticmethod
    def _with_superscript_dagger(label: str) -> str:
        # Convert trailing dagger to math superscript, e.g. "RX†" -> r"$\mathrm{RX}^{\dagger}$"
        if label.endswith("†"):
            base = label[:-1]
            return rf"$\mathrm{{{base}}}^{{\dagger}}$"
        return label

    @staticmethod
    def _gate_label(gate: Gate) -> str:
        """Build a display label for a (possibly parameterized) gate.

        Args:
            gate: Gate object.

        Returns:
            Label text. Parameterized gates get ``name ( $args$ )``, and resets the state they prepare.
        """
        if isinstance(gate, Reset):
            return r"$|0\rangle$"
        name = MatplotlibCircuitRenderer._with_superscript_dagger(gate.name)
        if gate.is_parameterized and gate.get_parameter_values():
            parameters = ", ".join(
                MatplotlibCircuitRenderer._pi_fraction(value) for value in gate.get_parameter_values()
            )
            return rf"{name} (${parameters}$)"
        return name

    @staticmethod
    def _make_axes(dpi: int) -> Axes:
        """
        Create a new figure and axes with the given DPI.

        Args:
            dpi (int): The DPI of the figure

        Returns:
            A newly created Matplotlib Axes.
        """
        figure = plt.figure(dpi=dpi)
        return figure.add_axes((0.0, 0.0, 1.0, 1.0))
