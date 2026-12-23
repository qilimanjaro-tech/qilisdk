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

import builtins
import itertools
from unittest.mock import MagicMock

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib import font_manager as fm
from matplotlib.colors import same_color, to_rgb
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.patches import Polygon, Rectangle, Wedge
from matplotlib.path import Path
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from PIL import ImageFont
from pydantic import ValidationError

import qilisdk.utils.visualization.circuit_renderers
import qilisdk.utils.visualization.decorations
import qilisdk.utils.visualization.hamiltonian_renderers
import qilisdk.utils.visualization.noise_model_renderers
import qilisdk.utils.visualization.schedule_renderers
from qilisdk.analog import Hamiltonian, I, Schedule, X, Y, Z
from qilisdk.core import QTensor
from qilisdk.digital import CNOT, RX, SWAP, Circuit, Controlled, M
from qilisdk.digital import X as XGate
from qilisdk.digital import Y as YGate
from qilisdk.settings import QiliSDKSettings, get_settings
from qilisdk.utils.visualization.circuit_renderers import MatplotlibCircuitRenderer
from qilisdk.utils.visualization.dataset_renderers import MatplotlibDatasetRenderer
from qilisdk.utils.visualization.decorations import contrast_color, decorate_title, emoji_image
from qilisdk.utils.visualization.hamiltonian_renderers import MatplotlibHamiltonianRenderer
from qilisdk.utils.visualization.noise_model_renderers import MatplotlibNoiseModelRenderer
from qilisdk.utils.visualization.qtensor_renderers import MatplotlibQTensorRenderer
from qilisdk.utils.visualization.schedule_renderers import MatplotlibEigenvalueRenderer, MatplotlibScheduleRenderer
from qilisdk.utils.visualization.style import (
    CircuitStyle,
    DatasetStyle,
    HamiltonianStyle,
    NoiseModelStyle,
    QTensorStyle,
    ScheduleStyle,
)
from qilisdk.utils.visualization.themes import christmas, dark, light


def mock_show():
    return None


def mock_save(self, *args, **kwargs):
    return None


def test_schedule_style_init():
    style = ScheduleStyle()
    assert style.dpi == 150
    assert style.theme.background is not None
    assert style.fontsize == 10
    assert isinstance(style.font, fm.FontProperties)
    assert style.tick_color is None


def test_schedule_renderer_init():
    H0 = X(1) + X(0)
    schedule = Schedule(total_time=10, hamiltonians={"H0": H0}, coefficients={})
    style = ScheduleStyle()
    renderer = MatplotlibScheduleRenderer(schedule=schedule, style=style)
    assert renderer.schedule == schedule
    assert renderer.style == style
    assert renderer.ax is not None


def test_schedule_renderer_with_axes(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)  # Prevent actual rendering during tests
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: None)  # Prevent file saving during tests

    H0 = X(1) + X(0)
    schedule = Schedule(total_time=10, hamiltonians={"H0": H0}, coefficients={})
    style = ScheduleStyle()
    style.grid = True
    style.grid_style = {}
    ax = plt.gca()
    renderer = MatplotlibScheduleRenderer(schedule=schedule, style=style, ax=ax)
    assert renderer.schedule == schedule
    assert renderer.style == style
    assert renderer.ax is not None
    renderer.plot(ax=ax)


def test_schedule_draw(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt.Figure, "savefig", mock_save)

    # Create a simple schedule for testing
    H0 = X(1) + X(0)
    H1 = Z(1) + Z(0)
    schedule = Schedule(total_time=10, hamiltonians={"H0": H0, "H1": H1}, coefficients={})
    schedule.draw()
    schedule.draw(filepath="test_schedule.png")


def test_circuit_style_init():
    style = CircuitStyle()
    assert np.isclose(style.padding, 0.3)


def test_circuit_renderer_init():
    circuit = Circuit(2)
    style = CircuitStyle()
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=style)
    assert renderer.circuit == circuit
    assert renderer.style == style
    assert renderer._ax is not None


def test_circuit_renderer_with_axes(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)  # Prevent actual rendering during tests
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: None)  # Prevent file saving during tests

    circuit = Circuit(2)
    style = CircuitStyle()
    ax = plt.gca()
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=style, ax=ax)
    assert renderer.circuit == circuit
    assert renderer.style == style
    assert renderer._ax is not None
    renderer.plot()


def test_circuit_draw(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt.Figure, "savefig", mock_save)

    # Create a simple circuit for testing
    circuit = Circuit(2)
    circuit.add(XGate(0))
    circuit.add(SWAP(0, 1))
    circuit.add(CNOT(0, 1))
    circuit.add(M(0))
    circuit.add(Controlled(0, basic_gate=XGate(1)))
    circuit.add(M(0))
    circuit.draw()
    circuit.draw(filepath="test_circuit.png")


def test_compact_layout(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt.Figure, "savefig", mock_save)

    circuit = Circuit(3)
    circuit.add(XGate(0))
    circuit.add(SWAP(0, 1))
    circuit.add(M(0))
    circuit.add(RX(0, theta=np.pi / 2))
    circuit.add(Controlled(0, basic_gate=XGate(1)))
    circuit.add(Controlled(0, basic_gate=YGate(1)))
    circuit.add(Controlled(2, basic_gate=SWAP(0, 1)))
    circuit.add(M(0))

    style = CircuitStyle()
    style.layout = "compact"
    style.title = "Compact Layout Test"
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=style)
    assert renderer.style.layout == "compact"
    renderer.plot()


def test_ipython(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt.Figure, "savefig", mock_save)

    monkeypatch.setattr(
        builtins,
        "get_ipython",
        MagicMock(return_value=True),
        raising=False,
    )

    circuit = Circuit(2)
    style = CircuitStyle()
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=style)
    renderer.plot()


def test_pi_fraction():
    circuit = Circuit(1)
    style = CircuitStyle()
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=style)

    # backslash blackslash pi
    assert renderer._pi_fraction(np.pi / 2) == "\\pi/2"
    assert renderer._pi_fraction(np.pi) == "\\pi"
    assert renderer._pi_fraction(3 * np.pi / 4) == "3\\pi/4"
    assert renderer._pi_fraction(np.pi / 3) == "\\pi/3"
    assert renderer._pi_fraction(2 * np.pi / 3) == "2\\pi/3"
    assert renderer._pi_fraction(np.pi / 6) == "\\pi/6"
    assert renderer._pi_fraction(0) == "0"
    assert renderer._pi_fraction(np.sqrt(2), tol=1e-7) == "1.41"


def test_superscript_dagger():
    circuit = Circuit(1)
    style = CircuitStyle()
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=style)

    assert renderer._with_superscript_dagger("RX†") == "$\\mathrm{RX}^{\\dagger}$"


def test_multi_target_gates(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt.Figure, "savefig", mock_save)

    # note: I'm not sure if we actually support these in qilisdk, so I'm mocking it
    three_target_gate = YGate(0)
    three_target_gate._target_qubits = (0, 1, 2)
    circuit = Circuit(3)
    style = CircuitStyle()
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=style)
    circuit.add(three_target_gate)
    renderer.plot()


def test_layer_stacking(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt.Figure, "savefig", mock_save)

    circuit = Circuit(3)
    style = CircuitStyle()
    style.layout = "compact"
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=style)
    circuit.add(XGate(1))
    circuit.add(CNOT(0, 2))
    renderer.plot()


def deep_circuit(nqubits=2, depth=40, measure=True):
    """Build a circuit deep enough that it has to be wrapped onto several rows."""
    circuit = Circuit(nqubits)
    for _ in range(depth):
        for qubit in range(nqubits):
            circuit.add(RX(qubit, theta=np.pi / 4))
        circuit.add(CNOT(0, nqubits - 1))
    if measure:
        circuit.add(M(*range(nqubits)))
    return circuit


@pytest.mark.parametrize(
    ("field", "value"), [("fold", 0), ("max_row_width", 0.0), ("max_view_height", -1.0), ("fold_dash", 0.0)]
)
def test_circuit_style_rejects_sizes_that_cannot_be_drawn(field, value):
    with pytest.raises(ValidationError, match="Input should be greater than 0"):
        CircuitStyle(**{field: value})


def test_deep_circuit_is_folded_into_rows(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    style = CircuitStyle(max_row_width=4.0)
    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=style)
    renderer.plot()

    assert len(renderer._row_widths) > 1
    assert max(renderer._row_widths) <= style.max_row_width
    # every row is as tall as the circuit, and the rows are stacked downwards
    _, height = renderer._drawing_size()
    assert height > (len(renderer._row_widths) - 1) * renderer._row_height


def dashed_spans(renderer, row):
    """Collect the ``(start, end)`` x of every dashed wire segment drawn on a row."""
    return [
        tuple(line.get_xdata())
        for line in renderer._row_artists[row]
        if isinstance(line, Line2D) and line.get_linestyle() == "--"
    ]


def vertical_wires(renderer, row):
    """Collect the x of every vertical wire-coloured line drawn on a row."""
    return [
        line.get_xdata()[0]
        for line in renderer._row_artists[row]
        if isinstance(line, Line2D)
        and line.get_zorder() == MatplotlibCircuitRenderer._Z["wire"]
        and line.get_xdata()[0] == line.get_xdata()[1]
    ]


def test_folded_wires_trail_off_in_dashes(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    circuit = deep_circuit(nqubits=3)
    style = CircuitStyle(max_row_width=4.0)
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=style)
    renderer.plot()

    assert len(renderer._row_widths) > 2
    last_row = len(renderer._row_widths) - 1
    for row, x_end in enumerate(renderer._row_widths):
        # a wire is dashed wherever the circuit carries on, and left open at its real ends
        expected = ([] if row == 0 else [(0.0, style.fold_dash)]) + (
            [] if row == last_row else [(x_end - style.fold_dash, x_end)]
        )
        spans = dashed_spans(renderer, row)
        assert sorted(set(spans)) == expected
        assert len(spans) == len(expected) * circuit.nqubits

    # the dashes take room of their own, so no gate is drawn over them
    assert all(x >= style.fold_dash for row, x in zip(renderer._layer_row, renderer._layer_x) if row)


def test_folded_rows_line_up(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    circuit = Circuit(3)
    for _ in range(30):
        circuit.add(XGate(0))
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=CircuitStyle(fold=10))
    renderer.plot()

    # a row that holds no dashes still keeps the room for them, so the columns line up
    assert renderer._layer_x[:10] == renderer._layer_x[10:20] == renderer._layer_x[20:]
    assert len(set(renderer._row_widths)) == 1


def test_unfolded_circuit_keeps_no_room_for_dashes(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    style = CircuitStyle(fold=None)
    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=style)
    renderer.plot()

    assert renderer._layer_x[0] == pytest.approx(style.start_pad)


def test_open_fold_edges_leave_the_rows_bare(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    style = CircuitStyle(max_row_width=4.0, fold_edges="open")
    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=style)
    renderer.plot()

    assert len(renderer._row_widths) > 1
    assert not any(dashed_spans(renderer, row) for row in range(len(renderer._row_widths)))
    assert not any(vertical_wires(renderer, row) for row in range(len(renderer._row_widths)))
    # bare ends need no room, so the rows start where an unfolded circuit would
    assert renderer._layer_x[0] == style.start_pad


def test_closed_fold_edges_join_the_wires(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    circuit = deep_circuit(nqubits=3)
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=CircuitStyle(max_row_width=4.0, fold_edges="closed"))
    renderer.plot()

    assert len(renderer._row_widths) > 2
    last_row = len(renderer._row_widths) - 1
    for row, x_end in enumerate(renderer._row_widths):
        # the wires are joined wherever the circuit carries on, and left open at its real ends
        assert vertical_wires(renderer, row) == ([] if row == 0 else [0.0]) + ([] if row == last_row else [x_end])
        assert not dashed_spans(renderer, row)


def test_a_single_wire_is_never_closed_off(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    circuit = Circuit(1)
    for _ in range(40):
        circuit.add(RX(0, theta=np.pi / 4))
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=CircuitStyle(max_row_width=4.0, fold_edges="closed"))
    renderer.plot()

    assert len(renderer._row_widths) > 1
    assert not any(vertical_wires(renderer, row) for row in range(len(renderer._row_widths)))


def test_fold_none_keeps_a_single_row(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=CircuitStyle(fold=None))
    renderer.plot()

    assert len(renderer._row_widths) == 1
    assert renderer._row_widths[0] > CircuitStyle().max_row_width


def test_fold_by_number_of_layers(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=CircuitStyle(fold=5))
    renderer.plot()

    rows = renderer._layer_row
    assert rows[:6] == [0, 0, 0, 0, 0, 1]
    assert max(rows) == (len(rows) - 1) // 5


def test_layer_wider_than_a_row_gets_its_own_row(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    circuit = Circuit(1)
    circuit.add(RX(0, theta=np.pi / 4))
    circuit.add(RX(0, theta=np.pi / 4))
    renderer = MatplotlibCircuitRenderer(circuit=circuit, style=CircuitStyle(max_row_width=0.01))
    renderer.plot()

    assert renderer._layer_row == [0, 1]


def test_huge_circuit_is_drawn_at_a_lower_dpi(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)
    monkeypatch.setattr(MatplotlibCircuitRenderer, "_MAX_CANVAS_PIXELS", 2**14)

    style = CircuitStyle(max_row_width=4.0)
    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=style)
    renderer.plot()

    assert renderer.axes.figure.dpi < style.dpi


def test_huge_circuit_on_a_given_axes_is_drawn_at_a_lower_dpi(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)
    monkeypatch.setattr(MatplotlibCircuitRenderer, "_MAX_CANVAS_PIXELS", 2**14)

    style = CircuitStyle(max_row_width=4.0)
    _, ax = plt.subplots(dpi=style.dpi)
    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), ax=ax, style=style)
    renderer.plot()

    assert renderer.axes is ax
    assert ax.figure.dpi < style.dpi


def test_circuit_too_large_to_draw_raises(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)
    monkeypatch.setattr(MatplotlibCircuitRenderer, "_MAX_CANVAS_PIXELS", 1)

    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=CircuitStyle())
    with pytest.raises(ValueError, match="too large to draw"):
        renderer.plot()


def test_tall_circuit_opens_on_its_first_rows(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    style = CircuitStyle(max_row_width=4.0, max_view_height=3.0)
    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=style)
    renderer.plot()

    _, drawing_height = renderer._drawing_size()
    bottom, top = renderer.axes.get_ylim()
    assert drawing_height > style.max_view_height
    assert top - bottom == pytest.approx(style.max_view_height)
    # the view is anchored at the top of the circuit, and the window matches it
    assert top == pytest.approx(style.padding + (renderer._wires - 1) * style.wire_sep)
    assert renderer.axes.figure.get_size_inches()[1] == pytest.approx(style.max_view_height)


def test_max_view_height_none_opens_on_the_whole_circuit(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    renderer = MatplotlibCircuitRenderer(
        circuit=deep_circuit(), style=CircuitStyle(max_row_width=4.0, max_view_height=None)
    )
    renderer.plot()

    bottom, top = renderer.axes.get_ylim()
    assert top - bottom == pytest.approx(renderer._drawing_size()[1])


def test_saving_holds_the_whole_circuit(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt.Figure, "savefig", mock_save)

    style = CircuitStyle(max_row_width=4.0, max_view_height=3.0)
    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=style)
    renderer.plot()
    renderer.save("test_circuit.png")

    bottom, top = renderer.axes.get_ylim()
    assert top - bottom == pytest.approx(renderer._drawing_size()[1])
    assert renderer.axes.figure.get_size_inches()[1] == pytest.approx(renderer._drawing_size()[1])


def test_offscreen_rows_are_not_drawn(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    style = CircuitStyle(max_row_width=4.0, max_view_height=3.0)
    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=style)
    renderer.plot()

    # the rows on screen are drawn, the ones scrolled past are not
    assert renderer._row_shown[0]
    assert not renderer._row_shown[-1]
    assert all(artist.get_visible() for artist in renderer._row_artists[0])
    assert not any(artist.get_visible() for artist in renderer._row_artists[-1])

    # panning to the bottom brings the last row back and drops the first
    bottom_row = -(len(renderer._row_widths) - 1) * renderer._row_height
    renderer.axes.set_ylim(bottom_row - style.padding, bottom_row + style.max_view_height)
    assert not renderer._row_shown[0]
    assert renderer._row_shown[-1]
    assert all(artist.get_visible() for artist in renderer._row_artists[-1])


def test_saving_draws_every_row(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt.Figure, "savefig", mock_save)

    style = CircuitStyle(max_row_width=4.0, max_view_height=3.0)
    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=style)
    renderer.plot()
    assert not all(renderer._row_shown)

    renderer.save("test_circuit.png")
    assert all(renderer._row_shown)
    assert all(artist.get_visible() for artists in renderer._row_artists for artist in artists)


def test_labels_scale_with_the_figure(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt.Figure, "savefig", mock_save)

    style = CircuitStyle()
    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(depth=4), style=style)
    renderer.plot()

    # as drawn, the labels are at the size the style asked for
    base = style.font.get_size_in_points()
    assert renderer._view_scale == pytest.approx(1.0)
    assert all(text.get_fontsize() == pytest.approx(base) for text in renderer._texts)

    # stretching the window scales the gates, so the labels have to follow
    width, height = renderer.axes.figure.get_size_inches()
    renderer.axes.figure.set_size_inches(width * 2, height * 2, forward=True)
    renderer._on_view_changed(None)
    assert renderer._view_scale == pytest.approx(2.0)
    assert all(text.get_fontsize() == pytest.approx(base * 2) for text in renderer._texts)

    # and a saved figure is back at the size it was drawn for
    renderer.save("test_circuit.png")
    assert renderer._view_scale == pytest.approx(1.0)
    assert all(text.get_fontsize() == pytest.approx(base) for text in renderer._texts)


def test_labels_get_their_size_back_after_zooming_far_out(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(depth=4), style=CircuitStyle(theme=christmas))
    renderer.plot()
    drawn = {text: text.get_fontsize() for text in renderer._texts}
    xlim, ylim = renderer.axes.get_xlim(), renderer.axes.get_ylim()

    # so far out that matplotlib clamps the labels to its smallest font size
    renderer.axes.set_xlim(xlim[0], xlim[0] + 40 * (xlim[1] - xlim[0]))
    renderer.axes.set_ylim(ylim[1] - 40 * (ylim[1] - ylim[0]), ylim[1])
    assert all(text.get_fontsize() == pytest.approx(1.0) for text in drawn)

    renderer.axes.set_xlim(xlim)
    renderer.axes.set_ylim(ylim)
    assert renderer._view_scale == pytest.approx(1.0)
    assert {text: text.get_fontsize() for text in drawn} == pytest.approx(drawn)


def test_title_gets_a_band_of_its_own(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    circuit = deep_circuit(depth=2)
    plain = MatplotlibCircuitRenderer(circuit=circuit, style=CircuitStyle())
    plain.plot()
    titled = MatplotlibCircuitRenderer(circuit=circuit, style=CircuitStyle(title="A title"))
    titled.plot()

    assert titled._title_band > 0
    assert plain._title_band == 0
    # the band is added to the figure, so the circuit itself keeps its size
    assert titled.axes.figure.get_size_inches()[1] == pytest.approx(
        plain.axes.figure.get_size_inches()[1] + titled._title_band
    )


def test_text_size_is_measured_once_per_label(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers.plt, "show", mock_show)

    renderer = MatplotlibCircuitRenderer(circuit=deep_circuit(), style=CircuitStyle())
    measured = []
    original = MatplotlibCircuitRenderer._text_size

    def counting_text_size(self, text):
        measured.append(text)
        return original(self, text)

    monkeypatch.setattr(MatplotlibCircuitRenderer, "_text_size", counting_text_size)
    renderer.plot()

    assert len(renderer._text_sizes) == len(set(measured))
    assert renderer._text_width("$q_{0}$") == renderer._text_sizes["$q_{0}$"][0]


def test_qtensor_draw_runs(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.qtensor_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.qtensor_renderers.plt.Figure, "savefig", mock_save)
    qobj = QTensor.ket(0)
    qobj.draw()


def test_qtensor_draw_with_filepath_runs(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.qtensor_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.qtensor_renderers.plt.Figure, "savefig", mock_save)
    qobj = QTensor.ket(0)
    qobj.draw(filepath="test_output.png")


def test_qtensor_draw_with_style_runs(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.qtensor_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.qtensor_renderers.plt.Figure, "savefig", mock_save)
    qobj = QTensor.ket(0)
    style = QTensorStyle(title="Custom Title")
    qobj.draw(filepath="test_output.png", style=style)


def test_qtensor_draw_density_matrix_runs(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.qtensor_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.qtensor_renderers.plt.Figure, "savefig", mock_save)
    qobj = QTensor.ket(0, 1).partial_trace({1})
    qobj.draw()


@pytest.mark.parametrize(
    ("qobj", "expected"),
    [
        (QTensor.ket(0), (0.0, 0.0, 1.0)),
        (QTensor.ket(1), (0.0, 0.0, -1.0)),
        (QTensor(np.array([[1], [1]], dtype=complex) / np.sqrt(2)), (1.0, 0.0, 0.0)),
        (QTensor(np.array([[1], [-1]], dtype=complex) / np.sqrt(2)), (-1.0, 0.0, 0.0)),
        (QTensor(np.array([[1], [1j]], dtype=complex) / np.sqrt(2)), (0.0, 1.0, 0.0)),
        (QTensor(np.array([[1], [-1j]], dtype=complex) / np.sqrt(2)), (0.0, -1.0, 0.0)),
        (QTensor(np.array([[1, -1j]], dtype=complex) / np.sqrt(2)), (0.0, 1.0, 0.0)),  # a bra
        (QTensor(np.array([[1, 0], [0, 0]], dtype=complex)), (0.0, 0.0, 1.0)),  # |0><0|
        (QTensor(np.array([[0.5, -0.5j], [0.5j, 0.5]], dtype=complex)), (0.0, 1.0, 0.0)),  # |+i><+i|
        (QTensor(np.eye(2, dtype=complex) / 2), (0.0, 0.0, 0.0)),  # maximally mixed
    ],
)
def test_qtensor_draw_bloch_vector(monkeypatch, qobj, expected):
    monkeypatch.setattr(qilisdk.utils.visualization.qtensor_renderers.plt, "show", mock_show)
    arrows = []
    monkeypatch.setattr(
        qilisdk.utils.visualization.qtensor_renderers.AXIS_TYPE,
        "quiver",
        lambda self, ox, oy, oz, x, y, z, **kwargs: arrows.append((x, y, z)),
    )
    qobj.draw()
    assert arrows == [pytest.approx(expected)]


def test_qtensor_draw_reduced_state_of_entangled_state_is_mixed(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.qtensor_renderers.plt, "show", mock_show)
    arrows = []
    monkeypatch.setattr(
        qilisdk.utils.visualization.qtensor_renderers.AXIS_TYPE,
        "quiver",
        lambda self, ox, oy, oz, x, y, z, **kwargs: arrows.append((x, y, z)),
    )
    amplitudes = np.zeros((8, 1), dtype=complex)
    amplitudes[0] = amplitudes[7] = 1 / np.sqrt(2)  # a 3-qubit GHZ state
    QTensor(amplitudes).partial_trace({0}).draw()
    assert arrows == [pytest.approx((0.0, 0.0, 0.0))]


def test_qtensor_draw_many_qubits_raises():
    qobj = QTensor.ket(0, 0, 0, 0)  # 4 qubits
    with pytest.raises(ValueError, match="Drawing is only supported for single-qubit states"):
        qobj.draw()


def test_qtensor_draw_many_qubit_density_matrix_raises():
    qobj = QTensor(np.eye(4, dtype=complex) / 4)  # 2 qubits
    with pytest.raises(ValueError, match="Drawing is only supported for single-qubit states"):
        qobj.draw()


def test_qtensor_draw_non_state_raises():
    qobj = QTensor(np.eye(2))  # Neither a state vector nor a density matrix, as its trace is 2
    with pytest.raises(ValueError, match="Drawing is only supported for state vectors"):
        qobj.draw()


def test_qtensor_make_axes_bad_type(monkeypatch):
    mock_axes = MagicMock()
    monkeypatch.setattr(
        qilisdk.utils.visualization.qtensor_renderers.plt, "subplots", lambda *args, **kwargs: (MagicMock(), mock_axes)
    )
    with pytest.raises(TypeError, match="Expected axes of type"):
        MatplotlibQTensorRenderer._make_axes(dpi=100)


def test_schedule_draw_eigenvalues(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt.Figure, "savefig", mock_save)

    # Create a simple schedule for testing
    H0 = X(1) + X(0)
    H1 = Z(1) + Z(0)
    schedule = Schedule(total_time=10, hamiltonians={"H0": H0, "H1": H1}, coefficients={}, dt=1.0)
    states = [QTensor.ket(0, 0) for _ in range(11)]
    schedule.draw_eigenvalues(intermediate_states=states, show_overlaps=True)
    schedule.draw_eigenvalues(filepath="test_schedule.png")


def test_schedule_draw_eigenvalues_with_no_state_but_overlaps_runs_with_warning(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt.Figure, "savefig", mock_save)

    # Create a simple schedule for testing
    H0 = X(1) + X(0)
    H1 = Z(1) + Z(0)
    schedule = Schedule(total_time=10, hamiltonians={"H0": H0, "H1": H1}, coefficients={})
    schedule.draw_eigenvalues(show_overlaps=True)  # Should warn but not fail


def test_schedule_draw_eigenvalues_not_hamiltonian_raises(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt.Figure, "savefig", mock_save)

    fake_h = MagicMock()
    fake_h.nqubits = 2

    # Create a schedule with a non-Hamiltonian functional
    schedule = Schedule(total_time=10, hamiltonians={"H0": fake_h}, coefficients={})
    states = [QTensor.ket(0) for _ in range(11)]
    with pytest.raises(ValueError, match="to be a Hamiltonian"):
        schedule.draw_eigenvalues(intermediate_states=states)


def test_schedule_draw_eigenvalues_calculate_overlaps(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt.Figure, "savefig", mock_save)

    # Create a simple schedule for testing
    H0 = X(1) + X(0)
    H1 = Z(1) + Z(0)
    schedule = Schedule(total_time=10, hamiltonians={"H0": H0, "H1": H1}, coefficients={}, dt=1.0)
    states = [QTensor.uniform(2) for _ in range(11)]
    renderer = MatplotlibEigenvalueRenderer(schedule=schedule, style=ScheduleStyle())
    overlaps = renderer._calculate_overlaps(
        state=states[0],
        eigenstates=[QTensor.ket(0, 0), QTensor.ket(0, 1), QTensor.ket(1, 0), QTensor.ket(1, 1)],
        eigenvalues=[[0.5], [0.5], [0.5], [0.5]],
        time_index=0,
        eigen_range=4.0,
        sig_figs=2,
    )
    assert overlaps == [(0.5, 100.0)]


def test_calculate_expectation_values_too_few_states_raises():
    H0 = X(1) + X(0)
    schedule = Schedule(total_time=10, hamiltonians={"H0": H0}, coefficients={}, dt=1.0)
    # tlist has 11 points (0..10), but only 5 states provided
    states = [QTensor.ket(0, 0) for _ in range(5)]
    renderer = MatplotlibEigenvalueRenderer(schedule=schedule, style=ScheduleStyle(), intermediate_states=states)
    with pytest.raises(ValueError, match="Length of intermediate_states must match"):
        renderer._calculate_expectation_values()


def test_calculate_expectation_values_non_hamiltonian_raises():
    fake_h = MagicMock()
    fake_h.nqubits = 1
    schedule = Schedule(total_time=10, hamiltonians={"H0": fake_h}, coefficients={}, dt=1.0)
    states = [QTensor.ket(0) for _ in range(11)]
    renderer = MatplotlibEigenvalueRenderer(schedule=schedule, style=ScheduleStyle(), intermediate_states=states)
    with pytest.raises(ValueError, match="Expected full_hamiltonian to be a Hamiltonian"):
        renderer._calculate_expectation_values()


# ---------------------------------------------------------------------------
# Schedule plot titles
# ---------------------------------------------------------------------------


@pytest.fixture
def plot_titles(monkeypatch):
    """Collect the axes title of every schedule plot rendered during the test.

    Both schedule renderers set their title in ``MatplotlibScheduleRenderer.setup_axes``,
    so spying there captures what ``Schedule.draw`` and ``Schedule.draw_eigenvalues``
    ended up titling their plot without reaching into the global pyplot state.
    """
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt, "draw", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers.plt.Figure, "savefig", mock_save)

    titles = []
    setup_axes = MatplotlibScheduleRenderer.setup_axes

    def spy(self):
        setup_axes(self)
        titles.append(self.ax.get_title())

    monkeypatch.setattr(MatplotlibScheduleRenderer, "setup_axes", spy)
    return titles


def make_schedule():
    return Schedule(total_time=10, hamiltonians={"H0": X(1) + X(0), "H1": Z(1) + Z(0)}, coefficients={}, dt=1.0)


def test_schedule_draw_is_not_titled_as_eigenvalues(plot_titles):
    # draw() used to fall through to the renderer default, which titled the coefficient
    # plot "Schedule Eigenvalues".
    make_schedule().draw()
    (title,) = plot_titles
    assert "Coefficient" in title
    assert "Eigenvalue" not in title


def test_schedule_draw_eigenvalues_is_titled_as_eigenvalues(plot_titles):
    make_schedule().draw_eigenvalues()
    (title,) = plot_titles
    assert "Eigenvalue" in title


def test_schedule_draw_and_draw_eigenvalues_have_distinct_titles(plot_titles):
    # The two plots showing the same title was the bug, independently of the wording chosen.
    schedule = make_schedule()
    schedule.draw()
    schedule.draw_eigenvalues()
    coefficient_title, eigenvalue_title = plot_titles
    assert coefficient_title != eigenvalue_title


@pytest.mark.parametrize("method", ["draw", "draw_eigenvalues"])
def test_schedule_draw_keeps_an_explicit_style_title(plot_titles, method):
    getattr(make_schedule(), method)(style=ScheduleStyle(title="My Own Title"))
    assert plot_titles == ["My Own Title"]


def test_schedule_renderer_falls_back_to_a_generic_title(plot_titles):
    # A renderer used directly, with a style carrying no title, gets the neutral default.
    MatplotlibScheduleRenderer(schedule=make_schedule(), style=ScheduleStyle()).plot()
    assert plot_titles == ["Schedule"]


@pytest.mark.parametrize(
    ("renderer_class", "title"),
    [(MatplotlibScheduleRenderer, "Schedule"), (MatplotlibEigenvalueRenderer, "Schedule Eigenvalues")],
)
def test_schedule_renderers_plot_on_the_passed_axes(renderer_class, title):
    renderer = renderer_class(schedule=make_schedule())
    own_ax = renderer.ax
    figure, ax = plt.subplots()
    figure.tight_layout = MagicMock()
    plt.figure()
    renderer.plot(ax=ax)

    assert len(ax.lines) > 0
    assert len(own_ax.lines) == 0
    assert ax.get_title() == title
    figure.tight_layout.assert_called_once()
    plt.close("all")


# ---------------------------------------------------------------------------
# Hamiltonian renderer
# ---------------------------------------------------------------------------


@pytest.fixture
def no_plot(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.hamiltonian_renderers.plt, "show", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.hamiltonian_renderers.plt, "draw", mock_show)
    monkeypatch.setattr(qilisdk.utils.visualization.hamiltonian_renderers.plt.Figure, "savefig", mock_save)
    yield
    plt.close("all")


def test_hamiltonian_style_defaults():
    style = HamiltonianStyle()
    assert style.layout == "spring"
    assert style.show_colorbar is True
    assert style.coupling_line_styles["ZZ"] == "-"
    assert isinstance(style.font, fm.FontProperties)


def test_hamiltonian_renderer_collects_terms(no_plot):
    H = 2 * X(0) - 1.5 * Z(0) + Y(1) + 0.5 * Z(0) * Z(1) + 0.25 * X(0) * X(1) + 3.0 * I(0)
    renderer = MatplotlibHamiltonianRenderer(H)
    renderer.plot()

    assert renderer._fields[0] == {"X": 2.0, "Z": -1.5}
    assert renderer._fields[1] == {"Y": 1.0}
    assert renderer._couplings[0, 1] == {"ZZ": 0.5, "XX": 0.25}
    assert renderer._multi_body == []
    assert renderer._offset == 3.0
    assert renderer._use_magnitude is False
    assert renderer.axes is renderer.ax


def test_hamiltonian_renderer_build_graph_matches_qubits():
    H = X(0) + Z(0) * Z(1) + Y(2)
    graph = MatplotlibHamiltonianRenderer(H).build_graph()
    assert graph.num_nodes() == 3
    assert sorted(graph.edge_list()) == [(0, 1)]
    assert graph[0] == {"X": 1.0}
    assert graph[2] == {"Y": 1.0}


def test_hamiltonian_renderer_isolated_qubit_and_no_field_node(no_plot):
    # q1 carries no local field, so its node is drawn as a plain disc.
    H = X(0) + Z(0) * Z(1)
    renderer = MatplotlibHamiltonianRenderer(H, style=HamiltonianStyle(layout="circular"))
    renderer.plot()
    assert renderer._fields.get(1) is None


def test_hamiltonian_renderer_multi_body_is_drawn(no_plot):
    H = Z(0) * Z(1) * Z(2) + X(0)
    renderer = MatplotlibHamiltonianRenderer(H)
    renderer.plot()
    assert renderer._multi_body == [((0, 1, 2), "ZZZ", 1.0)]
    assert renderer._line_style("ZZZ") in HamiltonianStyle().default_coupling_line_styles

    # A three-body term never reuses the line style of a two-body term drawn alongside it.
    renderer = MatplotlibHamiltonianRenderer(H + Z(0) * Z(1))
    renderer.plot()
    assert renderer._line_style("ZZZ") != renderer._line_style("ZZ")


def test_hamiltonian_renderer_multi_body_can_be_hidden(no_plot):
    H = Z(0) * Z(1) * Z(2) + X(0)
    renderer = MatplotlibHamiltonianRenderer(H, style=HamiltonianStyle(show_multi_body=False))
    renderer.plot()
    assert renderer._coupling_values() == []


def test_hamiltonian_renderer_complex_coefficients_use_magnitude(no_plot):
    H = 3j * X(0) + Z(0) * Z(1)
    renderer = MatplotlibHamiltonianRenderer(H)
    renderer.plot()
    assert renderer._use_magnitude is True
    assert renderer._fields[0] == {"X": 3.0}


def test_hamiltonian_renderer_separate_color_scales(no_plot):
    H = 5 * X(0) + 0.1 * Z(0) * Z(1)
    renderer = MatplotlibHamiltonianRenderer(H, style=HamiltonianStyle(separate_color_scales=True))
    renderer.plot()
    field_norm, coupling_norm = renderer._make_norms()
    assert field_norm is not coupling_norm
    assert coupling_norm.vmin == pytest.approx(-0.4)


def test_hamiltonian_renderer_shared_color_scale_is_symmetric_around_zero(no_plot):
    H = 2 * X(0) - 0.5 * Z(1) + Z(0) * Z(1)
    renderer = MatplotlibHamiltonianRenderer(H)
    renderer.plot()
    field_norm, coupling_norm = renderer._make_norms()
    assert field_norm is coupling_norm
    assert field_norm.vmin == pytest.approx(-2.0)
    assert field_norm.vmax == pytest.approx(2.0)


def test_hamiltonian_renderer_norm_edge_cases():
    norm_for = MatplotlibHamiltonianRenderer._norm_for
    empty = norm_for([])
    assert (empty.vmin, empty.vmax) == (-1.0, 1.0)
    flat = norm_for([2.0, 2.0])
    assert (flat.vmin, flat.vmax) == (1.5, 2.5)
    positive = norm_for([1.0, 3.0])
    assert (positive.vmin, positive.vmax) == (1.0, 3.0)


def test_hamiltonian_renderer_custom_colormap(no_plot):
    H = X(0) + Z(0) * Z(1)
    renderer = MatplotlibHamiltonianRenderer(H, style=HamiltonianStyle(colormap="viridis"))
    renderer.plot()
    assert renderer._make_colormap().name == "viridis"


def test_contrast_color():
    assert contrast_color((1.0, 1.0, 1.0, 1.0)) == "black"
    assert contrast_color((0.0, 0.0, 0.0, 1.0)) == "white"


@pytest.mark.parametrize("layout", ["spring", "circular", "shell", "spiral", "random"])
def test_hamiltonian_renderer_layouts(no_plot, layout):
    H = sum(Z(i) * Z(i + 1) for i in range(3)) + X(0)
    renderer = MatplotlibHamiltonianRenderer(H, style=HamiltonianStyle(layout=layout))
    renderer.plot()
    positions = renderer._compute_positions(renderer.build_graph())
    assert set(positions) == {0, 1, 2, 3}
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in positions.values())


def test_hamiltonian_renderer_explicit_positions(no_plot):
    H = X(0) + Z(0) * Z(1)
    style = HamiltonianStyle(positions={0: (0.0, 0.0), 1: (2.0, 0.0)})
    renderer = MatplotlibHamiltonianRenderer(H, style=style)
    renderer.plot()
    assert renderer._compute_positions(renderer.build_graph()) == {0: (0.0, 0.5), 1: (1.0, 0.5)}


def test_hamiltonian_renderer_incomplete_positions_raise():
    H = X(0) + Z(0) * Z(1)
    renderer = MatplotlibHamiltonianRenderer(H, style=HamiltonianStyle(positions={0: (0.0, 0.0)}))
    with pytest.raises(ValueError, match="missing entries for qubits"):
        renderer.plot()


def test_hamiltonian_renderer_coincident_positions_are_centred():
    normalized = MatplotlibHamiltonianRenderer._normalize_positions({0: (1.0, 1.0), 1: (1.0, 1.0)})
    assert normalized == {0: (0.5, 0.5), 1: (0.5, 0.5)}


def test_hamiltonian_renderer_single_qubit_radius(no_plot):
    H = X(0) + Z(0)
    renderer = MatplotlibHamiltonianRenderer(H)
    renderer.plot()
    assert renderer._compute_radius({0: (0.5, 0.5)}) == pytest.approx(HamiltonianStyle().node_radius)


def test_hamiltonian_renderer_radius_respects_lower_bound():
    style = HamiltonianStyle(node_radius=0.3, min_node_radius=0.2)
    renderer = MatplotlibHamiltonianRenderer(X(0) + X(1), style=style)
    assert renderer._compute_radius({0: (0.0, 0.0), 1: (0.1, 0.0)}) == pytest.approx(0.2)


def test_hamiltonian_renderer_label_position_and_angles():
    renderer = MatplotlibHamiltonianRenderer(X(0))
    straight = renderer._label_position((0.0, 0.0), (2.0, 0.0), 0.0)
    assert straight == (1.0, 0.0)
    curved = renderer._label_position((0.0, 0.0), (2.0, 0.0), 0.5)
    assert curved == (1.0, -1.0)

    trimmed_start, trimmed_end = renderer._trim((0.0, 0.0), (1.0, 0.0), 0.25)
    assert trimmed_start == pytest.approx((0.25, 0.0))
    assert trimmed_end == pytest.approx((0.75, 0.0))
    # Coincident nodes cannot be trimmed.
    assert renderer._trim((0.0, 0.0), (0.0, 0.0), 0.25) == ((0.0, 0.0), (0.0, 0.0))


def test_hamiltonian_renderer_qubit_label_avoids_edges():
    H = Z(0) * Z(1) + Z(0) * Z(2) + Z(0) * Z(1) * Z(2)
    renderer = MatplotlibHamiltonianRenderer(H)
    renderer._collect_terms()
    positions = {0: (0.0, 0.0), 1: (1.0, 0.0), 2: (0.0, 1.0)}
    # q0's edges leave to the right and upwards, so its label goes down-left.
    angle = renderer._label_angle(0, positions)
    assert -np.pi < angle < 0
    assert np.cos(angle) < 0
    # An isolated qubit keeps the default placement below the node.
    isolated = MatplotlibHamiltonianRenderer(X(0))
    isolated._collect_terms()
    assert isolated._label_angle(0, {0: (0.0, 0.0)}) == pytest.approx(-np.pi / 2)


def test_hamiltonian_renderer_alignment_helpers():
    renderer = MatplotlibHamiltonianRenderer
    assert renderer._horizontal_alignment(1.0) == "left"
    assert renderer._horizontal_alignment(-1.0) == "right"
    assert renderer._horizontal_alignment(0.0) == "center"
    assert renderer._vertical_alignment(1.0) == "bottom"
    assert renderer._vertical_alignment(-1.0) == "top"
    assert renderer._vertical_alignment(0.0) == "center"


def test_hamiltonian_renderer_unknown_coupling_type_falls_back():
    renderer = MatplotlibHamiltonianRenderer(X(0))
    assert renderer._line_style("ZZ") == HamiltonianStyle().default_coupling_line_styles[0]


def test_hamiltonian_renderer_configured_style_wins_over_cycle(no_plot):
    style = HamiltonianStyle(coupling_line_styles={"XY": (0, (1, 1))})
    renderer = MatplotlibHamiltonianRenderer(X(0) * Y(1) + Z(0) * Z(1), style=style)
    renderer.plot()
    assert renderer._line_style("XY") == (0, (1, 1))
    assert renderer._line_style("ZZ") != (0, (1, 1))


def test_hamiltonian_renderer_without_decorations(no_plot):
    style = HamiltonianStyle(
        show_colorbar=False,
        show_legend=False,
        show_field_labels=False,
        show_qubit_labels=False,
        show_coupling_labels=False,
        show_identity_offset=False,
        tight_layout=False,
        theme=dark,
    )
    H = X(0) + Z(0) * Z(1) + Z(0) * Z(1) * Z(2) + 2.0 * I(0)
    renderer = MatplotlibHamiltonianRenderer(H, style=style)
    renderer.plot()
    assert renderer.ax.get_legend() is None


def test_hamiltonian_renderer_legend_skipped_without_couplings(no_plot):
    renderer = MatplotlibHamiltonianRenderer(X(0) + Z(0))
    renderer.plot()
    assert renderer.ax.get_legend() is None


def test_hamiltonian_renderer_uses_given_axes(no_plot):
    _, ax = plt.subplots()
    renderer = MatplotlibHamiltonianRenderer(X(0) + Z(0) * Z(1), ax=ax)
    renderer.plot()
    assert renderer.axes is ax
    assert ax.get_title() == "Hamiltonian"


def test_hamiltonian_renderer_title_and_save(no_plot, tmp_path):
    renderer = MatplotlibHamiltonianRenderer(X(0) + Z(0) * Z(1), style=HamiltonianStyle(title="My H"))
    renderer.plot()
    assert renderer.ax.get_title() == "My H"
    renderer.save(str(tmp_path / "h.png"))
    renderer.show()


def test_hamiltonian_renderer_empty_hamiltonian_raises():
    empty_H = Hamiltonian()
    with pytest.raises(ValueError, match="does not act on any qubit"):
        empty_H.draw()


def test_hamiltonian_renderer_optional_edge_labels(no_plot):
    # Edge labels are off by default because the legend already maps styles to coupling types.
    assert HamiltonianStyle().show_coupling_labels is False
    H = Z(0) * Z(1) + X(0) * X(1) + Z(0) * Z(1) * Z(2)
    renderer = MatplotlibHamiltonianRenderer(H, style=HamiltonianStyle(show_coupling_labels=True))
    renderer.plot()
    assert {"ZZ", "XX", "ZZZ"} <= {text.get_text() for text in renderer.ax.texts}


def test_hamiltonian_renderer_separate_colorbar_texts_do_not_overlap(no_plot):
    H = 5 * X(0) - 3 * Z(0) + X(1) + 0.1 * Z(0) * Z(1) + 0.05 * X(0) * X(1)
    renderer = MatplotlibHamiltonianRenderer(
        H, style=HamiltonianStyle(separate_color_scales=True, title="My Hamiltonian")
    )
    renderer.plot()

    figure = renderer.ax.figure
    figure.canvas.draw()
    bars = [ax for ax in figure.axes if ax is not renderer.ax]
    assert len(bars) == 2
    # The inner bar keeps its label on the side that the neighbouring bar does not occupy.
    assert bars[0].yaxis.get_label_position() == "right"
    assert bars[1].yaxis.get_label_position() == "left"

    boxes = [
        text.get_window_extent() for bar in bars for text in bar.findobj(Text) if text.get_text() and text.get_visible()
    ]
    for first, second in itertools.combinations(boxes, 2):
        overlap = Bbox.intersection(first, second)
        # A one-pixel touch is fine, real overlap is not.
        assert overlap is None or overlap.width * overlap.height < 1.0


###############################################################################
# Style options must actually reach the artists
###############################################################################


def _relative_luminance(color) -> float:
    """WCAG relative luminance of a matplotlib colour."""
    channels = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)[:3]]
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast_ratio(first, second) -> float:
    """WCAG contrast ratio between two matplotlib colours (1 = identical, 21 = black on white)."""
    lighter, darker = sorted((_relative_luminance(first), _relative_luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


# The built-in themes share on_surface and on_background, so only this theme tells the two apart.
DARK_SURFACE_THEME = light.model_copy(update={"surface": "#2F2F2F", "on_surface": "#FFFFFF"})


@pytest.mark.parametrize("theme", [light, dark])
@pytest.mark.parametrize(
    ("foreground", "background"),
    [
        ("on_background", "background"),
        ("on_surface", "surface"),
        ("on_primary", "primary"),
        ("on_accent", "accent"),
    ],
)
def test_theme_foreground_colors_are_readable(theme, foreground, background):
    # Every on_* colour has to stand out against the surface it is drawn on.
    ratio = _contrast_ratio(getattr(theme, foreground), getattr(theme, background))
    assert ratio >= 4.5, f"{foreground} on {background} only reaches a contrast ratio of {ratio:.2f}"


@pytest.mark.parametrize("theme", [light, dark])
def test_circuit_renderer_title_is_readable_and_uses_style_font(no_plot, theme):
    renderer = MatplotlibCircuitRenderer(Circuit(2), style=CircuitStyle(title="My Circuit", theme=theme, fontsize=17))
    renderer.plot()

    title = renderer.axes.title
    assert title.get_text() == "My Circuit"
    assert title.get_fontsize() == 17
    assert same_color(title.get_color(), theme.on_background)
    assert _contrast_ratio(title.get_color(), renderer.axes.figure.get_facecolor()) >= 4.5
    # The bundled font is used instead of matplotlib's fallback.
    assert title.get_fontname() == fm.FontProperties(fname=CircuitStyle().fontfname).get_name()


def test_circuit_renderer_figure_follows_theme(no_plot):
    renderer = MatplotlibCircuitRenderer(Circuit(1), style=CircuitStyle(theme=dark))
    renderer.plot()
    assert same_color(renderer.axes.figure.get_facecolor(), dark.background)


def test_qtensor_renderer_centre_circle_color_is_used(no_plot):
    renderer = MatplotlibQTensorRenderer(QTensor.ket(0), style=QTensorStyle(centre_circle_color="red"))
    renderer.plot()
    dashed = [line for line in renderer.axes.lines if line.get_linestyle() == "--"]
    assert dashed, "the reference circle should be drawn by default"
    assert all(same_color(line.get_color(), "red") for line in dashed)


@pytest.mark.parametrize("theme", [light, dark])
def test_qtensor_renderer_follows_theme(no_plot, theme):
    renderer = MatplotlibQTensorRenderer(QTensor.ket(0), style=QTensorStyle(theme=theme))
    renderer.plot()

    assert same_color(renderer.axes.figure.get_facecolor(), theme.background)
    assert same_color(renderer.axes.title.get_color(), theme.on_background)
    # The |0>, |1>, ... reference labels have to stay visible on the canvas.
    labels = [text for text in renderer.axes.texts if text.get_text().startswith("|")]
    assert len(labels) == 6
    assert all(same_color(text.get_color(), theme.on_background) for text in labels)


def test_schedule_renderer_tick_color_overrides_theme(no_plot):
    H0 = X(1) + X(0)
    schedule = Schedule(total_time=10, hamiltonians={"H0": H0}, coefficients={})
    renderer = MatplotlibScheduleRenderer(schedule=schedule, style=ScheduleStyle(tick_color="red"))
    renderer.plot()

    ticks = renderer.ax.get_xticklabels() + renderer.ax.get_yticklabels()
    assert ticks
    assert all(same_color(tick.get_color(), "red") for tick in ticks)


@pytest.mark.parametrize("theme", [light, dark])
def test_schedule_renderer_tick_color_defaults_to_theme(no_plot, theme):
    H0 = X(1) + X(0)
    schedule = Schedule(total_time=10, hamiltonians={"H0": H0}, coefficients={})
    renderer = MatplotlibScheduleRenderer(schedule=schedule, style=ScheduleStyle(theme=theme))
    renderer.plot()

    ticks = renderer.ax.get_xticklabels() + renderer.ax.get_yticklabels()
    assert ticks
    assert all(same_color(tick.get_color(), theme.on_background) for tick in ticks)


def test_schedule_renderer_legend_text_uses_on_surface(no_plot):
    H0 = X(1) + X(0)
    schedule = Schedule(total_time=10, hamiltonians={"H0": H0}, coefficients={"H0": {(0, 10): 1.0}})
    renderer = MatplotlibScheduleRenderer(schedule=schedule, style=ScheduleStyle(theme=DARK_SURFACE_THEME))
    renderer.plot()

    legend = renderer.ax.get_legend()
    assert legend is not None
    texts = legend.get_texts()
    assert texts
    assert all(same_color(text.get_color(), DARK_SURFACE_THEME.on_surface) for text in texts)


def test_dataset_renderer_legend_text_uses_on_surface(no_plot):
    # Two channels, so the renderer draws a legend.
    series = np.column_stack([np.arange(10.0), np.arange(10.0) ** 2])
    renderer = MatplotlibDatasetRenderer(series, "1d", config=DatasetStyle(theme=DARK_SURFACE_THEME))
    renderer.plot()

    legend = renderer.ax.get_legend()
    assert legend is not None
    texts = legend.get_texts()
    assert len(texts) == 2
    assert all(same_color(text.get_color(), DARK_SURFACE_THEME.on_surface) for text in texts)


# ---------------------------------------------------------------------------
# Themes: the theme setting, and the decorations of the christmas theme
# ---------------------------------------------------------------------------


@pytest.fixture
def fake_emoji(monkeypatch):
    # A blank emoji twice as tall as it is wide, so that no emoji font is needed
    image = np.full((20, 10, 4), 255, dtype=np.uint8)
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers, "emoji_image", lambda emoji: image)


def test_style_theme_follows_the_theme_setting(monkeypatch):
    monkeypatch.setattr(get_settings(), "theme", "christmas")
    assert CircuitStyle().theme == christmas


def test_style_theme_given_wins_over_the_theme_setting(monkeypatch):
    monkeypatch.setattr(get_settings(), "theme", "christmas")
    assert CircuitStyle(theme=dark).theme == dark


def test_theme_setting_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("QILISDK_THEME", "dark")
    assert QiliSDKSettings().theme == "dark"


def test_theme_setting_rejects_an_unknown_theme():
    settings = get_settings()
    with pytest.raises(ValidationError):
        settings.theme = "xmas"


def test_emoji_fonts_are_the_colour_emoji_fonts_of_the_system(monkeypatch):
    decorations = qilisdk.utils.visualization.decorations
    monkeypatch.setattr(decorations, "findSystemFonts", lambda: ["/fonts/DejaVuSans.ttf", "/fonts/NotoColorEmoji.ttf"])
    # Past the cache, which holds the fonts of this system
    assert decorations._emoji_fonts.__wrapped__() == ("/fonts/NotoColorEmoji.ttf",)


def test_emoji_image_is_none_without_an_emoji_font(monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.decorations, "_emoji_fonts", tuple)
    # Past the cache, which may hold the emoji drawn with a real font
    assert emoji_image.__wrapped__("🦌") is None


def test_emoji_image_is_none_when_the_font_has_no_glyph_for_it(monkeypatch):
    decorations = qilisdk.utils.visualization.decorations
    monkeypatch.setattr(decorations, "_emoji_fonts", lambda: ("/fonts/NotoColorEmoji.ttf",))
    load = ImageFont.truetype
    sizes = []

    def truetype(fname, size):
        sizes.append(size)
        return load(fm.findfont("DejaVu Sans"), size)

    monkeypatch.setattr(decorations.ImageFont, "truetype", truetype)
    # A space draws nothing, as a missing glyph does in a colour emoji font
    image = emoji_image.__wrapped__(" ")

    assert image is None
    # A glyph missing at one size is missing at every size
    assert sizes == [109]


def test_emoji_image_draws_at_the_first_size_its_font_loads_at(monkeypatch):
    decorations = qilisdk.utils.visualization.decorations
    monkeypatch.setattr(decorations, "_emoji_fonts", lambda: ("/fonts/NotoColorEmoji.ttf",))
    load = ImageFont.truetype
    sizes = []

    def truetype(fname, size):
        sizes.append(size)
        # Like a bitmap font, it has no glyphs at the first size
        if size == 109:
            raise OSError
        return load(fm.findfont("DejaVu Sans"), size)

    monkeypatch.setattr(decorations.ImageFont, "truetype", truetype)
    image = emoji_image.__wrapped__("A")

    assert sizes == [109, 160]
    assert image.shape[2] == 4
    # Cropped to the glyph, so it is opaque somewhere on every edge
    assert image[0, :, 3].any()
    assert image[:, 0, 3].any()


def test_christmas_circuit_has_its_emoji_and_symbols(no_plot, fake_emoji):
    circuit = Circuit(3)
    circuit.add(CNOT(0, 1))
    renderer = MatplotlibCircuitRenderer(circuit, style=CircuitStyle(theme=christmas))
    renderer.plot()

    # One emoji before the wires, and one at the end of each
    assert len(renderer.axes.images) == 4
    texts = {text.get_text() for text in renderer.axes.texts}
    assert christmas.control_symbol in texts
    assert set(christmas.decorations) <= texts


def test_circuit_emoji_are_left_out_without_an_emoji_font(no_plot, monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.circuit_renderers, "emoji_image", lambda emoji: None)
    renderer = MatplotlibCircuitRenderer(Circuit(2), style=CircuitStyle(theme=christmas))
    renderer.plot()

    assert len(renderer.axes.images) == 0
    assert renderer._circuit_start_width == 0.0
    assert renderer._wire_end_width == 0.0


def test_circuit_start_emoji_is_centred_on_the_first_row(no_plot, fake_emoji):
    renderer = MatplotlibCircuitRenderer(deep_circuit(nqubits=3), style=CircuitStyle(theme=christmas))
    renderer.plot()

    assert len(renderer._row_widths) > 1
    # The only emoji left of the wires
    (start,) = [image for image in renderer.axes.images if image.get_extent()[1] < 0]
    _, _, bottom, top = start.get_extent()
    assert (bottom + top) / 2 == pytest.approx(renderer.style.wire_sep)
    assert start in renderer._row_artists[0]


def test_circuit_emoji_make_room_for_themselves(no_plot, fake_emoji):
    plain = MatplotlibCircuitRenderer(
        Circuit(2), style=CircuitStyle(theme=christmas.model_copy(update={"decorations": ()}))
    )
    plain.plot()
    bare = MatplotlibCircuitRenderer(Circuit(2), style=CircuitStyle(theme=light))
    bare.plot()

    plain_width = plain._drawing_size()[0]
    bare_width = bare._drawing_size()[0]
    assert plain_width == pytest.approx(bare_width + plain._circuit_start_width + plain._wire_end_width)


def test_star_nodes_clip_every_slice_to_a_star(no_plot):
    # Qubit 1 has no local field, so it is one muted slice
    renderer = MatplotlibHamiltonianRenderer(2 * X(0) - Z(0) + Z(0) * Z(1), style=HamiltonianStyle(theme=christmas))
    renderer.plot()

    stars = [patch for patch in renderer.ax.patches if isinstance(patch, Polygon)]
    slices = [patch for patch in renderer.ax.patches if isinstance(patch, Wedge)]
    assert len(stars) == 2
    assert all(len(star.get_xy()) == 11 for star in stars)
    assert len(slices) == 3
    assert all(piece.get_clip_path() is not None for piece in slices)
    assert same_color(slices[-1].get_facecolor(), christmas.surface_muted)


def test_round_nodes_are_not_clipped(no_plot):
    renderer = MatplotlibHamiltonianRenderer(Z(0) + Z(0) * Z(1), style=HamiltonianStyle(theme=light))
    renderer.plot()

    assert not any(isinstance(patch, Polygon) for patch in renderer.ax.patches)
    assert all(patch.get_clip_path() is None for patch in renderer.ax.patches if isinstance(patch, Wedge))


@pytest.mark.parametrize(("draw_center_circle", "bands"), [(True, 3), (False, 0)])
def test_bauble_hangs_from_a_string_above_the_sphere(no_plot, draw_center_circle, bands):
    style = QTensorStyle(theme=christmas, draw_center_circle=draw_center_circle)
    renderer = MatplotlibQTensorRenderer(QTensor.ket(0), style=style)
    renderer.plot()

    assert renderer.axes.get_zlim()[1] == pytest.approx(MatplotlibQTensorRenderer._STRING_TOP)
    # Besides the bands, the loop of the cap and the string
    assert len(renderer.axes.lines) == bands + 2


@pytest.mark.parametrize(("theme", "flanks"), [(christmas, list(christmas.decorations[:3]) * 2), (light, [])])
def test_title_is_flanked_by_the_theme_decorations(no_plot, theme, flanks):
    renderer = MatplotlibHamiltonianRenderer(Z(0), style=HamiltonianStyle(theme=theme))
    renderer.plot()

    assert [text.get_text() for text in renderer.ax.texts if isinstance(text, Annotation)] == flanks


def test_christmas_schedule_has_its_emoji_along_the_last_line(no_plot, monkeypatch):
    image = np.full((20, 10, 4), 255, dtype=np.uint8)
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers, "emoji_image", lambda emoji: image)
    renderer = MatplotlibScheduleRenderer(schedule=make_schedule(), style=ScheduleStyle(theme=christmas))
    renderer.plot()

    boxes = [artist for artist in renderer.ax.artists if isinstance(artist, AnnotationBbox)]
    assert len(boxes) == sum(len(stack) for stack in christmas.schedule_emoji)
    # One line per Hamiltonian, and the one joining the emoji
    assert len(renderer.ax.lines) == 3


def test_schedule_emoji_are_left_out_without_an_emoji_font(no_plot, monkeypatch):
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers, "emoji_image", lambda emoji: None)
    renderer = MatplotlibScheduleRenderer(schedule=make_schedule(), style=ScheduleStyle(theme=christmas))
    renderer.plot()

    assert len(renderer.ax.artists) == 0
    assert len(renderer.ax.lines) == 2


def test_eigenvalues_run_from_the_primary_to_the_accent_colour(no_plot):
    renderer = MatplotlibEigenvalueRenderer(schedule=make_schedule(), style=ScheduleStyle(theme=light), levels=4)
    renderer.plot()

    eigenvalue_lines = [line for line in renderer.ax.lines if line.get_linestyle() == "--"]
    assert len(eigenvalue_lines) == 4
    assert same_color(eigenvalue_lines[0].get_color(), light.primary)
    assert same_color(eigenvalue_lines[-1].get_color(), light.accent)


def test_state_expectation_value_is_drawn_in_the_theme_foreground(no_plot):
    states = [QTensor.ket(0, 0)] * len(make_schedule().tlist)
    renderer = MatplotlibEigenvalueRenderer(
        schedule=make_schedule(), style=ScheduleStyle(theme=dark), intermediate_states=states, show_overlaps=False
    )
    renderer.plot()

    (expectation,) = [line for line in renderer.ax.lines if line.get_linestyle() == "-"]
    assert same_color(expectation.get_color(), dark.on_background)


def test_christmas_eigenvalues_have_the_schedule_emoji_along_the_lowest(no_plot, monkeypatch):
    image = np.full((20, 10, 4), 255, dtype=np.uint8)
    monkeypatch.setattr(qilisdk.utils.visualization.schedule_renderers, "emoji_image", lambda emoji: image)
    renderer = MatplotlibEigenvalueRenderer(schedule=make_schedule(), style=ScheduleStyle(theme=christmas), levels=2)
    renderer.plot()

    boxes = [artist for artist in renderer.ax.artists if isinstance(artist, AnnotationBbox)]
    assert len(boxes) == sum(len(stack) for stack in christmas.schedule_emoji)
    lowest = renderer.ax.lines[0].get_ydata()
    assert all(box.xy[1] == pytest.approx(np.interp(box.xy[0], make_schedule().tlist, lowest)) for box in boxes)


def test_schedule_draw_eigenvalues_labels_its_y_axis_as_eigenvalues(monkeypatch):
    ylabels = []
    monkeypatch.setattr(MatplotlibEigenvalueRenderer, "plot", lambda self: ylabels.append(self.style.ylabel))
    monkeypatch.setattr(MatplotlibEigenvalueRenderer, "show", lambda self: None)
    make_schedule().draw_eigenvalues()
    assert ylabels == ["eigenvalue"]


@pytest.mark.parametrize("theme", [light, dark, christmas])
def test_schedule_and_dataset_frames_follow_the_theme(no_plot, theme):
    schedule = MatplotlibScheduleRenderer(schedule=make_schedule(), style=ScheduleStyle(theme=theme))
    schedule.plot()
    dataset = MatplotlibDatasetRenderer(np.linspace(0, 1, 10), "1d", config=DatasetStyle(theme=theme))
    dataset.plot()

    for ax in (schedule.ax, dataset.ax):
        assert all(same_color(spine.get_edgecolor(), theme.border) for spine in ax.spines.values())


@pytest.mark.parametrize("theme", [light, dark, christmas])
def test_grid_and_3d_panes_follow_the_theme(no_plot, theme):
    schedule = MatplotlibScheduleRenderer(schedule=make_schedule(), style=ScheduleStyle(theme=theme))
    schedule.plot()
    dataset = MatplotlibDatasetRenderer(
        np.random.default_rng(0).random((10, 3)), "3d", config=DatasetStyle(theme=theme)
    )

    assert all(same_color(line.get_color(), theme.surface) for line in schedule.ax.get_xgridlines())
    assert same_color(dataset.ax.xaxis.pane.get_facecolor(), theme.surface_muted)


def test_controlled_gate_label_is_coloured_for_the_accent(no_plot):
    circuit = Circuit(2)
    circuit.add(XGate(0))
    circuit.add(Controlled(1, basic_gate=YGate(0)))
    theme = dark.model_copy(update={"on_primary": "#111111", "on_accent": "#eeeeee"})
    renderer = MatplotlibCircuitRenderer(circuit, style=CircuitStyle(theme=theme))
    renderer.plot()

    colors = {text.get_text(): text.get_color() for text in renderer.axes.texts}
    assert same_color(colors["X"], theme.on_primary)
    assert same_color(colors["Y"], theme.on_accent)


def test_star_labels_sit_clear_of_the_star_and_field_labels_inside_it(no_plot):
    # Three slices, one of them centred on an inner corner of the star
    renderer = MatplotlibHamiltonianRenderer(X(0) + 2 * Y(0) - Z(0), style=HamiltonianStyle(theme=christmas))
    renderer.plot()

    (star,) = [patch for patch in renderer.ax.patches if isinstance(patch, Polygon)]
    outline = Path(star.get_xy())
    centre = star.get_xy()[:10].mean(axis=0)
    reach = np.hypot(*(star.get_xy()[0] - centre))
    texts = {text.get_text(): np.array(text.get_position()) for text in renderer.ax.texts}

    assert all(outline.contains_point(texts[label]) for label in ("X", "Y", "Z"))
    assert np.hypot(*(texts["q0"] - centre)) > reach


@pytest.mark.parametrize(
    ("theme", "sphere_color", "line_color"),
    [(light, light.primary, light.accent), (dark, dark.bloch_color, dark.bloch_line_color)],
)
def test_plain_bloch_sphere_follows_the_theme(no_plot, theme, sphere_color, line_color):
    renderer = MatplotlibQTensorRenderer(QTensor.ket(0), style=QTensorStyle(theme=theme))
    renderer.plot()

    (arrow,) = [collection for collection in renderer.axes.collections if isinstance(collection, Line3DCollection)]
    assert same_color(arrow.get_color()[0], line_color)
    assert all(same_color(line.get_color(), line_color) for line in renderer.axes.lines)
    # Unshaded, so every face is the same colour
    (sphere,) = [collection for collection in renderer.axes.collections if isinstance(collection, Poly3DCollection)]
    assert all(same_color(face, (*to_rgb(sphere_color), theme.bloch_alpha)) for face in sphere.get_facecolor())


@pytest.mark.parametrize(("own_axes", "computed_zorder"), [(True, False), (False, True)])
def test_bauble_changes_the_depth_sorting_of_its_own_axes_only(no_plot, own_axes, computed_zorder):
    ax = None if own_axes else plt.figure().add_subplot(projection="3d")
    renderer = MatplotlibQTensorRenderer(QTensor.ket(0), ax, style=QTensorStyle(theme=christmas))
    renderer.plot()

    assert renderer.axes.computed_zorder is computed_zorder


def test_bauble_zero_label_follows_the_reference_point_distance(no_plot):
    style = QTensorStyle(theme=christmas, reference_point_distance=1.5)
    renderer = MatplotlibQTensorRenderer(QTensor.ket(0), style=style)
    renderer.plot()

    # Past the decorations of the title, which are not placed in 3D
    positions = {
        text.get_text(): text.get_position_3d() for text in renderer.axes.texts if not isinstance(text, Annotation)
    }
    assert positions["|0⟩"][2] == pytest.approx(1.5)


def test_title_decorations_are_replaced_when_the_title_is_decorated_again(no_plot):
    ax = plt.figure().add_subplot()
    title = ax.set_title("A title")
    decorate_title(ax, title, christmas)
    decorate_title(ax, title, christmas)
    assert len(ax.texts) == 6

    # and a theme without decorations takes them away
    decorate_title(ax, title, light)
    assert len(ax.texts) == 0


# ---------------------------------------------------------------------------
# Noise model error budget
# ---------------------------------------------------------------------------


def test_noise_model_renderer_stacks_largest_on_top_with_shares_in_legend():
    renderer = MatplotlibNoiseModelRenderer(0.8, {"small": 0.05, "large": 0.15})
    renderer.plot()
    bars = [patch for patch in renderer.ax.patches if isinstance(patch, Rectangle)]
    assert [bar.get_y() for bar in bars] == pytest.approx([0.05, 0.0])
    assert [bar.get_height() for bar in bars] == pytest.approx([0.15, 0.05])
    assert [text.get_text() for text in renderer.ax.texts] == ["75.0%", "25.0%"]
    assert renderer.ax.get_ylim() == pytest.approx((0.0, 0.2))
    assert renderer.ax.figure.get_layout_engine() is not None
    legend = renderer.ax.get_legend()
    assert [text.get_text() for text in legend.get_texts()] == ["large · 75.0%", "small · 25.0%"]
    assert not legend.get_title().get_text()
    assert same_color(bars[0].get_facecolor(), renderer.style.theme.primary)
    assert same_color(bars[1].get_facecolor(), renderer.style.theme.accent)
    plt.close("all")


def test_noise_model_renderer_merges_beyond_max_segments_and_drops_non_lowering(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        qilisdk.utils.visualization.noise_model_renderers.logger, "warning", lambda *args: warnings.append(args)
    )
    contributions = {"a": 0.4, "b": 0.3, "c": 0.2, "d": 0.1, "e": -0.01}
    renderer = MatplotlibNoiseModelRenderer(
        0.5, contributions, style=NoiseModelStyle(max_segments=3, colormap="viridis")
    )
    renderer.plot()
    labels = [text.get_text() for text in renderer.ax.get_legend().get_texts()]
    assert labels == ["a · 40.0%", "b · 30.0%", "other (2 elements) · 30.0%"]
    bars = [patch for patch in renderer.ax.patches if isinstance(patch, Rectangle)]
    assert same_color(bars[-1].get_facecolor(), renderer.style.theme.border)
    assert "e" in warnings[0][1]
    plt.close("all")


def test_noise_model_renderer_without_segments_writes_a_note():
    renderer = MatplotlibNoiseModelRenderer(1.0, {"a": 0.0}, style=NoiseModelStyle(theme=christmas))
    renderer.plot()
    assert not [patch for patch in renderer.ax.patches if isinstance(patch, Rectangle)]
    assert any("No element lowers the fidelity" in text.get_text() for text in renderer.ax.texts)
    plt.close("all")


def test_noise_model_renderer_without_legend_on_given_axes(monkeypatch):
    saved = []
    monkeypatch.setattr(plt.Figure, "savefig", lambda self, *args, **kwargs: saved.append(args))
    _, ax = plt.subplots()
    renderer = MatplotlibNoiseModelRenderer(
        0.9, {"a": 0.1}, ax=ax, style=NoiseModelStyle(show_legend=False, tight_layout=False)
    )
    renderer.plot()
    renderer.save("budget.png")
    assert renderer.ax is ax
    assert ax.get_legend() is None
    assert saved == [("budget.png",)]
    plt.close("all")


@pytest.mark.parametrize("subtitle", [None, "line one\nline two"])
def test_noise_model_renderer_on_given_axes_keeps_title_and_legend_on_them(subtitle):
    figure, ax = plt.subplots()
    renderer = MatplotlibNoiseModelRenderer(0.9, {"a": 0.1}, ax=ax, subtitle=subtitle)
    renderer.plot()
    figure.canvas.draw()
    (title,) = [text for text in ax.texts if text.get_text() == "Noise Model Error Budget"]
    assert title.get_window_extent().y0 > ax.get_window_extent().y1
    subtitles = [text for text in ax.texts if text.get_text() == subtitle]
    assert len(subtitles) == (subtitle is not None)
    if subtitles:
        assert subtitles[0].get_window_extent().y0 > ax.get_window_extent().y1
        assert subtitles[0].get_window_extent().y1 < title.get_window_extent().y0
    assert [text.get_text() for text in ax.get_legend().get_texts()] == ["a · 100.0%"]
    assert not figure.legends
    plt.close("all")


def test_noise_model_renderer_skips_colormap_stops_matching_the_background():
    renderer = MatplotlibNoiseModelRenderer(0.5, {"a": 0.3, "b": 0.2, "c": 0.1}, style=NoiseModelStyle(theme=christmas))
    renderer.plot()
    bars = [patch for patch in renderer.ax.patches if isinstance(patch, Rectangle)]
    assert same_color(bars[0].get_facecolor(), christmas.colormap[0])
    assert same_color(bars[-1].get_facecolor(), christmas.colormap[2])
    plt.close("all")


@pytest.mark.parametrize("size", [(8, 5), (12, 3.5)])
@pytest.mark.parametrize(
    "subtitle", [None, "Fidelity regained by removing each noise source\nAveraged over 5 circuits"]
)
@pytest.mark.parametrize("contributions", [{"a": 0.3, "b": 0.1}, {"a": 0.0}])
def test_noise_model_renderer_keeps_titles_clear_of_bar_and_on_the_figure(size, subtitle, contributions):
    renderer = MatplotlibNoiseModelRenderer(0.5, contributions, subtitle=subtitle)
    renderer.plot()
    figure = renderer.ax.figure
    figure.set_size_inches(*size)
    figure.canvas.draw()
    titles = [artist.get_window_extent() for artist in figure.artists if isinstance(artist, Annotation)]
    assert len(titles) == 1 + (subtitle is not None)
    spacing = renderer.style.subtitle_spacing * figure.dpi / 72
    assert titles[-1].y0 - renderer.ax.get_window_extent().y1 == pytest.approx(spacing, abs=1.0)
    assert titles[0].y0 >= titles[-1].y0
    assert figure.bbox.y1 - titles[0].y1 == pytest.approx(renderer.style.padding * figure.dpi, abs=1.0)
    plt.close("all")


def test_noise_model_renderer_keeps_title_centred_when_saving_crops_the_figure(monkeypatch, tmp_path):
    renderer = MatplotlibNoiseModelRenderer(0.5, {"a": 0.3, "b": 0.1})
    renderer.plot()
    centres = []
    original_draw = Annotation.draw

    def recording_draw(self, canvas_renderer):
        original_draw(self, canvas_renderer)
        if self is renderer._title:
            title, bar = self.get_window_extent(), renderer.ax.get_window_extent()
            centres.append((title.x0 + title.x1) / 2 - bar.x0)

    monkeypatch.setattr(Annotation, "draw", recording_draw)
    renderer.ax.figure.canvas.draw()
    renderer.save(str(tmp_path / "budget.png"))
    # The last draw is of the cropped figure
    assert len(centres) > 1
    assert centres[-1] == pytest.approx(centres[0], abs=1.0)
    plt.close("all")


def test_noise_model_renderer_accepts_labels_spanning_lines():
    renderer = MatplotlibNoiseModelRenderer(0.5, {"Custom(a\nb) on CNOT": 0.3})
    renderer.plot()
    assert [text.get_text() for text in renderer.ax.get_legend().get_texts()] == ["Custom on CNOT · 100.0%"]
    plt.close("all")


def test_noise_model_renderer_puts_parameters_on_a_second_legend_line():
    contributions = {"PauliChannel(pX=0.02, pY=0) on CNOT qubits 1": 0.3, "Custom() on qubits 0": 0.1, "plain": 0.1}
    renderer = MatplotlibNoiseModelRenderer(0.5, contributions)
    renderer.plot()
    figure = renderer.ax.figure
    figure.canvas.draw()
    legend = renderer.ax.get_legend()
    labels = legend.get_texts()
    assert [text.get_text() for text in labels] == [
        "PauliChannel on CNOT qubits 1 · 60.0%",
        "Custom on qubits 0 · 20.0%",
        "plain · 20.0%",
    ]
    details = [
        text
        for text in legend.findobj(Text)
        if text.get_text() not in {label.get_text() for label in labels} and text.get_text()
    ]
    assert [text.get_text() for text in details] == ["pX=0.02, pY=0"]
    assert details[0].get_window_extent().y1 <= labels[0].get_window_extent().y0
    assert details[0].get_fontsize() == renderer.style.legend_details_fontsize
    assert legend.get_window_extent().x1 <= figure.bbox.x1
    plt.close("all")


@pytest.mark.parametrize("size", [(8, 5), (14, 4), (6, 8)])
def test_noise_model_renderer_attaches_legend_to_bar_and_centres_them(size):
    renderer = MatplotlibNoiseModelRenderer(0.5, {"PauliChannel(pX=0.1) on CNOT": 0.3, "b": 0.1}, subtitle="sub")
    renderer.plot()
    figure = renderer.ax.figure
    figure.set_size_inches(*size)
    figure.canvas.draw()
    bar = renderer.ax.get_window_extent()
    axis = renderer.ax.yaxis.get_tightbbox(figure.canvas.get_renderer())
    legend = renderer.ax.get_legend().get_window_extent()
    style = renderer.style
    assert bar.width == pytest.approx(style.bar_width * figure.dpi)
    assert legend.x0 - bar.x1 == pytest.approx(style.legend_padding * style.legend_fontsize * figure.dpi / 72, abs=1.0)
    assert axis.x0 - figure.bbox.x0 == pytest.approx(figure.bbox.x1 - legend.x1, abs=1.0)
    margin = style.padding * figure.dpi
    assert axis.x0 >= margin - 1
    assert bar.y0 >= margin - 1
    plt.close("all")
