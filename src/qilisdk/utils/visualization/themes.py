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

from typing import Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from qilisdk.settings import ThemeName

WHITE: Final[str] = "#FFFFFF"
BLACK: Final[str] = "#000000"

# Neutral ramp (light → dark)
NEUTRAL_050: Final[str] = "#F0F0F0"
NEUTRAL_100: Final[str] = "#DCDCDC"
NEUTRAL_200: Final[str] = "#CACACA"
NEUTRAL_500: Final[str] = "#8A8A8A"
NEUTRAL_700: Final[str] = "#404040"
NEUTRAL_800: Final[str] = "#2F2F2F"
NEUTRAL_900: Final[str] = "#1F1F1F"

# Brand colours
VIOLET: Final[str] = "#5E56A1"
SOFT_VIOLET: Final[str] = "#9A91F0"
MAGENTA: Final[str] = "#AC115F"
SOFT_MAGENTA: Final[str] = "#E85A9E"

# Festive colours
HOLLY_RED: Final[str] = "#C0392B"
PINE_GREEN: Final[str] = "#1E7B45"
SNOW: Final[str] = "#FFFAFA"
DARK_PINE: Final[str] = "#0B3D20"
GOLD: Final[str] = "#D4AF37"


class Theme(BaseModel):
    """Colour Theme."""

    model_config = ConfigDict(frozen=True)

    background: str = Field(description="Canvas background.")
    on_background: str = Field(description="Default text/line color on background.")
    surface: str = Field(description="Raised surface/panel fill, and grid lines.")
    on_surface: str = Field(description="Text/line color on surface.")
    surface_muted: str = Field(description="Muted fill on background, such as the panes of a 3D plot.")
    border: str = Field(description="Neutral stroke/border color.")
    primary: str = Field(description="Primary/brand fill.")
    on_primary: str = Field(description="Text/icons over primary.")
    accent: str = Field(description="Accent/highlight color.")
    on_accent: str = Field(description="Text/icons over accent.")
    decorations: tuple[str, ...] = Field(
        default=(), description="Symbols scattered around the edge of a drawing, in turn primary and accent coloured."
    )
    control_symbol: str | None = Field(
        default=None, description="Symbol drawn for the controls of a controlled gate. None draws a filled dot."
    )
    node_shape: Literal["circle", "star"] = Field(default="circle", description="Shape of the qubits of a Hamiltonian.")
    bloch_shape: Literal["sphere", "bauble"] = Field(
        default="sphere",
        description="Shape of the Bloch sphere: a plain translucent sphere, or a shiny bauble hanging from a gold cap.",
    )
    bloch_color: str | None = Field(default=None, description="Color of a Bloch sphere. None uses the primary.")
    bloch_line_color: str | None = Field(
        default=None,
        description="Color of the arrow and the circle around the middle of a plain Bloch sphere. None uses the accent.",
    )
    bloch_alpha: float = Field(default=0.1, description="Opacity of the surface of a plain Bloch sphere.")
    circuit_start_emoji: str | None = Field(
        default=None, description="Emoji drawn once before the wire labels of a circuit. None draws nothing."
    )
    wire_end_emoji: str | None = Field(
        default=None,
        description="Emoji drawn at the end of every wire of a circuit, joined to it by a line. None draws nothing.",
    )
    schedule_emoji: tuple[tuple[str, ...], ...] = Field(
        default=(),
        description=(
            "Stacks of emoji drawn in a row along the last line of a schedule, or the lowest eigenvalue of a plot of "
            "its eigenvalues, joined by a line. Each stack is listed from the bottom up, each emoji sitting halfway up "
            "the one below it, and the row is led by the last stack."
        ),
    )
    coefficient_midpoint: str | None = Field(
        default=None,
        description="Color of a coefficient of zero in a Hamiltonian, between primary and accent. None uses the surface.",
    )
    colormap: tuple[str, ...] = Field(
        default=(),
        description=(
            "Colours, from lowest to highest, of the colormap of data drawn as a colour map, such as a 2D experiment "
            "sweep. Empty uses viridis."
        ),
    )


light = Theme(
    background=WHITE,
    on_background=BLACK,
    surface=NEUTRAL_100,
    on_surface=BLACK,
    surface_muted=NEUTRAL_050,
    border=NEUTRAL_200,
    primary=VIOLET,
    on_primary=WHITE,
    accent=MAGENTA,
    on_accent=WHITE,
)

dark = Theme(
    background=NEUTRAL_900,
    on_background=WHITE,
    surface=NEUTRAL_700,
    on_surface=WHITE,
    surface_muted=NEUTRAL_800,
    border=NEUTRAL_500,
    # Lighter than those of the light theme, which have too little contrast against dark grey
    primary=SOFT_MAGENTA,
    on_primary=BLACK,
    accent=SOFT_VIOLET,
    on_accent=BLACK,
    coefficient_midpoint=NEUTRAL_500,
    # A violet sphere with a magenta arrow, as in the light theme
    bloch_color=SOFT_VIOLET,
    bloch_line_color=SOFT_MAGENTA,
    bloch_alpha=0.15,
)

christmas = Theme(
    background=SNOW,
    on_background=PINE_GREEN,
    surface=NEUTRAL_100,
    on_surface=PINE_GREEN,
    surface_muted=NEUTRAL_050,
    border=PINE_GREEN,
    primary=HOLLY_RED,
    on_primary=WHITE,
    accent=PINE_GREEN,
    on_accent=WHITE,
    decorations=("❄", "☃", "★", "❅", "☃", "❆"),
    control_symbol="❆",
    node_shape="star",
    bloch_shape="bauble",
    circuit_start_emoji="🎅",
    wire_end_emoji="🦌",
    schedule_emoji=(("🛷", "🎅"), ("🦌",), ("🦌",), ("🦌",)),
    # Rising in lightness, so that it reads in order like viridis does
    colormap=(DARK_PINE, HOLLY_RED, GOLD, SNOW),
)

# The themes that the `theme` setting can name, looked up by name so that each one it names must be defined here
THEMES: Final[dict[ThemeName, Theme]] = {name: globals()[name] for name in get_args(ThemeName)}
