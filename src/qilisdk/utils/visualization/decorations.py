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

from functools import cache
from pathlib import Path
from typing import Final

import numpy as np
from loguru import logger
from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties, findSystemFonts
from matplotlib.text import Text
from PIL import Image, ImageDraw, ImageFont

from qilisdk.utils.visualization.themes import Theme

# Colour emoji fonts of Linux, macOS and Windows, and the sizes (px) they can be drawn at
_EMOJI_FONTS: Final = ("notocoloremoji.ttf", "apple color emoji.ttc", "seguiemj.ttf")
_EMOJI_SIZES: Final = (109, 160)
# Tags the decorations flanking a title, so that drawing the title again replaces them
_TITLE_DECORATION_GID: Final = "qilisdk-title-decoration"


@cache
def _emoji_fonts() -> tuple[str, ...]:
    """
    Find the system's colour emoji fonts, once, as searching every installed font is slow.

    Returns:
        The paths of the colour emoji fonts installed.
    """
    return tuple(fname for fname in findSystemFonts() if Path(fname).name.lower() in _EMOJI_FONTS)


@cache
def emoji_image(emoji: str) -> np.ndarray | None:
    """
    Draw an emoji in the system's colour emoji font, which matplotlib cannot draw as text.

    Args:
        emoji: The emoji to draw.

    Returns:
        The emoji as a cropped RGBA image, or None if no colour emoji font of the system can draw it.
    """
    for fname in _emoji_fonts():
        for size in _EMOJI_SIZES:
            # A bitmap font has no glyphs at most sizes, and fails to load at them
            try:
                font = ImageFont.truetype(fname, size)
            except OSError:
                continue
            image = Image.new("RGBA", (2 * size, 2 * size))
            ImageDraw.Draw(image).text((0, 0), emoji, font=font, embedded_color=True)
            # Nothing drawn means the font has no glyph for it, at any size
            bbox = image.getbbox()
            if bbox is None:
                break
            return np.asarray(image.crop(bbox))
    logger.warning("[Visualization] No colour emoji font can draw {}, so the plot is drawn without it.", emoji)
    return None


def decorate_title(ax: Axes, title: Text, theme: Theme) -> None:
    """
    Flank a plot's title with a few of the theme's decorations, in turn primary and accent coloured.

    Any decorations drawn for an earlier title of the axes are removed first.

    Args:
        ax: The axes the title is drawn on.
        title: The title.
        theme: The theme whose decorations to draw. A theme without any leaves the title as it is.
    """
    for text in [text for text in ax.texts if text.get_gid() == _TITLE_DECORATION_GID]:
        text.remove()
    colors = (theme.primary, theme.accent)
    font = FontProperties(family="DejaVu Sans", size=title.get_fontsize())
    for side, (x, align) in enumerate(((0.0, "right"), (1.0, "left"))):
        # Each placed against the last, so they follow the title wherever it is drawn
        anchor = title
        for i, symbol in enumerate(theme.decorations[:3]):
            anchor = ax.annotate(
                symbol,
                xy=(x, 0.5),
                xycoords=anchor,
                xytext=((1 if side else -1) * 6, 0),
                textcoords="offset points",
                ha=align,
                va="center",
                fontproperties=font,
                color=colors[i % len(colors)],
                gid=_TITLE_DECORATION_GID,
            )
