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
from matplotlib.font_manager import findSystemFonts
from PIL import Image, ImageDraw, ImageFont

# Colour emoji fonts of Linux, macOS and Windows, and the sizes (px) they can be drawn at
_EMOJI_FONTS: Final = ("notocoloremoji.ttf", "apple color emoji.ttc", "seguiemj.ttf")
_EMOJI_SIZES: Final = (109, 160)


@cache
def emoji_image(emoji: str) -> np.ndarray | None:
    """
    Draw an emoji in the system's colour emoji font, which matplotlib cannot draw as text.

    Args:
        emoji: The emoji to draw.

    Returns:
        The emoji as a cropped RGBA image, or None if the system has no colour emoji font.
    """
    for fname in findSystemFonts():
        if Path(fname).name.lower() not in _EMOJI_FONTS:
            continue
        for size in _EMOJI_SIZES:
            try:
                font = ImageFont.truetype(fname, size)
            except OSError:  # A bitmap font that has no glyphs of this size
                continue
            image = Image.new("RGBA", (2 * size, 2 * size))
            ImageDraw.Draw(image).text((0, 0), emoji, font=font, embedded_color=True)
            return np.asarray(image.crop(image.getbbox()))
    logger.warning("[Visualization] No colour emoji font found, so the plot is drawn without {}.", emoji)
    return None
