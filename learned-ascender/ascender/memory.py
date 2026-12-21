"""Per-level map memory for the learned policy.

The policy only sees a 21x79 window of the current dungeon level, and while the
player stands on a stairs cell that cell shows the player glyph instead of the
stairs. This remembers what each level looked like, keyed by dungeon/level
number, so the encoder can condition on explored terrain, stairs and items that
are no longer on screen.

It is observation bookkeeping, not a gameplay rule: it stores the glyphs that
were seen and a visited mask, and the model decides what they mean. NumPy only,
because both the trainer and the arena inference path use it.
"""

from __future__ import annotations

import numpy as np

MAP_ROWS, MAP_COLS = 21, 79
# Stable indices into NLE's blstats (same values as nethackers.arena.progress).
BL_X, BL_Y = 0, 1
BL_DUNGEON_NUMBER, BL_LEVEL_NUMBER = 23, 24


def view_offset(player_y: int, player_x: int) -> tuple[int, int]:
    """Top-left level coordinate of the 21x79 view.

    Once the player is inside the screen the view is the whole level, which was
    verified against NLE on Dlvl:1 (the player glyph sits exactly at blstats
    x/y). A scrolled view is assumed to be centred. NetHack levels are at most
    80x21, so the error at the edges of a large level is at most one column.
    """
    if 0 <= player_y < MAP_ROWS and 0 <= player_x < MAP_COLS:
        return 0, 0
    return player_y - MAP_ROWS // 2, player_x - MAP_COLS // 2


class LevelMemory:
    """One dungeon level's remembered glyphs and visited mask."""

    def __init__(self) -> None:
        self.glyph = np.zeros((MAP_ROWS, MAP_COLS), dtype=np.int16)
        self.visited = np.zeros((MAP_ROWS, MAP_COLS), dtype=bool)

    def observe(
        self,
        view: np.ndarray,
        offset_y: int,
        offset_x: int,
        player_y: int,
        player_x: int,
    ) -> None:
        """Merge one 21x79 view into the level at the given offset."""
        y0, y1 = max(0, -offset_y), min(MAP_ROWS, MAP_ROWS - offset_y)
        x0, x1 = max(0, -offset_x), min(MAP_COLS, MAP_COLS - offset_x)
        if y1 <= y0 or x1 <= x0:
            return
        top, left = y0 + offset_y, x0 + offset_x
        block = view[y0:y1, x0:x1]
        height, width = block.shape

        player_inside = 0 <= player_y < MAP_ROWS and 0 <= player_x < MAP_COLS
        remembered = self.glyph[player_y, player_x] if player_inside else 0
        self.glyph[top : top + height, left : left + width] = block
        self.visited[top : top + height, left : left + width] = True
        if player_inside:
            # The player glyph must not erase what was there (e.g. stairs).
            self.glyph[player_y, player_x] = remembered

    def crop(
        self, player_y: int, player_x: int, size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        top = min(max(player_y - size // 2, 0), max(MAP_ROWS - size, 0))
        left = min(max(player_x - size // 2, 0), max(MAP_COLS - size, 0))
        return (
            self.glyph[top : top + size, left : left + size].copy(),
            self.visited[top : top + size, left : left + size].copy(),
        )


class MapMemory:
    """All levels seen in one episode."""

    def __init__(self, crop: int = 21) -> None:
        self.crop_size = crop
        self.levels: dict[tuple[int, int], LevelMemory] = {}

    def reset(self) -> None:
        self.levels.clear()

    def update(self, glyphs: np.ndarray, blstats: np.ndarray) -> None:
        key = (int(blstats[BL_DUNGEON_NUMBER]), int(blstats[BL_LEVEL_NUMBER]))
        level = self.levels.get(key)
        if level is None:
            level = LevelMemory()
            self.levels[key] = level
        player_y, player_x = int(blstats[BL_Y]), int(blstats[BL_X])
        offset_y, offset_x = view_offset(player_y, player_x)
        level.observe(np.asarray(glyphs), offset_y, offset_x, player_y, player_x)

    def crop(self, blstats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        key = (int(blstats[BL_DUNGEON_NUMBER]), int(blstats[BL_LEVEL_NUMBER]))
        level = self.levels.get(key)
        if level is None:
            return (
                np.zeros((self.crop_size, self.crop_size), dtype=np.int16),
                np.zeros((self.crop_size, self.crop_size), dtype=bool),
            )
        return level.crop(int(blstats[BL_Y]), int(blstats[BL_X]), self.crop_size)
