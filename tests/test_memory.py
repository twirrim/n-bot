import numpy as np
from ascender.memory import MAP_COLS, MAP_ROWS, LevelMemory, MapMemory, view_offset


def blstats(x=10, y=10, dungeon=0, level=1) -> np.ndarray:
    stats = np.zeros(27, dtype=np.int64)
    stats[0], stats[1] = x, y
    stats[23], stats[24] = dungeon, level
    return stats


def view(fill: int = 0) -> np.ndarray:
    return np.full((MAP_ROWS, MAP_COLS), fill, dtype=np.int16)


def test_view_offset_assumes_unscrolled_while_player_is_visible():
    assert view_offset(10, 20) == (0, 0)
    assert view_offset(0, 0) == (0, 0)
    assert view_offset(30, 100) == (30 - MAP_ROWS // 2, 100 - MAP_COLS // 2)


def test_observation_is_stored_at_level_coordinates():
    memory = MapMemory()
    glyphs = view(0)
    glyphs[3, 4] = 1234
    memory.update(glyphs, blstats(x=20, y=10))
    level = memory.levels[(0, 1)]
    assert level.glyph[3, 4] == 1234
    assert level.visited[3, 4]
    assert level.visited.all()  # the unscrolled view covers the whole canvas


def test_player_cell_keeps_the_remembered_glyph():
    memory = MapMemory()
    first = view(0)
    first[6, 7] = 999  # stairs seen while standing somewhere else
    memory.update(first, blstats(x=20, y=20))
    assert memory.levels[(0, 1)].glyph[6, 7] == 999
    second = view(500)  # now the player stands on the stairs; its cell shows '@'
    memory.update(second, blstats(x=7, y=6))
    level = memory.levels[(0, 1)]
    assert level.glyph[6, 7] == 999
    assert level.visited[6, 7]
    # Neighbouring cells do take the new view.
    assert level.glyph[6, 8] == 500


def test_levels_are_independent_and_restored_on_return():
    memory = MapMemory()
    one = view(0)
    one[2, 2] = 11
    two = view(0)
    two[2, 2] = 22
    memory.update(one, blstats(dungeon=0, level=1))
    memory.update(two, blstats(dungeon=0, level=2))
    assert memory.crop(blstats(dungeon=0, level=1))[0].max() == 11 or (
        memory.levels[(0, 1)].glyph[2, 2] == 11
    )
    assert memory.levels[(0, 2)].glyph[2, 2] == 22
    assert (0, 1) in memory.levels and (0, 2) in memory.levels


def test_crop_is_clamped_to_map_edges():
    level = LevelMemory()
    level.glyph[:] = np.arange(MAP_COLS, dtype=np.int16)[None, :]
    left, _ = level.crop(player_y=10, player_x=0, size=21)
    middle, _ = level.crop(player_y=10, player_x=39, size=21)
    right, _ = level.crop(player_y=10, player_x=78, size=21)
    assert left.shape == middle.shape == right.shape == (21, 21)
    assert left[0, 0] == 0
    assert middle[0, 0] == 39 - 10
    assert right[0, -1] == MAP_COLS - 1


def test_missing_level_returns_zeros():
    memory = MapMemory()
    glyphs, visited = memory.crop(blstats(dungeon=1, level=3))
    assert glyphs.shape == (21, 21)
    assert not visited.any()
    assert not glyphs.any()


def test_reset_clears_every_level():
    memory = MapMemory()
    memory.update(view(7), blstats())
    assert memory.levels
    memory.reset()
    assert memory.levels == {}


def test_vectorised_overlay_matches_naive_loop():
    rng = np.random.default_rng(0)
    for offset_y, offset_x in [(0, 0), (5, 7), (-3, -4), (15, 70), (-21, 0)]:
        level = LevelMemory()
        glyphs = rng.integers(0, 5000, (MAP_ROWS, MAP_COLS)).astype(np.int16)
        level.observe(glyphs, offset_y, offset_x, player_y=-1, player_x=-1)

        expected_glyph = np.zeros((MAP_ROWS, MAP_COLS), np.int16)
        expected_visited = np.zeros((MAP_ROWS, MAP_COLS), bool)
        for row in range(MAP_ROWS):
            for col in range(MAP_COLS):
                level_y, level_x = row + offset_y, col + offset_x
                if 0 <= level_y < MAP_ROWS and 0 <= level_x < MAP_COLS:
                    expected_glyph[level_y, level_x] = glyphs[row, col]
                    expected_visited[level_y, level_x] = True
        np.testing.assert_array_equal(level.glyph, expected_glyph)
        np.testing.assert_array_equal(level.visited, expected_visited)


def test_repeated_updates_are_idempotent():
    memory = MapMemory()
    glyphs = np.arange(MAP_ROWS * MAP_COLS, dtype=np.int16).reshape(MAP_ROWS, MAP_COLS)
    memory.update(glyphs, blstats(x=20, y=10))
    once = memory.levels[(0, 1)].glyph.copy()
    memory.update(glyphs, blstats(x=20, y=10))
    np.testing.assert_array_equal(memory.levels[(0, 1)].glyph, once)
