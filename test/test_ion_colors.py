from pyopenms_viz._core import _ion_color
from pyopenms_viz._misc import ColorGenerator

BLUE = ColorGenerator.color_blind_friendly_map[ColorGenerator.Colors.BLUE]
RED = ColorGenerator.color_blind_friendly_map[ColorGenerator.Colors.RED]
LIGHTBLUE = ColorGenerator.color_blind_friendly_map[ColorGenerator.Colors.LIGHTBLUE]
ORANGE = ColorGenerator.color_blind_friendly_map[ColorGenerator.Colors.ORANGE]
PURPLE = ColorGenerator.color_blind_friendly_map[ColorGenerator.Colors.PURPLE]
YELLOW = ColorGenerator.color_blind_friendly_map[ColorGenerator.Colors.YELLOW]
GRAY = ColorGenerator.color_blind_friendly_map[ColorGenerator.Colors.DARKGRAY]


def test_bare_fragment_ions_get_their_series_color():
    assert _ion_color("b") == BLUE
    assert _ion_color("b3") == BLUE
    assert _ion_color("y3") == RED
    assert _ion_color("a1") == PURPLE
    assert _ion_color("c2") == LIGHTBLUE
    assert _ion_color("x4") == YELLOW
    assert _ion_color("z5") == ORANGE


def test_single_and_multiple_charge_suffixes_are_accepted():
    for ion in ("b3+", "b3-", "b8++", "b8--", "y3^2", "y3^2+", "y3^2--"):
        assert _ion_color(ion) != GRAY, ion


def test_unknown_labels_stay_dark_gray():
    for ion in ("hello", "b3x", "precursor", "", None, 3, "b 3"):
        assert _ion_color(ion) == GRAY, ion
