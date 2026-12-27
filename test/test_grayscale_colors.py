import pytest

from pyopenms_viz._misc import ColorGenerator


@pytest.fixture
def load_backend():
    """ColorGenerator tests do not require a plotting backend."""
    pass


@pytest.mark.parametrize("name", ["grayscale", "GrayScale"])
def test_grayscale_defaults_to_palette_length(name):
    size = len(ColorGenerator.color_blind_friendly_map)
    palette = ColorGenerator(colormap=name)

    assert len(palette.colors) == size > 0
    assert palette.colors == ColorGenerator("grayscale", n=size).colors
    assert palette.generate_colors(size + 1) == palette.colors + [palette.colors[0]]


@pytest.mark.parametrize(
    "n, expected",
    [(0, []), (1, ["#323232"]), (3, ["#323232", "#7d7d7d", "#c8c8c8"])],
)
def test_grayscale_respects_explicit_size(n, expected):
    assert ColorGenerator("grayscale", n=n).colors == expected


def test_default_palette():
    assert ColorGenerator().colors == list(
        ColorGenerator.color_blind_friendly_map.values()
    )
