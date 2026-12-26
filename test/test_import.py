"""
test/test_import
~~~~~~~~~~~~~~~~
matplotlib, bokeh and plotly are optional extras: importing pyopenms_viz must
work with any one of them. The ci-extras workflow runs this with one extra
installed at a time.
"""

import importlib
from importlib.util import find_spec

import numpy as np
import pytest

from pyopenms_viz._misc import ColorGenerator, _sample_dark2


@pytest.fixture(autouse=True)
def load_backend():
    """Override the conftest fixture: these tests do not depend on the plotting backend"""
    yield


def test_import_pyopenms_viz():
    importlib.import_module("pyopenms_viz")


@pytest.mark.parametrize("library", ["matplotlib", "bokeh", "plotly"])
def test_import_backend(library):
    pytest.importorskip(library)
    importlib.import_module(f"pyopenms_viz._{library}")


@pytest.mark.parametrize("n", range(1, 21))
def test_builtin_dark2_matches_matplotlib(n):
    plt = pytest.importorskip("matplotlib.pyplot")
    expected = [
        "#{:02X}{:02X}{:02X}".format(int(r * 255), int(g * 255), int(b * 255))
        for r, g, b, _ in plt.get_cmap("Dark2", n)(np.linspace(0, 1, n))
    ]
    assert _sample_dark2(n) == expected


@pytest.mark.skipif(
    find_spec("matplotlib") is not None, reason="only without matplotlib"
)
def test_other_colormaps_name_the_matplotlib_extra():
    with pytest.raises(ImportError, match=r"pyopenms_viz\[matplotlib\]"):
        ColorGenerator(colormap="viridis", n=3)


def test_constants_star_import_includes_icons():
    pytest.importorskip("PIL")
    namespace = {}
    exec("from pyopenms_viz.constants import *", namespace)
    assert namespace["PEAK_BOUNDARY_ICON"].size[0] > 0
    assert namespace["FEATURE_BOUNDARY_ICON"].size[0] > 0


@pytest.mark.parametrize("colormap", ["grayscale", "Dark2", "viridis"])
def test_named_colormap_without_n(colormap):
    if colormap == "viridis":
        pytest.importorskip("matplotlib")
    n_default = len(ColorGenerator().colors)
    colors = ColorGenerator(colormap=colormap).colors
    assert colors == ColorGenerator(colormap=colormap, n=n_default).colors
    assert len(colors) == n_default
