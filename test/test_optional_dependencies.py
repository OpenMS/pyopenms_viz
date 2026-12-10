"""
test/test_optional_dependencies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
matplotlib and Pillow are optional: pyopenms_viz must import and plot with
plotly without them (#173, #218).
"""

import subprocess
import sys
import textwrap

import pandas as pd
import pytest

# Make importing matplotlib and PIL fail, as in an environment without them
BLOCK_IMPORTS = """
import sys
for mod in ("matplotlib", "matplotlib.pyplot", "PIL", "PIL.Image"):
    sys.modules[mod] = None
"""


@pytest.fixture(autouse=True)
def run_once(load_backend):
    # these tests do not depend on the plotting backend fixture
    if pd.options.plotting.backend != "ms_plotly":
        pytest.skip("backend independent, run once")


def run_without_optional_deps(code):
    script = BLOCK_IMPORTS + textwrap.dedent(code)
    return subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )


def test_import_and_plotly_plots_without_matplotlib_or_pillow():
    result = run_without_optional_deps(
        """
        import pandas as pd
        import pyopenms_viz

        spectrum = pd.DataFrame({"mz": [300.0, 400.0], "intensity": [100, 60]})
        spectrum.plot(kind="spectrum", backend="ms_plotly", x="mz", y="intensity",
                      show_plot=False)

        # default annotation colormap ("Dark2") without matplotlib
        from pyopenms_viz._misc import ColorGenerator
        assert next(ColorGenerator(colormap="Dark2", n=3)) == "#1B9E77"
        """
    )
    assert result.returncode == 0, result.stderr


def test_other_colormaps_without_matplotlib_name_the_extra():
    result = run_without_optional_deps(
        """
        from pyopenms_viz._misc import ColorGenerator
        ColorGenerator(colormap="viridis", n=3)
        """
    )
    assert result.returncode != 0
    assert "pyopenms_viz[matplotlib]" in result.stderr


@pytest.mark.parametrize("n", range(1, 21))
def test_builtin_dark2_matches_matplotlib(n):
    plt = pytest.importorskip("matplotlib.pyplot")
    import numpy as np
    from pyopenms_viz._misc import _sample_dark2

    expected = [
        "#{:02X}{:02X}{:02X}".format(int(r * 255), int(g * 255), int(b * 255))
        for r, g, b, _ in plt.get_cmap("Dark2", n)(np.linspace(0, 1, n))
    ]
    assert _sample_dark2(n) == expected


def test_boundary_icons_load_on_access():
    pytest.importorskip("PIL")
    from pyopenms_viz.constants import FEATURE_BOUNDARY_ICON, PEAK_BOUNDARY_ICON

    assert PEAK_BOUNDARY_ICON.size[0] > 0
    assert FEATURE_BOUNDARY_ICON.size[0] > 0
