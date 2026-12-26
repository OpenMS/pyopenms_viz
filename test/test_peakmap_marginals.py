"""
test/test_peakmap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

import numpy as np
import pytest
import pandas as pd


def test_peakmap_marginals(featureMap_data, snapshot):
    fig = featureMap_data.plot(
        x="mz",
        y="rt",
        z="int",
        kind="peakmap",
        xlabel="mass-to-charge",
        ylabel="Retention Time",
        zlabel="Intensity",
        add_marginals=True,
        show_plot=False,
    )

    # apply tight layout to matplotlib to ensure not cut off
    if pd.options.plotting.backend == "ms_matplotlib":
        fig.tight_layout()

    assert snapshot == fig


def test_peakmap_marginals_share_group_colors():
    """Each group gets the same colour in the x and y marginals."""
    if pd.options.plotting.backend != "ms_matplotlib":
        pytest.skip("reads line colours from matplotlib axes")

    # The groups' order along x ("z" then "a") is the reverse of their name order
    data = pd.DataFrame(
        {"mz": [1, 2], "rt": [20, 10], "int": [100, 80], "group": ["z", "a"]}
    )
    fig = data.plot(
        x="mz",
        y="rt",
        z="int",
        by="group",
        kind="peakmap",
        add_marginals=True,
        show_plot=False,
    )
    x_marginal, y_marginal, _ = fig.axes  # top right, bottom left, main plot

    # A group's intensity is the top of its line in the x marginal
    # and the right end of its line in the y marginal.
    x_colors = {
        max(line.get_ydata()): line.get_color() for line in x_marginal.get_lines()
    }
    y_colors = {
        max(line.get_xdata()): line.get_color() for line in y_marginal.get_lines()
    }
    assert x_colors == y_colors


def _heights(points):
    """Map each position to its height, ignoring the zero baseline points of the lines."""
    heights = {}
    for position, value in points:
        if value:
            heights[float(position)] = max(heights.get(float(position), 0), float(value))
    return heights


def _marginal_heights(fig):
    """Read a peakmap's x marginal ({m/z: height}) and y marginal ({rt: height})."""
    backend = pd.options.plotting.backend
    if backend == "ms_matplotlib":
        x_ax, y_ax, _ = fig.axes  # top right, bottom left, main plot
        x_points = [p for l in x_ax.get_lines() for p in zip(l.get_xdata(), l.get_ydata())]
        y_points = [(rt, v) for l in y_ax.get_lines() for v, rt in zip(l.get_xdata(), l.get_ydata())]
    elif backend == "ms_plotly":
        # the x marginal is drawn on y-axis "y3", the y marginal on x-axis "x3"
        x_points = [p for t in fig.data if t.yaxis == "y3" for p in zip(t.x, t.y)]
        y_points = [(rt, v) for t in fig.data if t.xaxis == "x3" for v, rt in zip(t.x, t.y)]
    else:
        # imported here so the module loads without bokeh installed
        from bokeh.models import GlyphRenderer

        # a marginal's data has only one of the two axis columns
        x_points, y_points = [], []
        for renderer in fig.select({"type": GlyphRenderer}):
            d = renderer.data_source.data
            if "mz" in d and "rt" not in d:
                x_points += zip(d["mz"], d["int"])
            elif "rt" in d and "mz" not in d:
                y_points += zip(d["rt"], d["int"])
    return _heights(x_points), _heights(y_points)


# Two peaks share m/z 500 and two share RT 10, so each marginal has to add them up
LOG_SCALE_DATA = pd.DataFrame(
    {"mz": [500.0, 500.0, 600.0], "rt": [10.0, 20.0, 10.0], "int": [100.0, 10000.0, 1000.0]}
)


@pytest.mark.parametrize("z_log_scale", [False, True])
def test_peakmap_marginals_use_real_intensities(z_log_scale):
    """z_log_scale only changes the colours: the marginals add up real intensities (#65)."""
    fig = LOG_SCALE_DATA.plot(
        x="mz",
        y="rt",
        z="int",
        kind="peakmap",
        add_marginals=True,
        z_log_scale=z_log_scale,
        bin_peaks=False,
        show_plot=False,
    )

    x_heights, y_heights = _marginal_heights(fig)
    assert x_heights == pytest.approx({500.0: 10100.0, 600.0: 1000.0})
    assert y_heights == pytest.approx({10.0: 1100.0, 20.0: 10000.0})


def test_peakmap_log_scale_still_applies_to_colors():
    """The main plot's colours stay on a log scale when the marginals are shown."""
    if pd.options.plotting.backend != "ms_matplotlib":
        pytest.skip("reads the colour values from the matplotlib scatter")

    fig = LOG_SCALE_DATA.plot(
        x="mz",
        y="rt",
        z="int",
        kind="peakmap",
        add_marginals=True,
        z_log_scale=True,
        bin_peaks=False,
        show_plot=False,
    )

    main_plot = fig.axes[2]
    colour_values = main_plot.collections[0].get_array()
    assert sorted(colour_values) == pytest.approx(np.log1p([100.0, 1000.0, 10000.0]))


def test_peakmap_log_scale_marginals_with_non_string_columns():
    """Column labels don't have to be strings, so undoing the log must not assume they are."""
    if pd.options.plotting.backend != "ms_matplotlib":
        pytest.skip("the plotly and bokeh peakmaps already fail with non-string column labels")

    fig = LOG_SCALE_DATA.set_axis([0, 1, 2], axis=1).plot(
        x=0,
        y=1,
        z=2,
        kind="peakmap",
        add_marginals=True,
        z_log_scale=True,
        bin_peaks=False,
        show_plot=False,
    )

    x_heights, y_heights = _marginal_heights(fig)
    assert x_heights == pytest.approx({500.0: 10100.0, 600.0: 1000.0})
    assert y_heights == pytest.approx({10.0: 1100.0, 20.0: 10000.0})


def test_peakmap_mz_im(featureMap_data, snapshot):
    fig = featureMap_data.plot(
        x="rt",
        y="im",
        z="int",
        by="Annotation",
        add_marginals=True,
        x_kind="chromatogram",
        y_kind="chromatogram",
        xlabel="Retention Time",
        ylabel="Ion Mobility",
        zlabel="Intensity",
        kind="peakmap",
        show_plot=False,
    )

    # apply tight layout to matplotlib to ensure not cut off
    if pd.options.plotting.backend == "ms_matplotlib":
        fig.tight_layout()

    assert snapshot == fig
