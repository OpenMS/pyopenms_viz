"""
test/test_peakmap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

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
