"""
test/test_peakmap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

import pytest
import pandas as pd
import pyopenms_viz as oms_viz

@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(by="Annotation"),
        dict(by="Annotation", num_x_bins=20, num_y_bins=20),
        dict(by="Annotation", z_log_scale=True),
        dict(by="Annotation", fill_by_z=False, marker_size=50),
    ],
)
def test_peakmap_plot(featureMap_data, snapshot, kwargs):

    out = featureMap_data.plot(
        x="mz", y="rt", z="int", kind="peakmap", show_plot=False, **kwargs
    )

    # apply tight layout to matplotlib to ensure not cut off
    if pd.options.plotting.backend == "ms_matplotlib":
        fig = out.get_figure()
        fig.tight_layout()

    assert snapshot == out


# use peakmap to plot a 2D spectrum
def test_peakmap_mz_im(featureMap_data, snapshot):
    out = featureMap_data.plot(
        x="mz",
        y="im",
        z="int",
        ylabel="Ion Mobility",
        xlabel="mass-to-charge",
        title="2D Spectrum",
        kind="peakmap",
        show_plot=False,
    )

    # apply tight layout to matplotlib to ensure not cut off
    if pd.options.plotting.backend == "ms_matplotlib":
        fig = out.get_figure()
        fig.tight_layout()

    assert snapshot == out

# New tests for plot_peakmap function
def test_plot_peakmap_basic(featureMap_data):
    pytest.importorskip("matplotlib")
    fig = oms_viz.plot_peakmap(
        featureMap_data, 
        x='mz', 
        y='rt', 
        z='int',
        backend='ms_matplotlib'  # Add backend
    )
    assert fig is not None

def test_plot_peakmap_missing_z(featureMap_data):
    pytest.importorskip("matplotlib")
    with pytest.raises(TypeError):
        oms_viz.plot_peakmap(
            featureMap_data, 
            x='mz', 
            y='rt',
            backend='ms_matplotlib'  # Add backend
        )

def test_plot_peakmap_invalid_backend(featureMap_data):
    with pytest.raises(ValueError):
        oms_viz.plot_peakmap(
            featureMap_data, 
            x='mz', 
            y='rt', 
            z='int',
            backend='invalid_backend'  # Use an invalid backend
        )

def test_plot_peakmap_empty_data():
    pytest.importorskip("matplotlib")
    with pytest.raises(ValueError):
        oms_viz.plot_peakmap(
            pd.DataFrame(), 
            x='mz', 
            y='rt', 
            z='int',
            backend='ms_matplotlib'  # Add backend
        )


def _plotted_intensities(fig):
    """The intensity of every point drawn on a peakmap, sorted."""
    backend = pd.options.plotting.backend
    if backend == "ms_matplotlib":
        values = [v for c in fig.collections for v in c.get_array()]
    elif backend == "ms_plotly":
        values = [v for trace in fig.data for v in trace.marker.color]
    else:
        from bokeh.models import GlyphRenderer

        values = [
            v
            for renderer in fig.select({"type": GlyphRenderer})
            for v in renderer.data_source.data.get("int", [])
        ]
    return sorted(float(v) for v in values)


@pytest.mark.parametrize(
    "aggregation_method, expected",
    [("mean", 200.0), ("sum", 400.0), ("max", 300.0)],
)
@pytest.mark.parametrize("by", [None, "group"])
def test_peakmap_binning_uses_aggregation_method(aggregation_method, expected, by):
    """Binning combines the peaks in one bin with aggregation_method, with or without `by` (#240)."""
    # 100 and 300 land in the same bin; 50 is alone in another one
    data = pd.DataFrame(
        {
            "mz": [500.0, 500.1, 600.0],
            "rt": [10.0, 10.1, 20.0],
            "int": [100.0, 300.0, 50.0],
            "group": ["a", "a", "a"],
        }
    )

    fig = data.plot(
        x="mz",
        y="rt",
        z="int",
        kind="peakmap",
        by=by,
        bin_peaks=True,
        num_x_bins=2,
        num_y_bins=2,
        aggregation_method=aggregation_method,
        show_plot=False,
    )

    assert _plotted_intensities(fig) == [50.0, expected]
