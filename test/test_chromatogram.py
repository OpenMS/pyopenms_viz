"""
test/plotting/test_matplotlib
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
        dict(by="Annotation", relative_intensity=True),
        dict(xlabel="RETENTION", ylabel="INTENSITY"),
        dict(grid=False),
    ],
)
def test_chromatogram_plot(chromatogram_data, snapshot, kwargs):
    out = chromatogram_data.plot(
        x="rt", y="int", kind="chromatogram", show_plot=False, **kwargs
    )

    # apply tight layout to matplotlib to ensure not cut off
    if pd.options.plotting.backend == "ms_matplotlib":
        fig = out.get_figure()
        fig.tight_layout()

    assert snapshot == out

@pytest.mark.parametrize(
    "kwargs",
    [
        dict(by="Annotation"),
    ],
)
def test_chromatogram_with_annotation(
    chromatogram_data, chromatogram_features, snapshot, kwargs
): 
    out = chromatogram_data.plot(
        x="rt",
        y="int",
        kind="chromatogram",
        annotation_data=chromatogram_features,
        show_plot=False,
        **kwargs,
    )
    # apply tight layout to matplotlib to ensure not cut off
    if pd.options.plotting.backend == "ms_matplotlib":
        fig = out.get_figure()
        fig.tight_layout()

    assert snapshot == out

def test_chromatogram_annotation_data_unchanged(chromatogram_data):
    # apexIntensity is an integer column here, but the computed intensities are floats
    features = pd.DataFrame(
        {"leftWidth": [6235, 6260], "rightWidth": [6250, 6270], "apexIntensity": [0, 0]}
    )
    expected = features.copy()

    chromatogram_data.plot(
        x="rt",
        y="int",
        kind="chromatogram",
        annotation_data=features,
        show_plot=False,
    )

    pd.testing.assert_frame_equal(features, expected)


# New tests for plot_chromatogram function
def test_plot_chromatogram_basic(chromatogram_data):
    pytest.importorskip("matplotlib")
    fig = oms_viz.plot_chromatogram(
        chromatogram_data, 
        x='rt', 
        y='int',
        backend='ms_matplotlib'  # Add backend
    )
    assert fig is not None

def test_plot_chromatogram_missing_y(chromatogram_data):
    pytest.importorskip("matplotlib")
    with pytest.raises(TypeError):
        oms_viz.plot_chromatogram(
            chromatogram_data, 
            x='rt',
            backend='ms_matplotlib'  # Add backend
        )

def test_plot_chromatogram_invalid_backend(chromatogram_data):
    with pytest.raises(ValueError):
        oms_viz.plot_chromatogram(
            chromatogram_data, 
            x='rt', 
            y='int',
            backend='invalid_backend'  # Use an invalid backend
        )

def test_plot_chromatogram_empty_data():
    pytest.importorskip("matplotlib")
    with pytest.raises(ValueError):
        oms_viz.plot_chromatogram(
            pd.DataFrame(), 
            x='rt', 
            y='int',
            backend='ms_matplotlib'  # Add backend
        )