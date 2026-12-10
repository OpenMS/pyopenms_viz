"""
test/test_spectrum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

import pytest
import pandas as pd
import pyopenms_viz as oms_viz

@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(by="spectrum"),
        dict(peak_color="color_annotation", relative_intensity=True),
        dict(xlabel="RETENTION", ylabel="INTENSITY"),
    ],
)
def test_spectrum_plot(spectrum_data, snapshot, kwargs):
    out = spectrum_data.plot(
        x="mz", y="intensity", kind="spectrum", show_plot=False, **kwargs
    )

    # apply tight layout to matplotlib to ensure not cut off
    if pd.options.plotting.backend == "ms_matplotlib":
        fig = out.get_figure()
        fig.tight_layout()

    assert snapshot == out

@pytest.mark.parametrize(
    "kwargs",
    [
        dict(peak_color='color', annotation_color='color', annotate_top_n_peaks=1),
        dict(peak_color='color', annotation_color='color', annotate_top_n_peaks=0),
    ],
)
def test_spectrum_plot_with_peak_color(spectrum_data2, snapshot, kwargs):
    out = spectrum_data2.plot(
        x="mz", y="intensity", kind="spectrum", show_plot=False, **kwargs
    )

    # apply tight layout to matplotlib to ensure not cut off
    if pd.options.plotting.backend == "ms_matplotlib":
        fig = out.get_figure()
        fig.tight_layout()

    assert snapshot == out

@pytest.mark.parametrize(
    "kwargs",
    [
        dict(bin_peaks=None),  # no binning
        dict(bin_peaks=True, num_x_bins=20),  # manual binning
        dict(bin_peaks="auto", bin_method="sturges"),  # automatic binning sturges
        dict(
            bin_peaks="auto", bin_method="freedman-diaconis"
        ),  # automatic binning freedman-diacontis
        dict(bin_peaks="auto", bin_method="mz-tol-bin"),  # automatic binning mz-tol-bin
    ],
)
def test_spectrum_binning(spectrum_data, snapshot, kwargs):
    out = spectrum_data.plot(
        x="mz", y="intensity", kind="spectrum", show_plot=False, **kwargs
    )

    # apply tight layout to matplotlib to ensure not cut off
    if pd.options.plotting.backend == "ms_matplotlib":
        fig = out.get_figure()
        fig.tight_layout()

    assert snapshot == out


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(),
        dict(relative_intensity=True),
    ],
)
def test_mirror_spectrum(spectrum_data, snapshot, kwargs):
    out = spectrum_data.plot(
        x="mz",
        y="intensity",
        kind="spectrum",
        mirror_spectrum=True,
        reference_spectrum=spectrum_data,
        show_plot=False,
        **kwargs,
    )
    # apply tight layout to matplotlib to ensure not cut off
    if pd.options.plotting.backend == "ms_matplotlib":
        fig = out.get_figure()
        fig.tight_layout()

    assert snapshot == out


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(ion_annotation="ion_annotation"),
        dict(custom_annotation="custom_annotation"),
        dict(ion_annotation="ion_annotation", custom_annotation="custom_annotation"),
    ],
)
def test_spectrum_with_annotations(spectrum_data, snapshot, kwargs):
    out = spectrum_data.plot(
        x="mz", y="intensity", kind="spectrum", show_plot=False, **kwargs
    )

    # apply tight layout to matplotlib to ensure not cut off
    if pd.options.plotting.backend == "ms_matplotlib":
        fig = out.get_figure()
        fig.tight_layout()

    assert snapshot == out

# New tests for plot_spectrum function
def test_plot_spectrum_basic(spectrum_data):
    fig = oms_viz.plot_spectrum(
        spectrum_data, 
        x='mz', 
        y='intensity',
        backend='ms_matplotlib'  # Add backend
    )
    assert fig is not None

def test_plot_spectrum_missing_x(spectrum_data):
    with pytest.raises(TypeError):
        oms_viz.plot_spectrum(
            spectrum_data, 
            y='intensity',
            backend='ms_matplotlib'  # Add backend
        )

def test_plot_spectrum_invalid_backend(spectrum_data):
    with pytest.raises(ValueError):
        oms_viz.plot_spectrum(
            spectrum_data, 
            x='mz', 
            y='intensity',
            backend='invalid_backend'  # Use an invalid backend
        )

def test_plot_spectrum_empty_data():
    with pytest.raises(ValueError):
        oms_viz.plot_spectrum(
            pd.DataFrame(), 
            x='mz', 
            y='intensity',
            backend='ms_matplotlib'  # Add backend
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(peak_color="color", ion_annotation="ion"),
        dict(by="ion"),
    ],
)
def test_plotly_mirror_hover_matches_peaks(kwargs):
    """Hover data of the mirrored reference spectrum must belong to the hovered peak (#218)."""
    if pd.options.plotting.backend != "ms_plotly":
        pytest.skip("plotly-only behaviour")

    # groups are interleaved, so grouping the rows changes their order
    exp = pd.DataFrame(
        {
            "mz": [300.0, 400.0, 500.0, 600.0],
            "intensity": [100, 60, 40, 20],
            "ion": ["b3^1", "y3^1", "b8^2", "y11^2"],
            "color": ["#4575B4", "#D73027", "#4575B4", "#D73027"],
        }
    )
    ref = exp.copy()
    ref["intensity"] = [50, 100, 30, 70]
    fig = exp.plot(
        kind="spectrum",
        x="mz",
        y="intensity",
        reference_spectrum=ref,
        mirror_spectrum=True,
        show_plot=False,
        **kwargs,
    )

    expected = {
        sign * row.intensity: (row.mz, row.ion)
        for df, sign in ((exp, 1), (ref, -1))
        for row in df.itertuples()
    }
    traces = [t for t in fig.data if t.customdata is not None]
    assert any(min(t.y) < 0 for t in traces)  # reference traces are checked too
    for trace in traces:
        for x, y, hover in zip(trace.x, trace.y, trace.customdata):
            if y in (None, 0):
                continue
            # the hovered peak's own m/z and intensity ...
            assert (hover[0], hover[1]) == (x, y)
            # ... and its own ion, when the ion is in the tooltip
            if "ion_annotation" in kwargs:
                assert expected[y] == (x, hover[2])
