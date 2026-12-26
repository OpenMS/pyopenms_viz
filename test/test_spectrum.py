"""
test/test_spectrum
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
"""

import pytest
import pandas as pd
import pyopenms_viz as oms_viz
from pyopenms_viz._misc import ColorGenerator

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


ION_COLORS = {
    "b3+": ColorGenerator.color_blind_friendly_map[ColorGenerator.Colors.BLUE],
    "y3+": ColorGenerator.color_blind_friendly_map[ColorGenerator.Colors.RED],
}


def _peak_colors(ax):
    """Map each drawn peak's height to its colour in a matplotlib spectrum.

    Each ion is drawn as one line whose tallest point is its peak (negative for
    mirror peaks); the x-axis line stays at 0.
    """
    drawn = {}
    for line in ax.get_lines():
        top = max(line.get_ydata(), key=abs)
        if top != 0:
            drawn[top] = line.get_color()
    return drawn


@pytest.mark.parametrize("ions", [["y3+", "b3+"], ["b3+", "y3+"]])
def test_spectrum_peak_colors_match_ions(ions):
    """Each peak keeps its ion's colour whatever order the rows are in (#217)."""
    if pd.options.plotting.backend != "ms_matplotlib":
        pytest.skip("reads peak colours from matplotlib lines")

    intensities = [100, 80]
    data = pd.DataFrame({"mz": [300.1, 400.2], "intensity": intensities, "ion": ions})

    ax = data.plot(
        x="mz", y="intensity", kind="spectrum", ion_annotation="ion", show_plot=False
    )

    assert _peak_colors(ax) == {
        intensity: ION_COLORS[ion] for ion, intensity in zip(ions, intensities)
    }


@pytest.mark.parametrize("ref_ions", [["y3+", "b3+"], ["b3+", "y3+"]])
def test_mirror_spectrum_peak_colors_match_ions(ref_ions):
    """Reference peaks in a mirror plot keep their ion's colour too."""
    if pd.options.plotting.backend != "ms_matplotlib":
        pytest.skip("reads peak colours from matplotlib lines")

    data = pd.DataFrame(
        {"mz": [300.1, 400.2], "intensity": [100, 80], "ion": ["b3+", "y3+"]}
    )
    reference = pd.DataFrame(
        {"mz": [310.1, 410.2], "intensity": [90, 70], "ion": ref_ions}
    )

    ax = data.plot(
        x="mz",
        y="intensity",
        kind="spectrum",
        by="ion",
        ion_annotation="ion",
        mirror_spectrum=True,
        reference_spectrum=reference,
        show_plot=False,
    )

    # Mirror peaks are drawn downwards, so their heights are negative
    assert _peak_colors(ax) == {
        100: ION_COLORS["b3+"],
        80: ION_COLORS["y3+"],
        -90: ION_COLORS[ref_ions[0]],
        -70: ION_COLORS[ref_ions[1]],
    }


def test_spectrum_peak_colors_match_categorical_ions():
    """A categorical ion column whose categories are not in text order keeps its colours."""
    if pd.options.plotting.backend != "ms_matplotlib":
        pytest.skip("reads peak colours from matplotlib lines")

    data = pd.DataFrame(
        {
            "mz": [300.1, 400.2],
            "intensity": [100, 80],
            "ion": pd.Categorical(["b3+", "y3+"], categories=["y3+", "b3+"]),
        }
    )

    ax = data.plot(
        x="mz", y="intensity", kind="spectrum", ion_annotation="ion", show_plot=False
    )

    assert _peak_colors(ax) == {100: ION_COLORS["b3+"], 80: ION_COLORS["y3+"]}


def _annotation_colors(out):
    """Map annotation text to its colour, whichever backend drew the plot."""
    backend = pd.options.plotting.backend
    if backend == "ms_matplotlib":
        return {t.get_text(): t.get_color() for t in out.texts}
    if backend == "ms_plotly":
        return {a.text: a.font.color for a in out.layout.annotations}
    from bokeh.models import Label

    return {label.text: label.text_color for label in out.select({"type": Label})}


def _ion_data(ions=("b3+", "y3+"), mzs=(300.1, 400.2), intensities=(100, 80)):
    return pd.DataFrame(
        {"mz": list(mzs), "intensity": list(intensities), "ion": list(ions)}
    )


def _plot_ions(data, **kwargs):
    return data.plot(
        x="mz",
        y="intensity",
        kind="spectrum",
        ion_annotation="ion",
        annotate_mz=False,
        show_plot=False,
        **kwargs,
    )


def test_annotation_color_black_by_default():
    out = _plot_ions(_ion_data())
    assert _annotation_colors(out) == {"b3+": "black", "y3+": "black"}


def test_annotation_matches_peak_color_for_ions():
    out = _plot_ions(_ion_data(), annotation_match_peak_color=True)
    assert _annotation_colors(out) == ION_COLORS


def test_annotation_matches_peak_color_column():
    data = _ion_data().assign(color=["#112233", "#445566"])
    out = data.plot(
        x="mz",
        y="intensity",
        kind="spectrum",
        peak_color="color",
        custom_annotation="ion",
        annotate_mz=False,
        annotation_match_peak_color=True,
        show_plot=False,
    )
    assert _annotation_colors(out) == {"b3+": "#112233", "y3+": "#445566"}


def test_explicit_annotation_color_overrides_peak_color_matching():
    # annotation_color names a column holding the colour of each annotation
    data = _ion_data().assign(label_color=["red", "green"])
    out = _plot_ions(
        data, annotation_color="label_color", annotation_match_peak_color=True
    )
    assert _annotation_colors(out) == {"b3+": "red", "y3+": "green"}


def test_annotation_match_falls_back_to_black_without_peak_colors():
    data = _ion_data()
    out = data.plot(
        x="mz",
        y="intensity",
        kind="spectrum",
        custom_annotation="ion",
        annotate_mz=False,
        annotation_match_peak_color=True,
        show_plot=False,
    )
    assert _annotation_colors(out) == {"b3+": "black", "y3+": "black"}


def test_mirror_annotation_matches_peak_color():
    reference = _ion_data(("a2+", "z1+"), mzs=(310.1, 410.2), intensities=(90, 70))
    out = _plot_ions(
        _ion_data(),
        mirror_spectrum=True,
        reference_spectrum=reference,
        annotation_match_peak_color=True,
    )
    assert _annotation_colors(out) == {
        **ION_COLORS,
        "a2+": ColorGenerator.color_blind_friendly_map[ColorGenerator.Colors.PURPLE],
        "z1+": ColorGenerator.color_blind_friendly_map[ColorGenerator.Colors.ORANGE],
    }


# New tests for plot_spectrum function
def test_plot_spectrum_basic(spectrum_data):
    pytest.importorskip("matplotlib")
    fig = oms_viz.plot_spectrum(
        spectrum_data, 
        x='mz', 
        y='intensity',
        backend='ms_matplotlib'  # Add backend
    )
    assert fig is not None

def test_plot_spectrum_missing_x(spectrum_data):
    pytest.importorskip("matplotlib")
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
    pytest.importorskip("matplotlib")
    with pytest.raises(ValueError):
        oms_viz.plot_spectrum(
            pd.DataFrame(), 
            x='mz', 
            y='intensity',
            backend='ms_matplotlib'  # Add backend
        )


@pytest.mark.parametrize(
    "group_kwargs",
    [{"peak_color": "color", "ion_annotation": "ion"}, {"by": "color"}],
    ids=["peak_color", "by"],
)
def test_mirror_spectrum_hover_matches_peaks_when_unsorted(group_kwargs):
    """Hover data of the reference spectrum must belong to the peak it is drawn on,
    even when the rows are not sorted by the colour/group column (#218)."""
    if pd.options.plotting.backend != "ms_plotly":
        pytest.skip("hover data is only checked for the plotly backend")

    exp = pd.DataFrame(
        {
            "mz": [300.0, 400.0, 500.0, 600.0],
            "intensity": [100, 60, 40, 20],
            "ion": ["b3+", "y3+", "b8++", "y11++"],
            "color": ["#4575B4", "#D73027", "#4575B4", "#D73027"],
        }
    )
    ref = exp.copy()
    ref["intensity"] = [50, 100, 30, 70]

    fig = exp.plot(
        x="mz",
        y="intensity",
        kind="spectrum",
        reference_spectrum=ref,
        mirror_spectrum=True,
        show_plot=False,
        **group_kwargs,
    )

    checked_reference = False
    for trace in fig.data:
        if trace.customdata is None:
            continue
        for x, y, hover in zip(trace.x, trace.y, trace.customdata):
            if y is None or x is None:
                continue
            assert hover[0] == x
            if y != 0:  # the other point of each peak line sits on the baseline
                # reference peaks are drawn below the axis, but the hover shows
                # their real (positive) intensity
                assert hover[1] == abs(y)
                checked_reference = checked_reference or y < 0
    assert checked_reference, "no reference peaks were checked"


@pytest.mark.parametrize("group_kwargs", [{}, {"by": "color"}], ids=["no_group", "by"])
def test_mirror_spectrum_hover_shows_positive_reference_intensity(group_kwargs):
    """The reference spectrum is plotted with negative y values, but its hover
    data must show the original intensities."""
    if pd.options.plotting.backend != "ms_plotly":
        pytest.skip("hover data is only checked for the plotly backend")

    exp = pd.DataFrame(
        {"mz": [300.0, 400.0], "intensity": [100, 60], "color": ["a", "b"]}
    )
    ref = pd.DataFrame(
        {"mz": [350.0, 450.0], "intensity": [50, 80], "color": ["a", "b"]}
    )

    fig = exp.plot(
        x="mz",
        y="intensity",
        kind="spectrum",
        reference_spectrum=ref,
        mirror_spectrum=True,
        show_plot=False,
        **group_kwargs,
    )

    reference_hover = {}
    for trace in fig.data:
        if trace.customdata is None:
            continue
        for y, hover in zip(trace.y, trace.customdata):
            if y is not None and y < 0:
                reference_hover[hover[0]] = hover[1]
                assert y == -hover[1]  # plotted position is unchanged
    assert reference_hover == {350.0: 50, 450.0: 80}


def test_plotly_mirror_ref_suffix_only_in_legend():
    """The " (ref)" legend suffix must not leak into ion labels or ion colours (#218)."""
    if pd.options.plotting.backend != "ms_plotly":
        pytest.skip("plotly-only behaviour")

    df = pd.DataFrame(
        {
            "mz": [300.0, 400.0, 500.0, 600.0],
            "intensity": [100, 60, 40, 20],
            "ion": ["b3^1", "y3^1", "b8^2", "y11^2"],
        }
    )
    ref = df.copy()
    fig = df.plot(
        kind="spectrum",
        x="mz",
        y="intensity",
        by="ion",
        ion_annotation="ion",
        reference_spectrum=ref,
        mirror_spectrum=True,
        show_plot=False,
    )

    colors = {t.name: t.line.color for t in fig.data if t.name}
    for ion in df["ion"]:
        # reference traces keep the suffix in the legend ...
        assert f"{ion} (ref)" in colors
        # ... and are coloured like the same ion in the top spectrum
        assert colors[f"{ion} (ref)"] == colors[ion]
    assert "#555555" not in colors.values()

    assert not any("(ref)" in a.text for a in fig.layout.annotations)
    pd.testing.assert_frame_equal(ref, df)
