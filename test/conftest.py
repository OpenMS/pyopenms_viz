import pytest
import pandas as pd
import sys
from pathlib import Path
from pyopenms_viz import testing

try:
    import matplotlib

    matplotlib.use('Agg')
except ImportError:
    pass  # optional, tests that need it are skipped

@pytest.fixture
def test_path():
    # the test data sits next to this file in checkouts, worktrees and source archives
    return Path(__file__).resolve().parent / "test_data"


@pytest.fixture
def snapshot(snapshot):
    current_backend = pd.options.plotting.backend
    if current_backend == "ms_matplotlib":
        return snapshot.use_extension(testing.MatplotlibSnapshotExtension)
    elif current_backend == "ms_bokeh":
        return snapshot.use_extension(testing.BokehSnapshotExtension)
    elif current_backend == "ms_plotly":
        return snapshot.use_extension(testing.PlotlySnapshotExtension)
    else:
        raise ValueError(f"Backend {current_backend} not supported")


@pytest.fixture(
    scope="function", autouse=True, params=["ms_matplotlib", "ms_bokeh", "ms_plotly"]
)
def load_backend(request):
    import pandas as pd

    # skip backends whose plotting library is not installed
    pytest.importorskip(request.param.removeprefix("ms_"))
    pd.set_option("plotting.backend", request.param)
    yield

    pd.reset_option("plotting.backend")


@pytest.fixture
def featureMap_data(test_path):
    return pd.read_csv(test_path / "ionMobilityTestFeatureDf.tsv", sep="\t")


@pytest.fixture
def chromatogram_data(test_path):
    return pd.read_csv(test_path / "ionMobilityTestChromatogramDf.tsv", sep="\t")


@pytest.fixture
def spectrum_data(test_path):
    return pd.read_csv(test_path / "TestSpectrumDf.tsv", sep="\t")

@pytest.fixture
def spectrum_data2(test_path):
    return pd.read_csv(test_path / "TestSpectrumDf2.tsv", sep="\t")

@pytest.fixture
def chromatogram_features(test_path):
    return pd.read_csv(test_path / "ionMobilityTestChromatogramFeatures.tsv", sep="\t")

@pytest.fixture(autouse=True)
def close_plots():
    """Close all plots after each test to prevent GUI hangs"""
    yield
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close('all')
