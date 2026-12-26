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

def find_git_directory(start_path):
    """Find the full path to the nearest '.git' directory by climbing up the directory tree.

    Args:
        start_path (str or Path, optional): The starting path for the search. If not provided,
            the current working directory is used.

    Returns:
        Path or None: The full path to the '.git' directory if found, or None if not found.
    """
    # If start_path is not provided, use the current working directory
    start_path = Path(start_path)
    # Iterate through parent directories until .git is found
    current_path = start_path
    while current_path:
        git_path = current_path / ".git"
        if git_path.exists():
            return git_path.resolve()
        if current_path.parent == current_path:
            break  # reached the filesystem root
        current_path = current_path.parent

    # If .git is not found in any parent directory, return None
    return None


@pytest.fixture
def test_path():
    git_directory = find_git_directory(Path(__file__).resolve())
    if git_directory is None:
        # no .git, for example in a source tarball
        return Path(__file__).resolve().parent / "test_data"
    return git_directory.parent / "test" / "test_data"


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
