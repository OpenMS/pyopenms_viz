"""
test/test_path_lookup
~~~~~~~~~~~~~~~~~~~~~
The directory lookups in test/conftest.py, docs/conf.py and
pyopenms_viz.TEST_DATA_PATH climb parent folders. They must stop at the
filesystem root instead of looping forever when the folder is not found,
and they must find the repository in a git worktree (where .git is a file)
or fall back to the source tree when there is no .git at all.
See https://github.com/OpenMS/pyopenms_viz/issues/235
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = 30  # seconds, a looping lookup is killed and fails the test


@pytest.fixture(autouse=True)
def load_backend():
    """Override the conftest fixture: these tests do not depend on the plotting backend"""
    yield


def run_lookup(code, *args, cwd=None):
    """Run a lookup in a subprocess so that a hang fails instead of blocking pytest"""
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, *map(str, args)],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"lookup did not finish within {TIMEOUT} seconds")
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


CONFTEST_LOOKUP = """
import importlib.util
import sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("conftest", sys.argv[1])
conftest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conftest)
print(conftest.find_git_directory(Path(sys.argv[2])))
"""

DOCS_LOOKUP = """
import ast
import sys
from pathlib import Path
# docs/conf.py imports plotly, which is optional, so only load the function
source = Path(sys.argv[1]).read_text()
functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)]
function = [f for f in functions if f.name == "find_git_directory"][0]
namespace = {"Path": Path}
exec(compile(ast.Module(body=[function], type_ignores=[]), sys.argv[1], "exec"), namespace)
print(namespace["find_git_directory"](Path(sys.argv[2])))
"""

TEST_DATA_LOOKUP = """
import pyopenms_viz
try:
    print(pyopenms_viz.TEST_DATA_PATH())
except ValueError as e:
    print("ValueError:", e)
"""


def make_tree(root, git):
    """Create root/pkg/test and put a .git directory, a .git file or nothing in root"""
    start = root / "pkg" / "test"
    start.mkdir(parents=True)
    if git == "dir":
        (root / ".git").mkdir()
    elif git == "file":
        (root / ".git").write_text("gitdir: /somewhere/else/.git/worktrees/pkg\n")
    return start


def enclosing_git(path):
    """Return the nearest .git (directory or file) above path, or None"""
    for parent in path.resolve().parents:
        if (parent / ".git").exists():
            return (parent / ".git").resolve()
    return None


LOOKUPS = [
    pytest.param(CONFTEST_LOOKUP, REPO_ROOT / "test" / "conftest.py", id="conftest"),
    pytest.param(DOCS_LOOKUP, REPO_ROOT / "docs" / "conf.py", id="docs_conf"),
]

GIT_KINDS = pytest.mark.parametrize("git", ["dir", "file", None], ids=["git_dir", "git_file", "no_git"])


@pytest.mark.parametrize("code, source", LOOKUPS)
def test_find_git_directory_in_checkout(code, source):
    git_dir = REPO_ROOT / ".git"
    if not git_dir.exists():
        pytest.skip("not a git checkout")
    out = run_lookup(code, source, REPO_ROOT / "test")
    assert out == str(git_dir.resolve())


@pytest.mark.parametrize("code, source", LOOKUPS)
@GIT_KINDS
def test_find_git_directory_stops_at_root(code, source, git, tmp_path):
    start = make_tree(tmp_path, git)
    out = run_lookup(code, source, start)
    if git is not None:
        # a .git directory (regular checkout) and a .git file (worktree) are both found
        assert out == str((tmp_path / ".git").resolve())
    else:
        # nothing below tmp_path: an enclosing repository may still have a .git
        enclosing = enclosing_git(tmp_path)
        assert out == (str(enclosing) if enclosing else "None")


FIXTURE_PATH_TEST = (
    "import pytest\n"
    "\n"
    "\n"
    "@pytest.fixture(autouse=True)\n"
    "def load_backend():\n"
    "    # these checks do not need a plotting backend\n"
    "    yield\n"
    "\n"
    "\n"
    "def test_fixture_path(test_path):\n"
    "    assert test_path.is_dir()\n"
    "    print(test_path)\n"
)

DOCS_SETUP = """
import importlib.util
import sys
import types
# docs/conf.py imports plotly, which is optional, so stub it when it is missing
try:
    import plotly.io
except ImportError:
    plotly = types.ModuleType("plotly")
    pio = types.ModuleType("plotly.io")
    pio.renderers = types.SimpleNamespace(default=None)
    plotly.io = pio
    sys.modules["plotly"] = plotly
    sys.modules["plotly.io"] = pio
spec = importlib.util.spec_from_file_location("docs_conf", sys.argv[1])
conf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conf)

class App:
    def add_css_file(self, name):
        pass

conf.setup(App())
"""


def run_fixture_path_test(root):
    """Run the test_path fixture through pytest inside root and return its stdout"""
    (root / "test" / "test_fixture_path.py").write_text(FIXTURE_PATH_TEST)
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-s", "-q",
             "test/test_fixture_path.py"],
            cwd=root,
            env=dict(os.environ, PYTHONPATH=str(REPO_ROOT)),
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"pytest did not finish within {TIMEOUT} seconds")
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def make_source_tree(root, git):
    """Copy test/conftest.py and test/test_data into root and add the given .git"""
    shutil.copytree(REPO_ROOT / "test" / "test_data", root / "test" / "test_data")
    shutil.copy(REPO_ROOT / "test" / "conftest.py", root / "test" / "conftest.py")
    if git == "dir":
        (root / ".git").mkdir()
    elif git == "file":
        (root / ".git").write_text("gitdir: /somewhere/else/.git/worktrees/root\n")


def test_test_path_fixture_in_checkout(test_path):
    assert test_path == REPO_ROOT / "test" / "test_data"
    assert test_path.is_dir()


@GIT_KINDS
def test_test_path_fixture_without_git_dir(git, tmp_path):
    if git is None and enclosing_git(tmp_path) is not None:
        pytest.skip("temporary directory is inside a git repository")
    make_source_tree(tmp_path, git)
    # run the fixture through pytest itself inside the copied tree
    out = run_fixture_path_test(tmp_path)
    assert str(tmp_path / "test" / "test_data") in out


ENCLOSING_GIT = pytest.mark.parametrize("git", ["dir", "file"], ids=["git_dir", "git_file"])


@ENCLOSING_GIT
def test_paths_in_source_tree_inside_other_repository(git, tmp_path):
    """A source archive unpacked inside another repository keeps its own test and docs paths"""
    # the enclosing repository has its own test data and gallery templates
    if git == "dir":
        (tmp_path / ".git").mkdir()
    else:
        (tmp_path / ".git").write_text("gitdir: /somewhere/else/.git/worktrees/outer\n")
    (tmp_path / "test" / "test_data").mkdir(parents=True)
    (tmp_path / "docs" / "gallery_scripts_template").mkdir(parents=True)

    source = tmp_path / "pyopenms_viz-src"
    make_source_tree(source, None)
    shutil.copytree(
        REPO_ROOT / "docs" / "gallery_scripts_template",
        source / "docs" / "gallery_scripts_template",
    )
    shutil.copy(REPO_ROOT / "docs" / "conf.py", source / "docs" / "conf.py")

    out = run_fixture_path_test(source)
    assert str(source / "test" / "test_data") in out
    assert str(tmp_path / "test" / "test_data") not in out

    run_lookup(DOCS_SETUP, source / "docs" / "conf.py")
    assert (source / "docs" / "gallery_scripts" / "GALLERY_HEADER.rst").is_file()
    assert not (tmp_path / "docs" / "gallery_scripts").exists()


def test_test_data_path_in_repo():
    out = run_lookup(TEST_DATA_LOOKUP, cwd=REPO_ROOT / "test")
    assert out == str((REPO_ROOT / "test" / "test_data").resolve())


def test_test_data_path_outside_repo_raises(tmp_path):
    if any((p / "test" / "test_data").is_dir() for p in [tmp_path, *tmp_path.resolve().parents]):
        pytest.skip("temporary directory is inside a checkout with test data")
    out = run_lookup(TEST_DATA_LOOKUP, cwd=tmp_path)
    assert out == "ValueError: Could not find the test directory."
