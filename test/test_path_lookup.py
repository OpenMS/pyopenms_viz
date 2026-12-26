"""TEST_DATA_PATH finds the test data or raises, instead of looping forever (#235)."""

from pathlib import Path

import pytest

from pyopenms_viz import TEST_DATA_PATH


def test_test_data_path_in_repo(monkeypatch):
    test_dir = Path(__file__).resolve().parent
    monkeypatch.chdir(test_dir)
    assert TEST_DATA_PATH() == test_dir / "test_data"


def test_test_data_path_outside_repo_raises(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Could not find the test directory"):
        TEST_DATA_PATH()
