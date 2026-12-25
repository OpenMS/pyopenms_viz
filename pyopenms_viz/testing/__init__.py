"""
massdash/testing
~~~~~~~~~~~~~~~~

This package contains classes for testing massdash. SnapShotExtension classes are based off of syrupy snapshots
"""

import importlib

__all__ = [
    "MatplotlibSnapshotExtension",
    "BokehSnapshotExtension",
    "NumpySnapshotExtension",
    "PandasSnapshotExtension",
    "PlotlySnapshotExtension",
]


def __getattr__(name):
    # Load an extension on first use, so that using one of them does not require
    # the plotting libraries of the others
    if name in __all__:
        extension = getattr(importlib.import_module(f"{__name__}.{name}"), name)
        # the import above bound this name to the submodule, replace it with the class
        globals()[name] = extension
        return extension
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
