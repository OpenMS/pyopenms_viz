"""
pyopenms_viz/constants
~~~~~~~~~~~~~~~~~~
"""

import os

# Lists the icons explicitly: they are loaded lazily, so a star import would
# not pick them up otherwise
__all__ = [
    "PYOPENMS_VIZ_DIRNAME",
    "PEAK_BOUNDARY_ICON",
    "FEATURE_BOUNDARY_ICON",
    "IS_SPHINX_BUILD",
    "IS_NOTEBOOK",
]

PYOPENMS_VIZ_DIRNAME = os.path.dirname(__file__)

######################
## Icons
# Opened on first access only (they need Pillow, which only the bokeh backend
# uses), so importing pyopenms_viz does not require Pillow.
_ICON_FILES = {
    "PEAK_BOUNDARY_ICON": "assets/img/peak_boundary.png",
    "FEATURE_BOUNDARY_ICON": "assets/img/feature_boundary.png",
}


def __getattr__(name):
    if name in _ICON_FILES:
        from PIL import Image

        icon = Image.open(
            os.path.normpath(os.path.join(PYOPENMS_VIZ_DIRNAME, _ICON_FILES[name]))
        )
        globals()[name] = icon  # cache, later lookups skip __getattr__
        return icon
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


######################
## Determine if running in SPHINX build
IS_SPHINX_BUILD = False
try:
    import sphinx

    IS_SPHINX_BUILD = hasattr(sphinx, "application")
except ImportError:
    pass  # Not running SPHINX


######################
## Determine if running in Jupyter Notebook
IS_NOTEBOOK = False
if "JPY_PARENT_PID" in os.environ:
    IS_NOTEBOOK = True
