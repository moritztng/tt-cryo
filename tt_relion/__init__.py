"""Backward-compatibility shim for ``tt_microscopy``.

Import from ``tt_microscopy`` directly in new code.
"""

from tt_microscopy import __version__

__all__ = ["__version__"]
