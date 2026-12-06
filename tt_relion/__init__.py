"""Backward-compatibility shim for ``tt_cryo``.

Import from ``tt_cryo`` directly in new code.
"""

from tt_cryo import __version__

__all__ = ["__version__"]
