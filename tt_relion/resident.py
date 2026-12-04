"""Backward-compatibility shim for ``tt_microscopy.refine.resident``."""

import sys
from tt_microscopy.refine import resident as _target

sys.modules[__name__] = _target
