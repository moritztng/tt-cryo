"""Backward-compatibility shim for ``tt_microscopy.refine.record``."""

import sys
from tt_microscopy.refine import record as _target

sys.modules[__name__] = _target
