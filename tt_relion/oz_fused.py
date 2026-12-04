"""Backward-compatibility shim for ``tt_microscopy.refine.oz_fused``."""

import sys
from tt_microscopy.refine import oz_fused as _target

sys.modules[__name__] = _target
