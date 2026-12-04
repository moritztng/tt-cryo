"""Backward-compatibility shim for ``tt_microscopy.refine.fast_ops``."""

import sys
from tt_microscopy.refine import fast_ops as _target

sys.modules[__name__] = _target
