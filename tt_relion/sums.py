"""Backward-compatibility shim for ``tt_microscopy.refine.sums``."""

import sys
from tt_microscopy.refine import sums as _target

sys.modules[__name__] = _target
