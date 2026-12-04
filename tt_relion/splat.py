"""Backward-compatibility shim for ``tt_microscopy.refine.splat``."""

import sys
from tt_microscopy.refine import splat as _target

sys.modules[__name__] = _target
