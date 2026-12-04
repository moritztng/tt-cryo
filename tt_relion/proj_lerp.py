"""Backward-compatibility shim for ``tt_microscopy.refine.proj_lerp``."""

import sys
from tt_microscopy.refine import proj_lerp as _target

sys.modules[__name__] = _target
