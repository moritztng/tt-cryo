"""Backward-compatibility shim for ``tt_cryo.refine.proj_lerp``."""

import sys
from tt_cryo.refine import proj_lerp as _target

sys.modules[__name__] = _target
