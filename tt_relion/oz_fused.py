"""Backward-compatibility shim for ``tt_cryo.refine.oz_fused``."""

import sys
from tt_cryo.refine import oz_fused as _target

sys.modules[__name__] = _target
