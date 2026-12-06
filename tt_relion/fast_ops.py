"""Backward-compatibility shim for ``tt_cryo.refine.fast_ops``."""

import sys
from tt_cryo.refine import fast_ops as _target

sys.modules[__name__] = _target
