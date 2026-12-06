"""Backward-compatibility shim for ``tt_cryo.refine.record``."""

import sys
from tt_cryo.refine import record as _target

sys.modules[__name__] = _target
