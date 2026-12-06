"""Backward-compatibility shim for ``tt_cryo.refine.sums``."""

import sys
from tt_cryo.refine import sums as _target

sys.modules[__name__] = _target
