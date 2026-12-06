"""Backward-compatibility shim for ``tt_cryo.refine.resident``."""

import sys
from tt_cryo.refine import resident as _target

sys.modules[__name__] = _target
