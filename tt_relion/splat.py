"""Backward-compatibility shim for ``tt_cryo.refine.splat``."""

import sys
from tt_cryo.refine import splat as _target

sys.modules[__name__] = _target
