"""Backward-compatibility shim for ``tt_cryo.refine.prep``."""

import sys
from tt_cryo.refine import prep as _target

sys.modules[__name__] = _target
