"""Backward-compatibility shim for ``tt_cryo.refine.relion``."""

import sys
from tt_cryo.refine import relion as _target

sys.modules[__name__] = _target
