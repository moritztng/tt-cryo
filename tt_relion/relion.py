"""Backward-compatibility shim for ``tt_microscopy.refine.relion``."""

import sys
from tt_microscopy.refine import relion as _target

sys.modules[__name__] = _target
