"""Backward-compatibility shim for ``tt_microscopy.refine.prep``."""

import sys
from tt_microscopy.refine import prep as _target

sys.modules[__name__] = _target
