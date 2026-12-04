"""Backward-compatibility shim for ``tt_microscopy.primitives.kdir``."""

import sys
from tt_microscopy.primitives import kdir as _target

sys.modules[__name__] = _target
