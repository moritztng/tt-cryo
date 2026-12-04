"""Backward-compatibility shim for ``tt_microscopy.primitives.device``."""

import sys
from tt_microscopy.primitives import device as _target

sys.modules[__name__] = _target
