"""Backward-compatibility shim for ``tt_microscopy.primitives.fft2d``."""

import sys
from tt_microscopy.primitives import fft2d as _target

sys.modules[__name__] = _target
