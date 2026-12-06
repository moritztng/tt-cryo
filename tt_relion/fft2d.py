"""Backward-compatibility shim for ``tt_cryo.primitives.fft2d``."""

import sys
from tt_cryo.primitives import fft2d as _target

sys.modules[__name__] = _target
