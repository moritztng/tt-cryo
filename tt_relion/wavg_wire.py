"""Backward-compatibility shim for ``tt_microscopy.refine.wavg_wire``."""

import sys
from tt_microscopy.refine import wavg_wire as _target

sys.modules[__name__] = _target
