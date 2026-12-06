"""Backward-compatibility shim for ``tt_cryo.refine.wavg_wire``."""

import sys
from tt_cryo.refine import wavg_wire as _target

sys.modules[__name__] = _target
