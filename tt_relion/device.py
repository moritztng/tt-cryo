"""Backward-compatibility shim for ``tt_cryo.primitives.device``."""

import sys
from tt_cryo.primitives import device as _target

sys.modules[__name__] = _target
