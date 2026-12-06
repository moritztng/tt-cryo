"""Backward-compatibility shim for ``tt_cryo.primitives.kdir``."""

import sys
from tt_cryo.primitives import kdir as _target

sys.modules[__name__] = _target
