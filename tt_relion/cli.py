"""Backward-compatibility shim for ``tt_microscopy.cli``."""

if __name__ == "__main__":
    from tt_microscopy.cli import main

    raise SystemExit(main())
else:
    import sys
    from tt_microscopy import cli as _target

    sys.modules[__name__] = _target
