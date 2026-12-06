"""Backward-compatibility shim for ``tt_cryo.cli``."""

if __name__ == "__main__":
    from tt_cryo.cli import main

    raise SystemExit(main())
else:
    import sys
    from tt_cryo import cli as _target

    sys.modules[__name__] = _target
