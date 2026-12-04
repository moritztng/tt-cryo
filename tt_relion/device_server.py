"""Backward-compatibility shim for ``tt_microscopy.refine.device_server``."""

if __name__ == "__main__":
    from tt_microscopy.refine.device_server import main

    main()
else:
    import sys
    from tt_microscopy.refine import device_server as _target

    sys.modules[__name__] = _target
