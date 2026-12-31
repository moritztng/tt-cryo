"""Device-only branches never run on a CPU host, so check their global names statically."""

import builtins
import importlib
import pkgutil
import symtable
from pathlib import Path

import tt_cryo


def _unresolved(table, defined):
    for sym in table.get_symbols():
        if sym.is_referenced() and sym.is_global() and sym.get_name() not in defined:
            yield f"{table.get_name()}: {sym.get_name()}"
    for child in table.get_children():
        yield from _unresolved(child, defined)


def test_no_undefined_global_names():
    missing = []
    for info in pkgutil.walk_packages(tt_cryo.__path__, "tt_cryo."):
        try:
            module = importlib.import_module(info.name)
        except ImportError:
            continue
        path = Path(getattr(module, "__file__", "") or "")
        if path.suffix != ".py":
            continue
        table = symtable.symtable(path.read_text(), str(path), "exec")
        # names bound at module level under a condition count as defined
        bound = {s.get_name() for s in table.get_symbols() if s.is_imported() or s.is_assigned()}
        defined = set(vars(module)) | set(vars(builtins)) | bound
        missing += [f"{info.name} {m}" for m in _unresolved(table, defined)]
    assert not missing, "\n".join(missing)
