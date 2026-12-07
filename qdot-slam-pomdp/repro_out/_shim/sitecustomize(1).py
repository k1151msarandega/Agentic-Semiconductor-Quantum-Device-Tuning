import os, builtins
_SRC, _DST = "/home/claude/results", os.environ.get("QDOT_RESULTS", "")
def _r(p):
    return (_DST + p[len(_SRC):]) if (_DST and isinstance(p, str) and (p == _SRC or p.startswith(_SRC + "/"))) else p
if _DST:
    _ex, _mk, _op = os.path.exists, os.makedirs, builtins.open
    os.path.exists = lambda p: _ex(_r(p)); os.makedirs = lambda p, *a, **k: _mk(_r(p), *a, **k)
    builtins.open = lambda f, *a, **k: _op(_r(f), *a, **k)
    try:
        import numpy as _np
        _ld, _sv = _np.load, _np.savez; _np.load = lambda f, *a, **k: _ld(_r(f), *a, **k); _np.savez = lambda f, *a, **k: _sv(_r(f), *a, **k)
    except Exception: pass
