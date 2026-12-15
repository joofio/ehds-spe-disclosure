"""F4: communication cost of a package (methods_spec 13.7.6)."""
from __future__ import annotations

import gzip
import json

import numpy as np

from .local import Package


def _bytes_part(name: str, a: np.ndarray, dp_on: bool) -> int:
    a = np.asarray(a)
    if name == "tab_ids":
        return int(a.size * 8)                                   # int64 lattice ids
    if np.issubdtype(a.dtype, np.integer) or name.startswith(("tab:", "rob:", "risk", "other:", "marg")):
        return int(a.size * 4)                                   # int32 counts (also fractional ones are shipped as counts)
    return int(a.size * 8)                                       # float64


def package_size(pkg: Package) -> dict:
    by = {k: _bytes_part(k, v, pkg.meta.get("dp", False)) for k, v in pkg.parts.items()}
    num = {k: int(np.asarray(v).size) for k, v in pkg.parts.items()}
    js = json.dumps({k: np.asarray(v).tolist() for k, v in pkg.parts.items()})
    return dict(n_numbers=int(sum(num.values())), bytes_raw=int(sum(by.values())),
                bytes_gzip=len(gzip.compress(js.encode())), bytes_by_part=by, numbers_by_part=num)
