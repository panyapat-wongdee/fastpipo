"""Compatibility shim for the old scripts (deleted with them in v0.17): everything now lives in benchmarks/harness."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.harness import models as _models  # noqa: E402
from benchmarks.harness import references as _references  # noqa: E402
from benchmarks.harness import report as _report  # noqa: E402
from benchmarks.harness import timing as _timing  # noqa: E402

for _m in (_references, _models, _timing, _report):
    globals().update({k: v for k, v in vars(_m).items() if not k.startswith("__")})
