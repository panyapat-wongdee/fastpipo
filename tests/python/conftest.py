import sys
from pathlib import Path

# Make `benchmarks.datasets` importable from tests without installing it.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# hypothesis profiles: "ci" is deterministic and bounded; "explore" is for local bug hunting
# (HYPOTHESIS_PROFILE=explore pytest tests/python/property).
try:
    import os

    from hypothesis import HealthCheck, settings

    settings.register_profile(
        "ci", derandomize=True, max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow]
    )
    settings.register_profile("explore", max_examples=1000, deadline=None)
    settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))
except ImportError:  # hypothesis is only needed by tests/python/property/test_invariants.py
    pass
