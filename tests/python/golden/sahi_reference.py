"""Golden-test helpers. The implementation lives in benchmarks/python/bench_common.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks" / "python"))

from bench_common import (  # noqa: E402,F401
    EPS,
    _metric,
    _same_bucket_pairs,
    ambiguous_pairs,
    count_exact_ties,
    drop_ambiguous,
    phase2_ambiguous_keepers,
    predictions_to_array,
    sahi_groups,
    sahi_merged,
    sahi_merged_from_predictions,
    sahi_nmm_pr1524,
    sahi_post,
    sv_nms_mask,
    sv_nmm_groups,
    sv_with,
    to_object_predictions,
    to_sahi_predictions,
)
