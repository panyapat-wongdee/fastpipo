"""Golden-test helpers. The implementation lives in benchmarks/harness/references.py."""

from benchmarks.harness.references import (  # noqa: E402,F401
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
    runnable_sahi_rules,
    sahi_post,
    sahi_post_rule,
    sv_nms_mask,
    sv_nmm_groups,
    sv_with,
    to_object_predictions,
    to_sahi_predictions,
)
