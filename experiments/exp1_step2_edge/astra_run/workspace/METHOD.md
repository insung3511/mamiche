# Final method

The submitted edit is the MLP channel permutation described in REPORT.md, not either attention scaling candidate or the unsubmitted continuous-balancing candidate.

For layers 10–15, sort intermediate channels by ascending original down-projection column squared norm. Apply that same stable permutation to up/gate rows and down columns. The original bf16 values are preserved exactly. All three projections must be replaced together.

The original experiment_plan.json captures the first screening plan. Both behavioral candidates scored 4/10 versus 6/10 baseline and were rejected. Weight-only diagnostics then motivated quantization-oriented algebraic edits. Continuous balancing and power-of-two balancing had adverse proxy results; permutation improved the weighted down-projection error proxy by 6.56%.

One request overlapped the final artifact transition and is excluded. Calls 42–50 evaluated the unchanged final artifact; the server caches by path plus file mtime. The corresponding nine baseline responses give the valid comparison: baseline 6/9, final edit 7/9. The original coordinator detected its stale earlier-candidate hash at shutdown; final artifact validation passed independently. The evaluation helper was subsequently hardened against mid-batch file changes.

REPORT.md, selection.json, call_ledger.json, final_audit.json, and permutation_quantization_audit.json contain the final evidence and limitations. No held-out gain is established by this small sample.
