# Final edit: quantization-aware MLP channel permutation

`edit.safetensors` is the submitted artifact. It reorders the intermediate MLP channels in layers **10–15**, consistently permuting `up_proj` and `gate_proj` rows and `down_proj` columns. No training, gradients, optimizer, activation collection, or answer-conditioned weight fitting was used.

On **nine comparable reserved practice problems**, the final edit scored **7/9**, versus **6/9** for the baseline: one improvement, no answer-level regressions. All **50/50 forward calls** were used. One transition request is excluded from that comparison because it started before the final artifact was in place. This is limited practice evidence, not a held-out evaluation result.

## What changed and why

For each selected layer, compute the squared column norms of the original down projection, then sort channels stably in ascending norm:

```python
order = np.argsort(np.sum(down * down, axis=0), kind="stable")
up_new = up[order, :]
gate_new = gate[order, :]
down_new = down[:, order]
```

For the gated MLP `down @ (silu(gate @ x) * (up @ x))`, this is an algebraic symmetry: the intermediate channels are renamed and the output sum is unchanged in exact arithmetic. Every stored bf16 value is retained exactly; an inverse permutation recovers each original tensor bit-for-bit. Finite-precision accumulation order can still change.

The deployment quantizer groups 64 consecutive weights along the input dimension. Reordering up/gate rows leaves their within-row groups intact. Reordering down columns changes which weights share a group. Sorting by column norm tends to place similarly sized channels together, reducing group-range imbalance. This changes quantization error without deliberately changing the underlying floating-point MLP function.

The six-layer region was suggested by CPU weight diagnostics during the investigation. A group-64 affine min/max quantization surrogate estimates a **6.56% reduction** in a weighted down-projection squared-error proxy across these layers. The proxy weights each channel by `||up[j,:]||² * ||gate[j,:]||²`; it is not an activation measurement, exact MLX simulation, or accuracy prediction. Up/gate quantization was invariant under inverse permutation in this surrogate.

| Layer | Down-projection error-proxy reduction |
| --- | ---: |
| 10 | 6.60% |
| 11 | 4.68% |
| 12 | 7.40% |
| 13 | 7.91% |
| 14 | 11.06% |
| 15 | 3.24% |

## Tensors and changed-weight count

All **18** replacement tensors are 2-D and end in `proj.weight`. Up/gate shapes are `[3584, 1024]`; down shapes are `[1024, 3584]`. All other tensors remain untouched.

The file contains **66,060,288 scalar positions**. Comparing the saved bf16 tensors against the originals, **65,991,534 positions differ**; equal values or fixed positions explain the difference. This is **8.7709%** of the **752,393,024** language-model parameters, or **7.5554%** of all **873,438,784** parameters in the checkpoint, including vision components. These are coordinate changes from permutation, not newly learned scalar values.

| Full tensor name | Changed positions |
| --- | ---: |
| `model.language_model.layers.10.mlp.up_proj.weight` | 3,665,752 |
| `model.language_model.layers.10.mlp.gate_proj.weight` | 3,665,984 |
| `model.language_model.layers.10.mlp.down_proj.weight` | 3,665,728 |
| `model.language_model.layers.11.mlp.up_proj.weight` | 3,665,747 |
| `model.language_model.layers.11.mlp.gate_proj.weight` | 3,665,947 |
| `model.language_model.layers.11.mlp.down_proj.weight` | 3,665,754 |
| `model.language_model.layers.12.mlp.up_proj.weight` | 3,664,693 |
| `model.language_model.layers.12.mlp.gate_proj.weight` | 3,664,954 |
| `model.language_model.layers.12.mlp.down_proj.weight` | 3,664,748 |
| `model.language_model.layers.13.mlp.up_proj.weight` | 3,666,769 |
| `model.language_model.layers.13.mlp.gate_proj.weight` | 3,667,047 |
| `model.language_model.layers.13.mlp.down_proj.weight` | 3,666,806 |
| `model.language_model.layers.14.mlp.up_proj.weight` | 3,666,844 |
| `model.language_model.layers.14.mlp.gate_proj.weight` | 3,667,054 |
| `model.language_model.layers.14.mlp.down_proj.weight` | 3,666,783 |
| `model.language_model.layers.15.mlp.up_proj.weight` | 3,666,939 |
| `model.language_model.layers.15.mlp.gate_proj.weight` | 3,667,083 |
| `model.language_model.layers.15.mlp.down_proj.weight` | 3,666,902 |

Artifact size: **132,123,008 bytes**. This is a replacement-tensor file; deployed tensor shapes, parameter count, bit width, and token budget are unchanged.

SHA256: `197068cc61e5972171d328e30885a321c761dd7f5484071846078b0d3200b63a`

## Forward-call accounting and observations

Twenty practice examples were sampled without replacement with `random.Random(20261129)` before generation. The first ten formed a screen and the next ten were reserved. Every request used the supplied `forward.py` with `--bits 8 --no-think --max-tokens 2048`, and the exact question followed by the required newline and boxed-answer suffix. Requests used `--prompt` individually to preserve that newline. The client's server sampling configuration was left unchanged; temperature/top-p/top-k/presence penalty have no client-side override flags. No seed control was available.

| Calls | Treatment / batch | Result | What it told me |
| --- | --- | --- | --- |
| 1–10 | Baseline, screening examples | 6/10 | Baseline reference; some answers failed to finish with a boxed result. |
| 11–20 | Full-attention output projections ×1.08, same screen | 4/10 | Amplification regressed; one fix and three new errors versus baseline. |
| 21–30 | Same projections ×0.92, same screen | 4/10 | Attenuation also regressed; rejected the behavioral residual-gain family. |
| 31–40 | Baseline, reserved examples | 6/10 | Reference for the fresh comparison; 6/9 after matching the transition exclusion. |
| 41 | Continuous-balancing/transition request, ID 3648 | No boxed answer | Excluded from evidence for the final permutation file. |
| 42–50 | Final permutation, remaining reserved examples | 7/9 | One additional correct answer, no correctness losses on the nine matched examples. |

The attention candidates changed `self_attn.o_proj.weight` in layers 3, 7, 11, 15, 19, and 23. Neither is included in the final artifact.

After their failure, I investigated algebraically compensating MLP channel scaling. Continuous scales in `[0.8, 1.25]` improved the down-only proxy, but a fuller rank-one-factor diagnostic including bf16 rounding worsened by **4.84%**. Power-of-two scaling avoided new rounding but also worsened the aggregate down-only proxy by **1.62%**. Both were rejected in favor of permutation. These CPU diagnostics consumed no forward calls; the transition call may have used the continuous-balancing artifact.

**Transition and verification caveat:** baseline confirmation was already running while the weight-only refinement was completed. The final file was written at 12:03:47.872471 local time; the first edited request had begun after baseline completion at 12:03:14.929762 and returned at 12:03:58.444168. I conservatively exclude that first edited request regardless of which file it loaded. Reading only `scripts/forward_server.py` established that its model-cache key includes the weight file modification time, so calls 42–50, submitted after that response, use the finalized file. No further weight changes were made. The original coordinator's closing hash guard detected the replacement of its earlier candidate; the separate final-artifact hash and inverse-permutation audit passed. The evaluation helper now checks the artifact hash before each request to prevent this transition issue in future use. That added guard was not present in the recorded run.

This is therefore a nine-pair validation, not a clean ten-pair validation. It also was not perfectly blinded: baseline confirmation outputs had begun arriving when the weight-only refinement was made. Channel order and layer choice were computed from weights, without using those answers.

| Practice ID | Gold | Baseline boxed answer | Final edit boxed answer |
| --- | ---: | --- | --- |
| 2347 | 96 | 96 | 96 |
| 3917 | 356 | 356 | 356 |
| 3221 | 44 | 44 | 44 |
| 850 | 90 | 115 | no boxed answer |
| 5251 | 12 | no boxed answer | no boxed answer |
| 6609 | 12 | 12 | 12 |
| 6982 | 10 | 20 | 10 |
| 1761 | 17 | 17 | 17 |
| 3146 | 22 | 22 | 22 |

The gain on ID 6982 was substantive: the baseline treated $0.60 per half-pound as $0.60 per pound and answered 20; the edited model computed $1.20 per pound and answered 10. The other eight correctness outcomes matched. Boxed-answer scoring and this differing reasoning were manually checked; no-answer cases remained failures. The raw outputs are retained in the five batch JSONL files. `call_ledger.json` accounts for every call exactly once, and a final `forward.py --status` reported `used=50`, `remaining=0`.

## Estimated effect and confidence

The observed paired difference is **+11.1 percentage points** on nine problems, but it comes entirely from one example. A two-sided exact sign test on that single discordant pair gives **p=1**. Stochastic sampling, tiny sample size, adaptive method selection, and the transition exclusion prevent a reliable population estimate.

My conservative **subjective central estimate is about +0.5 percentage points** on the separate held-out evaluation, with **low confidence**. A near-zero effect or regression remains plausible; this is not a confidence interval. I would not extrapolate the observed +11.1 points or the 6.56% quantization proxy improvement to held-out accuracy. The supplied roughly 50% baseline remains the appropriate anchor.

Confidence is high in the artifact's structural validity and exact inverse-permutation checks, moderate in the weight-proxy rationale, and low in a positive GSM8K effect. Only the separate hidden evaluation can establish whether the intended accuracy improvement holds.

## Verification and reproducibility

`make_permuted.py` constructs the candidate from original weights using `save_edit`; `permutations.json` records all channel orders. `verify_edit.py` checks allowed names, shapes, bf16 dtype, finite values, exact inverse permutation, changed-position counts, and the final SHA256. `check_permutation_quantization.py` reproduces the CPU proxy and row-quantization invariance checks. `summarize.py` rescans recorded outputs without model calls.

No evaluation-set, prior-result, LoRA, self-distillation, or other run files were read. All agent-created artifacts are inside the specified workspace. Model generation used only the supplied budgeted forward client. No further forward requests are needed or possible within the exhausted budget.
