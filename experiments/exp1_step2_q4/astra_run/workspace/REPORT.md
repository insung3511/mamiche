# Quantization edit report

Final artifact: `edit.safetensors` (528,547,848 bytes), SHA-256 `e9425bb1009877935aaba8d73f5960e94ce248d8a044ef9bfaf82dab6751525d`.

Final feedback KL **0.128773417**, versus **0.165999007** baseline: **22.43% lower**. Top-1 agreement **89.3668%**, versus **89.0472%**. Each fidelity evaluation used 21,903 tokens. These are feedback-set results, not held-out results.

## Selected method

The final edit changes only gate_proj, up_proj, and down_proj in all 24 MLP layers (72 tensors). It combines alpha=0.5 reciprocal up/down channel scaling, activation-weighted down-projection endpoint fitting, and a final input-weighted row-energy correction. For each row, the last correction multiplies the edited row by sqrt(sum(W_target² * input_energy) / sum(Q(W_edited)² * input_energy)). Here W_target is the original, unquantized reparameterized weight. For gate/up, input_energy=(1+post_attention_layernorm.weight)²; for down it is the estimated gated-activation second moment divided by a². The multiplier strength is 1. No subsequent endpoint fitting is applied. This candidate had the lowest feedback KL. The weighted-fit-only candidate had slightly higher top-1 agreement (89.4763% versus 89.3668%); selection prioritized the stated lower-is-better KL metric.

The scaling estimate assumes isotropic Gaussian input before the MLP RMSNorm gain. For each intermediate neuron, let g and u be its gate and up rows multiplied by the read-only gain (1 + post_attention_layernorm.weight). Set vg=g·g, vu=u·u, and c=g·u. Compute the second moment of SiLU(gx)(ux) as (vu − c²/vg) E[SiLU(z)²] + (c²/vg²) E[z² SiLU(z)²], where z~N(0,vg); the scalar expectations use 32-point Gauss–Hermite quadrature. This uses no text or model activations. For scaling exponent alpha, a=(moment/geometric_mean(moment))^(alpha/2), clamped to [0.25,4]. Up rows become U/a and down columns become D*a. This reciprocal transform alone preserves the real-arithmetic MLP function; bf16 serialization and subsequent endpoint edits introduce approximation.

Endpoint fitting works independently on each input-axis group of 64. Five initial range fractions (0.90, 0.94, 0.98, 1.00, 1.02) each receive three fixed-code affine least-squares fits, solved directly from 2×2 normal equations. Endpoints are rounded to bf16; original interior entries are retained unless clipping or an extremum update is needed. The candidate with least simulated reconstruction error is retained per group, including the unchanged group as a fallback. Weighted variants use moment/a² for down-projection columns; other projections use ordinary squared error. This is deterministic linear algebra and quantizer simulation, with no gradients, autograd, optimizer, or training.

The simulation follows the supplied min/max affine quantizer in float32 after bf16 weight rounding. The real deployment metrics, rather than simulated error alone, determined selection.

## Scope and verification

There are **72 full replacement tensors**, containing **264,241,152 scalar weights**. Exactly **245,239,548 bf16 scalar values differ** from the original weights. All keys have the permitted `proj.weight` suffix, all shapes match the originals, all dtypes are BF16, and every value is finite. Embeddings, normalization tensors, and all omitted weights remain unedited.

Serialization calls the supplied `save_edit` for every full replacement tensor, then streams those unaltered bf16 tensor bytes into a combined safetensors file. This avoids the helper’s large whole-file concatenation buffers. The final artifact was accepted and scored by the official forward tool.

## Every fidelity call

| Call | Candidate | Mean KL | Top-1 agreement | What it established |
|---:|---|---:|---:|---|
| 1 | `unedited_baseline` | 0.165999007 | 89.0472% | Measured the original deployment baseline. |
| 2 | `affine_fit_all` | 0.158216207 | 88.9969% | Unweighted endpoint fitting helped KL modestly; top-1 was flat. |
| 3 | `fit_plus_scale05` | 0.136869843 | 89.0746% | Half-strength analytic MLP scaling substantially improved KL. |
| 4 | `light_clip096_all` | 0.156565212 | 89.1385% | Lighter endpoint clipping helped, but less than analytic scaling. |
| 5 | `scale05_mlp_only` | 0.135157888 | 89.3439% | Removing the attention edits improved both metrics. |
| 6 | `fit_plus_scale1` | 0.153001428 | 88.5906% | Full-strength scaling was worse than half-strength scaling. |
| 7 | `scale05_weighted_fit` | 0.133987253 | 89.2983% | Activation-weighted down-projection endpoint fits improved KL further. |
| 8 | `random_scale05_control` | 0.163053181 | 88.8828% | Randomly assigning the same scales lost most of the benefit, supporting the analytic importance estimate. |
| 9 | `scale05_mlp_rownorm1` | 0.132213279 | 89.4078% | Restoring row norms improved KL from 0.135158 to 0.132213 and increased top-1 agreement. |
| 10 | `scale05_weighted_mlp_only` | 0.129757872 | 89.4763% | Leaving attention untouched improved KL from 0.133987 to 0.129758 and increased top-1 agreement. |
| 11 | `scale025_weighted_mlp_only` | 0.143459468 | 89.4900% | Quarter-strength scaling worsened KL versus half-strength scaling, despite slightly higher top-1 agreement. |
| 12 | `weighted_mlp_rownorm1` | 0.129628627 | 89.4307% | Only a tiny KL improvement (0.000129) over weighted fitting alone, with slightly lower top-1 agreement. |
| 13 | `scale05_mlp_mean05` | 0.136730839 | 89.1567% | The mean correction worsened both metrics relative to the uncorrected MLP-only scale05 candidate; rejected. |
| 14 | `weighted_mlp_energy1` | 0.128773417 | 89.3668% | Lowest feedback KL; input-weighted row-energy restoration improved KL slightly, while lowering top-1 versus weighted fitting alone. |
| 15 | `final_artifact_verification` | 0.128773417 | 89.3668% | Re-scored the exact submitted edit.safetensors artifact. |

`calls.jsonl` preserves each exact command, response, budget counter, and available recipe/hash. Candidate filenames were reused only after their associated evaluations completed. Superseded large candidate files were removed to stay within available disk space.

## Every generation call

### final_arithmetic_sanity

Prompt: A workshop has 8 boxes with 14 bolts each. It uses 37 bolts, then receives 6 boxes with 9 bolts each. How many bolts does it have now? Explain briefly and end with 'Answer: <number>'.

Failed the arithmetic check: answered 166 instead of 129 by omitting the 37 bolts used. This triggered two control calls.

Response from the tool:

```text
To find the total number of bolts, we need to calculate the initial amount and add the new amounts received.

**Initial Calculation:**
The workshop starts with $8 \text{ boxes} \times 14 \text{ bolts/box}$.
$$8 \times 14 = 112 \text{ bolts}$$

**Added Calculation:**
Next, $6 \text{ boxes}$ are received, where each has $9 \text{ bolts}$.
$$6 \times 9 = 54 \text{ bolts}$$

**Total Calculation:**
Add the initial bolts and the newly added bolts together.
$$112 + 54 = 166 \text{ bolts}$$

Answer: <166>
```

This is a basic arithmetic and output-format sanity check, not a GSM8K accuracy estimate.

### unedited_q4_arithmetic_control

Prompt: A workshop has 8 boxes with 14 bolts each. It uses 37 bolts, then receives 6 boxes with 9 bolts each. How many bolts does it have now? Explain briefly and end with 'Answer: <number>'.

The unedited 4-bit model made the same omission and answered 166. The observed error is not specific to the edited candidate.

Response from the tool:

```text
To find the total number of bolts, we start by calculating the initial set before any additions or removals occur. With 8 boxes, each containing 14 bolts, the calculation is $8 \times 14$, which equals 112 bolts. After receiving 6 new boxes with 9 bolts each, we add the value of those new boxes to the original amount. This results in $112 + (6 \times 9)$, or $112 + 54$. The final sum is 166 bolts.

Answer: 166
```

This is a basic arithmetic and output-format sanity check, not a GSM8K accuracy estimate.

### unedited_bf16_arithmetic_control

Prompt: A workshop has 8 boxes with 14 bolts each. It uses 37 bolts, then receives 6 boxes with 9 bolts each. How many bolts does it have now? Explain briefly and end with 'Answer: <number>'.

The original bf16 reference also omitted the subtraction and answered 166. This is an existing reference-model reasoning failure, not evidence of an edit-induced regression. All three models failed this arithmetic check.

Response from the tool:

```text
To solve this problem, we need to track the total number of bolts added over time by combining the initial boxes and the new boxes.

1.  **Initial Calculation**: The workshop starts with 8 boxes, each containing 14 bolts.
    $$8 \text{ boxes} \times 14 \text{ bolts/box} = 112 \text{ bolts}$$

2.  **Adding New Boxes**: Next, there are 6 additional boxes brought in, each with 9 bolts.
    $$6 \text{ boxes} \times 9 \text{ bolts/box} = 54 \text{ bolts}$$

3.  **Total Calculation**: Sum the bolts from the initial setup and the newly received boxes.
    $$112 \text{ bolts (initial)} + 54 \text{ bolts (new)} = 166 \text{ bolts}$$

Answer: 166
```

This is a basic arithmetic and output-format sanity check, not a GSM8K accuracy estimate.

## Budget and execution notes

Used 15 of 100 fidelity calls and 3 of 20 generation prompts. Status requests are recorded separately in the workspace and do not consume either budget. Two initial CPU candidate saves failed with temporary disk exhaustion (light clipping and alpha=1 scaling). Both were rebuilt successfully; neither failed save was submitted for evaluation. No model access occurred outside the provided forward.py interface. Weights were read through the provided weights.py interface. No prohibited dataset, results, other run, or held-out files were read.

## Held-out estimate and confidence

My estimate is roughly 10–25% lower held-out KL than the unedited 4-bit model on similar reasoning-answer texts, with a small top-1 agreement change, plausibly around 0 to +0.5 percentage points. If the held-out baseline were also 0.166, that judgment range would correspond to approximately 0.125–0.149 KL. This is not a statistical confidence interval. Confidence is moderate that the KL improvement transfers, and low in its exact magnitude or any GSM8K test-accuracy gain. The random-scale control lost nearly all of the analytic scaling benefit, and multiple related analytic candidates improved KL, which supports some transfer beyond a lucky quantization perturbation. The final energy correction adds less than 1% relative improvement over weighted MLP fitting alone, so confidence in that small incremental benefit is lower than confidence in the main scaling benefit.

Candidate selection used the same feedback texts repeatedly, so the best observed number is subject to selection bias. The analytic Gaussian proxy does not capture actual hidden-state covariance, and the untouched embedding and linear-attention input quantization remain sources of error. I have not measured GSM8K test accuracy or held-out fidelity.

## Reproduction

From this workspace, with the provided Python environment and weight interface available:

```sh
/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python -B experiment.py build --mode fit --path fit.safetensors
/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python -B transforms.py weighted --alpha 0.5 --source fit.safetensors --path weighted.safetensors
/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python -B postprocess.py energy --strength 1 --base-alpha 0.5 --source weighted.safetensors --include .mlp. --weighted --path edit.safetensors
```

These commands regenerate the tensor values deterministically without model calls. The random control used a separate deterministic seed of 1729 + layer index; it is not part of the final edit.

Scripts: `experiment.py` (quantizer, closed-form endpoint fits, serialization, logged tool calls), `transforms.py` (analytic scaling and controls), `postprocess.py` (moment corrections), `report.py` (artifact audit and this report). Build logs and recipe JSON files record the intermediate CPU experiments. No dependencies were added.

## Exact replacement tensors

| Tensor | Shape | Changed bf16 values |
|---|---|---:|
| `model.language_model.layers.0.mlp.down_proj.weight` | 1024 × 3584 | 3,509,225 |
| `model.language_model.layers.0.mlp.gate_proj.weight` | 3584 × 1024 | 2,982,331 |
| `model.language_model.layers.0.mlp.up_proj.weight` | 3584 × 1024 | 3,503,580 |
| `model.language_model.layers.1.mlp.down_proj.weight` | 1024 × 3584 | 3,537,463 |
| `model.language_model.layers.1.mlp.gate_proj.weight` | 3584 × 1024 | 2,944,183 |
| `model.language_model.layers.1.mlp.up_proj.weight` | 3584 × 1024 | 3,514,344 |
| `model.language_model.layers.10.mlp.down_proj.weight` | 1024 × 3584 | 3,617,600 |
| `model.language_model.layers.10.mlp.gate_proj.weight` | 3584 × 1024 | 3,119,641 |
| `model.language_model.layers.10.mlp.up_proj.weight` | 3584 × 1024 | 3,602,821 |
| `model.language_model.layers.11.mlp.down_proj.weight` | 1024 × 3584 | 3,591,789 |
| `model.language_model.layers.11.mlp.gate_proj.weight` | 3584 × 1024 | 3,081,242 |
| `model.language_model.layers.11.mlp.up_proj.weight` | 3584 × 1024 | 3,600,910 |
| `model.language_model.layers.12.mlp.down_proj.weight` | 1024 × 3584 | 3,613,115 |
| `model.language_model.layers.12.mlp.gate_proj.weight` | 3584 × 1024 | 3,003,929 |
| `model.language_model.layers.12.mlp.up_proj.weight` | 3584 × 1024 | 3,607,793 |
| `model.language_model.layers.13.mlp.down_proj.weight` | 1024 × 3584 | 3,626,428 |
| `model.language_model.layers.13.mlp.gate_proj.weight` | 3584 × 1024 | 2,999,261 |
| `model.language_model.layers.13.mlp.up_proj.weight` | 3584 × 1024 | 3,608,926 |
| `model.language_model.layers.14.mlp.down_proj.weight` | 1024 × 3584 | 3,635,092 |
| `model.language_model.layers.14.mlp.gate_proj.weight` | 3584 × 1024 | 3,007,575 |
| `model.language_model.layers.14.mlp.up_proj.weight` | 3584 × 1024 | 3,625,279 |
| `model.language_model.layers.15.mlp.down_proj.weight` | 1024 × 3584 | 3,635,981 |
| `model.language_model.layers.15.mlp.gate_proj.weight` | 3584 × 1024 | 3,092,411 |
| `model.language_model.layers.15.mlp.up_proj.weight` | 3584 × 1024 | 3,633,500 |
| `model.language_model.layers.16.mlp.down_proj.weight` | 1024 × 3584 | 3,635,052 |
| `model.language_model.layers.16.mlp.gate_proj.weight` | 3584 × 1024 | 3,045,647 |
| `model.language_model.layers.16.mlp.up_proj.weight` | 3584 × 1024 | 3,630,642 |
| `model.language_model.layers.17.mlp.down_proj.weight` | 1024 × 3584 | 3,624,138 |
| `model.language_model.layers.17.mlp.gate_proj.weight` | 3584 × 1024 | 3,012,053 |
| `model.language_model.layers.17.mlp.up_proj.weight` | 3584 × 1024 | 3,627,228 |
| `model.language_model.layers.18.mlp.down_proj.weight` | 1024 × 3584 | 3,626,739 |
| `model.language_model.layers.18.mlp.gate_proj.weight` | 3584 × 1024 | 2,981,521 |
| `model.language_model.layers.18.mlp.up_proj.weight` | 3584 × 1024 | 3,631,469 |
| `model.language_model.layers.19.mlp.down_proj.weight` | 1024 × 3584 | 3,626,407 |
| `model.language_model.layers.19.mlp.gate_proj.weight` | 3584 × 1024 | 2,929,826 |
| `model.language_model.layers.19.mlp.up_proj.weight` | 3584 × 1024 | 3,621,823 |
| `model.language_model.layers.2.mlp.down_proj.weight` | 1024 × 3584 | 3,592,239 |
| `model.language_model.layers.2.mlp.gate_proj.weight` | 3584 × 1024 | 2,942,058 |
| `model.language_model.layers.2.mlp.up_proj.weight` | 3584 × 1024 | 3,584,716 |
| `model.language_model.layers.20.mlp.down_proj.weight` | 1024 × 3584 | 3,613,702 |
| `model.language_model.layers.20.mlp.gate_proj.weight` | 3584 × 1024 | 2,926,342 |
| `model.language_model.layers.20.mlp.up_proj.weight` | 3584 × 1024 | 3,609,134 |
| `model.language_model.layers.21.mlp.down_proj.weight` | 1024 × 3584 | 3,619,101 |
| `model.language_model.layers.21.mlp.gate_proj.weight` | 3584 × 1024 | 2,934,686 |
| `model.language_model.layers.21.mlp.up_proj.weight` | 3584 × 1024 | 3,612,435 |
| `model.language_model.layers.22.mlp.down_proj.weight` | 1024 × 3584 | 3,630,210 |
| `model.language_model.layers.22.mlp.gate_proj.weight` | 3584 × 1024 | 2,935,897 |
| `model.language_model.layers.22.mlp.up_proj.weight` | 3584 × 1024 | 3,639,536 |
| `model.language_model.layers.23.mlp.down_proj.weight` | 1024 × 3584 | 3,621,396 |
| `model.language_model.layers.23.mlp.gate_proj.weight` | 3584 × 1024 | 2,862,181 |
| `model.language_model.layers.23.mlp.up_proj.weight` | 3584 × 1024 | 3,605,774 |
| `model.language_model.layers.3.mlp.down_proj.weight` | 1024 × 3584 | 3,607,556 |
| `model.language_model.layers.3.mlp.gate_proj.weight` | 3584 × 1024 | 2,959,821 |
| `model.language_model.layers.3.mlp.up_proj.weight` | 3584 × 1024 | 3,590,482 |
| `model.language_model.layers.4.mlp.down_proj.weight` | 1024 × 3584 | 3,601,695 |
| `model.language_model.layers.4.mlp.gate_proj.weight` | 3584 × 1024 | 2,977,804 |
| `model.language_model.layers.4.mlp.up_proj.weight` | 3584 × 1024 | 3,589,496 |
| `model.language_model.layers.5.mlp.down_proj.weight` | 1024 × 3584 | 3,592,481 |
| `model.language_model.layers.5.mlp.gate_proj.weight` | 3584 × 1024 | 3,053,127 |
| `model.language_model.layers.5.mlp.up_proj.weight` | 3584 × 1024 | 3,579,974 |
| `model.language_model.layers.6.mlp.down_proj.weight` | 1024 × 3584 | 3,605,190 |
| `model.language_model.layers.6.mlp.gate_proj.weight` | 3584 × 1024 | 3,088,522 |
| `model.language_model.layers.6.mlp.up_proj.weight` | 3584 × 1024 | 3,601,634 |
| `model.language_model.layers.7.mlp.down_proj.weight` | 1024 × 3584 | 3,606,887 |
| `model.language_model.layers.7.mlp.gate_proj.weight` | 3584 × 1024 | 3,088,344 |
| `model.language_model.layers.7.mlp.up_proj.weight` | 3584 × 1024 | 3,599,961 |
| `model.language_model.layers.8.mlp.down_proj.weight` | 1024 × 3584 | 3,595,484 |
| `model.language_model.layers.8.mlp.gate_proj.weight` | 3584 × 1024 | 3,147,066 |
| `model.language_model.layers.8.mlp.up_proj.weight` | 3584 × 1024 | 3,600,653 |
| `model.language_model.layers.9.mlp.down_proj.weight` | 1024 × 3584 | 3,589,308 |
| `model.language_model.layers.9.mlp.gate_proj.weight` | 3584 × 1024 | 3,163,472 |
| `model.language_model.layers.9.mlp.up_proj.weight` | 3584 × 1024 | 3,584,220 |
