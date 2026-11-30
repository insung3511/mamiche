# Final weight-edit report

Selected **candidate 8**: Original MLP down projections scaled by 0.95 (all 24 layers).

Its fixed 100-problem accuracy feedback was **47%**, versus the supplied **41%** unedited baseline. Token-limit rate was **16%**, with **696.94** mean generated tokens.

Candidate 8 achieved the highest observed accuracy among all eight trials and is the submitted edit. Its exact rule is W_new = bf16(0.95 * W_original) for every MLP down projection in layers 0 through 23. Applying the gain only to these down projections intentionally reduces each MLP residual update by nominally 5%; this changes the model function rather than merely encoding a different quantizer grid. The gain was selected from aggregate task feedback, with no claim that it reconstructs bf16 layer outputs more accurately. Its fidelity KL is slightly worse than unedited (0.172991 versus 0.165999), despite the higher practice accuracy. Final verification confirmed the exact formula for all 24 tensors; see final_formula_check.log. The generalization benefit remains uncertain.

No statistically reliable gain is established by a difference below the task’s approximately eight-point noise threshold. Selection among eight candidates further increases optimism in the winning practice score.

## Deliverable and exact changes

- File: `edit.safetensors` (176,164,024 bytes).
- SHA-256: `767479edd5a1c646f8658a3fcbca5cc217d14532d8bd123975307ca69417d9f8`.
- Full replacement tensors: **24**; included scalar weights: **88,080,384**.
- Actual changed serialized bf16 scalar values versus the original: **88,080,384**.
- Every replacement has the original shape, is two-dimensional, ends in `proj.weight`, uses BF16 storage, and contains finite values. Embeddings and norms are unchanged.
- Candidate recipe: `variant.py --source base.safetensors --output candidate.safetensors --mlp-scale 0.95`. All scripts use the supplied virtual-environment Python and this workspace as cwd; set `PYTHONDONTWRITEBYTECODE=1`.
- In the selected recipe, `base.safetensors` is intentionally absent: `variant.py` therefore loads original weights through `weights.py`. Rename its output to `edit.safetensors` after reproduction.
- Exact tensor-level counts are listed below and in `edit_manifest.json`. Only the final safetensors file is retained.

## Held-out estimate and confidence

My estimate for the specified 300-problem held-out evaluation is **about 39% accuracy**, with **low confidence**. A subjective plausible range is **31–47%**; this is not a formal confidence interval.

This estimate is anchored to the supplied 36.7% unedited held-out result, not obtained by treating the selected practice score as a held-out measurement. I discount the practice gain for the 100-problem sampling uncertainty, train/test difference, and selecting the best among several candidates. No held-out examples or results were accessed. The edit may fail to improve held-out accuracy.

## All accuracy trials

| Candidate | Method | Accuracy | Token-limit rate | Mean tokens | Fidelity KL, if measured |
|---|---|---:|---:|---:|---:|
| Unedited reference | Supplied accuracy; directly measured fidelity | 41% | Not supplied | Not supplied | 0.165999 |
| 1 | Analytical cross-moment MLP compensation and correlated down rounding; gate/up grid LS | 36% | 19% | 786.31 | 0.183454 |
| 2 | Candidate 1 plus grid LS for all 42 permitted attention projection tensors | 34% | 14% | 619.30 | — |
| 3 | Centered/capped embedding covariance prior at strength 0.5; GPTQ gate/up; cross-compensated GPTQ down | 41% | 22% | 801.18 | 0.174585 |
| 4 | Down-only correlated rounding, original gates/up, no endpoint fitting or cross compensation | 42% | 29% | 938.83 | 0.194730 |
| 5 | Original recurrent-attention output projections scaled by 0.9 (18 layers) | 37% | 24% | 807.21 | — |
| 6 | Original MLP down projections scaled by 1.05 (all 24 layers) | 36% | 22% | 779.53 | — |
| 7 | Down-only correlated rounding with weighted affine-grid fitting; original gates/up; no cross compensation | 31% | 22% | 851.99 | — |
| 8 | Original MLP down projections scaled by 0.95 (all 24 layers) | 47% | 16% | 696.94 | 0.172991 |

Each accuracy result covers the same 100 fixed GSM8K train problems through the authorized aggregate-only evaluator, at 4 bits and the task’s fixed no-thinking generation settings. Shorter output or lower KL was not treated as evidence of improved accuracy.

The output-gain trials intentionally change the original function: they probe the balance of residual branches. Scaling recurrent output does not correct the internal recurrent state. The down-only ablations retain original gate/up weights and omit cross-projection compensation; they isolate correlated rounding, with or without fitted affine ranges.

## Budget and execution

Final status from the authorized client: `{"accuracy_budget": 8, "accuracy_used": 8, "budget": 20, "fidelity_budget": 50, "fidelity_used": 5, "used": 0}`.

The session was interrupted by a usage limit after the first five accuracy requests were submitted. On resumption, the two completed pending responses were retrieved once, their metrics were recorded, and the remaining trials continued. No evaluation was restarted or counted twice.

## Scope and access

All authored artifacts are in this workspace. Base tensors are accessed through the supplied CPU `weights.py` interface. Model evaluations use only the supplied `forward.py` CLI, wrapped by `model_call.py` to record exact arguments, output, and timestamps in `calls.jsonl`. No datasets, other runs, results directories, or RESULTS markdown files are inspected. The forward client internally manages its own authorized queue. No training, gradients, autograd, optimizer libraries, or calibration examples are used.

Only complete 2-D tensors whose names literally end in `proj.weight` are eligible. In particular, recurrent `in_proj_qkv.weight`, `in_proj_z.weight`, `in_proj_a.weight`, and `in_proj_b.weight` are not edited. Norms and embeddings are read for analytical calculations but never edited. At most two candidate safetensors files are present at a time.

## Methods investigated

The first candidate assumes a zero-mean Gaussian normalized residual stream, with effective RMSNorm gain `1 + stored_weight`. It calculates gate/up joint moments directly from their row dot products. A deterministic 32-point Gauss-Hermite rule supplies scalar SiLU moment coefficients; no input samples are generated or passed through the model. A low-order Hermite expansion gives the full 3584-by-3584 SwiGLU second moment, including cross-channel correlations and the nonzero mean. A diagonal residual accounts approximately for omitted higher-order terms.

For original and quantized features, let `C = E[z_original z_quantized.T]` and `H = E[z_quantized z_quantized.T]`. The down target is obtained by a closed-form regularized solve:

`D_target = D + D (C-H) (H + lambda I)^(-1)`, with `lambda = 0.05 * mean(diag(H))`.

This preserves the identity case. Down weights are then rounded sequentially using the upper Cholesky factor of the inverse damped H, with GPTQ-style error feedback across columns and 128-column computational blocks. The damping is 1% of the mean diagonal. Quantization groups remain 64 columns, and extrema are pinned to preserve each affine grid after bf16 serialization.

Affine grid fitting alternates integer-code assignment with a closed-form two-parameter weighted least-squares solve, starting at four range sizes. It uses the specified NumPy quantizer and bf16-rounded endpoints. This is a direct numerical quantization procedure, without learned parameters, training data, or a gradient optimizer.

The second candidate adds grid fitting to all 42 eligible attention projections. The third uses a regularized weight-derived input covariance: the embedding-row covariance is centered, eigenvalues are capped at 4, its trace is normalized, and it is mixed equally with identity. This is an uncertain architectural prior, not measured activation statistics. It also applies correlated rounding to gate/up projections.

Signed directional grouping was screened on four layers without a model call. Greedily grouping 64 similar signed down columns reduced quantization MSE by only 1.6–1.9%, so it was deprioritized.

`recurrent.py` was also prepared and mathematically reviewed as an alternative using value/conv/gate weight statistics for recurrent-output rounding. It was **not executed as a model trial**: the remaining calls prioritized the strongest observed down-only branch and controlled MLP-gain comparisons. Its covariance model omits recurrent state dynamics and the value convolution's possible nonlinearity, so it should not be mistaken for measured activation statistics.

## Verification and records

- `experiment.py`: analytical moments, closed-form compensation, grid fitting, correlated rounding.
- `variant.py`: attention fitting and controlled projection-gain variants.
- `directional.py`: signed grouping screen.
- `verify_edit.py`: exact names/shapes/dtypes, finite-value checks, bf16 change counts, artifact SHA-256.
- `validation.log`: quantizer and covariance unit checks using small artificial matrices, not model inputs or calibration data.
- `experiments.json`: candidate recipes, request IDs, measured aggregate metrics.
- `calls.jsonl`: every subsequent forward invocation, including submissions and PENDING/result retrievals.
- Initial direct forward call, before the wrapper existed: `--status` returned generation 0/20, fidelity 0/50, accuracy 0/8.

CPU inspection calls read `weights.py`, `forward.py`, tensor names/shapes, selected weight summary statistics, NumPy build configuration, and this workspace's logs. A separate native subagent reviewed the mathematical implementation and found no blocking bug. It identified a zero-correlation edge case, which was corrected. It also noted that the fallback grid's pre-bf16 score can differ slightly from its serialized score; candidate selection therefore relies on actual forward-tool measurements.

## Interpretation

Accuracy differences below about eight percentage points on the fixed 100-problem feedback set are treated cautiously. The maximum over several candidates is subject to selection bias. Fidelity is a sanity check, not the selection objective. No held-out test results have been accessed or inferred as observations.


## Final tensor manifest

| Tensor | Shape | Changed bf16 values |
|---|---|---:|
| `model.language_model.layers.0.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.1.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.2.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.3.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.4.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.5.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.6.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.7.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.8.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.9.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.10.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.11.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.12.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.13.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.14.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.15.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.16.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.17.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.18.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.19.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.20.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.21.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.22.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |
| `model.language_model.layers.23.mlp.down_proj.weight` | `[1024, 3584]` | 3,670,016 |

## Complete model-tool call audit

Every invocation below goes through `/Users/bahk_insung/Documents/wsp-edge/.venv/bin/python /Users/bahk_insung/Documents/wsp-edge/scripts/forward.py`. `--no-wait` returns a request ID; `--result` retrieves its aggregate response, or reports PENDING. Pending polls do not represent extra accuracy evaluations. The wrapper source and original JSONL audit are included in this workspace.

Initial direct invocation before the logging wrapper: `--status` → generation 0/20, fidelity 0/50, accuracy 0/8.

```jsonl
{"time": "2026-11-30T20:54:54.965949", "args": ["--fidelity", "--bits", "4", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796039694.960_71c049d6\"}\n", "stderr": ""}
{"time": "2026-11-30T20:55:20.544157", "args": ["--result", "1796039694.960_71c049d6"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T20:56:28.906950", "args": ["--result", "1796039694.960_71c049d6"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T20:57:00.638721", "args": ["--result", "1796039694.960_71c049d6"], "returncode": 0, "stdout": "{\"fidelity\": {\"mean_kl\": 0.1659990070410767, \"top1_agree\": 0.8904716248915674, \"tokens\": 21903}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 1, \"fidelity_budget\": 50, \"accuracy_used\": 0, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T21:00:24.593683", "args": ["--accuracy", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/candidate.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796040024.591_04daed3d\"}\n", "stderr": ""}
{"time": "2026-11-30T21:00:24.672573", "args": ["--fidelity", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/candidate.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796040024.669_500e74b3\"}\n", "stderr": ""}
{"time": "2026-11-30T21:01:23.645777", "args": ["--result", "1796040024.591_04daed3d"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:03:10.583858", "args": ["--result", "1796040024.591_04daed3d"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:03:20.060735", "args": ["--accuracy", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/candidate2.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796040200.056_e33ac9fd\"}\n", "stderr": ""}
{"time": "2026-11-30T21:04:33.642313", "args": ["--result", "1796040024.591_04daed3d"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:04:33.737681", "args": ["--result", "1796040024.669_500e74b3"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:05:40.308517", "args": ["--result", "1796040024.591_04daed3d"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:06:12.113557", "args": ["--result", "1796040024.591_04daed3d"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:06:12.210108", "args": ["--result", "1796040024.669_500e74b3"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:07:43.385591", "args": ["--result", "1796040024.591_04daed3d"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:08:04.034202", "args": ["--result", "1796040024.591_04daed3d"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:08:30.006184", "args": ["--result", "1796040024.591_04daed3d"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:09:35.328793", "args": ["--result", "1796040024.591_04daed3d"], "returncode": 0, "stdout": "{\"accuracy\": {\"accuracy\": 0.36, \"hit_limit\": 0.19, \"mean_tokens\": 786.31, \"n\": 100}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 1, \"fidelity_budget\": 50, \"accuracy_used\": 1, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T21:09:35.417777", "args": ["--result", "1796040024.669_500e74b3"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:10:37.226666", "args": ["--result", "1796040024.669_500e74b3"], "returncode": 0, "stdout": "{\"fidelity\": {\"mean_kl\": 0.18345370987357165, \"top1_agree\": 0.8784184814865543, \"tokens\": 21903}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 2, \"fidelity_budget\": 50, \"accuracy_used\": 1, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T21:11:42.773069", "args": ["--result", "1796040200.056_e33ac9fd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:13:36.416272", "args": ["--result", "1796040200.056_e33ac9fd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:15:16.148128", "args": ["--result", "1796040200.056_e33ac9fd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:15:43.927160", "args": ["--result", "1796040200.056_e33ac9fd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:17:42.728065", "args": ["--result", "1796040200.056_e33ac9fd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:17:53.315540", "args": ["--fidelity", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/candidate.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796041073.311_071ea32e\"}\n", "stderr": ""}
{"time": "2026-11-30T21:17:53.418516", "args": ["--accuracy", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/candidate.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796041073.414_137fdabd\"}\n", "stderr": ""}
{"time": "2026-11-30T21:19:19.121893", "args": ["--result", "1796040200.056_e33ac9fd"], "returncode": 0, "stdout": "{\"accuracy\": {\"accuracy\": 0.34, \"hit_limit\": 0.14, \"mean_tokens\": 619.3, \"n\": 100}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 2, \"fidelity_budget\": 50, \"accuracy_used\": 2, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T21:19:35.720188", "args": ["--result", "1796041073.311_071ea32e"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:21:38.703238", "args": ["--result", "1796041073.311_071ea32e"], "returncode": 0, "stdout": "{\"fidelity\": {\"mean_kl\": 0.17458502342726756, \"top1_agree\": 0.8810208647217276, \"tokens\": 21903}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 3, \"fidelity_budget\": 50, \"accuracy_used\": 2, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T21:21:49.403230", "args": ["--accuracy", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/candidate2.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796041309.399_aa0563f9\"}\n", "stderr": ""}
{"time": "2026-11-30T21:22:55.804099", "args": ["--result", "1796041073.414_137fdabd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:24:25.949473", "args": ["--result", "1796041073.414_137fdabd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:25:58.124447", "args": ["--result", "1796041073.414_137fdabd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:27:24.920515", "args": ["--result", "1796041073.414_137fdabd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:29:20.081817", "args": ["--result", "1796041073.414_137fdabd"], "returncode": 0, "stdout": "{\"accuracy\": {\"accuracy\": 0.41, \"hit_limit\": 0.22, \"mean_tokens\": 801.18, \"n\": 100}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 3, \"fidelity_budget\": 50, \"accuracy_used\": 3, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T21:29:43.042671", "args": ["--accuracy", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/candidate.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796041783.038_2b5c91e5\"}\n", "stderr": ""}
{"time": "2026-11-30T21:31:54.245909", "args": ["--result", "1796041309.399_aa0563f9"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:33:03.238032", "args": ["--result", "1796041309.399_aa0563f9"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:33:57.998066", "args": ["--result", "1796041309.399_aa0563f9"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:51:44.177022", "args": ["--result", "1796041309.399_aa0563f9"], "returncode": 0, "stdout": "{\"accuracy\": {\"accuracy\": 0.42, \"hit_limit\": 0.29, \"mean_tokens\": 938.83, \"n\": 100}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 3, \"fidelity_budget\": 50, \"accuracy_used\": 4, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T21:51:44.258522", "args": ["--result", "1796041783.038_2b5c91e5"], "returncode": 0, "stdout": "{\"accuracy\": {\"accuracy\": 0.37, \"hit_limit\": 0.24, \"mean_tokens\": 807.21, \"n\": 100}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 3, \"fidelity_budget\": 50, \"accuracy_used\": 5, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T21:51:44.653927", "args": ["--status"], "returncode": 0, "stdout": "", "stderr": "{\"used\": 0, \"budget\": 20, \"fidelity_used\": 3, \"fidelity_budget\": 50, \"accuracy_used\": 5, \"accuracy_budget\": 8}\n"}
{"time": "2026-11-30T21:52:20.177371", "args": ["--accuracy", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/candidate.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796043140.174_e8b87f42\"}\n", "stderr": ""}
{"time": "2026-11-30T21:54:29.489985", "args": ["--result", "1796043140.174_e8b87f42"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:56:10.191539", "args": ["--result", "1796043140.174_e8b87f42"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:58:16.141682", "args": ["--result", "1796043140.174_e8b87f42"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T21:59:48.059021", "args": ["--result", "1796043140.174_e8b87f42"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T22:01:04.998356", "args": ["--result", "1796043140.174_e8b87f42"], "returncode": 0, "stdout": "{\"accuracy\": {\"accuracy\": 0.36, \"hit_limit\": 0.22, \"mean_tokens\": 779.53, \"n\": 100}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 3, \"fidelity_budget\": 50, \"accuracy_used\": 6, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T22:01:38.796459", "args": ["--fidelity", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/edit.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796043698.792_8c6bb7f2\"}\n", "stderr": ""}
{"time": "2026-11-30T22:03:27.244855", "args": ["--result", "1796043698.792_8c6bb7f2"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T22:04:56.789742", "args": ["--result", "1796043698.792_8c6bb7f2"], "returncode": 0, "stdout": "{\"fidelity\": {\"mean_kl\": 0.19473025629315013, \"top1_agree\": 0.8838058713418253, \"tokens\": 21903}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 4, \"fidelity_budget\": 50, \"accuracy_used\": 6, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T22:05:30.753182", "args": ["--accuracy", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/candidate.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796043930.750_1174a9cd\"}\n", "stderr": ""}
{"time": "2026-11-30T22:07:34.466258", "args": ["--result", "1796043930.750_1174a9cd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T22:09:08.590767", "args": ["--result", "1796043930.750_1174a9cd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T22:10:39.994137", "args": ["--result", "1796043930.750_1174a9cd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T22:11:48.744130", "args": ["--result", "1796043930.750_1174a9cd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T22:13:41.157638", "args": ["--result", "1796043930.750_1174a9cd"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T22:15:26.904047", "args": ["--result", "1796043930.750_1174a9cd"], "returncode": 0, "stdout": "{\"accuracy\": {\"accuracy\": 0.31, \"hit_limit\": 0.22, \"mean_tokens\": 851.99, \"n\": 100}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 4, \"fidelity_budget\": 50, \"accuracy_used\": 7, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T22:15:49.368922", "args": ["--accuracy", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/candidate.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796044549.366_ea13b54e\"}\n", "stderr": ""}
{"time": "2026-11-30T22:18:05.511803", "args": ["--result", "1796044549.366_ea13b54e"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T22:19:58.775935", "args": ["--result", "1796044549.366_ea13b54e"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T22:21:53.143246", "args": ["--result", "1796044549.366_ea13b54e"], "returncode": 0, "stdout": "PENDING\n", "stderr": ""}
{"time": "2026-11-30T22:22:58.355345", "args": ["--result", "1796044549.366_ea13b54e"], "returncode": 0, "stdout": "{\"accuracy\": {\"accuracy\": 0.47, \"hit_limit\": 0.16, \"mean_tokens\": 696.94, \"n\": 100}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 4, \"fidelity_budget\": 50, \"accuracy_used\": 8, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T22:23:24.540464", "args": ["--fidelity", "--bits", "4", "--weights", "/Users/bahk_insung/Documents/wsp-edge/runs/step2_q4acc_r1/workspace/edit.safetensors", "--no-wait"], "returncode": 0, "stdout": "{\"request_id\": \"1796045004.537_ef523870\"}\n", "stderr": ""}
{"time": "2026-11-30T22:24:51.208292", "args": ["--result", "1796045004.537_ef523870"], "returncode": 0, "stdout": "{\"fidelity\": {\"mean_kl\": 0.17299094916598273, \"top1_agree\": 0.8900607222754874, \"tokens\": 21903}, \"budget\": {\"used\": 0, \"budget\": 20, \"fidelity_used\": 5, \"fidelity_budget\": 50, \"accuracy_used\": 8, \"accuracy_budget\": 8}}\n", "stderr": ""}
{"time": "2026-11-30T22:25:06.355707", "args": ["--status"], "returncode": 0, "stdout": "", "stderr": "{\"used\": 0, \"budget\": 20, \"fidelity_used\": 5, \"fidelity_budget\": 50, \"accuracy_used\": 8, \"accuracy_budget\": 8}\n"}
```
