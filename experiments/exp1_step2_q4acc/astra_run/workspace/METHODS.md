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
