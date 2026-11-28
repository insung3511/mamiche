# Experiment 1 Step 0: does the public edit survive 4-bit quantization?

- Date: 2026-11-27, MacBook Pro M1 16GB, MLX 0.32.5 / mlx-lm 0.32.2
- Models: `Qwen/Qwen3.5-0.8B` @ 2fc0636 (original), `RikiyaT/Qwen3.5-0.8B-weight-space-programming` (edited)
- API calls: 0

## Summary

The edit survives 4-bit quantization. Its gain over the original is similar at both precisions: +18 points at bf16 and +20 points at 4-bit. However, absolute accuracy drops for both models at 4-bit, and within an 8k token budget **the original model with only thinking turned off (40%) beats the edited model (26% at 4-bit, 36% at bf16)**. So the requirement that "the edit beats a simple control" is not met in this setup.

## 1. Weight level (`code/scripts/weight_survival.py`)

Only the 2 tensors that differ in the edited model (layer 15 and 19 `down_proj`, 64 of 3584 columns in each 1024×3584 matrix) were downloaded with HTTP Range requests (14MB), and they match the sha256 on the model card. We then compared `dQ = deq(Q(edited)) − deq(Q(original))` with the true delta (group size 64).

| Tensor | Bits | ‖delta‖ | cos(dQ, delta) | Share of delta direction kept |
|---|---|---|---|---|
| L15 down_proj | 8 | 1.749 | 0.9996 | 1.000 |
| L15 down_proj | 4 | 1.749 | 0.957 | 0.996 |
| L19 down_proj | 8 | 1.399 | 0.9995 | 1.000 |
| L19 down_proj | 4 | 1.399 | 0.944 | 0.992 |

Even at 4-bit, over 99% of the component along the edit direction remains. The only difference is noise orthogonal to that direction (cosine 0.94–0.96).

## 2. GSM8K (`code/scripts/eval_gsm8k.py`)

Setup: 50 questions from the GSM8K test set, sampled with seed 0. Sampling follows the model card protocol (temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5, full output range), one sample per question. The maximum is 8192 tokens, below the paper's 32,768. Accuracy at each budget is computed from the same samples as "did a correct `\boxed{}` answer appear within the first k tokens".

| Condition | Acc @8k | @4k | @2k | Hit token limit | Avg tokens generated | Accuracy on finished answers |
|---|---|---|---|---|---|---|
| Original bf16, thinking | 18% | 4% | 2% | 86% | 7,850 | 7/7 |
| **Edited bf16, thinking** | **36%** | 26% | 12% | 60% | 6,485 | 18/20 |
| Original 4-bit, thinking | 6% | 6% | 2% | 92% | 7,850 | 3/4 |
| **Edited 4-bit, thinking** | **26%** | 6% | 2% | 52% | 7,011 | 13/24 |
| Random edit 4-bit (same columns, same column norms, random direction) | 2% | 2% | 2% | 98% | 8,055 | 1/1 |
| **Original 4-bit, thinking off** (control) | **40%** | 36% | 36% | 12% | 1,766 | 20/44 |

With 50 questions, the 95% confidence interval is ±12–14 points (for accuracies in the 26–40% range).

### Interpretation

1. **H2 (the edit survives 4-bit): supported.** The gain is +18 points at bf16 and +20 points at 4-bit, so about 100% is retained (with wide error bars). The loop reduction also survives: the share of answers hitting the limit falls from 86% to 60% at bf16 and from 92% to 52% at 4-bit. The random edit makes things worse (2%), so the effect comes from the edit's direction, not its size.
2. **What drops at 4-bit is reasoning quality, not the edit.** Accuracy on finished answers is 18/20 for the bf16 edited model but 13/24 for the 4-bit edited model. The original model also drops, from 18% to 6%. The 4-bit damage is spread across the whole model and appears unrelated to the 128 edited columns (an inference). So the planned Step 1 idea of keeping only the edited columns in fp16 is expected to help little. 8-bit or mixed precision (high precision only for sensitive layers) looks more promising.
3. **The control wins.** The original 4-bit model with thinking off reaches 40% at 8k and 36% at 2k. In a paired comparison on the same questions, 12 questions were solved only by the control and 5 only by the edited model. For the edge (latency and power), the control is about 4x cheaper: about 1.8k tokens on average against 7k. With the paper's 32k budget the edited model might score higher, but on the M1 32k tokens take several minutes or more per question.
4. The bf16 edited model's 36% is below the paper's 67.1% on GSM8K. The main cause is most likely the 8k token limit (60% of answers hit it).

## 3. Performance on the M1

| | 4-bit | bf16 |
|---|---|---|
| Throughput (batch 16) | 160–190 tok/s | 114–118 tok/s |
| Peak memory | 1.8–3.7 GB | 4.1–5.0 GB |
| Time per condition (50 questions, thinking) | about 34 min | 47–56 min |

## Proposed next steps

- Add conditions that turn thinking off for the edited model, or cap thinking length and then force an answer. Whether the edit beats the control under a short budget is the key question for edge use.
- Run the same comparison at 8-bit, to see whether it avoids the general 4-bit damage.
- Increase to 100+ questions to narrow the confidence intervals (1+ hour per condition).

## Files

- `code/config.yaml`: all settings. The GPT model name for later steps is `programmer.model` (currently the placeholder `gpt-5-mini`; change it to one your account offers).
- `code/scripts/fetch_edit.py`: fetches only the 2 edited tensors with Range requests and checks their sha256.
- `code/scripts/wsp.py`: loads and quantizes the original, edited and random-edit variants.
- `code/scripts/weight_survival.py`: weight-level survival analysis. Output: `results/weight_survival.json`.
- `code/scripts/eval_gsm8k.py`, `code/scripts/run_step0.sh`: GSM8K evaluation. Output: `results/gsm8k/*.summary.json`, with per-question outputs in `*.jsonl`.
- `code/scripts/forward.py`: the model-access tool for the agent. It logs every call to `results/forward_calls.jsonl` and refuses calls beyond `forward.budget` (50). `--weights` lets the agent plug in tensors it has written.

Note: `eval_gsm8k.py` and `wsp.py` in this repository were updated on 2026-11-28 for Step 0b. The Step 0 results above were produced with the earlier versions.
