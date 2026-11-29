# Experiment 1 Step 0b/0c: short budgets, 8-bit, and gradient (LoRA) baselines

- Dates: 2026-11-28 20:47 – 2026-11-29 11:07 KST, MacBook Pro M1 16GB, MLX 0.32.5 / mlx-lm 0.32.2
- Same protocol as Step 0: 50 GSM8K test problems (seed 0), model-card sampling (temp 0.6, top_p 0.95, top_k 20, presence penalty 1.5), 1 sample per problem, max 8192 tokens. Scripts: `code/scripts/run_step0b.sh`, `run_step0c2.sh`.
- API calls: 0

## Summary

The public edit only helps in **thinking mode**, and it survives 4-, 8- and 16-bit. With thinking off, edited and original are tied. Under edge budgets (≤2k tokens) the original model with thinking off is best. 8-bit is clearly better than 4-bit for reasoning quality. Naive supervised LoRA on GSM8K gold solutions **collapses to 2%**. Self-distillation LoRA does not collapse but does not help either.

## All conditions (including Step 0)

Accuracy at budget k = a correct `\boxed{}` appears within the first k tokens of the same sample. "force2048" = think for at most 2,048 tokens, then force `</think>` and allow up to 1,024 answer tokens.

| Condition | Acc | @1k / 2k / 4k / 8k | Hit limit / no answer | Mean tokens | tok/s | Peak mem |
|---|---|---|---|---|---|---|
| original bf16, thinking | 18% | 0 / 2 / 4 / 18 | 86% | 7,850 | 118 | 5.0GB |
| edited bf16, thinking | 36% | 6 / 12 / 26 / 36 | 60% | 6,485 | 114 | 4.1GB |
| original bf16, no-think | 48% | 44 / 46 / 48 / 48 | 8% | 1,331 | 54 | 2.6GB |
| original 8-bit, thinking | 16% | 0 / 8 / 8 / 16 | 84% | 7,611 | 162 | 4.1GB |
| edited 8-bit, thinking | 40% | 0 / 10 / 24 / 40 | 58% | 6,439 | 160 | 3.6GB |
| original 8-bit, no-think | 56% | 44 / 52 / 56 / 56 | 10% | 1,708 | 114 | 2.1GB |
| edited 8-bit, no-think | 50% | 40 / 48 / 50 / 50 | 10% | 1,800 | 118 | 2.1GB |
| original 4-bit, thinking | 6% | 2 / 2 / 6 / 6 | 92% | 7,850 | 193 | 3.7GB |
| edited 4-bit, thinking | 26% | 0 / 2 / 6 / 26 | 52% | 7,011 | 170 | 3.4GB |
| random edit 4-bit, thinking | 2% | 4 / 2 / 2 / 2 | 98% | 8,055 | 190 | 3.7GB |
| original 4-bit, no-think | 40% | 34 / 36 / 36 / 40 | 12% | 1,766 | 158 | 1.8GB |
| edited 4-bit, no-think | 42% | 36 / 38 / 40 / 42 | 10% | 2,015 | 150 | 1.8GB |
| original 4-bit, force2048 | 34% | 2 / 0 / 34 / 34 | 60% | 2,779 | 186 | 5.9GB |
| edited 4-bit, force2048 | 22% | 2 / 4 / 22 / 22 | 72% | 2,831 | 184 | 5.9GB |
| original + naive LoRA, 4-bit no-think | 2% | 2 / 2 / 2 / 2 | 10% | 1,123 | 127 | 1.8GB |
| original + naive LoRA, bf16 no-think | 2% | 2 / 2 / 2 / 2 | 4% | 410 | 39 | 2.6GB |
| original + self-distill LoRA, 8-bit no-think | 52% | 46 / 48 / 52 / 52 | 2% | 1,143 | — | — |
| original + self-distill LoRA, 4-bit no-think | 34% | 30 / 34 / 34 / 34 | 8% | 1,182 | — | — |

With 50 problems the 95% interval is about ±12–14 points; differences of 6 points or less are noise. (Later, in Step 2, the same 4-bit no-think condition varied by ~10 points between runs.)

## Findings

1. **H2 supported at every bit width.** The thinking-mode gain is +18 (bf16), +24 (8-bit), +20 (4-bit) points, and the token-limit rate drops by 25–40 points.
2. **The edit only fixes thinking loops.** With thinking off, edited = original (42 vs 40 at 4-bit, 50 vs 56 at 8-bit). This matches the authors' reading that the edit unlocks a hidden ability by removing one obstacle.
3. **Edge budgets favor thinking off.** Within 2k tokens the original with thinking off scores 36–52%, the edited model with thinking 2–12%. With forced cutoff at 2k thinking tokens: original 34%, edited 22%.
4. **8-bit is the practical point.** 4-bit hurts both models (no-think 56% at 8-bit vs 40% at 4-bit) while 8-bit still needs only 2.1GB.
5. **Naive LoRA fails.** LoRA (rank 8, 16 layers, lr 1e-4, 600 steps, batch 2, seq 512) on GSM8K gold solutions lowered validation loss 1.41 → 0.78 but accuracy fell to 2%: the model imitates the short human solution style and makes arithmetic errors (e.g. "8 x 3.5 = 24"). Not a fuse bug: the unfused adapter behaves the same.
6. **Self-distillation LoRA (Step 0c):** 8-bit original, thinking off, generated answers for 1,000 GSM8K train problems; 520 (52%) were correct; samples under ~900 tokens were kept (466 train / 25 valid). LoRA rank 8, last 8 layers, lr 5e-5, batch 1, seq 1024. Configurations with 16 layers ran out of memory immediately at seq 2048 and 1024; the 8-layer run ran out of memory between steps 100 and 200, so the 100-step checkpoint was evaluated. Result: no collapse, no gain (52 vs 56 at 8-bit, 34 vs 40 at 4-bit); answers ~35% shorter.
7. **M1 limit:** LoRA on this model (Qwen3.5's linear-attention layers) hits the 16GB memory limit for sequences ≥ ~1k tokens. Gradient baselines on the M1 should be narrow (for example, only the columns an edit touches).
