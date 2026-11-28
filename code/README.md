# code/

Exp 1 실험 코드. Apple Silicon(M1, MLX)에서 돌렸습니다.

## 환경

Python 3.11.14 기준.

```bash
cd code
python3.11 -m venv .venv
.venv/bin/pip install mlx==0.32.5 mlx-lm==0.32.2 transformers==5.24.1 \
  huggingface_hub==2.5.0 safetensors==0.8.0 tokenizers==0.23.3 numpy==2.4.6 pyyaml==6.0.4
```

실제 실험 venv의 주요 버전: mlx 0.32.5 (mlx-metal 0.32.5), mlx-lm 0.32.2, transformers 5.24.1,
huggingface_hub 2.5.0, safetensors 0.8.0, tokenizers 0.23.3, numpy 2.4.6, PyYAML 6.0.4.

## 데이터 준비

스크립트는 `code/` 를 루트로 보고 다음 경로를 씁니다 (저장소에는 없음).

- `data/gsm8k_test.jsonl`: GSM8K test split (한 줄에 문제 하나, jsonl).
- `data/edit_tensors.safetensors`: `scripts/fetch_edit.py` 실행으로 생성. 공개 편집본에서 바뀐 텐서 2개만 받고 `config.yaml`의 sha256으로 검증합니다.
- `hf_cache/`: 베이스 모델(Qwen/Qwen3.5-0.8B) 캐시. `HF_HOME` 기본값으로 자동 설정됩니다.

```bash
.venv/bin/python scripts/fetch_edit.py
```

## 실행

```bash
.venv/bin/python scripts/weight_survival.py   # 양자화 후 편집 생존 분석 -> results/weight_survival.json
bash scripts/run_step0.sh                       # Step 0 GSM8K 6개 조건 -> results/gsm8k/
```

`run_step0b.sh`는 Step 0b(짧은 예산, 8-bit, LoRA 대조군)용이며 이 커밋 시점에 진행 중이었습니다.

## 참고

`config.yaml`의 `programmer.model` (`gpt-5-mini`)은 자리표시 값입니다. Step 0에서는 API 호출이 없고(0회),
이후 단계에서 계정에서 쓸 수 있는 모델로 바꿔야 합니다. API 키는 저장소에 넣지 않습니다.
