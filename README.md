# mamiche — Weight Space Programming으로 엣지 기기용 LLM 경량화하기

> **연구자:** INSUNG BAHK ([@insung3511](https://github.com/insung3511))
> **시작일:** 2026-11-27 (KST)
> **상태:** 실험 1 Step 0 완료 (2026-11-27), Step 0b 진행 중 (2026-11-28~)

이 저장소는 INSUNG이 2026년 11월 27일에 시작한 연구 프로젝트의 기록입니다. 질문은 하나입니다.

**"프론티어 LLM이 다른 모델의 가중치를 직접 읽고 쓸 수 있다면(Weight Space Programming), 그 능력으로 엣지 기기에 올릴 모델을 더 가볍게 만들 수 있는가?"**

Weight Space Programming 자체는 Takehi 외(MIT CSAIL, 2026-11-02)가 제안한 개념입니다. 이 프로젝트는 그 개념을 **엣지 AI 경량화**에 연결하는 방향을 독자적으로 세우고, MacBook Pro M1(16GB)이라는 실제 엣지급 하드웨어에서 검증하는 작업입니다. 원 연구의 인용은 아래 [출처](#출처)에 있습니다.

## 연구 이력 한눈에 보기

| 날짜 (KST) | 내용 | 기록 |
|---|---|---|
| 2026-11-27 15:00 | 연구 질문 제기: "WSP가 가능하다면 경량화도 가능하다" | [연구 일지](docs/RESEARCH_LOG.md#2026-11-27) |
| 2026-11-27 15:09 | 연구 설계 v1 완성 (가설 H1–H3, 실험 1·2, 대조군 조건) | [설계 문서](docs/DESIGN.md) |
| 2026-11-27 15:13–15:58 | API 예산(OpenAI GPT 소량), 하네스(Orca + Pi), 모델명 설정값화 결정 | [연구 일지](docs/RESEARCH_LOG.md#2026-11-27) |
| 2026-11-27 16:50 | 실험 1 Step 0 시작 (M1, MLX, API 호출 0회) | [실험 1 Step 0](experiments/exp1_step0/RESULTS.md) |
| 2026-11-27 16:57 | 가중치 수준 결과: 4비트에서도 편집 방향 성분 99% 이상 유지 | 〃 |
| 2026-11-27 20:37 | GSM8K 6개 조건 완료: 편집은 4비트에서 살아남지만 "thinking 끔" 대조군이 이김 | 〃 |
| 2026-11-28 20:47 | Step 0b 시작: 짧은 예산, 8비트, LoRA 학습 비교. M1 LoRA 학습 가능 확인 | [연구 일지](docs/RESEARCH_LOG.md#2026-11-28) |
| 2026-11-28 | 이 저장소에 지금까지의 기록 정리 | — |

## 핵심 아이디어

"경량화"를 파라미터 수 줄이기가 아니라 **시스템 경량화**로 봅니다. 엣지에서 흔히 쓰는 "작은 base 모델 + 역할별 보조 에이전트/큰 모델" 구성을, 프론티어 모델이 가중치를 직접 고쳐 넣은 작은 모델 하나로 대체할 수 있는지 봅니다.

- **H1 (가려진 능력 풀기 = 경량화):** 작은 모델의 약점 상당수는 능력 부족이 아니라 장애물(루프, 형식 붕괴 등)이고, 가중치 0.1% 미만 편집으로 풀 수 있다.
- **H2 (양자화 생존성):** 그 편집은 4비트 양자화 후에도 효과의 80% 이상을 유지한다.
- **H3 (에이전트 역할 = 초소형 네트워크):** 좁은 범위의 에이전트 역할(예: 라우터)은 프론티어 모델이 명세만 보고 직접 쓴 수십 KB짜리 네트워크로 대체된다.

모든 실험은 **간단한 대조군(디코딩 설정 변경, 같은 크기의 랜덤 편집)을 이겨야** 성공으로 칩니다. 자세한 내용은 [설계 문서](docs/DESIGN.md)에 있습니다.

## 지금까지의 결과 (실험 1 Step 0, 2026-11-27)

Qwen3.5-0.8B 원본과 RikiyaT의 공개 편집본을 M1에서 bf16·4비트로 비교했습니다(GSM8K 50문항, 8k 토큰).

| 조건 | 정답률 @8k |
|---|---|
| 원본 bf16, thinking | 18% |
| 편집본 bf16, thinking | 36% |
| 원본 4비트, thinking | 6% |
| 편집본 4비트, thinking | 26% |
| 랜덤 편집 4비트 | 2% |
| 원본 4비트, thinking 끔 (대조군) | **40%** |

- **H2 지지:** 편집 효과(원본 대비 +18%p → +20%p)는 4비트에서도 유지됩니다. 가중치 수준에서도 편집 방향 성분이 99% 이상 남습니다.
- **대조군이 이김:** 8k 예산에서는 thinking만 끈 원본이 편집본보다 정확하고 약 4배 짧습니다. 그래서 다음 단계는 "짧은 예산에서 편집이 대조군을 이기는가"입니다.

전체 표와 해석은 [실험 1 Step 0 결과](experiments/exp1_step0/RESULTS.md)에 있습니다.

## 저장소 구조

```
README.md                      이 문서
docs/RESEARCH_LOG.md           날짜별 연구 일지
docs/DESIGN.md                 연구 설계 v1 요약 (2026-11-27)
experiments/exp1_step0/        실험 1 Step 0 결과와 요약 수치
code/                          실험 코드 (config.yaml, scripts/)
```

모델 가중치, 가상환경, API 키는 올리지 않습니다. 공개 편집본은 Hugging Face에서 직접 받습니다(`code/scripts/fetch_edit.py`가 바뀐 텐서 2개만 받고 sha256을 검증합니다).

## 환경

- MacBook Pro M1, 16GB RAM
- MLX 0.32.5 / mlx-lm 0.32.2
- 프로그래머(가중치를 쓰는 쪽) 후보: OpenAI GPT API (소량 크레딧), Codex CLI의 `gpt-6-astra` 확인 (2026-11-28)

## 출처

이 프로젝트는 다음 연구와 공개 자료 위에 서 있습니다.

- Takehi, Teoh, Zhang, Khattab (MIT CSAIL). *Sparks of Weight-Space Programming.* 2026-11-02. https://rikiyat.github.io/blog/weight-space-programming/
- RikiyaT. 공개 편집 모델 `RikiyaT/Qwen3.5-0.8B-weight-space-programming`. https://huggingface.co/RikiyaT/Qwen3.5-0.8B-weight-space-programming (15·19층 `down_proj`의 일부 열만 원본과 다름). 이 저장소의 실험 1은 이 편집본을 그대로 평가했고, 편집 자체는 원 저자의 작업입니다.
- 원본 모델: `Qwen/Qwen3.5-0.8B` (Qwen 팀).
- Ahmed. *Can an LLM Actually Reason and Program about Neural Network's Weights...* arXiv:2611.08070v1, 2026-11-05. https://arxiv.org/html/2611.08070v1 (비판적 재검토. 이 프로젝트가 대조군을 필수로 둔 근거)
- 로컬 재현 블로그: "Weight Space Programming 로컬 Qwen 27B로 재현", 2026-11-04. https://grow-up-by-coding.tistory.com/entry/Weight-Space-Programming-%EB%A1%9C%EC%BB%AC-Qwen-27B%EB%A1%9C-%EC%9E%AC%ED%98%84
