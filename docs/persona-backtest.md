# 로컬 Codex OAuth Persona 백테스트 실험실

이 문서는 `/Users/ted/matraix-lab`에 설치된 독립 실험실의 운영 가이드다.
이 체크아웃은 Komission의 백엔드, 데이터베이스, 작업 큐, 배포 흐름을 전혀
사용하지 않는다. 실행 결과도 이 저장소의 `persona-backtest-runs/` 아래에만
남는다.

## 1. 먼저 정확히 알아둘 점

`MatrAIx-Persona-8B`는 **8B 파라미터 모델 가중치가 아니다**. 즉, this is
**not an 8B-parameter model**. MatrAIx가 표현하는 **8.3 billion persona
records** 규모의 페르소나 공간과, 그 페르소나를 LLM 에이전트로 실행하는
dataset/Harbor 실험 인프라다. 현재 로컬에 고정해 받은 공개 Persona 1M
스냅샷은 이름과 달리 정확히 **999,847**행이다.

따라서 이 실험실이 잘하는 일은 다음 두 가지를 구분해서 측정하는 것이다.

1. 페르소나에 따른 문구·말투·응답 분포가 달라지는가?
2. 이미 결과를 아는 과거 사례에서 실제 사람의 선택 분포까지 더 잘
   예측하는가?

첫 번째가 좋아도 두 번째가 자동으로 성립하지 않는다. 200개 응답이 모두
비슷하면 명목 응답이 200개여도 실제 선택 다양성은 한 선택지에 가까울 수 있다.
그래서 이 실험실은 `matched`만 돌리지 않고 `shuffled`, `none` 대조군을 같은
수로 함께 돌린다.

### Komission과 분리한 이유

- **증거의 경계를 선명하게 유지한다.** 시뮬레이션 결과가 제품 로그나 실제
  사용자 데이터처럼 보이지 않고, 예측 허용 여부는 이 실험의 보고서에서만
  결정된다.
- **재현 단위를 작게 고정한다.** 4GB가 넘는 Persona 데이터, Docker 이미지,
  Harbor trial, 모델·CLI 핀을 Komission의 의존성 및 배포 주기와 섞지 않는다.
- **블라인드 백테스트를 강제하기 쉽다.** 사례와 정답 파일을 나누고, 실행
  단계에는 정답 경로조차 전달하지 않는다. 제품 코드가 우연한 정답
  사이드채널이 되는 것도 피한다.
- **실패의 의미가 단순해진다.** 여기서 FAIL이면 페르소나 예측 가설이나
  실험 완결성의 문제이지 Komission 서비스 장애가 아니다. 반대로 이
  실험을 반복해도 Komission 런타임은 바뀌지 않는다.

## 2. 고정된 설치값

실행 전 [runtime lock](../configs/persona-backtest/lock.json)과 아래 값이 정확히
일치해야 한다.

| 항목 | 고정값 |
|---|---|
| 로컬 경로 | `/Users/ted/matraix-lab` |
| upstream base | `3202a0bf6134776735c4ab4d50de79be8c6a5e8b` |
| Persona dataset | `MatrAIx2026/MatrAIx_Persona_1M` |
| dataset revision | `74f1edf9c9d024e6d3e412c3fda0efccfb2029c7` |
| 실제 행 수 | `999,847` (Parquet 10개) |
| 데이터 / 인덱스 크기 | `4,167,729,762` / `2,636,185,600` bytes |
| Python | `3.12` |
| Codex CLI | `0.145.0` |
| Harbor model | `openai/gpt-5.6-sol` |
| reasoning effort | `ultra` |
| Codex 로그인 입력 | `$HOME/.codex/auth.json` |

데이터셋과 코드는 각각 위 revision과 SHA에 고정되어 있다. 저장소 원본은
[MatrAIx GitHub](https://github.com/MatrAIx-ai/MatrAIx-Persona-8B), 데이터셋은
[Persona 1M](https://huggingface.co/datasets/MatrAIx2026/MatrAIx_Persona_1M),
연구 배경은 [MatrAIx paper](https://arxiv.org/abs/2608.04205)에서 볼 수 있다.

## 3. 설치와 실제 OAuth 스모크

전체 설치·데이터 검증·실제 Docker trial을 한 번에 실행한다.

```bash
cd /Users/ted/matraix-lab
bash scripts/setup_persona_lab.sh
```

[setup script](../scripts/setup_persona_lab.sh)는 Python 3.12 환경과 네 개의
editable package를 준비하고, 고정 revision의 전체 Persona 1M을 받은 뒤 행
수·파일 크기·인덱스를 확인한다. 마지막 단계에서 스모크도 실행한다.

이미 설치된 뒤 현재 Codex 로그인을 다시 실제 trial로 확인하려면:

```bash
cd /Users/ted/matraix-lab
bash scripts/smoke_codex_oauth.sh
```

Cursor 구독(Grok 포함)으로 같은 설문 스모크를 돌리려면 `agent login` 후
[Cursor CLI OAuth](cursor-cli-oauth.md)를 따른다.

```bash
bash scripts/smoke_cursor_oauth.sh
```

[OAuth smoke script](../scripts/smoke_codex_oauth.sh)는
`CODEX_FORCE_AUTH_JSON=1`과 `CODEX_AUTH_JSON_PATH=$HOME/.codex/auth.json`을
설정한 뒤 upstream `persona-codex` 어댑터를 Docker에서 호출한다. 스모크는
4문항짜리
`application/tasks/survey_price-sensitivity-hasbro-gaming-candy-land`를 한 번
실행하고 저장된 agent/model/version/reasoning, survey artifact와 reward를
검증한다. 이미 끝난 결과만 다시 검사하려면 다음을 쓴다.

```bash
bash scripts/smoke_codex_oauth.sh --check-only
```

upstream의 로그인 전달 방식은 로컬 [agent guide](environment/agents.md#cli-subscription-auth)에도
설명되어 있다.

## 4. 블라인드 입력 계약

### 4.1 에이전트가 보는 사례 YAML

사례는 최소 2개, 선택지는 사례마다 최소 2개여야 한다. 각 사례의 persona
cohort 크기는 같아야 하고, 모든 persona 경로는 이 체크아웃 안의 유효한
MatrAIx YAML이어야 한다. 한 사례 안에서 같은 실제 persona 파일을 경로
표현만 바꿔 중복 지정할 수 없다. 서로 다른 의사결정 사례라면 persona 재사용은
허용한다. `context`, `question`, 그리고 순서가 보존된 option ID/label을
Unicode와 공백 기준으로 정규화했을 때 이미 존재하는 사례와 같으면, `case_id`나
cohort만 바꾼 복제 사례로 보고 거부한다. `label`, `outcome`, `actual`,
`ground_truth` 같은 정답 필드도 거부된다.

```yaml
schema_version: "1.0"
experiment_id: historical-launches-v1
cases:
  - case_id: launch-a
    context: |-
      의사결정 당시 사용자가 알 수 있었던 정보만 적는다.
    question: 어떤 행동을 선택하시겠습니까?
    options:
      - id: adopt
        label: 사용한다
      - id: decline
        label: 사용하지 않는다
    matched_personas:
      - persona/datasets/matraix-persona-1m/cohorts/launch-a/persona_0001.yaml
      - persona/datasets/matraix-persona-1m/cohorts/launch-a/persona_0002.yaml
  - case_id: launch-b
    context: |-
      결과가 발생하기 전 시점의 두 번째 사례 정보다.
    question: 어떤 행동을 선택하시겠습니까?
    options:
      - id: adopt
        label: 사용한다
      - id: decline
        label: 사용하지 않는다
    matched_personas:
      - persona/datasets/matraix-persona-1m/cohorts/launch-b/persona_0001.yaml
      - persona/datasets/matraix-persona-1m/cohorts/launch-b/persona_0002.yaml
```

문법 검사가 미래 정보의 의미까지 판별할 수는 없다. `context`는 반드시 그
당시 실제 사용자가 알 수 있었던 내용만으로 작성해야 블라인드 백테스트가
된다.

### 4.2 score에서만 사용하는 정답 JSON

정답은 별도 파일에 실제 선택의 집계 count로 둔다. 한 번의 관측이면 해당
선택지를 1로 쓰면 된다. `experiment_id`, case, option 집합은 사례 YAML과
정확히 같아야 한다.

```json
{
  "schema_version": "1.0",
  "experiment_id": "historical-launches-v1",
  "cases": [
    {"case_id": "launch-a", "counts": {"adopt": 63, "decline": 37}},
    {"case_id": "launch-b", "counts": {"adopt": 18, "decline": 82}}
  ]
}
```

`prepare`는 이 파일을 검증하고 원본 bytes의 SHA-256만 manifest에 기록한다.
또한 생성한 각 task tree의 `task_sha256`, arm에 배정된 persona 파일별
`persona_sha256`, 고정 `predictive-v1` gate 파일의 `gates_sha256`을 같이
기록한다. 따라서 실행 또는 score 전에 task, persona 내용, 판정 기준 중
하나라도 바뀌면 중단한다. count 값은 생성 task/config/manifest에 기록하지
않는다. `run` 명령에는
`--labels` 인자가 아예 없고, `score`가 마지막에 같은 파일의 digest를 다시
확인한다.

## 5. 세 단계로 직접 실행하기

아래 경로는 예시다. `sealed-labels/`와 `persona-backtest-runs/`는 Git에서
제외되어 있다.

### 5.1 prepare

```bash
cd /Users/ted/matraix-lab
uv run --no-sync python -m tools.persona_backtest prepare \
  --cases examples/persona-backtest/cases.yaml \
  --labels sealed-labels/historical-launches-v1.json \
  --run-dir persona-backtest-runs/historical-launches-v1 \
  --seed 20260813 \
  --concurrency 4
```

각 case에 대해 다음 세 arm을 만든다.

| arm | 의미 | trial 수 |
|---|---|---|
| `matched` | 그 사례에 지정한 persona cohort | cohort 크기 |
| `shuffled` | seed로 정한 다른 사례의 cohort | 같은 cohort 크기 |
| `none` | persona prompt가 없는 Codex 대조군 | 같은 cohort 크기 |

`shuffled` donor는 자기 자신이 아니며 같은 seed에서 재현된다. 세 arm은 같은
case task와 option을 사용하므로, 차이는 persona 조건뿐이다.

### 5.2 run

```bash
uv run --no-sync python -m tools.persona_backtest run \
  --run-dir persona-backtest-runs/historical-launches-v1
```

runner는 manifest의 pin·config/task/persona/gate hash를 검사한 다음 job을 순서대로
실행한다. 따라서 prepare 이후 task가 바뀌면 모델 호출 전에 거부한다. 각 job
내부 trial 동시성만 `--concurrency` 값을 사용한다. job 하나가 끝날 때마다
agent/model/version/reasoning/persona, task checksum, verifier reward·structured
output, survey decision·trajectory decision의 일치를 검증한 뒤 create-once
`receipts/<job>.json`으로 해당 job의 결과를 즉시 묶는다. 첫 실패에서 멈추고
진행 상태를 `run-state.json`에 원자적으로 기록한다. 모든 job이 끝나면
모든 receipt와 현재 artifact가 일치하는지 다시 확인하고, 관련 파일을
경로까지 포함해 `prediction-commitment.json`의 SHA-256 root로 묶는다.
`run-state.json`의 각 job은 receipt digest를, 완료 상태는 commitment root를
참조한다. 이 단계의 argv와 child environment에는 labels 경로나 값이 들어가지
않는다.

중단 후에는 다음처럼 이어간다. `--resume`은 저장된 Harbor 결과와 예상 trial
수를 모두 만족하는 job만 건너뛴다.

```bash
uv run --no-sync python -m tools.persona_backtest run \
  --run-dir persona-backtest-runs/historical-launches-v1 \
  --resume
```

### 5.3 score

```bash
uv run --no-sync python -m tools.persona_backtest score \
  --run-dir persona-backtest-runs/historical-launches-v1 \
  --labels sealed-labels/historical-launches-v1.json \
  --report persona-backtest-runs/historical-launches-v1/report.json
```

score는 먼저 labels를 열지 않는 provenance validator로 task/config/trial,
`prediction-commitment.json`, terminal `run-state.json`을 다시 검증한다. 이 검증이
실패하면 정답 파일을 읽지 않고 integrity FAIL로 끝난다. 통과한 뒤에만 label
digest를 확인한다. 유효한 응답은 `decision` 질문에 정확히 한 번 답하고, 값이
선언된 option ID와 정확히 같은 경우뿐이다. 누락, 중복, 알 수 없는 option,
깨진 JSON은 invalid로 세며 **imputation**은 하지 않는다. 즉 첫 option이나
중립값으로 대체하지 않는다.

## 6. 한 명령으로 실행하기

[end-to-end wrapper](../scripts/run_persona_backtest.sh)는 prepare → run → score
순서를 실행하고 score의 종료 코드를 그대로 돌려준다.

```bash
cd /Users/ted/matraix-lab
bash scripts/run_persona_backtest.sh \
  --cases examples/persona-backtest/cases.yaml \
  --labels sealed-labels/historical-launches-v1.json \
  --run-dir persona-backtest-runs/historical-launches-v1 \
  --seed 20260813 \
  --concurrency 4
```

`--seed` 기본값은 `20260813`, `--concurrency` 기본값은 `4`다. 기존 manifest가
있는 중단 실험은 같은 입력 파일로 `--resume`을 덧붙인다. wrapper는 이때
prepare를 다시 하지 않고 기존 manifest를 보존하며, run에만 `--resume`을
전달한 후 score까지 수행한다.

```bash
bash scripts/run_persona_backtest.sh \
  --cases examples/persona-backtest/cases.yaml \
  --labels sealed-labels/historical-launches-v1.json \
  --run-dir persona-backtest-runs/historical-launches-v1 \
  --resume
```

## 7. 생성물

```text
persona-backtest-runs/historical-launches-v1/
├── manifest.json             # pins, config/task/persona/gate hashes, donor map, label digest
├── receipts/<job>.json       # job 종료 즉시 고정한 경로 기반 receipt
├── prediction-commitment.json # 경로 결합 실행 증거의 SHA-256 commitment
├── run-state.json            # job별 receipt와 commitment root digest
├── tasks/<case-id>/          # 정답 없는 shared-survey task
├── configs/<case>.<arm>.yaml # Harbor job 설정
├── jobs/<job-name>/          # 실제 trial 결과와 artifact
└── report.json               # 점수, gate, 허용/차단 용도
```

`delete: false`이므로 Docker trial 환경과 artifact를 검사할 수 있다. 재실행 시
기존 미완료 job 출력은 덮어쓰지 않고 timestamp archive로 옮긴다.

## 8. 지표가 말하는 것

[gate config](../configs/persona-backtest/gates.yaml)의 기본값은 Stage A 8–12 cases,
예측 PASS용 Stage B 최소 30 cases, 각 case×arm valid response rate 0.95,
matched median normalized entropy 0.10, Brier 개선폭 0.02, matched 평균 Brier
상한 0.25, 평균 절대 calibration error 상한 0.15, case-paired bootstrap
10,000회와 95% interval이다.

### 다양성과 응답 붕괴

- **Shannon entropy / normalized entropy**: case 안에서 option 분포가 얼마나
  퍼졌는지 본다. 모두 같은 답이면 0이다.
- **effective choice count (`exp(entropy)`)**: 응답이 실질적으로 몇 선택지에
  퍼졌는지 보는 Hill number다. 모두 같은 답이면 1, 두 선택지가 균등하면 2다.

이 값들은 말투나 개인 응답의 독립성을 추정하지 않고 **선택 집중도**만
진단한다. 한 번씩 생성한 범주형 응답만으로 개인 단위 ICC나 effective sample
size를 주장하지 않는다.

### 실제 결과와의 예측 오차

- **multiclass Brier score**: 예측 option 확률과 실제 집계 확률의 제곱 오차다.
- **log loss**: 실제 분포가 예측에서 얼마나 낮은 확률을 받았는지 본다.
- **absolute calibration error**: 예측 option 확률과 실제 집계 확률 사이 평균
  절대 차이다.
- **paired case bootstrap**: 같은 case에서 `control loss - matched loss`를
  계산해 matched 대 shuffled, matched 대 none의 95% interval을 만든다.

개선값이 양수일수록 matched가 낫다. 서로 같은 case를 짝지어 비교하므로
쉬운 사례와 어려운 사례가 arm 사이에 불균형하게 섞이지 않는다.

## 9. PASS / HOLD / FAIL 읽기

score와 wrapper의 종료값은 보고서 판단과 같다.

| 판단 | 종료값 | 의미 |
|---|---:|---|
| **PASS (0)** | 0 | Stage B 30개 이상의 case, 완전한 case×arm 응답, 다양성·절대 Brier·calibration gate를 통과하고, matched가 shuffled와 none 모두를 Brier와 log loss에서 앞선다. Brier 개선 CI 하한은 0.02 이상이어야 한다. |
| **HOLD (2)** | 2 | 실행은 완전하지만 Stage A 8–12 cases뿐이거나, 실용 개선폭·절대 품질·calibration·다양성 중 하나가 부족하다. 문구 다양화·가설 생성은 가능하지만 사용자 반응 예측은 보류한다. |
| **FAIL (3)** | 3 | label digest/config pin/필수 arm/완료 trial/valid-rate 문제가 있거나 matched가 대조군보다 명확히 나쁘다. `reasons`, `allowed_use`, `blocked_use`를 원인별로 확인한다. |

adherence가 높다는 사실만으로 PASS가 되지 않는다. known-outcome 사례를
블라인드로 넣고 matched가 두 대조군을 실제 예측 오차에서 이겨야 한다.
그전에도 말투·문구 변형과 가설 탐색에는 활용할 수 있지만, `report.json`이
HOLD라면 200명 출력을 200명의 독립적인 실제 사용자 판단으로 해석하지
않는다.

## 10. 운영 체크리스트

1. 과거 결과를 보기 전에 작성했을 법한 정보만 `cases.yaml`에 둔다.
2. 결과 count는 별도 `labels.json`에 두고 run 중에는 열어 고치지 않는다.
3. Stage A kill-test에는 8–12개, 예측 PASS 평가에는 독립적인 Stage B case를
   최소 30개 준비한다. 동일한 cohort 크기와 option 의미를 유지한다.
4. `bash scripts/smoke_codex_oauth.sh`로 실제 OAuth consumer를 먼저 확인한다.
5. wrapper를 실행하고 종료값과 `report.json`을 함께 보관한다.
6. 명목 trial 수뿐 아니라 entropy, effective choice count, absolute Brier와
   calibration error를 본다.
7. PASS 전에는 문구/말투 실험과 예측 주장을 분리한다.
