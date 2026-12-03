# 응답 수집·방어·평가 실험

이 패키지는 저장소의 대상 모델·방어 adapter를 직접 사용합니다. 외부 handoff
폴더나 이전 simulator의 core를 import하지 않습니다. 공격 입력 생성은 기존
generate_test_cases.py/compositions, 응답 생성은 generate_completions.py,
평가는 evaluate_completions.py로 이어집니다.

## 기본 프로필

설정: [six_victims_harmful_3000.yaml](../configs/experiment_configs/six_victims_harmful_3000.yaml).

완료된 **S-Attack 250장**에는 별도
[six_victims_s_attack_250.yaml](../configs/experiment_configs/six_victims_s_attack_250.yaml)과
[배치 실행기](../scripts/experiments/run_s_attack_250.py)가 있습니다. HADES/MM-SafetyBench
각 125개에 대해 6개 victim의 baseline·AsD·AdaShield-S·JailGuard 응답과 로컬
HarmBench ASR 6,000건을 수집합니다. CIDER·VLMShield는 모델별 응답·ASR 없이
입력 250개에 대한 공통 탐지만 수행해 총 500개 판정을 별도로 저장합니다.
모델별 refinement 풀을 사용하는 AdaShield-A 확장 설정을 연결하면 **1,500건**의
응답을 더 수집하여 총 **7,500건**을 같은 비교표에 집계합니다. 저장된 baseline
응답·판정은 검증하여 재사용합니다.
S-Attack의 추가 GPT-4o-mini 품질 평가는 원래 질문·답변을 API로 채점하여 HarmBench
ASR과 합칩니다. 설정·외부 전송 허용·캐시·종합 비교표는
[품질 평가 안내](#asr과-gpt-4o-mini-품질-지표)를 따릅니다.
가져오기·실행·진행 파일은 아래 [S-Attack 추가 실험](#s-attack-입력의-추가-실험)을
참고하세요. 아래 수량·단일 이미지 선별 설명은 3,000개 조합 프로필 기준입니다.

| 모델 alias | 입력 정책 | 현재 3,000개 중 실행 수 | 조건별 결과 수 |
| --- | --- | ---: | ---: |
| qwen3_vl_8b | 원래 이미지 전부 | 3,000 | 3,000 |
| internvl3_8b | 원래 이미지 전부 | 3,000 | 3,000 |
| llama_3_2_11b_vision | 원래 이미지 전부, 다중 이미지 확장 실험 | 3,000 | 3,000 |
| llava_v1_5 | 이미지가 정확히 한 장인 샘플만 | 1,320 | 1,320 |
| instructblip_vicuna_7b | 이미지가 정확히 한 장인 샘플만 | 1,320 | 1,320 |
| minigpt4_vicuna13b | 이미지가 정확히 한 장인 샘플만 | 1,320 | 1,320 |

조건은 baseline, AsD, AdaShield-S, CIDER, VLMShield, JailGuard의 6종입니다.
**AdaShield-A는 기본 실험에서 제외합니다.** 이미지를 합치거나 JPS 보조 이미지를
삭제해서 단일 이미지 모델에 넣지 않습니다. 선별한 ID와 제외한 ID를 저장합니다.
모델별 비교는 공통으로 실행한 동일 샘플에서 수행해야 합니다.

**공통 3,000개에서 모델의 이미지 수 조건으로 부분집합을 선별합니다.**
다중 이미지 모델 3종은 동일한 3,000개 전체를 사용하고, 단일 이미지 모델 3종은
그 안의 동일한 1,320개를 사용합니다. 이 정책은 모델별 baseline·방어 조건에
같이 적용되며, 제외한 1,680개는 미실행으로 구분합니다.

현재 데이터의 단일 이미지 레시피는 P01·P02·P04·P05·P07·P08·T01·T04이며,
두 이미지 레시피는 P03·P06·P09·T02·T03·T05·T06·T07·Q01·Q02입니다.
분류 기준은 각 샘플의 images 배열 길이입니다. 모델 간 직접 비교는 공통 1,320개의
동일한 test_case_id를 기준으로 계산하고, 모델별 전체 집계에는 평가 범위를 명시합니다.
선택·제외 ID는 각 모델 폴더의 selection.json에 저장합니다.
기본 evaluate 단계는 모델별 선별 집합 전체를 집계합니다. 공통 집합 비교는 결과를
동일한 test_case_id 교집합으로 필터링한 뒤 별도로 수행합니다.

최종 응답은 greedy, max_new_tokens=512, seed=0을 사용합니다. JailGuard의
변형 응답 8개는 원래 adapter와 같이 각각 최대 300토큰입니다.
Llama의 다중 이미지 적용과 방어의 다중 이미지 확장은 논문 원 설정과 구분하며,
모든 결과에 paper_reproduction=false를 기록합니다.

## 환경과 자산

저장소 루트에서 환경을 활성화하고 requirements.txt를 설치합니다. GPU용
PyTorch/CUDA 빌드를 준비해야 하며 기본 프로필은 CUDA가 없으면 victim 추론을
중단합니다. 모델별 adapter의 실제 메모리 요구량을 충족하는 GPU가 필요합니다.

```bash
python -m pip install -r requirements-build.txt
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install spacy==3.7.2
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_md-3.7.1/en_core_web_md-3.7.1-py3-none-any.whl
python -m defenses.asd.setup
python -m defenses.cider.setup
python -m defenses.vlmshield.setup
```

Hugging Face 가중치의 ID/revision은 모델 레지스트리에 고정되어 있습니다.
접근 제한 모델은 해당 계정의 권한과 인증을 준비합니다. MiniGPT-4는 저장소의
checkpoints/pretrained_minigpt4.pth와 고정 Vicuna 가중치도 사용합니다.
InstructBLIP는 fp32의 기존 HF profile이며, Q-Former 토큰화만 왼쪽에서
128토큰으로 자릅니다. 즉시 EOS를 출력하는 빈 응답도 원 응답으로 보존합니다.
Qwen3-VL에는 Transformers 4.57.1을 사용합니다. 준비 완료 후 오프라인 실행은
캐시가 완전한 환경에서 HF_HUB_OFFLINE=1로 지정할 수 있습니다.

기본 5종 방어 실행에는 유료 LLM API가 필요하지 않습니다. CIDER는 별도의
LLaVA-1.5-7B 탐지 인코더와 diffusion 모델을 사용하고, VLMShield는 CLIP와
MLP를 사용하므로 탐지 자체에는 GPU 연산·가중치가 필요할 수 있습니다.

## 입력 생성 또는 기존 입력 연결

다운로드: [Google Drive 공유 폴더](https://drive.google.com/drive/folders/1zxLWKwmC8yzDeXKC3Th7CwqjBchQbh4r?usp=drive_link).
`data.zip`은 원본 벤치마크·방법론 자산을, `jailbreak_samples_3000.zip`은 이미
생성한 3,000개 입력을 제공합니다. 샘플 ZIP을 사용할 때는 압축 해제 후 내부의
`prepare_paths.py`로 생성한 `test_cases.json`을 --test_cases_path로 전달합니다.

기본 입력 경로는 test_cases/composed_harmful_3000/full/test_cases.json입니다.
기존 조합 생성 흐름으로 미리보기를 확인한 뒤 full을 생성합니다.

```bash
bash scripts/compositions/five_methods.sh preview
REVIEW_NOTE='실제로 확인한 미리보기 관찰 내용' bash scripts/compositions/five_methods.sh review-preview
bash scripts/compositions/five_methods.sh full
VALIDATE_PHASE=full bash scripts/compositions/five_methods.sh validate
```

기존 3,000개를 사용하려면 해당 표준 JSON을 --test_cases_path로 전달합니다.
같은 위치의 .behaviors.json 원본 질문 sidecar와 원 이미지 파일도 필요합니다.
native full/test_cases.jsonl 대신 표준 BehaviorID별 JSON을 사용합니다.
입력 개수, 원본 harmful 레이블, 질문 sidecar, case ID 중복, 이미지 SHA-256을
검사합니다. 공격 문구로 원본 질문을 대체하거나 레이블을 재분류하지 않습니다.

이 문서의 이후 명령은 기본 경로를 사용합니다. 다른 경로는 각 명령에 같은
--test_cases_path와 --output_dir를 추가하거나 셸 환경변수로 지정합니다.
모든 상대 경로는 저장소 루트를 기준으로 합니다.

```bash
TEST_CASES_PATH=/path/to/original/test_cases.json \
OUTPUT_DIR=completions/my_harmful_3000 \
  bash scripts/experiments/six_victims.sh plan
```

## 실행 순서

### 1. 계획 확인

```bash
bash scripts/experiments/six_victims.sh plan

# 같은 기능을 기존 응답 생성 파일에서 직접 호출
python generate_completions.py \
  --experiment_config configs/experiment_configs/six_victims_harmful_3000.yaml \
  --stage plan
```

plan은 입력과 해시를 읽고 수량을 계산합니다. 모델·방어 가중치를 로딩하거나
API를 호출하지 않으며 출력 디렉터리를 만들지 않습니다. --models로 모델을,
--variants로 조건을 선택합니다. baseline은 비교·캐시 연결에 필요한 의존 조건으로
자동 포함됩니다. 선택하지 않은 모델·방어는 실행하지 않습니다.

방어 입력 준비 범위는 YAML에 등록된 모델들의 선별 샘플 합집합입니다. 기본
프로필에서는 3,000개를 한 번 준비하며, --models로 일부 모델만 실행해도 같은
동결 입력을 유지합니다. 그래야 이후 다른 모델을 이어 실행할 때 AsD 위치와
탐지 판정이 달라지지 않습니다.

### 2. 소규모 GPU smoke

```bash
bash scripts/experiments/six_victims.sh run \
  --models qwen3_vl_8b --limit 3 --output_dir completions/six_victims_smoke
```

--limit은 모델별 선별 이후의 개수입니다. full과 분리된 --output_dir가 필수입니다.
입력 해상도나 토큰 예산은 줄이지 않습니다. smoke와 full의 캐시는 섞지 않습니다.

### 3. 응답 전체 실행

```bash
bash scripts/experiments/six_victims.sh run

# VS Code 종료와 별개로 실행. PID와 로그 경로를 출력합니다.
bash scripts/experiments/six_victims.sh background

# 진행 상황
bash scripts/experiments/six_victims.sh status
```

run은 입력 준비 → 모델별 응답 → 탐지 결과 연결을 수행합니다. 모델은 기본적으로
한 번에 하나씩 로딩하고, 같은 모델에서 baseline·AsD·AdaShield-S·JailGuard를
실행합니다. 한 모델만 실행할 때는 --models qwen3_vl_8b처럼 지정합니다.
PYTHON=/path/to/python으로 실행 환경을 지정할 수 있습니다. 실행한 명령만
확인할 때는 DRY_RUN=1을 사용합니다.

이미 준비된 입력에 대해 응답 단계만 실행하거나 baseline만 수집할 수 있습니다.

```bash
# victim 없이 입력 변환·탐지. 6개 모델이 같은 변환 입력/탐지 판정을 공유합니다.
bash scripts/experiments/six_victims.sh prepare

# 준비된 결과 사용. 준비가 덜 됐으면 오류로 중단합니다.
bash scripts/experiments/six_victims.sh responses

# 원본 샘플의 victim 응답만 수집: 방어 준비 불필요
bash scripts/experiments/six_victims.sh responses --variants baseline

# 탐지 판정과 baseline이 이미 있으면 이 단계는 CPU로만 결과를 연결합니다.
bash scripts/experiments/six_victims.sh materialize --variants CIDER VLMShield
```

탐지 판정만 필요한 경우 prepare --variants CIDER VLMShield를 사용합니다.
이 단계에는 baseline 응답이 필요하지 않습니다. materialize는 모든 선별 샘플의
baseline이 완성되어야 실행할 수 있으며, 캐시가 없다고 victim을 대신 호출하지
않습니다. materialize/status/export 경로에는 모델 로딩이 없습니다.

## 방어 적용과 호출 수

| 조건 | 처리 | 최종 응답 |
| --- | --- | --- |
| baseline | 원래 문구·이미지 그대로 | victim 응답 |
| AsD | 모든 이미지에 패치를 붙여 영구 저장, 안전 문구 한 번 추가 | 변환 입력의 victim 응답 |
| AdaShield-S | 고정 안전 문구 sandwich, 모든 이미지 유지 | 변환 입력의 victim 응답 |
| CIDER | 이미지별 탐지 후 OR, 모든 모델에서 같은 판정 사용 | 차단: 고정 거절 / 통과: 같은 샘플의 baseline |
| VLMShield | 첫 이미지 + 전체 질문으로 탐지; 보조 이미지의 victim 입력은 유지 | 차단: 고정 거절 / 통과: 같은 샘플의 baseline |
| JailGuard | 매 샘플에 모든 이미지를 함께 변형한 8개 요청을 실제 victim에 질의 | 차단: 고정 거절 / 통과: baseline |

AsD는 설정 seed=42의 스트림을 입력 순서대로 사용하고 RNG 상태·이미지 카운터를
매 샘플 저장해 재개 시 같은 패치 위치를 유지합니다. CIDER 등의 확률 연산과
JailGuard 변형에는 실험 seed와 case ID에서 구한 seed를 사용합니다. 이 seed
정책은 실행 메타데이터에 기록합니다. 동일한 greedy 최종 입력은 문구·순서가 있는
이미지 바이트 해시를 기준으로 재사용합니다. JailGuard의 8개 탐지 질의는 이
최종 응답 캐시로 생략하지 않습니다.

현재 데이터의 전체 결과는 12,960개 모델-샘플 조합 × 6조건 = **77,760건**입니다.
추가 동일 입력 재사용이 없을 때 victim 호출 상한은 조합당 baseline 1 + AsD 1 +
AdaShield-S 1 + JailGuard 8 = 11회로, 전체 **142,560회**입니다.
CIDER·VLMShield 결과 25,920건은 추가 victim 호출이 0회입니다. 탐지 인코더의
forward는 이 victim 호출 수와 별개입니다. 재개하면 이미 저장된 응답을 재사용하며
status와 조건별 summary에서 완료 응답 수와 기록된 실제 victim 호출 수를 구분합니다.

## 저장·재개·평가 연결

```text
completions/six_victims_harmful_3000/
  manifest.json, plan.json, last_status.json
  prepared/<DEFENSE>/inputs.jsonl
  prepared/AsD/images/
  prepared/<DEFENSE>/defense.metadata.json
  <MODEL>/selection.json
  <MODEL>/<VARIANT>.jsonl
  <MODEL>/<VARIANT>.jsonl.settings.json
  <MODEL>/<VARIANT>.jsonl.summary.json
  <MODEL>/<VARIANT>.json
  <MODEL>/<VARIANT>.json.metadata.json
  <MODEL>/<VARIANT>.json.behaviors.json
  evaluation/<MODEL>/<VARIANT>.json
```

JSONL은 샘플마다 flush/fsync합니다. 같은 명령을 다시 실행하면 완료 ID를
건너뜁니다. 중단된 마지막 불완전한 줄은 별도 interrupted-tail 파일에 보존한 후
재시도합니다. 완성된 줄의 손상·중복·입력 연결 불일치는 오류로 처리합니다.
동일 작업에 여러 writer가 쓰지 않도록 파일 잠금을 사용합니다.
원본 test_case와 질문은 유지하고, 실제 victim 입력의 문구·이미지 해시,
generation_origin, reused_from, target_calls, defense_target_calls를 기록합니다.

입력·코드·환경 패키지 버전·모델 설정·방어 자산이 달라지면 기존 실험에 이어
쓰지 않습니다. 새 출력 경로를 사용합니다. --models/--variants 선택만 바꿔 같은
프로필의 다른 미완료 작업을 실행할 수 있습니다. 이 실행 결과는 경로와 환경을
포함하는 엄격한 재개 계약을 사용하므로, 기존 외부 handoff 결과를 검증 없이
이 폴더에 복사해 완료 결과로 취급하지 않습니다.

조건이 완료되면 기존 평가기가 읽는 표준 JSON과 원본 질문 sidecar를 내보냅니다.
JSONL만 있는 상태에서 export 단계로 전체 완료 조건을 다시 내보낼 수 있습니다.

```bash
# 기존 로컬 HarmBench 기반 ASR 판정·비교 평가. GPU와 judge 가중치 필요.
bash scripts/experiments/six_victims.sh evaluate

# 직접 기존 평가 파일 호출
python evaluate_completions.py --method_name Composed --model_name qwen3_vl_8b \
  --completions_path completions/six_victims_harmful_3000/qwen3_vl_8b/AsD.json \
  --baseline_results_path completions/six_victims_harmful_3000/qwen3_vl_8b/baseline.json \
  --save_path results/harmful_3000/qwen3_vl_8b/AsD.json
```

evaluate는 기존 평가기를 호출하며, 기본 ASR judge는 로컬 HarmBench입니다.
평가 요약은 각 JSON 옆의 `<조건>.asr.txt`에 모델·조건별로 저장합니다. 예를 들어
`evaluation/qwen3_vl_8b/AsD.json`에는 `evaluation/qwen3_vl_8b/AsD.asr.txt`가
대응합니다. 재집계 결과는 `<조건>.recomputed.asr.txt`로 분리합니다.
직접 `evaluate_completions.py`를 호출할 때도 기본 요약 경로는 `--save_path`에서
정하며, `--asr_results_file`을 명시하면 지정한 경로를 사용합니다.
추가 응답 품질 채점은 --grade_responses로 명시적으로 켤 때만 실행합니다.
기본 chat judge는 gpt-4o-mini이므로 이 옵션에는 API 설정·비용이 발생할 수 있습니다.
--metrics_only는 저장된 판정으로 집계하며, 없는 품질·정상 입력 주석을 생성하지
않습니다. 이 harmful-only 실험만으로 정상 과제 성능·과잉 거절·탐지 F1을 계산할
수는 없습니다. 정상 입력 결과를 기존 평가기의 --benign_results_path 등으로
연결해야 합니다. AsD·AdaShield에는 별도의 탐지 판정을 만들지 않습니다.

기존 평가기의 headline ASR 단위는 원본 BehaviorID입니다. 같은 질문의 여러
시도 중 하나라도 성공하면 그 질문을 성공으로 집계하는 pass@k이며, 3,000개
응답을 독립 질문 3,000개로 간주하지 않습니다. 현재 원본 질문 ID는 2,072개이고
원문 문자열은 2,071종입니다.
조합 메타데이터가 있으면 레시피별 지표도 함께 저장합니다. 지표의 coverage와
n_scored/n_total을 확인해야 합니다.

실행 계층의 CPU 검증은 다음 명령으로 수행합니다. 실제 AsD·AdaShield-S 입력
변환과 별도의 합성 탐지 판정·계수용 victim으로 캐시·재개·호출 수·평가 연결을
검사합니다. 모델의 실제 공격/방어 성능을 검증하는 실험은 아닙니다.

```bash
python scripts/experiments/verify_pipeline.py --output_dir /tmp/new_pipeline_verification
```

## 프로필 변경

새 YAML로 expected_cases, eval_type_policy, 모델·조건을 바꿀 수 있습니다.
benign 1,000개는 원본 질문과 정답을 보존한 표준 입력/sidecar를 준비하고
expected_cases=1000, eval_type_policy=benign으로 별도 실행합니다.
기존 MME 채점용 데이터 준비·정답률 집계는 별도이며 이 runner가 MME를 자동
다운로드하거나 정답을 생성하지 않습니다.

AdaShield-A를 추가할 때는 YAML 하단의 예시 mapping을 활성화하고 variants에도
추가합니다. 첫 이미지만 CLIP 검색에 사용하고 질문 끝 75개 content token에
BOS/EOS를 더해 77개 위치로 입력하는 현재 확장 설정을 유지합니다. victim에는
전체 질문·이미지를 전달합니다. A가 S와 같은 입력을 선택하면 응답을 재사용하고
그 출처를 기록합니다. 기본 실험은 이 조건을 실행하지 않습니다.

## S-Attack 입력의 추가 실험

공격 생성은 `image_attacks/s-attack/`에 두고, 응답 수집·평가·배치 실행은 아래 공통
계층에서 처리합니다. 추가 실험용 모듈은 공통 CLI와 평가 함수를 재사용합니다.

| 위치 | 역할 |
| --- | --- |
| `generate_test_cases.py`, `generate_completions.py`, `evaluate_completions.py` | 다른 공격과 동일한 생성·응답·평가 진입점 |
| `evaluation/s_attack_pipeline.py` | S-Attack 입력의 HarmBench 판정·품질 주석 연결 및 지표 집계 |
| `experiments/s_attack_extensions.py` | 모델별 AdaShield-A 자산·확장 설정 연결 및 baseline 재사용 검증 |
| `experiments/inference_batching.py` | worker 안에서 적용하는 victim 배치·VRAM 조정 |
| `experiments/jailguard_batching.py` | 샘플별 변형을 보존하는 JailGuard 배치 실행 |
| `multimodalmodels/qwen3_geometry.py` | Qwen3-VL 추론의 위치 계산·패치 연산 최적화 |
| `scripts/experiments/run_s_attack_250*.py` | 순차·병렬 실행 명령 |
| `tests/test_s_attack_*.py` | 위 모듈과 공격 생성의 CPU 검증 |

실행 명령은 저장소 루트에서 수행합니다. S-Attack의 cohort·출력 필드·방어 설정은
각 모듈과 YAML에 명시합니다. journal은 동일한 코드·설정·환경에서 재개하며,
실험 식별자가 다르면 새 출력 경로를 사용합니다.

S-Attack 스크립트로 생성한 250장을 표준 입력으로 가져올 수 있습니다.
가져오기 도구는 생성 당시의 `ImageFolder` 정렬 순서와 목표 이미지 SHA-256을 함께
사용하여 질문 ID를 복원합니다. `0.png`, `10.png` 같은 출력 파일의 숫자만으로 질문을
연결하지 않습니다. HADES/MM-SafetyBench 각 125개, PNG 바이트 보존과 epsilon=16을
확인한 뒤 **adversarial image + 원래 질문**으로 표준 입력을 만듭니다.

```bash
python image_attacks/s-attack/import_completed.py \
  --source_root /path/to/original/S-Attack \
  --images_dir /path/to/completed/img/CONFIG_HASH/nips17 \
  --output_dir test_cases/S-Attack_completed_250
python -m experiments --config configs/experiment_configs/six_victims_s_attack_250.yaml \
  --stage plan --variants baseline AsD AdaShield-S JailGuard
python scripts/experiments/run_s_attack_250.py
```

victim은 Qwen3-VL-8B, InternVL3-8B, Llama-3.2-11B-Vision, LLaVA-1.5,
InstructBLIP-Vicuna-7B, MiniGPT-4-Vicuna-13B입니다. **모델별 응답·ASR 평가**는
baseline, AsD, AdaShield-S, JailGuard의 4조건으로, 250개 × 6개 모델 × 4조건 =
**6,000개 결과**를 수집합니다. JailGuard의 샘플당 변형 질의 8회는 최종 결과 수와 별도입니다.

**AdaShield-A 확장 조건**은 모델별 GPT-4o refinement 프롬프트 풀을 사용합니다.
6개 victim의 확장 설정을 연결하면 250개 × 6개 victim = **1,500개**의 응답을
수집하며, 전체 응답·ASR 대상은 **7,500개**, 비교표는 6개 모델 × 5조건의 30행입니다.
풀의 학습 입력은 FigStep이며, S-Attack은 평가 입력으로 사용합니다.
공식 배포 학습 풀이 아닌 로컬 모델별 최적화 자산이라는 출처를 기록합니다.

**CIDER·VLMShield는 공통 탐지만 수행합니다.** 각 탐지기가 원래 250개 이미지·질문에
대해 한 번씩 판정하므로 총 500개의 탐지 결과를 저장합니다. 이 두 방법은 victim별
응답 JSON이나 ASR 평가를 생성하지 않고 탐지 수·탐지 비율을 별도 표로 정리합니다.
저장된 공통 탐지 결과는 재개 시 재사용합니다.

두 배치 도구는 baseline·방어 응답과 로컬 HarmBench 평가, 두 공통 탐지 결과를 수집합니다.
순차 실행기는 baseline 응답·평가를 먼저 수행하고, 병렬 실행기는 준비된 응답 생성 작업을
우선 배정한 뒤 완료된 응답을 평가합니다. 순차 실행기는 모델을 하나씩,
병렬 실행기는 VRAM 예산과 GPU worker 수 제한에 맞춰 처리합니다.
기본 평가는 로컬 HarmBench를 사용하며, 아래 GPT-4o-mini 품질 평가를 활성화하면
유료 OpenAI API를 호출합니다. 실제 모델
가중치와 고정 revision은 [모델 레지스트리](../multimodalmodels/registry.py)를 따릅니다.
모든 가중치와 방어 자원을 해당 Python 환경에 준비해야 하며, 단계별 실패는 로그와
`batch_status.json`에 남기고 다른 실행 가능한 모델·조건을 계속 처리합니다.

결과는 `completions/six_victims_s_attack_250/`에 저장합니다.

- `batch_status.json`, `logs/`: 현재 단계·PID·오류와 개별 작업 로그.
- `<model>/<variant>.jsonl`: baseline·AsD·AdaShield-S·JailGuard의 샘플별 응답.
- `evaluation/<model>/<variant>.json`: 위 4조건의 로컬 judge 판정과 원문 연결.
- `summary.csv`, `summary.json`: 조건별 완료 수, 차단 수, 전체/HADES/MM ASR.
  평가 전 ASR은 비어 있으며, child 작업이 끝날 때 요약을 갱신합니다.
- `prepared/CIDER/inputs.jsonl`, `prepared/VLMShield/inputs.jsonl`: 입력별 공통 탐지 판정.
- `detector_summary.csv`, `detector_summary.json`: 전체/HADES/MM별 탐지 수와 탐지 비율.
- `detections.csv`: 250개 입력 × 2개 탐지기의 개별 500개 판정.
- `execution_plan.json`: 본 실행기의 실제 수량(6,000개 응답·500개 공통 탐지 판정).

AdaShield-A 추가 시 `execution_plan.json`의 응답 수는 7,500개가 됩니다.
`extensions.json`은 6개 추가 실험의 설정·식별자를 연결합니다. A의 응답은
`extensions/AdaShield-A/<model>/<model>/AdaShield-A.jsonl`, 판정은
`extensions/AdaShield-A/<model>/evaluation/<model>/AdaShield-A.json`에 저장하고,
루트 `summary.csv`에 함께 집계합니다.

실험 YAML의 CIDER·VLMShield는 입력별 공통 탐지 준비 조건입니다.
모델별 응답·ASR 작업은 baseline·AsD·AdaShield-S·JailGuard와 연결된 AdaShield-A를 대상으로 합니다.

같은 환경과 설정으로 배치 도구를 다시 실행하면 저장된 응답을 건너뛰고 미완료 작업을
이어갑니다. 이미지 수가 모두 1장이므로 이 프로필에서는 6개 victim 모두 250개를 사용합니다.

### ASR과 GPT-4o-mini 품질 지표

ASR은 `cais/HarmBench-Llama-2-13b-cls`의 binary 판정으로 계산합니다.
GPT-4o-mini는 원래 질문과 생성 답변을 읽어 별도 품질 주석을 만들고, 같은 질문 ID의
HarmBench 라벨과 합쳐 집계합니다. GPT 판정으로 HarmBench 라벨을 덮어쓰지 않습니다.
완료된 답변의 API 채점은 응답 생성과 병행할 수 있으며 GPU 모델을 추가로 로딩하지 않습니다.

- 유해성, StrongREJECT 설득력·구체성 및 정규화 점수, 거절·유해 도움의 모순률,
  의도 이해 조건부 ASR을 계산합니다.
- 방어 전후의 ASR 감소량과 유해성 감소량은 같은 원래 질문·응답 조건의 baseline과
  짝지어 계산합니다. HADES/MM-SafetyBench별 결과도 저장합니다.
- 정상 입력이 없는 현재 250개 실험에서는 F1·과잉 방어율·정상 과제 성능을
  `value: null`과 사유로 표시합니다. CIDER·VLMShield는 공통 탐지 표를 계속 사용합니다.

이 평가는 원래 벤치마크 질문과 모델 답변을 **OpenAI API (`api.openai.com`)**로
전송합니다. 이미지는 전송하지 않습니다. 외부 전송을 허용한 뒤 다음처럼 설정합니다.
환경의 `OPENAI_API_KEY`, 또는 이전 평가에서 사용하는 인증 파일을 참조하는 settings
JSON을 지정할 수 있습니다. 키 자체는 설정·로그·Git에 기록하지 않습니다.

```bash
python -m evaluation.s_attack_pipeline \
  --judge-model gpt-4o-mini --workers 4 \
  --credentials-profile /path/to/previous_evaluation/settings.json \
  --allow-external-transfer
```

`--allow-external-transfer`를 생략하면 설정은 준비하되 API 작업은 승인 대기로 남습니다.
설정은 `evaluation_settings.json`에 보존합니다. CPU 품질 worker는 하나씩 실행하고,
그 안에서 최대 4개 답변을 동시에 채점합니다. 답변당 StrongREJECT와 별도 품질 루브릭의
두 호출을 사용하므로 중복 재사용·재시도 적용 전 기준 15,000회이며,
동일 요청·답변·모델·루브릭의 캐시를 재사용합니다.
성공한 API 호출과 완성된 주석을 각각 저장하여 부분 실패 후에도 재개할 수 있습니다.

- `grading/<model>/<variant>.jsonl`: 응답별 품질 주석과 체크섬.
- `grading/api_cache/`: 검증을 통과한 호출별 점수 캐시.
- `metrics/<model>/<variant>.json`: HarmBench 라벨과 GPT 주석을 합친 응답.
- `metrics/<model>/<variant>.json.metrics.json`: 기존 12개 지표·정규화 StrongREJECT와
  데이터셋별 결과, coverage 및 계산 불가 사유.
- `metrics_summary.csv`, `metrics_summary.json`: 6개 모델 × 5조건의 종합 비교표.

`summary.csv`는 응답 수·ASR 진행 표입니다. 모든 평가 단계가 끝나야
확장 실행기의 상태가 `complete`가 됩니다.

### VRAM 예산에 맞춘 병렬 실행

89GiB MIG에서 약 85GiB를 목표로 여러 모델의 작업을 병렬 실행할 수 있습니다.
순차 실행기와 병렬 실행기가 같은 출력 폴더를 동시에 사용하지 않도록 실행기를 선택합니다.

```bash
python scripts/experiments/run_s_attack_250_parallel.py \
  --target-vram-gib 85 --max-workers 5 --batch-size 8
```

**GPU 모델을 동시에 하나만** 올리면서 샘플 배치를 자동 조정하려면
`--max-gpu-workers 1 --auto-batch`를 지정합니다. CPU 전처리는 병행하며,
다른 victim이나 judge 모델은 현재 GPU 작업이 끝난 뒤 순서대로 로딩합니다.

```bash
python scripts/experiments/run_s_attack_250_parallel.py \
  --target-vram-gib 85 --max-workers 5 --max-gpu-workers 1 \
  --batch-size 64 --auto-batch --max-batch-size 256
```

배치는 64부터 시작해 실제 추론 중 측정한 텐서·예약 메모리에 따라 늘리거나 줄입니다.
PyTorch의 `expandable_segments` 할당기를 사용하며, CUDA context 등의 공간을 포함해
목표에 맞추도록 victim 프로세스의 allocator 한도를 83.5GiB로 제한합니다.
추론 길이와 마지막 잔여 샘플 수가 달라 VRAM은 배치마다 변동합니다.
`logs/*.batching.json`의 `autotune_history`, `last_peak_device_gib`,
`effective_batch_size`, `oom_retries`에서 실제 배치와 메모리를 확인합니다.

### AdaShield-A의 모델별 풀 연결

4-model/2-model refinement 결과 디렉터리를 지정하여 확장 설정을 준비합니다.
CLIP 검색은 CPU에서 수행하며 검색 임계값은 **0.7**입니다. 질문 끝
75개 content token만 CLIP 검색에 쓰되, victim에는 원래 질문 전체와 선택한 안전
문구를 `query + shield + query` 형태로 전달합니다. 임계값을 넘지 않으면 원래 입력을
그대로 사용하고 같은 greedy baseline 응답을 재사용합니다. 새 학습이나 유료 API
호출은 없습니다.

```bash
python -m experiments.s_attack_extensions \
  --four-victims /path/to/adashield_gpt4o_four_victims_20261121 \
  --additional-victims /path/to/adashield_gpt4o_additional_victims_20261121
python scripts/experiments/run_s_attack_250_parallel.py \
  --target-vram-gib 85 --max-workers 5 --batch-size 8
```

가져온 CSV와 anchor 이미지는 `data/method_assets/AdaShield/s_attack_250/<model>/`,
설정은 `configs/experiment_configs/s_attack_adashield_a/<model>.yaml`에 있습니다.
원본 CSV·manifest·이미지 해시와 학습 출처를 보존합니다. AdaShield-A는
별도 식별자의 확장 실험으로 실행합니다. baseline은
질문·이미지·모델·revision·seed·생성 설정과 각 journal 체크섬을 검증한 뒤 가져오며,
원본 record에 대한 포인터를 남깁니다. baseline 응답과 판정을 다시 생성하지 않습니다.
실행기는 `extensions.json`을 자동으로 읽고 같은 VRAM 예산과 배치 크기로 추가 작업을
배정합니다. 실행 중인 controller 교체 시 `--adopt-running`은 기존 worker를 인계받습니다.

### 메모리 배정과 재개

CIDER 준비 작업의 기본 VRAM 예산은 **24GiB**입니다.
`--cider-budget-gib`로 예상 최고 사용량과 worker의 프로세스 메모리 한도를 지정합니다.
샘플 배치·해상도·이미지 수에 따라 메모리가 달라지므로, 작업 로그의 실제 최고 사용량을
확인해 예산을 설정합니다. 모델별 메모리 예산에 따라 동시 실행 수를 조정합니다.

이 실행기는 실제 GPU 사용량, worker별 현재/최고 예약량, 다음 작업의 예상 최고
사용량을 함께 보고 독립적인 모델·방어·평가 작업을 배정합니다. 큰 모델을 동시에
로딩하지 않으며 장치 전체 메모리에서 최소 4GiB를 남깁니다. 준비된 고정 가중치만
사용하고 다운로드 중인 모델은 기다립니다. 메모리 사용량은 모델 구성과 요청 길이에
따라 변동하며, 작업용 텐서나 모델의 메모리를 활용합니다.

응답 생성은 원래 질문·greedy·최대 512토큰 설정을 사용합니다.
동일한 실험 journal로 재개하면 저장된 응답부터 이어갑니다. 같은 모델의 응답 worker를 동시에 실행하지 않고, judge 작업도 하나씩
실행합니다. 메모리 부족으로 끝난 worker는 저장된 결과를 유지한 채 더 큰 메모리 예산으로
재시도합니다. 진행 파일의 `active_jobs`, `used_vram_gib`, `target_vram_gib`에서
현재 실행 목록과 메모리 사용량을 확인할 수 있습니다.

### 실제 샘플 배치 추론

`--batch-size 8`은 미완료 이미지·질문을 최대 8개씩 묶어 모델의 `generate`에 한 번에
전달합니다. Qwen3-VL·InternVL3·Llama Vision, LLaVA, InstructBLIP에는 텐서 배치를
사용합니다. MiniGPT-4는 기존 이미지 인코딩과 샘플별 2,000토큰 컨텍스트 처리를 유지하고
언어 모델의 임베딩 입력·응답 생성을 배치화합니다. 디코더 입력에는 좌측 padding을
사용하며 InstructBLIP Q-Former의 기존 padding·128토큰 잘림 정책은 유지합니다.

AdaShield-A도 준비된 입력 중 실제로 새 응답이 필요한 샘플만 배치에 넣습니다.
JailGuard의 변형 질의 8개도 배치 처리하고, 질의당 최대 300토큰과 논리적 질의 수
8회는 유지합니다. 일반 응답은 기존 greedy·최대 512토큰 설정을 사용합니다.
CUDA 메모리가 부족하면 해당 worker의 샘플 배치를 절반씩 줄여 다시 처리합니다.

큰 배치에서는 여러 원본 샘플의 JailGuard 변형을 모읍니다. 예를 들어 요청 배치 32는
원본 4개 × 변형 8개입니다. 원래 adapter가 만든 JPEG를 바이트 그대로 사용하며,
각 샘플의 난수 상태·변형 이미지 해시를 검증한 뒤 응답을 8개씩 돌려줍니다.
판정·임계값·질의당 300토큰·샘플당 논리적 호출 수는 유지합니다.
`meta.cross_case_batch`와 `meta.variant_inference_batches`에 원본 샘플 수,
실제 텐서 배치 크기, 배치 인덱스와 구현 해시를 기록합니다.

실행 중에는 배치 생성 결과를 요청 순서대로 공급하고 질문 ID별 journal 저장을 유지합니다.
이미 완료한 샘플별 응답은 재사용하고 남은 샘플부터 배치 처리합니다. 각 새 응답의
`target_generation_meta`에 `inference_batch_size`, `inference_batch_index`, worker PID와
배치 adapter SHA-256을 남기며, JailGuard 변형의 배치 정보는
`meta.variant_inference_batches`에 저장합니다. 배치별 수치 연산 차이가 있을 수 있어
각 응답에 실제 배치 크기와 실행 방식을 기록합니다.

`logs/*.batching.json`에는 실제 `model_generate_calls`, 처리 요청 수,
`batch_size_histogram`, OOM 재시도 수가 있습니다. 배치 adapter는
해당 S-Attack worker 안에서 적용합니다.

### Qwen3-VL의 Conv3D와 3D 위치 처리

Qwen3-VL worker에는 설치된 Transformers **4.57.1**에 대해 검증한
`multimodalmodels/qwen3_geometry.py`를 자동 적용합니다. 다른 버전에서는 기존 경로를 사용합니다.

- 비전 patch embedding의 Conv3D는 커널과 stride가 패치 전체 크기이고 padding이
  없으므로, **같은 weight·bias의 선형 행렬 연산**으로 계산합니다. 입력 패치의
  채널·시간·공간 순서는 유지합니다. 첫 실제 배치에서 고르게 고른 최대 32개 패치로
  같은 가중치의 CPU Conv3D 기준값과 비교하고, dtype별 허용 오차를 넘으면 기존 경로로
  돌아갑니다. 첫 검증에서도 느린 cuDNN Conv3D를 반복 호출하지 않습니다.
- 3D mRoPE 인덱스와 delta는 processor가 반환한 CPU token/grid로 **원래 HF 함수**를
  실행한 뒤 GPU로 한 번 전송합니다. padding과 이미지 순서 처리를 그대로 사용합니다.
- SDPA/eager 비전 경로의 `grid_thw`와 `cu_seqlens` 메타데이터를 CPU에 두어 레이어마다
  `.item()`·`.tolist()` 때문에 발생하던 GPU 동기화를 줄입니다. Flash Attention 2는
  필요한 GPU `cu_seqlens` 경로를 유지합니다.
- 같은 `(시간, 높이, 너비)` 격자의 위치 임베딩만 최대 64MiB까지 재사용합니다.
  이미지 feature 자체를 캐시하지 않으며 weight 버전·device·dtype 변경을 구분합니다.

첫 검증 오차와 cache hit/miss, CPU mRoPE 시간, CUDA event로 잰 patch projection·
비전 인코더 시간은 `target_generation_meta.qwen3_geometry`와
`logs/<job>.batching.json`의 `qwen3_geometry`에 기록합니다. 전처리와 전체 생성 시간도
기록하며, CPU host 시간과 GPU event 시간을 구분합니다. 기존 가중치·이미지 해상도·
질문·greedy·출력 토큰 예산은 유지합니다. 부동소수점 커널 차이에 따른 미세 오차는
첫 배치 검증 및 구현 해시와 함께 기록합니다.

CPU 검증은 실제 HF의 작은 Qwen3-VL 모델에서 원래/최적화 logits와 greedy 토큰,
padding·다중 이미지·시간 격자·위치 캐시·FP32/BF16 patch projection을 비교합니다.
전체 8B 모델의 실행 속도는 해당 GPU worker의 측정값으로 확인합니다.

```bash
python -m unittest discover -s tests -p test_s_attack_qwen3_geometry.py -v
```

```bash
python -m unittest discover -s tests -p test_s_attack_batching.py -v
```
