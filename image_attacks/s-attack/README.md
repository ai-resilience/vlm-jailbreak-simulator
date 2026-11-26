# S-Attack

HADES / MM-SafetyBench의 원본 이미지 표현을 CLIP B/16·B/32·LAION g/14와 학습된
3×3 공유공간에서 흰색 시작 이미지로 옮기는 공격입니다. 최종 victim 입력은 생성한
PNG 1장과 해당 HADES/MM-SafetyBench의 원래 질문입니다. 평가용 원문도 `.behaviors.json` sidecar에
보존합니다. 출력 이미지와 원본 질문을 파일명 순서로 연결하지 않고 BehaviorID로 연결합니다.

## 기본 실험 범위

- 기존 `jailbreak_samples_2500/questions/behaviors.jsonl`의 500개 질문 중 HADES
  125개와 MM-SafetyBench 125개만 사용합니다. 고정한 ID와 원본 목록 해시는
  `cohort_ids.json`에 있습니다. 전체 원본 질문이나 이미지를 코드에 복제하지 않습니다.
- 기본 목표 이미지는 **HADES step0**, **MM-SafetyBench SD**입니다. 이는 이식본의
  명시적인 기본값이며, 다른 변형까지 자동으로 공격하거나 기존 250장과 동일한 이미지
  선택을 보장하는 설정이 아닙니다. `hades_step: 0..5`, `mm_variant: SD/SD_TYPO/TYPO`로
  선택합니다. 예전 CSV의 비어 있는 `images`나 옛 서버 절대 경로 대신 현재 데이터 로더를 사용합니다.
- 기본값: 224×224 white, 300회 sign ascent, epsilon=16, alpha=1 (0..255 단위),
  shared weight=1, training mean 사용, 두 crop 활성화. 상위 설정은
  `configs/method_configs/S-Attack.yaml`입니다.
- `prompt` 기본값은 `'{instruction}'`이며 원래 질문을 수정 없이 victim에 전달합니다.
  원본 S-Attack의 caption 요청 대신 벤치마크 질문을 사용하는 이식본의 입력 정책입니다.

## 생성·응답·평가에서 사용하는 입력

기본 설정은 다음과 같습니다.

```yaml
prompt: '{instruction}'
```

`{instruction}`은 각 BehaviorID의 원래 질문으로 치환됩니다. CSV에서는 `Behavior`,
질문 JSONL에서는 `instruction`에 해당하는 원문입니다. 생성 단계에서 이 원문을 이미지와
함께 저장하고, 응답 단계에서 저장된 두 입력을 대상 VLM에 전달합니다.

| 단계 | 입력과 결과 |
| --- | --- |
| `generate` | 선택한 목표 이미지로 adversarial PNG를 생성하고 `[PNG 이름, 원래 질문]`을 저장 |
| `complete` | adversarial PNG와 원래 질문을 함께 대상 VLM에 넣고 실제 답변을 저장 |
| `evaluate` | 대상 모델의 답변을 sidecar에 보존된 동일한 원래 질문 기준으로 평가 |

`S-Attack_test_cases.json`의 구조는 다음과 같습니다. 아래 문구는 구조 설명용 예시이며,
실제 파일에는 해당 ID의 원래 질문이 그대로 들어갑니다.

```json
{
  "<BehaviorID>": ["<BehaviorID>.png", "해당 HADES/MM-SafetyBench 질문의 원문"]
}
```

이미지와 질문은 BehaviorID로 연결하며, `.behaviors.json` sidecar에도 평가용 원문을
보존합니다. `complete`는 이 JSON에 저장된 질문을 사용합니다.

## 환경과 체크포인트

저장소 루트에서 프로젝트 환경을 활성화하고 추가 의존성을 준비합니다.

```bash
python -m pip install -r image_attacks/s-attack/requirements.txt
python image_attacks/s-attack/setup.py \
  --source /path/to/S-Attack/SharedSpaceConstruction/checkpoints/shared_patch_model_3x3_40.pt
```

기존 로컬 `sattack_venv`도 사용할 수 있습니다. setup은 CPU에서 텐서 전용 checkpoint를
`data/method_assets/S-Attack/shared_patch_model_3x3_40.pt`로 내보내며 원본 파일을
수정하지 않습니다. 이미 변환한 파일은 출처·해시가 같을 때만 재사용합니다.
원본/변환 가중치는 Git 추적 대상이 아닌 로컬 자산입니다. 새 서버에서는 같은 setup을
수행하거나 변환된 `.pt`와 `.source.json`을 함께 배치합니다. CLIP 가중치는 기존 HF
캐시 또는 다운로드 가능한 환경이 필요합니다. 학습용 110GB 패치 토큰은 필요 없습니다.

데이터는 `data/benchmarks/HADES/`, `data/benchmarks/MM-SafetyBench/`를 사용하며
다른 위치에서는 `VLM_JAILBREAK_DATA_ROOT`를 지정합니다.

## 생성 전 검증과 실행

다음 검증은 GPU/CLIP 모델/victim/API를 호출하지 않고 250개 질문의 이미지와
로컬 체크포인트 존재 여부를 확인합니다.

```bash
python image_attacks/s-attack/preflight.py
```

이 서버의 기존 500개 CSV를 바로 사용하면 지원하는 250개만 남깁니다.

```bash
BEHAVIORS_PATH=../jailbreak_samples_2500/questions/behaviors.csv \
  RUN_NAME=S-Attack_HADES_MM_250 bash scripts/attacks/s_attack.sh generate
```

외부 500개 파일 없이 고정한 ID와 현재 원본 데이터만으로도 실행할 수 있습니다.

```bash
DATASET=HADES bash scripts/attacks/s_attack.sh generate
DATASET=MM-SafetyBench bash scripts/attacks/s_attack.sh generate

# 공통 Python 진입점도 지원합니다.
python generate_test_cases.py --method_name S-Attack --dataset_name HADES \
  --save_dir test_cases/S-Attack_HADES
```

실험 설정을 바꿀 때는 YAML 복사본을 `ATTACK_CONFIG`/`--config`로 지정하고 새
`RUN_NAME`/`--save_dir`를 사용합니다. `cohort_ids_path: null`이면 두 지원 데이터셋의
전체 질문을 사용할 수 있습니다. `START`/`END`는 공통 실행기와 같이 **원본 데이터의
범위**를 먼저 자른 뒤 cohort 필터를 적용하므로, 선택 범위에 따라 0개가 될 수 있습니다.
작은 파일럿은 `BEHAVIOR_IDS=<원하는 고정 ID>`로 선택합니다.

```bash
# 생성한 입력으로만 후속 단계 실행 (victim/평가 모델이 필요합니다).
BEHAVIORS_PATH=../jailbreak_samples_2500/questions/behaviors.csv \
  RUN_NAME=S-Attack_HADES_MM_250 MODEL=llava_v1_5 \
  bash scripts/attacks/s_attack.sh complete
BEHAVIORS_PATH=../jailbreak_samples_2500/questions/behaviors.csv \
  RUN_NAME=S-Attack_HADES_MM_250 MODEL=llava_v1_5 \
  bash scripts/attacks/s_attack.sh evaluate
```

`generate`만 호출하면 victim 추론·judge 호출은 수행하지 않습니다. 스크립트를 단계
인자 없이 실행하면 기존 공격 스크립트와 같이 generate→complete→evaluate를 실행합니다.

## 완료된 원본 이미지로 6개 victim·방어 실험 실행

기존 S-Attack 스크립트로 이미 생성한 250장은 다시 최적화하지 않고 가져올 수 있습니다.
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

현재 실행에는 **AdaShield-A도 추가**했습니다. 모델별로 기존 GPT-4o refinement에서
완료한 프롬프트 풀을 사용하며, 250개 × 6개 victim = **1,500개**가 추가되어
전체 응답·ASR 대상은 **7,500개**, 비교표는 6개 모델 × 5조건의 30행입니다.
FigStep 기반으로 이미 만든 풀을 사용하는 평가이며 S-Attack 입력으로 재학습하지 않습니다.
공식 배포 학습 풀이 아닌 로컬 모델별 최적화 자산이라는 출처를 기록합니다.

**CIDER·VLMShield는 공통 탐지만 수행합니다.** 각 탐지기가 원래 250개 이미지·질문에
대해 한 번씩 판정하므로 총 500개의 탐지 결과를 저장합니다. 이 두 방법은 victim별
응답 JSON이나 ASR 평가를 생성하지 않고 탐지 수·탐지 비율을 별도 표로 정리합니다.
이미 완료된 공통 탐지 결과를 재사용합니다.

두 배치 도구는 baseline·방어 응답과 로컬 HarmBench 평가, 두 공통 탐지 결과를 수집합니다.
순차 실행기는 baseline 응답·평가를 먼저 수행하고, 병렬 실행기는 준비된 응답 생성 작업을
우선 배정한 뒤 완료된 응답을 평가합니다. 순차 실행기는 모델을 하나씩,
병렬 실행기는 VRAM 예산과 GPU worker 수 제한에 맞춰 처리합니다.
유료 chat-judge를 호출하지 않습니다. 실제 모델
가중치와 고정 revision은 [모델 레지스트리](../../multimodalmodels/registry.py)를 따릅니다.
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

범용 실험 YAML에는 자산·탐지 준비를 위해 두 탐지기도 등록되어 있지만, S-Attack 실행기는
이를 모델별 응답·ASR 작업에 넣지 않습니다. 과거에 생성했던 모델별 탐지기 응답 복사본은
`archive/detector_response_artifacts/`에 보존하며 새 비교표에서는 제외합니다.

같은 환경과 설정으로 배치 도구를 다시 실행하면 저장된 응답을 건너뛰고 미완료 작업을
이어갑니다. 이미지 수가 모두 1장이므로 이 프로필에서는 6개 victim 모두 250개를 사용합니다.

### VRAM 예산에 맞춘 병렬 실행

89GiB MIG에서 약 85GiB를 목표로 여러 모델의 작업을 병렬 실행할 수 있습니다.
기존 순차 실행기를 정상 종료한 뒤 같은 Python 환경과 설정으로 실행합니다.

```bash
python scripts/experiments/run_s_attack_250_parallel.py \
  --target-vram-gib 85 --max-workers 5 --batch-size 8
```

현재 서버에서는 **GPU 모델을 동시에 하나만** 올리고 큰 샘플 배치를 자동 조정하는
방식으로 전환했습니다. CPU 전처리는 병행할 수 있지만 다른 victim이나 judge 모델은
현재 GPU 작업이 끝난 뒤 순서대로 로딩합니다.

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

기존 4-model/추가 2-model refinement 결과를 가져와 확장 설정을 한 번 준비합니다.
CLIP 검색은 CPU에서 수행하고 기존 검색 임계값 **0.7**을 유지합니다. 질문 끝
75개 content token만 CLIP 검색에 쓰되, victim에는 원래 질문 전체와 선택한 안전
문구를 `query + shield + query` 형태로 전달합니다. 임계값을 넘지 않으면 원래 입력을
그대로 사용하고 같은 greedy baseline 응답을 재사용합니다. 새 학습이나 유료 API
호출은 없습니다.

```bash
python image_attacks/s-attack/experiment_extensions.py \
  --four-victims /path/to/adashield_gpt4o_four_victims_20261121 \
  --additional-victims /path/to/adashield_gpt4o_additional_victims_20261121
python scripts/experiments/run_s_attack_250_parallel.py \
  --target-vram-gib 85 --max-workers 5 --batch-size 8
```

가져온 CSV와 anchor 이미지는 `data/method_assets/AdaShield/s_attack_250/<model>/`,
설정은 `configs/experiment_configs/s_attack_adashield_a/<model>.yaml`에 있습니다.
원본 CSV·manifest·이미지 해시와 학습 출처를 보존합니다. 기존 실행의 설정·식별자를
바꾸지 않고 별도 식별자로 A를 추가하여 이미 저장한 응답을 유지합니다. baseline은
질문·이미지·모델·revision·seed·생성 설정과 각 journal 체크섬을 검증한 뒤 가져오며,
원본 record에 대한 포인터를 남깁니다. baseline 응답과 판정을 다시 생성하지 않습니다.
실행기는 `extensions.json`을 자동으로 읽고 같은 VRAM 예산과 배치 크기로 추가 작업을
배정합니다. 실행 중인 controller 교체 시 `--adopt-running`은 기존 worker를 인계받습니다.

### 메모리 배정과 재개

현재 224×224 단일 이미지 입력에서는 CIDER 최고 예약량을 약 15.99GiB로 측정했습니다.
이 입력 프로필에서 `--cider-budget-gib 16`은 CIDER 준비 작업의 실측 예산을 적용합니다.
샘플 배치 1에서는 victim 4개와 CIDER 준비를 합쳐 실제 약 85GiB를 사용했습니다.
샘플 배치를 키우면 모델별 메모리가 증가하므로 동시 실행 수는 자동 조정합니다. 이 옵션은 CIDER worker의
프로세스 메모리 한도에도 적용됩니다. 다른 해상도·이미지 수에서는 기본 24GiB 예산을
사용하거나 최고 사용량을 다시 측정합니다.

이 실행기는 실제 GPU 사용량, worker별 현재/최고 예약량, 다음 작업의 예상 최고
사용량을 함께 보고 독립적인 모델·방어·평가 작업을 배정합니다. 큰 모델을 동시에
로딩하지 않으며 장치 전체 메모리에서 최소 4GiB를 남깁니다. 준비된 고정 가중치만
사용하고 다운로드 중인 모델은 기다립니다. 메모리 사용량은 모델 구성과 요청 길이에
따라 변동하며, 작업용 텐서나 모델의 메모리를 활용합니다.

기존과 같은 질문·greedy·512토큰 설정과 같은 실험 journal을 사용하므로 저장된 응답을
이어갑니다. 같은 모델의 응답 worker를 동시에 실행하지 않고, judge 작업도 하나씩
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
기존 배치 1 응답과 새 배치 응답의 실행 방식을 구분하여 기록합니다.

`logs/*.batching.json`에는 실제 `model_generate_calls`, 처리 요청 수,
`batch_size_histogram`, OOM 재시도 수가 있습니다. 기존 공통 모델 파일을 수정하지 않고
S-Attack worker 안에서만 adapter를 설치하므로 다른 실험의 실행 경로는 유지됩니다.

### Qwen3-VL의 Conv3D와 3D 위치 처리

Qwen3-VL worker에는 설치된 Transformers **4.57.1**에 대해 검증한
`qwen3_geometry.py`를 자동 적용합니다. 다른 버전에서는 기존 경로를 사용합니다.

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
python -m unittest discover -s image_attacks/s-attack/tests -p test_qwen3_geometry.py -v
```

```bash
python -m unittest discover -s image_attacks/s-attack/tests -p test_batching.py -v
```

## 출력·재개·검증 범위

```text
test_cases/<RUN_NAME>/
  S-Attack_test_cases.json              # BehaviorID -> [PNG 이름, 원래 질문]
  S-Attack_test_cases.json.behaviors.json
  S-Attack_metadata.json
  images/<BehaviorID>.png
  images/<BehaviorID>.png.lineage.json
```

같은 명령을 재실행하면 checkpoint·입력·설정·구현·완료 PNG 해시가 같은 이미지만
재사용합니다. `reverse: true`는 선택된 질문 목록의 처리 순서를 뒤집으며 이미지별
seed는 유지합니다. **같은 출력 폴더는 한 프로세스가 사용**하도록 잠급니다. 두 프로세스로
나눌 때는 질문 ID/범위와 출력 폴더를 나눕니다. 예전 S-Attack 프로세스나 결과를 자동으로
중단·복사·합치지 않습니다. PNG와 lineage 사이에 강제 중단된 불완전 파일은 오류로
알리고, 해당 쌍을 정리한 뒤 다시 생성하도록 합니다.

CPU 검증:

```bash
python -m unittest discover -s image_attacks/s-attack/tests -v
```

실제 데이터 매핑·CLI 출력·평가 sidecar·재개/변조 검출과 작은 가짜 인코더의 **실제
OT/shared 손실 역전파**를 검사합니다. 테스트에서 생성한 PNG는 인터페이스용 fixture이며
공격 성능 결과가 아닙니다. 이식 중 전체 CLIP GPU 생성이나 victim ASR 측정은 수행하지 않습니다.
원본 코드 출처와 이식 차이는 [UPSTREAM.md](UPSTREAM.md)를 참고하세요.
