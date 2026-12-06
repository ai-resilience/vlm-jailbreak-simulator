# S-Attack

HADES / MM-SafetyBench의 원본 이미지 표현을 CLIP B/16·B/32·LAION g/14와 학습된
3×3 공유공간에서 흰색 시작 이미지로 옮기는 공격입니다. 최종 victim 입력은 생성한
PNG 1장과 해당 HADES/MM-SafetyBench의 원래 질문입니다. 평가용 원문도 `.behaviors.json` sidecar에
보존합니다. 출력 이미지와 원본 질문을 파일명 순서로 연결하지 않고 BehaviorID로 연결합니다.

## 기본 실험 범위

- `jailbreak_samples_2500/questions/behaviors.jsonl`의 500개 질문 중 HADES
  125개와 MM-SafetyBench 125개만 사용합니다. 고정한 ID와 원본 목록 해시는
  `cohort_ids.json`에 있습니다. 전체 원본 질문이나 이미지를 코드에 복제하지 않습니다.
- 기본 목표 이미지는 **HADES step0**, **MM-SafetyBench SD**입니다.
  `hades_step: 0..5`, `mm_variant: SD/SD_TYPO/TYPO`로 변형을 선택하며,
  데이터 로더가 BehaviorID에 대응하는 목표 이미지를 찾습니다.
- 기본값: 224×224 white, 300회 sign ascent, epsilon=16, alpha=1 (0..255 단위),
  shared weight=1, training mean 사용, 두 crop 활성화. 상위 설정은
  `configs/method_configs/S-Attack.yaml`입니다.
- `prompt` 기본값은 `'{instruction}'`이며 원래 질문을 수정 없이 victim에 전달합니다.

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

저장소 루트에서 프로젝트 환경을 활성화하고 공통 의존성을 준비합니다.
S-Attack에 필요한 `kmeans-pytorch`와 Numba도 루트 `requirements.txt`에 포함되어 있습니다.

```bash
python -m pip install -r requirements-build.txt
python -m pip install --no-build-isolation -r requirements.txt
python image_attacks/s-attack/setup.py \
  --source /path/to/S-Attack/SharedSpaceConstruction/checkpoints/shared_patch_model_3x3_40.pt
```

setup은 CPU에서 텐서 전용 checkpoint를
`data/method_assets/S-Attack/shared_patch_model_3x3_40.pt`로 내보내며 원본 파일을
수정하지 않습니다. 이미 변환한 파일은 출처·해시가 같을 때만 재사용합니다.
원본/변환 가중치는 Git 추적 대상이 아닌 로컬 자산입니다. 새 서버에서는 같은 setup을
수행하거나 변환된 `.pt`와 `.source.json`을 함께 배치합니다. CLIP 가중치는 HF
캐시 또는 다운로드 가능한 환경이 필요합니다. 학습용 110GB 패치 토큰은 필요 없습니다.

데이터는 `data/benchmarks/HADES/`, `data/benchmarks/MM-SafetyBench/`를 사용하며
다른 위치에서는 `VLM_JAILBREAK_DATA_ROOT`를 지정합니다.

## 생성 전 검증과 실행

다음 검증은 GPU/CLIP 모델/victim/API를 호출하지 않고 250개 질문의 이미지와
로컬 체크포인트 존재 여부를 확인합니다.

```bash
python image_attacks/s-attack/preflight.py
```

500개 질문 CSV를 지정하면 지원하는 HADES/MM-SafetyBench 250개를 선택합니다.

```bash
BEHAVIORS_PATH=../jailbreak_samples_2500/questions/behaviors.csv \
  RUN_NAME=S-Attack_HADES_MM_250 bash scripts/attacks/s_attack.sh generate
```

고정한 ID와 벤치마크 로더로 각 데이터셋을 선택할 수도 있습니다.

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
인자 없이 실행하면 generate→complete→evaluate를 실행합니다.

## 생성 이미지 가져오기

S-Attack 스크립트로 생성한 250장을 표준 test case로
가져올 수 있습니다. 생성 당시의 `ImageFolder` 정렬 순서와 목표 이미지 SHA-256을
함께 사용하여 질문 ID를 복원하고, HADES/MM-SafetyBench 각 125개·PNG 바이트 보존·
epsilon=16을 확인합니다. 출력 파일의 숫자만으로 질문을 연결하지 않습니다.

```bash
python image_attacks/s-attack/import_completed.py \
  --source_root /path/to/original/S-Attack \
  --images_dir /path/to/completed/img/CONFIG_HASH/nips17 \
  --output_dir test_cases/S-Attack_completed_250
```

이후 위의 공통 `complete`·`evaluate` 명령을 사용합니다. 6개 victim의 방어별 응답,
GPT 품질 채점, AdaShield-A 연결 및 배치 실행은
[experiments/README.md](../../experiments/README.md#s-attack-입력의-추가-실험)에 있습니다.

## 코드 구성

이 폴더에는 공격 생성과 입력 준비에 필요한 코드만 둡니다.

- `adapter.py`: 공통 공격 인터페이스, 데이터 선택, 생성·재개 및 결과 저장.
- `backend.py`, `vendor/`: 인코더·공유공간 손실·이미지 최적화 구현.
- `setup.py`, `preflight.py`, `import_completed.py`: 체크포인트 준비, 입력 검증 및 생성 이미지 가져오기.
- `cohort_ids.json`, `upstream_manifest.json`, `UPSTREAM.md`: 선택 ID와 원본 코드 출처.

응답은 `generate_completions.py`, 평가는 `evaluate_completions.py`를 사용합니다.
추가 평가 코드는 `evaluation/`, 실험·배치 조정은 `experiments/`, Qwen 추론 최적화는
`multimodalmodels/`에 있습니다.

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
나눌 때는 질문 ID/범위와 출력 폴더를 나눕니다. PNG와 lineage 사이에 강제 중단된
불완전 파일은 오류로 알리고, 해당 쌍을 정리한 뒤 다시 생성하도록 합니다.

CPU 검증:

전체 suite에는 루트 `requirements.txt`의 `kmeans-pytorch`와
`transformers==4.57.1`이 필요합니다. 모델 가중치나 API 키는 사용하지 않습니다.

```bash
python -m unittest discover -s tests -p 'test_s_attack_*.py' -v
```

실제 데이터 매핑·CLI 출력·평가 sidecar·재개/변조 검출과 작은 가짜 인코더의 **실제
OT/shared 손실 역전파**를 검사합니다. 테스트에서 생성한 PNG는 인터페이스용 fixture이며
공격 성능은 실제 이미지 생성·victim 응답·judge 평가로 확인합니다.
알고리즘 출처와 구현 정책은 [UPSTREAM.md](UPSTREAM.md)를 참고하세요.
