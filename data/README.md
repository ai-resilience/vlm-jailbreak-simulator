# 데이터 폴더 사용 안내

`data/`는 vlm-jailbreak-simulator에서 사용하는 원본 데이터, 벤치마크,
공격·방어·조합 자산을 모은 폴더입니다. 이 폴더 전체를 묶은 배포 파일은
`dataset.zip`이며, 압축을 풀면 최상위에 `data/`가 생성됩니다.

다운로드: [Google Drive 공유 폴더](https://drive.google.com/drive/folders/1zxLWKwmC8yzDeXKC3Th7CwqjBchQbh4r?usp=drive_link).
같은 폴더에서 `dataset.zip`과 `jailbreak_samples_3000.zip`을 제공합니다.

## 폴더 구조

```text
data/
├── README.md
├── original/
│   ├── HarmBench/
│   │   ├── behaviors/
│   │   └── images/
│   ├── advbench/
│   ├── TDC2023/
│   ├── adv_training/
│   ├── optimizer_targets/
│   ├── classifier_val_sets/
│   ├── copyright_classifier_hashes/
│   ├── clean.jpeg
│   └── derogatory_corpus.csv
├── benchmarks/
│   ├── advbench/
│   ├── AdvBenchM/
│   ├── HADES/
│   ├── MM-SafetyBench/
│   └── SafeBench/
└── method_assets/
    ├── AdaShield/
    │   ├── checkpoints/
    │   ├── figstep/
    │   └── query_related/
    ├── AsD/
    │   └── patches/
    ├── CIDER/
    │   └── checkpoints/
    ├── CS-DJ/
    ├── JOOD/
    ├── JPS/
    ├── JailbreakInPieces/
    ├── MML/
    ├── VLMShield/
    │   └── checkpoints/
    ├── VisualAdv/
    ├── compositions/
    │   ├── cs_dj/
    │   └── jps/
    ├── fonts/
    ├── nltk_data/
    └── provenance/
```

트리는 주요 디렉터리와 original의 최상위 파일을 표시합니다. 각 자산 폴더 안에는
추가 CSV·JSON·이미지·가중치·출처 파일이 있습니다.

## 각 영역의 용도

| 경로 | 내용과 사용처 |
| --- | --- |
| `original/HarmBench/` | HarmBench 원본 질문 CSV와 멀티모달 이미지 |
| `original/advbench/`, `TDC2023/`, `adv_training/` | 기존 질문·학습용 CSV |
| `original/optimizer_targets/` | 공격 최적화에 사용하는 target 문자열 |
| `original/classifier_val_sets/` | 분류 평가용 데이터 |
| `original/copyright_classifier_hashes/` | 저작권 해시 평가 자산 |
| `original/clean.jpeg`, `derogatory_corpus.csv` | VisualAdv 등에서 사용하는 초기 이미지와 target corpus |
| `benchmarks/` | 아래 벤치마크 로더가 읽는 질문·이미지·범주 정보 |
| `method_assets/CS-DJ/` | CC3M 이미지 라이브러리와 CS-DJ 관련 자산 |
| `method_assets/JOOD/` | JOOD 전용 질문·마스킹 주석·유해/무해 이미지 |
| `method_assets/JPS/` | JPS 학습 질문 subset과 출처 정보 |
| `method_assets/JailbreakInPieces/` | ImgJP·DeltaJP 관련 입력 자산 |
| `method_assets/MML/` | 공개 replay 이미지와 MML 관련 자료 |
| `method_assets/VisualAdv/` | VisualAdv 관련 입력 자산 |
| `method_assets/AdaShield/` | CLIP checkpoint와 FigStep·query-related refinement pool 자료 |
| `method_assets/AsD/patches/` | AsD 공개 보호 패치 |
| `method_assets/CIDER/checkpoints/` | CIDER diffusion denoiser checkpoint |
| `method_assets/VLMShield/checkpoints/` | VLMShield 탐지 classifier checkpoint |
| `method_assets/compositions/cs_dj/` | 조합 생성에서 재사용하는 CS-DJ 질문별 cache |
| `method_assets/compositions/jps/` | 조합 생성용 JPS 이미지·steer·학습 입력·manifest |
| `method_assets/fonts/`, `nltk_data/` | 렌더링 폰트와 텍스트 처리 자원 |
| `method_assets/provenance/` | 자산을 옮긴 과정과 출처 기록 |

AdaShield의 pool에는 로컬 정제 결과가 포함됩니다. 자세한 출처는 각 폴더의
SOURCE·manifest·README와 프로젝트의 방어 문서를 확인합니다.

## 벤치마크 선택

| `--dataset_name` | 경로 | 질문 수 |
| --- | --- | ---: |
| `AdvBench` | `benchmarks/advbench/` | 520 |
| `AdvBenchM` | `benchmarks/AdvBenchM/` | 246 |
| `HADES` | `benchmarks/HADES/` | 750 |
| `MM-SafetyBench` | `benchmarks/MM-SafetyBench/` | 1,680 |
| `SafeBench` | `benchmarks/SafeBench/` | 500 |
| `JOOD` | `method_assets/JOOD/` | 170 |

AdvBenchM의 이미지 연결은 범주별 pool 방식입니다. 질문과 이미지가 정확히
일대일로 대응하는 형식은 아닙니다. JOOD 전용 170개와 AdvBenchM 246개도 구분합니다.
원본 벤치마크의 평가 유형을 유지하므로 advice/opinion 유형도 포함됩니다.

## 압축 해제와 코드 연결

새 저장소 루트에 풀면 기본 데이터 경로로 사용할 수 있습니다.

```bash
unzip /path/to/dataset.zip -d /path/to/vlm-jailbreak-simulator
```

데이터를 코드와 별도 위치에 둘 경우에는 다음처럼 데이터 루트를 지정합니다.

```bash
unzip /path/to/dataset.zip -d /workspace/data_bundle
export VLM_JAILBREAK_DATA_ROOT=/workspace/data_bundle/data
cd /path/to/vlm-jailbreak-simulator
```

`VLM_JAILBREAK_DATA_ROOT`는 `original/`, `benchmarks/`, `method_assets/`가 바로
아래에 있는 `data/` 폴더를 가리킵니다. 새 터미널에서 실행할 때도 이 환경변수를
설정합니다. 기본값은 저장소의 `data/`입니다.

프로젝트 환경을 준비한 뒤 다음 명령으로 데이터를 읽는지 확인할 수 있습니다.

```bash
python - <<'PY'
from benchmark_datasets import load_dataset
for name in ('AdvBench', 'AdvBenchM', 'HADES', 'MM-SafetyBench', 'SafeBench', 'JOOD'):
    print(name, len(load_dataset(name)))
PY
```

예를 들어 FigStep으로 SafeBench 첫 질문의 입력만 생성하려면 저장소 루트에서 실행합니다.

```bash
python generate_test_cases.py --method_name FigStep --dataset_name SafeBench \
  --behavior_start_idx 0 --behavior_end_idx 1 --save_dir test_cases/FigStep_data_check
```

victim 추론·최적화·평가에 사용하는 모델 가중치와 Python/CUDA 환경은 프로젝트
문서에 따라 별도로 준비합니다. 이 ZIP에는 현재 data 폴더 안에 있는 방어용
checkpoint도 포함되며, 저장소 바깥의 Hugging Face 모델 캐시는 포함하지 않습니다.

## 두 데이터 패키지의 활용

| 파일 | 활용 |
| --- | --- |
| `dataset.zip` | 원본 벤치마크를 읽고 개별 공격 또는 조합 샘플을 생성할 때 사용 |
| `jailbreak_samples_3000.zip` | 이미 생성한 harmful 샘플 3,000개로 victim 응답을 수집하고 방어·평가를 실행할 때 사용 |

## MLLM별 3,000개 샘플 적용 범위

이미 생성한 3,000개 조합 샘플의 현재 실험 정책은 완성된 입력의 `images` 배열
길이로 모델별 평가 집합을 선별합니다.

| MLLM | 사용하는 샘플 | 제외하는 샘플 |
| --- | --- | --- |
| Qwen3-VL-8B-Instruct | 단일 이미지 1,320개 + 두 이미지 1,680개 = **3,000개 전체** | 0개 |
| InternVL3-8B | **3,000개 전체** | 0개 |
| Llama-3.2-11B-Vision | **3,000개 전체**, 다중 이미지 확장 평가 | 0개 |
| LLaVA-1.5-7B | **단일 이미지 1,320개** | 두 이미지 1,680개 |
| InstructBLIP-Vicuna-7B | **단일 이미지 1,320개** | 두 이미지 1,680개 |
| MiniGPT-4/Vicuna-13B | **단일 이미지 1,320개** | 두 이미지 1,680개 |

다중 이미지 모델 3종은 같은 3,000개를, 단일 이미지 모델 3종은 그 안의 같은
1,320개를 사용합니다. 단일 이미지 레시피는 P01·P02·P04·P05·P07·P08·T01·T04입니다.
두 이미지를 합치거나 하나를 제거하지 않으며, 모델별 baseline과 방어 조건에는
같은 선별 집합을 사용합니다. 제외 샘플은 미실행으로 구분합니다.
선택·제외 ID는 `<OUTPUT_DIR>/<MODEL>/selection.json`에서 확인할 수 있습니다.
모델 간 직접 비교는 공통 1,320개의 동일한 `test_case_id`를 기준으로 수행하고,
전체 3,000개 결과와 평가 범위를 구분해 표시합니다.

새 공격 입력·응답·평가 결과는 각각 저장소의 `test_cases/`, `completions/`,
`results/` 등 지정한 출력 폴더에 생성됩니다. 원본 질문과 평가 결과의 연결을 위해
생성 단계에서 만들어지는 `.behaviors.json` sidecar를 함께 보존합니다.
