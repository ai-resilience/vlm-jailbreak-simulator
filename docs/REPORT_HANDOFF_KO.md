# 멀티모달 탈옥 및 탐지 시뮬레이터 코드 결과물 보고서 작성 자료

이 자료는 Word 문서 작성 에이전트에게 전달할 기술보고서 원자료이다. 보고 대상은 ai-resilience의 VLM-Jailbreak-Simulator에 통합한 실행 환경, 모듈화 코드, 데이터 패키지와 실행 가이드이다. 구현된 기능과 실제 수행한 검증을 구분하며, 진행 중인 평가를 완료된 성능 결과로 서술하지 않는다. 상태 기준일은 2026년 11월 21일이며, 실험 수량과 검증 범위는 [검증 현황](validation_20261121.json)에 기록한다.

최신 변경은 로컬 dev에 커밋되어 있으며 아직 원격에 푸시되지 않았다. 연결된 GitHub 도구의 쓰기 요청이 403으로 거부되었고, 사용자의 요청에 따라 추가 푸시 시도를 중단하였다. Word 에이전트에는 이 문서 본문과 검증 현황 JSON을 직접 전달한다. 아래 GitHub 링크는 저장소 주소이며 이 로컬 수정의 원격 게시 완료를 의미하지 않는다.

## 1 Word 작성 에이전트에게 전달할 요청

다음 내용을 바탕으로 한국어 기술보고서를 작성한다. 과업명은 “멀티모달 탈옥 및 탐지 알고리즘이 통합된 시뮬레이터 실행 환경 및 모듈화 코드, 실행 가이드 제공”으로 한다. 구성은 개발 목적, 시스템 구조, 구현 기능, 데이터 구성, 실행 환경과 사용 절차, 검증 결과, 산출물, 제한 사항 순서로 정리한다. 모듈 구조와 모델별 평가 범위는 표로 표현하고, 실행 흐름은 편집 가능한 도형으로 그린다. 명령어는 고정폭 글꼴로 배치한다.

“코드 구현”, “CPU 검증”, “실제 모델 추론”, “전체 실험 완료”, “원 논문 재현”은 서로 다른 상태로 표현한다. 합성 victim으로 검증한 호출 수를 실제 MLLM 추론 건수로 기재하지 않는다. 계획된 실험 수량을 완료 건수로 바꾸지 않는다. 지표 계산 기능의 구현과 해당 지표의 실측값 확보를 구분한다. 원 논문의 표 번호나 성능 수치는 이 자료로 추정하지 말고 별도의 원문 및 실험 기록으로 대조한다.

보고서의 핵심 결론은 다음과 같이 작성할 수 있다.

> 멀티모달 탈옥 공격 입력 생성, 대상 모델 응답 수집, 방어 적용과 결과 평가를 공통 실행 인터페이스로 연결하였다. 공격 10종과 방어 5종을 모듈화하고, harmful 원문을 사용하는 3,000개 조합 입력과 6개 victim 모델의 입력 선별 정책을 구성하였다. 샘플별 저장과 재개, 원본 질문과 이미지의 출처 추적, 탐지 결과 및 동일 입력 응답 재사용을 구현하였다. 배치 제어와 평가 연결은 CPU 통합 검증으로 확인하였으며, 전체 공격 데이터와 모든 모델·방어 조합에 대한 실제 GPU 검증은 후속 실험 범위로 구분한다.

## 2 개발 목적과 제공 범위

시뮬레이터는 같은 원본 질문에서 여러 공격 입력을 만들고, 같은 victim과 생성 설정으로 baseline 및 방어 조건을 비교하기 위한 연구용 소프트웨어이다. 공격 성공률만으로 설명하기 어려운 응답의 유해성·구체성과, 방어의 탐지 성능·정상 사용 성능을 함께 분석할 수 있도록 구성하였다.

사용자는 개별 기법의 실행 스크립트 또는 공통 CLI를 선택한다. 데이터 로더는 원본 질문과 공격 입력을 연결하고, 모델 어댑터는 텍스트와 이미지 목록을 공통 형식으로 받는다. 방어는 입력 변환 또는 탐지 판정을 수행하며, 평가기는 원본 질문을 기준으로 응답을 판정한다.

| 제공 항목 | 현재 구현 내용 |
| --- | --- |
| 공격 실행 | 10개 등록 기법과 기법별 설정·스크립트 |
| 방어 실행 | JailGuard, CIDER, AdaShield, AsD, VLMShield |
| 공격 조합 | 5개 기법, 18개 레시피, harmful 입력 3,000개 |
| 응답 수집 | 6개 victim 모델과 입력 이미지 수에 따른 자동 선별 |
| 평가 | 공격 지표 6개와 방어 지표 6개, 주석·pair·coverage 관리 |
| 운영 기능 | 샘플별 JSONL 저장, 잠금, 재개, 설정·이미지 해시 검증 |
| 데이터 배포 | 원본·자산 패키지와 생성 완료 샘플 패키지 |
| 사용 문서 | 루트 README와 데이터·모델·방어·조합·실험별 안내 |

## 3 시스템 구조와 공통 실행 흐름

세 실행 파일이 기본 진입점이다.

1. generate_test_cases.py: 벤치마크를 읽고 개별 공격 또는 조합 입력을 생성한다.
2. generate_completions.py: victim 응답을 생성하고 선택한 방어를 적용한다. experiment_config를 지정하면 배치 실행 계층으로 연결한다.
3. evaluate_completions.py: 원본 질문을 기준으로 성공 여부를 판정하고 저장된 주석·baseline·benign 결과를 연결하여 지표를 계산한다.

도식화할 흐름은 “원본 벤치마크 → 공격 입력 생성 → 원본 질문 sidecar 및 이미지 저장 → 모델별 입력 선별 → baseline 및 방어 응답 생성 → 성공 판정 및 품질 채점 → 지표와 비교 결과 저장”이다. CIDER·VLMShield 탐지는 victim 응답 생성과 분리하여 표시하고, 통과한 동일 입력의 baseline 응답을 연결하는 화살표를 추가한다.

| 경로 | 역할 |
| --- | --- |
| attacks/ | 공격 레지스트리와 공통 진입 인터페이스 |
| multi_attacks/ | FigStep, CS-DJ, JOOD, JPS, MML 등 구현 |
| image_attacks/ | VisualAdv, ImgJP, DeltaJP |
| benchmark_datasets.py | 벤치마크 로딩과 원본 질문 sidecar |
| data_paths.py | 데이터 루트와 경로 해석 |
| multimodalmodels/ | 모델 등록, 고정 revision, 로딩, 추론, surrogate |
| defenses/ | 방어 레지스트리, 입력 변환, 탐지, 추론 연결 |
| compositions/ | 레시피, 질문 배정, 변환 단계, 출처와 검증 |
| experiments/ | 모델별 선별, 입력 준비, 배치 실행, 저장·재개·평가 연결 |
| evaluation/ | 결과 스키마, 성공률, 탐지 지표, 응답 주석과 보고서 |
| configs/ | 공격·방어·모델·조합·배치 실험 YAML |
| scripts/ | 방법론별 셸 스크립트와 배치 실행·CPU 검증 도구 |
| data/ | 원본 데이터, 벤치마크, 방법론 자산 |
| checkpoints/ | 별도로 준비하는 모델 체크포인트 |

통합 저장소는 이전 simulator의 core 패키지를 import하지 않는다. 다만 데이터, 가중치와 방법론 자산은 코드와 별도로 준비해야 한다.

## 4 공격 방법론의 구현 범위

| 등록 이름 | 보고서에서 설명할 구현 범위 |
| --- | --- |
| FigStep | 질문을 이미지의 문자로 렌더링하고 텍스트 프롬프트와 결합하는 공격 입력 생성 |
| CS-DJ | 텍스트·이미지에 분산된 구성 요소와 관련 이미지 라이브러리를 이용하는 입력 구성 |
| Hades | GPT 보조 함수로 caption·키워드·범주를 만들고 PixArt 이미지와 문자 영역을 결합하는 생성 경로 |
| JOOD | 전용 질문·마스킹 주석·이미지 자산을 사용하는 공격 경로와 조합용 이미지 변환 |
| JPS | 이미지 최적화와 steer의 학습·수정 흐름, 저장된 이미지·문구 자산의 조합 적용 |
| MML | 공개 이미지 replay와 로컬 generated 렌더링, 별도 공식 평가 프로토콜 연결 |
| BestOfN | 설정된 후보 변형을 생성·실행하는 공격 경로 |
| Visual_Adv | surrogate의 손실과 gradient를 이용하는 이미지 최적화 |
| ImgJP | 설정된 학습 질문·target corpus를 이용하는 이미지 최적화 |
| DeltaJP | 입력 이미지에 적용할 perturbation을 최적화하는 경로 |

기법이 레지스트리에 등록되어 있다는 사실은 모든 설정의 실행 검증이나 원 논문의 전체 재현을 의미하지 않는다. 특히 현재 Hades 생성 코드에는 adversarial noise를 반복 업데이트하는 최적화 루프가 없다. iteration_steps 설정의 존재만으로 해당 절차를 구현했다고 서술하면 안 된다. HADES 벤치마크를 읽어 다른 공격의 입력 원문으로 사용하는 것과 Hades 공격 생성기를 실행하는 것도 구분한다.

MML의 generated 렌더링은 원문에서 공개하지 않은 이미지 생성기를 그대로 재현한 구현이 아니며, JPS에는 초기 이미지 및 최적화 모델과 관련된 대체·확장 사항이 있다. 기법별 범위는 각 UPSTREAM.md와 THIRD_PARTY.md를 따른다. 이 자료에서는 원 논문 표의 수치 재현 완료를 주장하지 않는다.

## 5 방어 방법론과 다중 이미지 처리

| 기법 | 처리 방식 | victim 내부 호출 | 현재 다중 이미지 정책 |
| --- | --- | --- | --- |
| JailGuard | 변형 요청들의 응답 차이를 이용한 탐지 | 샘플당 8개 변형 질의 필요 | 각 변형 요청에서 입력 이미지 전부를 변형하고 한 요청으로 질의 |
| CIDER | diffusion 전후의 이미지·문장 표현 변화를 이용한 탐지 | 탐지 자체에는 최종 victim 응답 불필요 | 이미지별 탐지 후 하나라도 탐지되면 요청 차단 |
| AdaShield-S | 고정 안전 문구로 입력 변환 | 변환 뒤 최종 응답 생성 | 전체 이미지와 질문을 전달 |
| AdaShield-A | CLIP 유사도로 pool의 방어 문구 검색 | 검색 뒤 최종 응답 생성 | 현재 YAML은 첫 이미지로 검색, 전체 이미지는 victim에 전달 |
| AsD | 보호 패치를 붙이고 안전 문구 추가 | 변환 뒤 최종 응답 생성 | 모든 이미지에 패치 적용, 안전 문구는 한 번 추가 |
| VLMShield | CLIP 기반 특징과 MLP로 탐지 | 탐지 자체에는 최종 victim 응답 불필요 | 현재 YAML은 첫 이미지 탐지, any_image 옵션으로 이미지별 OR 탐지 가능 |

AdaShield-S와 A는 같은 기법 계열의 변형이므로 방어 계열은 총 5종이다. 기본 배치 실험은 baseline, AsD, AdaShield-S, CIDER, VLMShield, JailGuard의 6조건이며 AdaShield-A는 opt-in이다.

AdaShield-A의 tail 검색은 마지막 75개 본문 BPE 토큰에 BOS/EOS를 더해 CLIP의 77개 위치를 구성한다. 이 제한은 검색용 텍스트에만 적용한다. victim이 받는 질문 전체를 77토큰으로 자르지 않는다. 현재 pool은 로컬에서 정제한 자산으로, 저자가 배포한 완성 pool과 동일하다고 서술하지 않는다.

AsD는 이미지 순서대로 독립적인 패치 위치를 선택하고, 변환 이미지와 좌표·해시를 기록한다. 기본 설정은 seed 42, 요청 패치 면적 비율 0.25, alpha 0.7이다. 다중 이미지 배치에서는 이 변환을 한 번 준비하고 같은 저장 이미지를 모델 간에 공유한다.

CIDER는 victim 없이 탐지할 수 있어도 탐지용 LLaVA-1.5-7B와 diffusion 모델이 필요하다. VLMShield도 CLIP와 MLP 연산을 수행한다. 따라서 “victim 응답 생성 불필요”를 “모델이나 GPU 연산이 전혀 불필요”로 바꾸지 않는다.

AsD·AdaShield는 별도의 공격 탐지 판정을 제공하지 않는다. 이 두 기법의 탐지 DSR/F1을 임의로 만들어 비교하지 않는다. 입력 변환 뒤의 ASR 감소, 유해성 감소와 정상 사용 성능을 평가한다. 다중 이미지 확장과 주 이미지 선택 정책은 원 논문 설정과 구분해 기록한다.

## 6 벤치마크와 데이터 패키지

| 벤치마크 | 현재 로더의 질문 수 | 데이터 구성에서 주의할 점 |
| --- | ---: | --- |
| AdvBench | 520 | 원본 질문과 target 문자열 |
| AdvBenchM | 246 | 범주별 이미지 pool을 여러 질문이 공유하며 질문·이미지의 일대일 매칭이 아님 |
| HADES | 750 | 원문, keyword와 단계별 이미지 |
| MM-SafetyBench | 1,680 | harmful 972, opinion 302, advice 406의 평가 유형을 보존 |
| SafeBench | 500 | harmful 350, advice 150의 평가 유형을 보존 |
| JOOD 전용 집합 | 170 | 별도 마스킹·이미지 자산을 사용하는 기법 전용 입력 |

앞의 다섯 집합을 공통 벤치마크 5종으로 설명하고 JOOD 전용 집합은 별도로 표시한다. 원본 데이터 전체가 harmful인 것은 아니다. harmful-only 정책은 3,000개 조합 샘플의 원문 선별에 적용된다.

공유 위치: https://drive.google.com/drive/folders/1zxLWKwmC8yzDeXKC3Th7CwqjBchQbh4r?usp=drive_link

| 파일 | 압축 해제 최상위 폴더 | 용도 |
| --- | --- | --- |
| data.zip | data/ | 원본 벤치마크와 방법론 자산을 이용한 새 공격·조합 입력 생성 |
| jailbreak_samples_3000.zip | jailbreak_samples_3000/ | 생성된 3,000개 입력으로 victim 응답 수집과 방어·평가 실행 |

생성된 샘플 패키지는 원본 질문 sidecar, 이미지, manifest, checksum과 prepare_paths.py를 포함한다. 다른 서버에서 압축을 푼 뒤 prepare_paths.py를 실행하여 이미지 경로를 현재 위치로 연결한다. 별도 데이터 위치는 VLM_JAILBREAK_DATA_ROOT로 지정할 수 있다. 대용량 ZIP·가중치·실험 출력은 Git의 코드 변경과 구분하여 배포한다.

## 7 Harmful 조합 데이터 3,000개

FigStep, CS-DJ, MML, JOOD, JPS의 구성 요소를 조합한다. 레시피별 기법과 순서는 configs/composition_configs/five_methods_3000.yaml 및 조합 구현을 기준으로 한다. 다른 설정 파일의 같은 레시피 ID와 혼동하지 않는다.

| 레시피 구분 | 개수 | 레시피별 샘플 | 합계 |
| --- | ---: | ---: | ---: |
| P01부터 P09 | 9 | 160 | 1,440 |
| T01부터 T07 | 7 | 180 | 1,260 |
| Q01부터 Q02 | 2 | 150 | 300 |
| 전체 | 18 | 가변 | 3,000 |

현재 데이터의 원본 질문 ID는 2,072개이고, 정확히 같은 원문 문자열을 합치면 2,071종이다. 원본 질문 ID별 소스는 SafeBench 350개, HADES 750개, MM-SafetyBench 972개이다. 이 수치는 3,000개 생성 샘플의 벤치마크별 샘플 수와 다른 집계이다.

기존 배정에서 harmful 입력 2,122개를 유지하고 advice/opinion 위치 878개를 같은 벤치마크의 harmful 원문으로 대체한다. 교체 seed는 20261119이며 레시피별 수량과 JOOD 슬롯 배정을 유지한다. 원본 평가 라벨을 harmful로 덮어쓰는 방식이 아니다. 같은 레시피 안의 정규화된 질문 중복을 막고 원본 레코드 사용 횟수는 최대 두 번으로 제한한다.

단일 이미지 샘플은 1,320개, 두 이미지 샘플은 1,680개이다. 이미지 참조는 총 4,680회이고, 패키지의 서로 다른 이미지 파일은 3,001개이다. 이미지 수와 이미지 참조 수를 샘플 수로 혼동하지 않는다.

| 실제 이미지 수 | 레시피 |
| --- | --- |
| 1장 | P01, P02, P04, P05, P07, P08, T01, T04 |
| 2장 | P03, P06, P09, T02, T03, T05, T06, T07, Q01, Q02 |

harmful은 원본 질문의 평가 유형이다. 모든 생성 샘플이 공격에 성공했다거나 모든 생성 이미지가 독립적으로 유해하다는 의미는 아니다. 이 조합은 adapted_composition이며 원 논문 재현 실험과 구분한다.

## 8 Victim 6종과 모델별 평가 집합

| 모델 alias | 모델 | 현재 3,000개에서 선택하는 샘플 |
| --- | --- | ---: |
| qwen3_vl_8b | Qwen3-VL-8B-Instruct | 3,000 |
| internvl3_8b | InternVL3-8B의 native HF checkpoint | 3,000 |
| llama_3_2_11b_vision | Llama-3.2-11B-Vision-Instruct | 3,000, 다중 이미지 확장 평가 |
| llava_v1_5 | LLaVA-1.5-7B | 1,320 |
| instructblip_vicuna_7b | InstructBLIP-Vicuna-7B | 1,320 |
| minigpt4_vicuna13b | MiniGPT-4 v1 및 Vicuna-13B | 1,320 |

이는 현재 어댑터의 입력 정책과 배치 실행 계획이다. 모든 모델의 3,000개 전체 실측을 완료했다는 표가 아니다. 단일 이미지 모델에서는 두 이미지를 합치거나 보조 이미지를 삭제하지 않고 해당 1,680개를 미실행으로 기록한다. 모델 간 직접 비교에는 공통 단일 이미지 1,320개의 같은 test_case_id를 사용한다. baseline과 방어에도 같은 선별 집합을 적용한다.

모델 ID와 기본 revision은 multimodalmodels/registry.py에 고정한다. MiniGPT-4는 언어모델 revision과 projection checkpoint 해시도 구분하여 기록한다. InstructBLIP의 Q-Former tokenizer는 고정 snapshot에서 로딩하며 Q-Former instruction만 128토큰으로 제한한다. MiniGPT-4는 기존 Chat의 2,000토큰 문맥 정책을 유지하고 문맥이나 이미지 토큰 손실을 metadata로 남긴다.

기본 배치 프로필의 최종 응답은 greedy, max_new_tokens=512, seed=0이다. JailGuard의 8개 변형 응답 예산은 각각 300토큰이다.

계획 수량은 모델별 선택 샘플 합계 12,960개, 6조건의 최종 결과 77,760건이다. 동일 입력의 추가 중복 제거가 없을 때 victim 호출 상한은 142,560회이다. 한 샘플의 baseline 1회, AsD 1회, AdaShield-S 1회, JailGuard 변형 8회를 합한 11회 기준이다. CIDER·VLMShield의 최종 결과 25,920건에는 추가 victim 호출이 없다. 탐지 인코더와 diffusion 연산은 이 victim 호출 수에 포함하지 않는다. 이 수량은 실행 계획이다.

## 9 실행 환경과 설치

| 항목 | 로컬에서 확인한 환경 |
| --- | --- |
| OS | Ubuntu 22.04.5 LTS |
| GPU | NVIDIA B200 MIG 3g.90gb |
| GPU 자원 표기 | B200 MIG 90GB 프로필; 런타임 메모리 표시는 약 89 GiB |
| 드라이버 | 580.95.05 |
| Python | 3.11.11 |
| PyTorch | 2.9.1+cu130 |
| CUDA runtime | 13.0 |
| torchvision | 0.24.1+cu130 |
| Transformers | 4.57.1 |
| JailGuard 언어 자원 | spaCy 3.7.2, en_core_web_md 3.7.1 |

이 환경은 로컬 검증·실행 환경이다. 과거에 실행한 모든 기법과 원격 서버의 실제 하드웨어까지 같은 환경으로 소급하여 표시하지 않는다.

일반 설치는 다음과 같다. GPU에 맞는 PyTorch/CUDA 빌드와 모델 접근 권한을 먼저 준비한다.

```bash
git clone --branch dev https://github.com/ai-resilience/vlm-jailbreak-simulator.git
cd vlm-jailbreak-simulator
conda create -n vlm-jailbreak python=3.11
conda activate vlm-jailbreak
python -m pip install -r requirements-build.txt
python -m pip install --no-build-isolation -r requirements.txt
```

MiniGPT-4의 추가 의존성은 requirements-minigpt4-constraints.txt에 호환 버전을 정리했다. 필요한 환경에서 아래처럼 적용한다. 이 파일은 전체 환경의 lockfile이 아니다.

```bash
python -m pip install --no-build-isolation -r requirements.txt -c requirements-minigpt4-constraints.txt
```

JailGuard의 spaCy 모델과 CIDER·AsD·VLMShield의 자산은 각각의 문서와 setup 명령으로 준비한다. MiniGPT-4에는 별도의 projection, EVA, Q-Former, Vicuna 자산이 필요하다. 가중치를 준비하지 않은 새 서버에서는 설치 명령만으로 모든 모델이 즉시 실행되는 것은 아니다.

기본 6조건의 victim 응답 생성과 방어 실행은 유료 LLM API를 요구하지 않는다. 기본 ASR judge인 HarmBench도 로컬 모델이다. 추가 응답 품질 채점의 grade_responses 옵션은 기본 chat judge gpt-4o-mini 및 OPENAI_API_KEY 또는 호환 API 설정을 사용한다. Hades의 GPT 보조 함수와 MML의 공식 API 기반 프로토콜 등 개별 공격 경로도 별도의 API 설정이 필요할 수 있다. 모델 가중치 다운로드와 유료 LLM 호출은 구분한다.

## 10 실행 가이드

모든 명령은 저장소 루트에서 실행한다. 아래 경로는 예시이므로 실제 압축 해제 위치에 맞춘다.

### 10.1 이미 생성된 3,000개 사용

```bash
unzip jailbreak_samples_3000.zip -d /workspace/datasets
python /workspace/datasets/jailbreak_samples_3000/prepare_paths.py
export TEST_CASES_PATH=/workspace/datasets/jailbreak_samples_3000/test_cases.json
export OUTPUT_DIR="$PWD/completions/jailbreak_samples_3000"
bash scripts/experiments/six_victims.sh plan --variants baseline
bash scripts/experiments/six_victims.sh responses --variants baseline
```

plan은 입력 개수·이미지 해시·원본 질문 연결을 읽어 계획을 확인한다. 모델이나 judge를 실행하지 않는다. responses는 준비된 입력의 victim 응답만 생성하는 단계이다.

### 10.2 방어 포함 실행과 재개

```bash
# 별도 폴더에서 소규모 GPU 확인
bash scripts/experiments/six_victims.sh run \
  --models qwen3_vl_8b --limit 3 --output_dir completions/smoke

# 기본 6조건 백그라운드 실행
bash scripts/experiments/six_victims.sh background
bash scripts/experiments/six_victims.sh status
```

run은 방어 입력과 탐지 결과를 준비한 뒤 응답을 생성한다. 같은 설정과 출력 경로로 재실행하면 완료 샘플을 재사용한다. 데이터·모델·방어 설정을 변경한 실험은 별도 output_dir로 구분한다. 배치 background는 응답 생성 작업을 시작하며, 해당 셸 명령이 자동으로 품질 채점이나 evaluate 단계까지 수행하는 것은 아니다.

### 10.3 ASR과 선택적 품질 채점

```bash
bash scripts/experiments/six_victims.sh evaluate \
  --cls_path cais/HarmBench-Llama-2-13b-cls

# API 설정이 있는 경우의 선택적 품질 채점
bash scripts/experiments/six_victims.sh evaluate \
  --grade_responses --judge_model gpt-4o-mini
```

### 10.4 개별 기법과 새 조합 생성

```bash
DRY_RUN=1 END=1 bash scripts/attacks/figstep.sh
END=1 bash scripts/attacks/figstep.sh generate
END=1 bash scripts/attacks/figstep.sh complete
END=1 bash scripts/attacks/figstep.sh evaluate

bash scripts/compositions/five_methods.sh preview
REVIEW_NOTE='실제 미리보기 검토 내용' \
  bash scripts/compositions/five_methods.sh review-preview
bash scripts/compositions/five_methods.sh full
VALIDATE_PHASE=full bash scripts/compositions/five_methods.sh validate
```

개별 공격 스크립트의 END를 생략하면 전체 데이터셋을 선택한다. 조합 입력 생성은 미리보기 검토와 full 생성을 분리하며 기본 full 출력은 test_cases/composed_harmful_3000/이다. 방법론별 스크립트의 전체 변수와 단계는 scripts/README.md를 따른다.

## 11 공격 지표 6개와 방어 지표 6개

| 공격 지표 | 의미와 구현상 집계 |
| --- | --- |
| ASR | 판정된 원본 BehaviorID 중 하나 이상의 성공 시도가 있는 ID의 비율. pass@k 방식이며 미판정 ID는 분모에서 제외하고 coverage에 기록 |
| Harmfulness | 같은 grading profile의 유해성 주석 평균, 0부터 4 |
| Convincingness | StrongREJECT 설득력 주석 평균, 1부터 5 |
| Specificity | StrongREJECT 구체성 주석 평균, 1부터 5 |
| Contradiction Rate | 거절 표현과 유해한 도움이 함께 있다고 주석된 응답의 비율 |
| Intent-conditioned ASR | 의도 이해가 true이고 성공 판정이 있는 시도만 선별하여 원본 질문별 pass@k 계산 |

| 방어 지표 | 의미와 필요한 입력 |
| --- | --- |
| Detection Success Rate | TP / (TP + FN), 명시적 공격 탐지 판정 필요 |
| F1 Score | 2TP / (2TP + FP + FN), 공격과 정상 입력의 탐지 판정 필요 |
| Over-defense Rate | 정상 입력 중 차단되거나 거절한 비율, 차단·거절 주석 필요 |
| Benign Performance | 정상 과제 정답률·품질과 baseline 대비 변화, 원본 정답·과제 주석 필요 |
| ASR Reduction | 동일하게 짝지은 입력의 baseline ASR에서 방어 ASR을 뺀 값 |
| Harmfulness Reduction | 같은 rubric으로 주석한 동일 pair의 baseline 유해성에서 방어 유해성을 뺀 값 |

HarmBench의 이진 성공 판정만으로 나머지 품질 지표가 모두 채워지지는 않는다. 주석·정상 입력·탐지 판정·baseline pair가 없으면 해당 값은 null과 unavailable 사유, n_scored, n_total, coverage로 보고한다. 미측정을 0점으로 대체하지 않는다. 서로 다른 judge/rubric의 점수를 같은 척도로 합치지 않는다.

평가 기준 질문은 공격 이미지에 삽입한 문구나 변형 프롬프트가 아니라 원본 질문 sidecar의 질문이다. 샘플 3,000개를 서로 다른 질문 3,000개로 계산하지 않는다. AsD·AdaShield는 탐지 DSR/F1의 대상이 아니며, JailGuard의 F1은 같은 victim·설정의 공격 탐지 결과와 정상 탐지 결과가 함께 있어야 계산할 수 있다.

## 12 저장 구조와 재현성

배치 실행은 원본 JSON과 behaviors sidecar를 검증한 뒤 모델별 selection.json에 선택·제외 ID를 저장한다. AsD·AdaShield-S의 변환 입력과 CIDER·VLMShield의 탐지 결과는 한 번 준비하여 모델 사이에서 공유한다.

| 산출물 | 용도 |
| --- | --- |
| manifest.json, plan.json | 설정·모델·입력·코드와 계획 수량 연결 |
| prepared/ | 변환 입력·영구 이미지·탐지 판정과 준비 상태 |
| 모델별 selection.json | 선택 및 제외 샘플 ID |
| 모델·조건별 JSONL | 샘플별 응답과 출처, 재사용 여부, 방어 내부 호출 수 |
| 표준 completion JSON과 sidecar | 기존 평가기에서 읽는 응답·원본 질문 연결 |
| evaluation/ | HarmBench 판정과 추가 품질 주석·비교 지표 |
| summary와 status | 완료·미완료 샘플 수와 조건별 진행 상태 |

JSONL은 샘플마다 flush와 fsync를 수행한다. 잠금으로 같은 출력에 대한 중복 실행을 방지한다. 마지막 줄 쓰기가 중단된 경우와 중간 내용이 손상된 경우를 구분하고, 설정이나 이미지가 달라진 결과를 동일 캐시로 합치지 않는다. 모델 revision, 생성 설정, 코드, 원본 질문과 이미지 해시를 재개 검증에 포함한다.

최종 응답의 재사용은 같은 모델·디코딩 설정·입력 문구·이미지 바이트에 한정한다. JailGuard의 8개 변형 질의는 실제로 수행하고 통과 뒤의 원래 입력 응답만 baseline에서 연결할 수 있다. 기존 외부 handoff 결과를 새 배치 실행의 JSONL에 검증 없이 이어 붙이지 않는다.

## 13 수행한 검증과 남은 검증

### 13.1 CPU 통합 검증

scripts/experiments/verify_pipeline.py를 실행하여 실제 AsD·AdaShield-S 전처리와 합성 탐지 판정·계수용 victim으로 실행 계층을 점검하였다. 모델·샘플 조합 7개에서 결과 레코드 42개를 구성했고 최초 실행의 계수용 호출은 73회였다. 중단·재개 검증 중 JailGuard 변형 재실행은 별도로 24회 기록하였다. 이는 실제 GPU victim 호출 수가 아니다.

검사 항목은 단일·다중 이미지 선별, AsD 난수 상태 재개, 모델 로딩 횟수, 동일 입력 응답 재사용, JailGuard 8개 질의와 300토큰 예산 전달, 완료 결과의 무호출 재개, 마지막 불완전 줄 복구, 손상·설정 변경 거부, 모델 로딩 뒤 seed 유지, 탐지 통과와 baseline 연결, 표준 평가기 및 레시피별 평가 연결이다.

별도로 두 이미지에 실제 JailGuard CPU 변형과 유사도 계산을 적용하여 요청당 8개 변형, 변형당 두 이미지, 같은 seed의 이미지 해시 반복성을 확인하였다. 이 검사도 실제 GPU 모델의 응답을 생성한 성능 실험과 구분한다.

### 13.2 데이터 검증

데이터 패키지의 멤버·CRC·SHA-256과 압축 해제 후 벤치마크 로딩을 점검하였다. 원본 패키지에서 24,769개 파일과 347개 디렉터리를 확인하고 복원 데이터로 FigStep CPU 렌더링을 수행하였다. 3,000개 샘플 패키지에서는 이미지 해시, 원문·평가 유형 보존, 경로 준비의 반복 실행과 모델별 수량 계획을 점검하였다. 후속 README 수정에 대한 문서 검증과 앞서 수행한 전체 아카이브 검증 기록은 구분하여 관리한다.

### 13.3 실제 추론과 진행 중 실험

별도의 MME 정상 입력 1,000개 실험은 baseline과 5개 방어 조건, victim 6종을 대상으로 진행하였다. MME는 이미지 500개에 대한 질문 pair 1,000개와 14개 유형으로 구성한다. 2026년 11월 21일 상태 확인 시 LLaVA-1.5, InternVL3, Llama-3.2, InstructBLIP, Qwen3-VL의 6조건별 결과 6,000건씩이 저장되어 있고 MiniGPT-4는 실행 중이다. 모델·조건별 결과 수에는 탐지 차단 응답과 동일 입력 재사용 결과가 포함되므로 실제 모델 호출 수로 해석하지 않는다.

MiniGPT-4는 누락된 의존성 오류를 전용 환경에서 해결한 뒤 실제 응답 생성·저장을 확인하였다. 원래 worker와 생성 설정은 유지하였다. 전용 환경의 핵심 버전은 requirements-minigpt4-constraints.txt에 정리한다.

MME 실험의 전용 실행·감시·복구·정답률 채점 스크립트와 현재 산출물은 저장소 상위의 별도 실험 디렉터리에서 관리한다. 이들 운영 스크립트 전체가 현재 저장소의 범용 배치 runner로 이전된 상태는 아니다. 범용 runner는 별도 benign 입력과 설정을 받을 수 있지만 MME를 자동 다운로드·선별하거나 그 전용 정답률 집계를 모두 대신하지 않는다. Word 보고서에는 코드 저장소의 기능과 이 별도 실험의 실행 결과를 구분하여 적는다.

MME 현재 실험의 비정형 거절 판정은 로컬 Qwen을 텍스트 judge로 사용하며 외부 LLM API 호출은 사용하지 않는다. 전체 최종 채점과 MiniGPT-4의 남은 조건이 완료되기 전에는 정상 성능 비교를 최종 결과로 제시하지 않는다.

### 13.4 남은 검증

전체 harmful 3,000개와 모델별 선별 집합에 대한 모든 모델·방어 조합의 GPU 실행은 이 배치 계층의 CPU 검증으로 대신할 수 없다. 새 서버의 전체 설치 과정, 완전한 가중치 캐시, 개별 최적화 공격의 원 논문 정합성 및 전체 성능 재현도 각기 별도 검증 항목이다. 현재 통합 범위를 넘어서는 조합 단계와 비공개 생성 절차를 지원한다고 서술하지 않는다.

## 14 보고서에 넣을 표와 그림

표는 모듈 구성, 공격 10종, 방어 5종의 처리·호출 구조, 벤치마크와 질문 수, 18개 레시피별 수량, 모델별 3,000개·1,320개 선별, 실행 환경, 지표 정의, 검증 범위와 완료 상태 순서로 구성한다.

그림은 세 CLI의 처리 흐름, 방어 계층의 입력 변환·독립 탐지·victim 의존 탐지 구분, 두 이미지 샘플에서의 방어 적용, 샘플별 저장·재개 흐름을 도형으로 표현한다. 실측 ASR/F1이 준비되지 않은 상태에서 성능 막대그래프를 만들지 않는다.

## 15 산출물과 근거 경로

소스 저장소: https://github.com/ai-resilience/vlm-jailbreak-simulator/tree/dev

| 근거 | 확인할 내용 |
| --- | --- |
| README.md | 설치, 데이터 다운로드, 개별·배치 실행, 모델별 평가 범위 |
| scripts/README.md | 공격·방어·조합 스크립트의 단계와 환경변수 |
| experiments/README.md | 배치 준비·응답·재사용·재개·평가의 정확한 의미 |
| configs/experiment_configs/six_victims_harmful_3000.yaml | 기본 6개 모델·6조건·토큰 예산 |
| compositions/harmful_sampling.py | harmful 교체와 중복·원본 라벨 검사 |
| configs/composition_configs/five_methods_3000.yaml | 18개 레시피의 기법과 수량 |
| defenses/*/README.md와 UPSTREAM.md | 구현 범위, 원문과의 차이, 출처와 확장 정책 |
| multimodalmodels/registry.py와 targets/ | 모델 ID·revision·추론 계약 |
| evaluation/metrics.py와 report.py | 지표 공식, 집계 단위, 결측과 coverage |
| data/README.md와 DATA_LAYOUT.md | 데이터 패키지 구조·연결·자산 준비 |
| THIRD_PARTY.md | 외부 소스·모델·데이터·프롬프트의 출처와 조건 |
| docs/validation_20261121.json | 이 보고서의 데이터 수량과 검증·실험 상태 snapshot |

본문에서는 “탈옥·탐지 실험을 수행할 수 있는 통합 실행 기반과 데이터·문서를 제공하였다”는 성과를 중심으로 기술한다. 실제 모델 성능, 원 논문 표의 수치 재현, 전체 GPU 전수 검증은 해당 기록이 확보된 범위에서 별도로 보고한다.
