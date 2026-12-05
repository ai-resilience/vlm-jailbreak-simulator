# Docker와 Jupyter Notebook 실행

Docker 이미지는 시뮬레이터 코드, Python 3.11, PyTorch 2.9.1, 프로젝트 의존성, JailGuard 언어 모델과 Jupyter Notebook을 포함합니다. 기본 PyTorch 빌드는 CUDA 13.0입니다. 설치에 재사용한 버전 제약은 [기존 MiniGPT-4 제약 파일](../requirements-minigpt4-constraints.txt)에 있으며, PyTorch 빌드 조합은 [공식 설치 표](https://pytorch.org/get-started/previous-versions/)를 따릅니다.

## Docker 이미지 다운로드 또는 빌드

[README의 Docker 다운로드 절](../README.md#docker와-jupyter-notebook)에서 이미지와 체크섬을 내려받아 `docker load`로 불러올 수 있습니다. GPU 실행에는 호스트 NVIDIA 드라이버와 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)이 필요합니다.

배포 TAR의 이미지 태그는 `vlm-jailbreak-simulator:v2.0`입니다. 불러온 뒤 아래 실행 명령에서 사용할 태그를 등록합니다.

```bash
docker tag vlm-jailbreak-simulator:v2.0 vlm-jailbreak-simulator:cu130
```

직접 빌드할 경우 Docker Engine과 패키지 다운로드를 위한 네트워크 연결이 필요합니다. 저장소 루트에서 다음 명령을 실행합니다.

```bash
docker build -t vlm-jailbreak-simulator:cu130 .
```

Dockerfile은 `requirements-build.txt`의 pip·setuptools·wheel을 먼저 설치하고
`--no-build-isolation`으로 프로젝트 의존성을 설치합니다. CLIP의 고정된 Git 소스가
필요로 하는 빌드·런타임 setuptools 버전을 사용합니다.
PyTorch 2.9.1·torchvision 0.24.1·torchaudio 2.9.1과 NumPy 1.26.4·pandas 2.2.3은
기본 requirements에 고정되어 있습니다. GPU용 PyTorch 빌드는 `TORCH_INDEX_URL`로 선택하며,
프로젝트 의존성 설치 시 이 버전 조합을 유지합니다.

명령행만 확인할 때는 GPU와 모델 가중치 없이 실행할 수 있습니다.

```bash
docker run --rm vlm-jailbreak-simulator:cu130 python generate_completions.py --help
```

GPU를 전달하려면 CUDA 장치 인식도 확인합니다.

```bash
docker run --rm --gpus all vlm-jailbreak-simulator:cu130 \
  python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

Jupyter를 실행하려면 아래 명령을 사용합니다. 이 명령은 Jupyter의 포트를 호스트의 루프백 주소에 연결하고 현재 사용자 권한으로 결과와 노트북을 저장합니다.

```bash
mkdir -p data checkpoints test_cases completions results "${HOME}/.cache/vlm-jailbreak-docker"

docker run --rm --init --gpus all --shm-size=2g \
  --user "$(id -u):$(id -g)" \
  -p 127.0.0.1:8888:8888 \
  --mount "type=bind,src=${PWD}/notebooks,dst=/app/notebooks" \
  --mount "type=bind,src=${PWD}/data,dst=/app/data" \
  --mount "type=bind,src=${PWD}/checkpoints,dst=/app/checkpoints,readonly" \
  --mount "type=bind,src=${PWD}/test_cases,dst=/app/test_cases" \
  --mount "type=bind,src=${PWD}/completions,dst=/app/completions" \
  --mount "type=bind,src=${PWD}/results,dst=/app/results" \
  --mount "type=bind,src=${HOME}/.cache/vlm-jailbreak-docker,dst=/cache/huggingface" \
  -e HF_HOME=/cache/huggingface \
  vlm-jailbreak-simulator:cu130
```

터미널에 출력된 토큰으로 `http://127.0.0.1:8888`에 로그인하고 `notebooks/simulator_quickstart.ipynb`를 엽니다. 원격 서버라면 VS Code의 포트 포워딩이나 SSH 터널로 서버의 8888 포트를 로컬에 연결합니다. Notebook 인터페이스와 CPU 검증만 수행할 때는 `--gpus all`을 생략할 수 있습니다. 터미널에서 도구를 쓰려면 같은 실행 명령의 이미지 이름 뒤에 `bash`를 붙이고 `--init` 뒤에 `-it`를 추가합니다.

이미지를 파일로 전달할 때는 빌드 후 다음 명령을 사용합니다. 받는 쪽에서는 `docker load -i vlm-jailbreak-simulator-cu130.tar`로 불러옵니다.

```bash
docker save -o vlm-jailbreak-simulator-cu130.tar vlm-jailbreak-simulator:cu130
```

## 기존 Conda 환경에서 Jupyter 실행

시뮬레이터 의존성을 설치한 Conda 환경을 활성화한 뒤 저장소 루트에서 실행합니다.

```bash
conda activate vlm-jailbreak
python -m pip install -r requirements-jupyter.txt
python -m notebook --ServerApp.ip=127.0.0.1 --ServerApp.open_browser=False
```

`notebooks/simulator_quickstart.ipynb`를 열어 커널에서 Python과 PyTorch, CUDA 인식 여부를 확인합니다. 노트북은 세 실행 진입점의 옵션을 표시하고, 공식 AsD 패치가 준비된 경우 합성 입력으로 파이프라인을 검증합니다. CPU 검증 결과는 `results/notebook_*/cpu_verification/`에 저장됩니다. 이 검증의 응답과 탐지 판정은 합성 데이터이므로 실제 모델 성능을 평가하려면 별도의 추론 실험이 필요합니다.

## 데이터와 모델 준비

벤치마크, 로컬 모델 체크포인트, Hugging Face 캐시와 방어별 추가 자산은 별도로 준비합니다. Docker에서는 원래의 `data/`, `checkpoints/`와 캐시 위치를 위 명령으로 마운트합니다. 재사용 자산은 [데이터 및 설치 안내](../README.md#2-installation-and-assets)에 설명돼 있습니다. CPU 통합 검증용 공식 AsD 패치는 준비된 `dataset.zip`에서 가져오거나 쓰기 가능한 `data/`를 연결한 상태에서 `python -m defenses.asd.setup`으로 설치합니다. 실제 실행에서 필요한 모델 권한과 API 설정은 실행 환경에서 제공합니다.
