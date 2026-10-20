# 형강 절단 돌발상황 판단 AI

한화오션 형강 절단 라인 CCTV 영상에서 절단완료 직후 절단·배출부(BC_detect 영역)를 보고,
다음 절단이 연속으로 이어지지 못하게 **방해하는 상황**(잔재 기울어짐·걸림 등)을 검출하는 AI 개발 저장소.
잔재 자체는 정상 산출물이므로 검출 대상이 아니다.
결과는 절단 로봇 제어 시스템(PCRS_HanwhaOcean)에 연계하는 것을 목표로 한다.

> 개발 방향: 2026-08-28에 PatchCore(정상 외관 암기) 대신 판별학습(정상 vs 방해)으로 전환하기로 했다.
> 근거는 [docs/형강절단_이상탐지_모델검토_및_방향전환_연구노트_2026-08.md](docs/형강절단_이상탐지_모델검토_및_방향전환_연구노트_2026-08.md) 참고.
> 아래 파이프라인 표의 학습·평가 단계는 아직 PatchCore 기준이며, 판별학습 관련 스크립트는 `scripts/experiments/`에 있다.

## 폴더 구조

```
calib/            카메라 시야별 보정값 (zone 좌표, zone 참고 이미지, 토치 홈 템플릿)
labels/           라벨 — 절단완료 이벤트 CSV(cut_events_*.csv), 수작업 목록
docs/             연구노트, 분석 문서, 보고 자료(pptx/hwpx)
scripts/          현행 파이프라인(00~15), 라벨링 도구, 공용 모듈
  experiments/    모델 비교·평가 등 일회성 실험 스크립트
requirements_vm.txt   Ubuntu VM 학습 환경 패키지 목록 (scripts/setup_vm_ubuntu.sh에서 사용)
```

모든 경로는 [scripts/config.py](scripts/config.py)에서만 관리한다. 파일을 옮기면 여기만 고친다.

### git에 포함되지 않는 폴더

용량 문제로 아래 폴더는 [.gitignore](.gitignore)에서 제외한다. 새 PC에서는 직접 채워 넣어야 한다.

| 폴더 | 내용 | 확보 방법 |
|---|---|---|
| `test_video/` | CCTV 원본 영상(D01_*.mp4) + NVR 이벤트 로그(.txt), 재인코딩본 | 원본 위치: `G:\Gwon_Ho\홍권호 연구원 자료\한화오션 CCTV` (파일명은 `config.py`의 `VIDEOS` 참고) |
| `dataset/` | 프레임 추출본, zone crop 학습셋 | `scripts/12_add_session_data.py` 등으로 재생성 |
| `results/` | 학습 체크포인트, 추론 결과 | 학습 스크립트로 재생성 |
| `logs/` | 실행 로그, 검토용 이미지 | 실행 시 생성 |
| `scratch/` | 임시 산출물 | — |

## 환경 구축

conda 환경 `ai` (Python 3.11, PyTorch 2.11 + CUDA 12.8)에서 실행한다.
패키지 목록 `requirements_vm.txt`는 노트북의 `ai` 환경을 pip freeze한 것이다 (주요: anomalib 2.5.0, timm 1.0.27, lightning 2.6.5).

**전제:** Anaconda 또는 Miniconda 설치, NVIDIA 드라이버가 CUDA 12.8 이상을 지원할 것 (`nvidia-smi` 출력 우측 상단 `CUDA Version` 확인).

### Windows

저장소 루트에서 실행한다.

```powershell
conda create -n ai python=3.11 pip -y
conda activate ai
pip install -r requirements_vm.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install PyQt5==5.15.11   # autolabel_gui.py용 (requirements_vm.txt에는 빠져 있음)
```

`--extra-index-url`은 `torch==2.11.0+cu128` 같은 CUDA 빌드를 받기 위해 필요하다.

### Ubuntu VM

GPU 드라이버가 설치된 상태에서 저장소 루트에서 실행한다.
Miniconda 설치(없을 때) → `ai` 환경 생성 → 패키지 설치 → 버전 출력까지 한 번에 한다.

```bash
bash scripts/setup_vm_ubuntu.sh
```

### 설치 확인

```
conda activate ai
python scripts/00_check_gpu.py   # PyTorch 버전, CUDA 사용 가능 여부, GPU 연산 테스트
```

모든 스크립트는 저장소 루트에서 `python scripts/<이름>.py` 형태로 실행한다.

## 파이프라인

현행 순서: **라벨링 → zone crop → 학습 → 평가**

| 단계 | 스크립트 | 설명 |
|---|---|---|
| zone 지정 | `13_define_zones_rotated.py` | 회전 사각형으로 zone을 지정해 `calib/zone_config.yaml`에 기록 |
| 라벨링 준비 | `14_make_proxy.py` | 라벨링용 저해상도 프록시 영상 생성 |
| 토치 템플릿 | `mark_torch_roi.py` | 절단완료 판정용 토치 홈 템플릿을 `calib/`에 저장 |
| 자동 라벨링 | `auto_label.py` / `autolabel_gui.py` | 절단완료 시점 자동 검출 → `labels/cut_events_<영상>_auto.csv` |
| 수동 라벨링 | `11_mark_cut_events.py` | 절단완료 시점·이상 여부 마킹/검토 → `labels/cut_events_<세션>.csv` |
| zone crop | `12_add_session_data.py` | 라벨 기준으로 zone crop 학습셋 생성 |
| 학습 | `07_train_patchcore_zoneC.py` | PatchCore 학습 |
| 평가 | `09_realtime_inference_demo.py` / `15_evaluate_headless.py` | 실시간 데모 / 헤드리스 일괄 평가 |

`01`~`06`, `10`은 축 정렬 crop 시절의 구 파이프라인으로, 현행 학습에는 쓰지 않는다.
`08_define_zones.py`는 축 정렬 zone 지정 도구이며, 현행 회전 zone은 `13`으로 지정한다.
