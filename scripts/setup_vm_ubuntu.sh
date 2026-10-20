#!/usr/bin/env bash
# Ubuntu VM에 현재 노트북의 conda "ai" 환경을 동일하게 재현하는 스크립트.
# 사용법:
#   1) requirements_vm.txt 와 이 파일을 VM으로 복사 (scp)
#   2) bash setup_vm_ubuntu.sh
#   3) conda activate ai
# 전제: NVIDIA 드라이버가 이미 설치돼 있고 `nvidia-smi`가 동작할 것.
set -euo pipefail

echo "==== [0/5] 드라이버 확인 ===="
if ! command -v nvidia-smi >/dev/null; then
  echo "!! nvidia-smi 없음. GPU 드라이버부터 설치하세요 (GCP는 GPU 이미지/설치 스크립트)."; exit 1
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "==== [1/5] 시스템 라이브러리 (opencv용 libGL 포함) ===="
sudo apt-get update -y
sudo apt-get install -y libgl1 libglib2.0-0 git wget ca-certificates

echo "==== [2/5] Miniconda (없으면 설치) ===="
if ! command -v conda >/dev/null; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc.sh
  bash /tmp/mc.sh -b -p "$HOME/miniconda3"
  eval "$("$HOME/miniconda3/bin/conda" shell.bash hook)"
  conda init bash
else
  eval "$(conda shell.bash hook)"
fi

echo "==== [3/5] conda env 'ai' (python 3.11) ===="
conda create -y -n ai python=3.11
conda activate ai
python -m pip install --upgrade pip

echo "==== [4/5] 패키지 설치 (torch cu128 인덱스 포함) ===="
# requirements_vm.txt 의 torch==2.11.0+cu128 등을 찾으려면 pytorch cu128 인덱스가 필요.
pip install -r requirements_vm.txt --extra-index-url https://download.pytorch.org/whl/cu128

echo "==== [5/5] 검증 ===="
python - <<'PY'
import torch, torchvision, timm, anomalib, lightning, cv2, numpy, sys
print("python     ", sys.version.split()[0])
print("torch      ", torch.__version__, "| cuda avail:", torch.cuda.is_available())
print("torch.cuda ", torch.version.cuda)
print("gpu        ", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")
print("torchvision", torchvision.__version__)
print("anomalib   ", anomalib.__version__)
print("timm       ", timm.__version__)
print("lightning  ", lightning.__version__)
print("cv2        ", cv2.__version__)   # 여기서 libGL 에러 나면 apt install libgl1 재확인
print("numpy      ", numpy.__version__)
PY

echo ""
echo "==== 완료. 기대 버전: torch 2.11.0+cu128 / anomalib 2.5.0 / timm 1.0.27 / python 3.11 ===="
echo "다음: 프로젝트 폴더(scripts, calib, labels, test_video, dataset/zone_crops)를 복사한 뒤"
echo "      conda activate ai && python scripts/07_train_patchcore_zoneC.py"
