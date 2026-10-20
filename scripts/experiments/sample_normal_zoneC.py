"""frames_zoneC/normal에서 일부만 샘플링해 frames_zoneC_sample/normal로 복사.
전체 4,479장 대신 600장만 써서 coreset 선별 시간을 크게 줄인다.
abnormal은 그대로(456장) 심볼릭 복사.
"""
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/의 config.py를 import
from config import FRAMES_ZONEC_DIR, FRAMES_ZONEC_SAMPLE_DIR

random.seed(42)

SRC = str(FRAMES_ZONEC_DIR)
DST = str(FRAMES_ZONEC_SAMPLE_DIR)
N_NORMAL = 600

os.makedirs(os.path.join(DST, "normal"), exist_ok=True)
os.makedirs(os.path.join(DST, "abnormal"), exist_ok=True)

normal_files = os.listdir(os.path.join(SRC, "normal"))
sampled = random.sample(normal_files, N_NORMAL)
for f in sampled:
    shutil.copy(os.path.join(SRC, "normal", f), os.path.join(DST, "normal", f))

abnormal_files = os.listdir(os.path.join(SRC, "abnormal"))
for f in abnormal_files:
    shutil.copy(os.path.join(SRC, "abnormal", f), os.path.join(DST, "abnormal", f))

print(f"normal sampled: {len(sampled)}, abnormal copied: {len(abnormal_files)}")
