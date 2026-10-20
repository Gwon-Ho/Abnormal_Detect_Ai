"""사용자가 직접 라벨링한 '안정 상태' 프레임(151장) + 비정상 전체(456장)로 Zone C 학습셋을 구성.
frames_resized에서 zone_config.yaml의 C_outlet 좌표로 크롭해 frames_zoneC_stable/{normal,abnormal}에 저장한다.
"""
import csv
import os
import shutil

from config import DATASET_ROOT, FRAMES_CSV, FRAMES_ZONEC_STABLE_DIR, STABLE_FRAMES_LIST
from PIL import Image
from zone_utils import load_zone_bbox

CSV_PATH = FRAMES_CSV
STABLE_LIST = STABLE_FRAMES_LIST
OUT_ROOT = str(FRAMES_ZONEC_STABLE_DIR)
ZONE_C = load_zone_bbox("C_outlet")


def crop_zone_c(img: Image.Image) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = ZONE_C
    return img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))


def main():
    print(f"Zone C bbox_relative (zone_config.yaml): {ZONE_C}")

    normal_dir = os.path.join(OUT_ROOT, "normal")
    abnormal_dir = os.path.join(OUT_ROOT, "abnormal")
    # 기존 결과(구 좌표로 크롭됨) 제거 후 재생성
    shutil.rmtree(normal_dir, ignore_errors=True)
    shutil.rmtree(abnormal_dir, ignore_errors=True)
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(abnormal_dir, exist_ok=True)

    # 각 줄의 첫 토큰이 frame_idx. 주석(#로 시작)과 빈 줄은 건너뛴다.
    stable_idxs = set()
    with open(STABLE_LIST, encoding="utf-8") as f:
        for line in f:
            tokens = line.split()
            if not tokens:
                continue
            token = tokens[0].lstrip("#")
            if token.isdigit():
                stable_idxs.add(int(token))
    print(f"stable frame count: {len(stable_idxs)}")

    with open(CSV_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    normal_rows = {int(r["frame_idx"]): r for r in rows if r["label"] == "normal"}
    abnormal_rows = [r for r in rows if r["label"] == "abnormal"]

    missing = stable_idxs - set(normal_rows.keys())
    if missing:
        print(f"WARNING: {len(missing)} frame_idx not found in frames.csv normal rows: {sorted(missing)[:10]}")

    saved_normal = 0
    for idx in sorted(stable_idxs & set(normal_rows.keys())):
        row = normal_rows[idx]
        src = os.path.join(DATASET_ROOT, row["resized_path"])
        img = Image.open(src).convert("RGB")
        crop = crop_zone_c(img)
        fname = os.path.basename(row["resized_path"])
        crop.save(os.path.join(normal_dir, fname), quality=95)
        saved_normal += 1

    saved_abnormal = 0
    for row in abnormal_rows:
        src = os.path.join(DATASET_ROOT, row["resized_path"])
        img = Image.open(src).convert("RGB")
        crop = crop_zone_c(img)
        fname = os.path.basename(row["resized_path"])
        crop.save(os.path.join(abnormal_dir, fname), quality=95)
        saved_abnormal += 1

    print(f"saved normal: {saved_normal} -> {normal_dir}")
    print(f"saved abnormal: {saved_abnormal} -> {abnormal_dir}")


if __name__ == "__main__":
    main()
