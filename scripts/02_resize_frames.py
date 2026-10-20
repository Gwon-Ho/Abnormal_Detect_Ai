"""dataset/frames의 원본(2560x1920) 이미지를 절반 해상도(1280x960)로 리사이즈해 frames_resized에 저장.
원본은 보존하고, frames.csv에 resized_path 컬럼을 추가한다.
"""
import csv
import os

import cv2
from config import DATASET_ROOT, FRAMES_CSV, FRAMES_RESIZED_DIR

SRC_CSV = FRAMES_CSV
DST_SUBDIR = FRAMES_RESIZED_DIR.name
TARGET_SIZE = (1280, 960)  # (width, height)


def main():
    with open(SRC_CSV, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    print(f"total rows: {len(rows)}")

    for i, row in enumerate(rows):
        src_path = os.path.join(DATASET_ROOT, row["file_path"])
        rel_resized = row["file_path"].replace("frames" + os.sep, DST_SUBDIR + os.sep, 1)
        dst_path = os.path.join(DATASET_ROOT, rel_resized)
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)

        img = cv2.imread(src_path)
        if img is None:
            print(f"  WARN: failed to read {src_path}")
            continue
        resized = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        cv2.imwrite(dst_path, resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
        row["resized_path"] = rel_resized

        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(rows)} resized")

    out_csv = FRAMES_CSV
    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"done. resized images under {DST_SUBDIR}/, metadata updated: {out_csv}")


if __name__ == "__main__":
    main()
