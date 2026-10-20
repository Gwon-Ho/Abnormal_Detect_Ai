"""frames_resized(1280x960)에서 Zone C(배출측) 영역만 잘라 frames_zoneC/{normal,abnormal}에 저장.
excluded(작업자 개입) 프레임은 포함하지 않는다.
"""
import csv
import os

from config import DATASET_ROOT, FRAMES_CSV, FRAMES_ZONEC_DIR
from PIL import Image
from zone_utils import load_zone_bbox

CSV_PATH = FRAMES_CSV
ZONE_C = load_zone_bbox("C_outlet")


def crop_zone_c(img: Image.Image) -> Image.Image:
    w, h = img.size
    x0, y0, x1, y1 = ZONE_C
    return img.crop((int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)))


def main():
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    counts = {"normal": 0, "abnormal": 0}
    for label in counts:
        os.makedirs(FRAMES_ZONEC_DIR / label, exist_ok=True)
    for row in rows:
        if row["label"] not in ("normal", "abnormal"):
            continue
        src = os.path.join(DATASET_ROOT, row["resized_path"])
        img = Image.open(src).convert("RGB")
        crop = crop_zone_c(img)
        fname = os.path.basename(row["resized_path"])
        dst = os.path.join(FRAMES_ZONEC_DIR, row["label"], fname)
        crop.save(dst, quality=95)
        counts[row["label"]] += 1

    print(counts)


if __name__ == "__main__":
    main()
