"""정상 프레임(1fps)에서 10초 간격으로 썸네일을 뽑아 base64로 인코딩,
스캔용 갤러리 HTML에 심을 JS 데이터 파일을 만든다.
"""
import base64
import csv
import io
import json
import os

from config import DATASET_ROOT, FRAMES_CSV, GALLERY_DATA_JS
from PIL import Image

CSV_PATH = FRAMES_CSV
OUT_JS = GALLERY_DATA_JS
STEP_SEC = 1  # 1fps 정상 프레임을 그대로(원본 밀도) 사용
LIMIT = 1000  # 앞쪽 1000장만
THUMB_SIZE = (176, 132)
JPEG_QUALITY = 55


def main():
    with open(CSV_PATH, encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["label"] == "normal"]

    rows.sort(key=lambda r: int(r["frame_idx"]))
    sampled = rows[:LIMIT][::STEP_SEC]
    print(f"normal total: {len(rows)}, using first {LIMIT}, step {STEP_SEC}s: {len(sampled)}")

    items = []
    for r in sampled:
        path = os.path.join(DATASET_ROOT, r["resized_path"])
        img = Image.open(path).convert("RGB")
        img.thumbnail(THUMB_SIZE, Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=JPEG_QUALITY)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        items.append({
            "idx": int(r["frame_idx"]),
            "ts": r["timestamp_hms"],
            "sec": float(r["timestamp_sec"]),
            "src": f"data:image/jpeg;base64,{b64}",
        })

    OUT_JS.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JS, "w", encoding="utf-8") as f:
        f.write("window.GALLERY_DATA = ")
        json.dump(items, f)
        f.write(";")

    size_mb = os.path.getsize(OUT_JS) / (1024 * 1024)
    print(f"saved: {OUT_JS} ({size_mb:.1f} MB, {len(items)} items)")


if __name__ == "__main__":
    main()
