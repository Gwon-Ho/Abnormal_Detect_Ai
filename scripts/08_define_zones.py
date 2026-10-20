"""참고 이미지 위에서 마우스로 Zone A/B/C 영역을 직접 지정해 zone_config.yaml을 갱신하는 도구.

사용법: conda activate ai 후 python scripts/08_define_zones.py
각 zone마다 창이 뜨면:
  - 마우스 드래그로 사각형 지정
  - ENTER 또는 SPACE: 확정하고 다음 zone으로
  - ESC: 이 zone은 건너뜀 (기존 값 유지)
  - c: 다시 그리기
"""
import re

import cv2
import numpy as np
from config import ZONE_CONFIG, ZONE_REFERENCE_IMAGE


def imread_unicode(path):
    """cv2.imread는 Windows에서 한글 경로를 못 읽어서 우회."""
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

IMAGE_PATH = ZONE_REFERENCE_IMAGE
CONFIG_PATH = ZONE_CONFIG

# (zone_key, yaml field, 안내 문구)
ZONES = [
    ("A_inlet", "bbox_relative", "Zone A - 유입측 (자재가 절단 전 대기/이송되는 영역)"),
    ("B_cut_center", "bbox_relative_fallback", "Zone B - 중앙 절단부 (로봇팔/토치가 걸치는 영역, fallback 좌표)"),
    ("C_outlet", "bbox_relative", "Zone C - 배출측 (잔재가 낙하/걸리는 어두운 캐비티 영역)"),
]

ZONE_NAMES = {"A_inlet", "B_cut_center", "C_outlet", "D_clamp", "E_torch"}


def to_relative(box, img_w, img_h):
    x, y, w, h = box
    x0, y0 = x / img_w, y / img_h
    x1, y1 = (x + w) / img_w, (y + h) / img_h
    return [round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)]


def pick_zones(img):
    h, w = img.shape[:2]
    results = {}
    for zone_key, field, instruction in ZONES:
        print(f"\n[{zone_key}] {instruction}")
        print("  드래그로 사각형 지정 -> ENTER/SPACE 확정, ESC 건너뛰기, c 다시 그리기")
        window = f"{zone_key} : ENTER=confirm  ESC=skip"
        box = cv2.selectROI(window, img, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(window)

        if box == (0, 0, 0, 0):
            print(f"  -> 건너뜀 (기존 값 유지)")
            continue

        rel = to_relative(box, w, h)
        results[(zone_key, field)] = rel
        print(f"  -> {zone_key}.{field} = {rel}")

    return results


def apply_to_config(results):
    with open(CONFIG_PATH, encoding="utf-8") as f:
        lines = f.readlines()

    current_zone = None
    updated_zones = {key[0] for key in results}
    out = []

    for line in lines:
        head = re.match(r"^(\s*)([A-Za-z_]+):\s*(#.*)?$", line.rstrip("\n"))
        if head and head.group(2) in ZONE_NAMES:
            current_zone = head.group(2)

        replaced = False
        for field in ("bbox_relative", "bbox_relative_fallback"):
            key = (current_zone, field)
            field_match = re.match(rf"^(\s*){field}:\s*\[", line)
            if field_match and key in results:
                indent = field_match.group(1)
                out.append(f"{indent}{field}: {results[key]}  # 사용자 직접 지정 (08_define_zones.py)\n")
                replaced = True
                break

        if not replaced:
            status_match = re.match(r"^(\s*)status:\s*\S+\s*$", line)
            if status_match and current_zone in updated_zones:
                indent = status_match.group(1)
                out.append(f"{indent}status: CONFIRMED_MANUAL\n")
                replaced = True

        if not replaced:
            out.append(line)

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        f.writelines(out)


def main():
    img = imread_unicode(IMAGE_PATH)
    if img is None:
        raise RuntimeError(f"이미지를 열 수 없습니다: {IMAGE_PATH}")

    results = pick_zones(img)

    if not results:
        print("\n변경된 zone이 없어 zone_config.yaml을 수정하지 않았습니다.")
        return

    apply_to_config(results)
    print(f"\nzone_config.yaml 업데이트 완료: {CONFIG_PATH}")


if __name__ == "__main__":
    main()
