"""기울어진(회전) 사각형으로 zone A/B/C를 지정해 zone_config.yaml에 기록하는 도구.

CCTV 화각이 기울어져 있어 축 정렬 사각형으로는 A/B/C가 서로 겹친다. 이 도구는 박스를 그린 뒤
키로 회전·이동·크기조절을 할 수 있게 해서, 설비 방향에 맞춘 영역을 지정하게 한다.

기존 08_define_zones.py를 대체하지 않는다. 08은 축 정렬 `bbox_relative`를 쓰고,
이 도구는 `rotated_rect_relative`를 추가로 기록한다. 기존 필드는 건드리지 않으므로
Zone C를 다시 그리기 전까지 학습 데이터·모델은 그대로 유효하다.

주의: Zone C를 새로 지정하면 그 순간부터 crop 모양이 달라진다. 기존 frames_zoneC_stable
      985장과 v6 모델은 축 정렬 crop 기준이므로, Zone C를 바꾸면 재크롭·재학습이 필요하다.

사용법:
    conda activate ai
    python scripts/13_define_zones_rotated.py [session_key 또는 이미지/영상 경로] [frame_idx]

    예) python scripts/13_define_zones_rotated.py d01 1500   # 영상 1500번째 프레임을 배경으로
        python scripts/13_define_zones_rotated.py            # 기본 참고 이미지를 배경으로

조작 (마우스만으로도 대부분 됩니다):
    좌클릭 드래그    새 박스를 그린다 (그 전까지는 기존 정의가 표시됨)
    휠              회전 1도씩         Shift+휠   회전 5도씩
    우클릭          그 지점으로 박스 중심 이동
    ENTER          확정하고 다음 zone
    ESC            이 zone은 건너뜀 (기존 정의 유지)

  키보드 미세조정:
    , .            회전 -1도 / +1도    < >   회전 -5도 / +5도
    방향키          이동 (2px)          wasd  폭·높이 조절
    r              다시 그리기          q     전체 종료 (확정한 것은 저장)
"""
import os
import re
import sys

import cv2
import numpy as np
from config import VIDEOS, ZONE_CONFIG, ZONE_REFERENCE_IMAGE
from zone_utils import load_zone_polygon, load_zone_rotated

DISPLAY_MAX_WIDTH = 1280

ZONES = [
    ("A_inlet", "A", (0, 165, 255), "유입측 — 자재가 절단 전 대기·이송되는 영역"),
    ("B_cut_center", "B", (255, 0, 255), "중앙 절단부 — 로봇 토치가 걸치는 영역"),
    ("C_outlet", "C", (0, 255, 255), "배출측 — 잔재가 낙하·배출되는 영역"),
]

WHITE = (255, 255, 255)
GREY = (150, 150, 150)


def imread_unicode(path):
    """cv2.imread는 Windows에서 한글 경로를 못 읽어서 우회."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def wheel_delta(flags):
    """마우스 휠 방향(+/-)을 flags에서 뽑는다.

    cv2.getMouseWheelDelta()는 C++ 전용이라 Python 바인딩에 없다. 휠 값은 flags의
    상위 16비트에 부호있는 정수로 실려 오므로 직접 해석한다. 처리계에 따라 flags가
    음수 정수로 오기도 하고 부호 없는 큰 값으로 오기도 해서 두 경우 모두 대응한다.
    """
    delta = (flags >> 16) & 0xFFFF
    return delta - 0x10000 if delta >= 0x8000 else delta


def load_background():
    """배경 이미지를 준비한다. session_key/영상 경로면 지정 프레임을 순차 디코딩해 뽑는다."""
    if len(sys.argv) < 2:
        img = imread_unicode(ZONE_REFERENCE_IMAGE)
        if img is None:
            raise RuntimeError(f"이미지를 열 수 없습니다: {ZONE_REFERENCE_IMAGE}")
        return img, f"{ZONE_REFERENCE_IMAGE.name} (참고 이미지)"

    target = sys.argv[1]
    path = str(VIDEOS[target]) if target in VIDEOS else os.path.abspath(target)
    if os.path.splitext(path)[1].lower() in (".png", ".jpg", ".jpeg", ".bmp"):
        img = imread_unicode(path)
        if img is None:
            raise RuntimeError(f"이미지를 열 수 없습니다: {path}")
        return img, os.path.basename(path)

    frame_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {path}")
    # seek은 이 HEVC 영상에서 프레임을 손상시키므로 순차 디코딩만 사용한다.
    for _ in range(frame_idx):
        if not cap.grab():
            break
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"frame {frame_idx}를 읽을 수 없습니다.")
    return frame, f"{os.path.basename(path)} frame {frame_idx}"


class Box:
    """회전 사각형. 좌표는 배경 이미지의 픽셀 단위."""

    def __init__(self, cx, cy, w, h, angle=0.0):
        # cv2.boxPoints는 numpy 정수를 거부하므로 여기서 한 번에 float으로 맞춘다.
        self.cx, self.cy = float(cx), float(cy)
        self.w, self.h = float(max(w, 10)), float(max(h, 10))
        self.angle = float(angle)

    @classmethod
    def from_drag(cls, p0, p1):
        return cls((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2,
                   abs(p1[0] - p0[0]), abs(p1[1] - p0[1]))

    @classmethod
    def from_zone(cls, zone_key, w, h):
        """기존 정의(회전 우선, 없으면 축 정렬)를 Box로."""
        rot = load_zone_rotated(zone_key)
        if rot is not None:
            (cx, cy), (rw, rh), angle = rot
            return cls(cx * w, cy * h, rw * w, rh * h, angle)
        poly = load_zone_polygon(zone_key, w, h)
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        return cls((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, 0.0)

    def points(self):
        return cv2.boxPoints(((self.cx, self.cy), (self.w, self.h), self.angle)).astype(np.int32)

    def to_relative(self, w, h):
        return {
            "center": [round(self.cx / w, 4), round(self.cy / h, 4)],
            "size": [round(self.w / w, 4), round(self.h / h, 4)],
            "angle_deg": round(self.angle, 1),
        }


def pick_zone(base, zone_key, letter, color, desc, scale):
    """한 zone에 대해 박스를 잡는다. (Box 또는 None(건너뜀), 전체종료 여부)"""
    h, w = base.shape[:2]
    box = Box.from_zone(zone_key, w, h)
    drag = {"start": None, "cur": None, "active": False}
    window = f"[{letter}] {zone_key}"

    def on_mouse(event, x, y, flags, _):
        nonlocal box
        if event == cv2.EVENT_LBUTTONDOWN:
            drag.update(start=(x, y), cur=(x, y), active=True)
        elif event == cv2.EVENT_MOUSEMOVE and drag["active"]:
            drag["cur"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drag["active"]:
            drag["active"] = False
            p0, p1 = drag["start"], (x, y)
            if abs(p1[0] - p0[0]) > 5 and abs(p1[1] - p0[1]) > 5:
                box = Box.from_drag((p0[0] / scale, p0[1] / scale), (p1[0] / scale, p1[1] / scale))
        elif event == cv2.EVENT_MOUSEWHEEL:
            # 휠로 회전. Shift를 누르면 5도씩.
            step = 5.0 if flags & cv2.EVENT_FLAG_SHIFTKEY else 1.0
            box.angle += step if wheel_delta(flags) > 0 else -step
        elif event == cv2.EVENT_RBUTTONDOWN:
            # 우클릭한 지점으로 박스 중심 이동
            box.cx, box.cy = x / scale, y / scale

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    print(f"\n[{letter}] {zone_key} — {desc}")
    print("  드래그=그리기  휠=회전1도  Shift+휠=회전5도  우클릭=중심이동  ENTER=확정  ESC=건너뜀")
    print("  (키보드: ,.<> 회전  방향키 이동  wasd 크기  r 되돌리기  q 종료)")

    while True:
        disp = cv2.resize(base, (int(w * scale), int(h * scale))) if scale < 1 else base.copy()

        # 다른 zone은 회색으로 참고 표시
        for other, oletter, _c, _d in ZONES:
            if other == zone_key:
                continue
            try:
                poly = (load_zone_polygon(other, w, h) * scale).astype(np.int32)
                cv2.polylines(disp, [poly], True, GREY, 1)
                cv2.putText(disp, oletter, tuple(poly[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREY, 1)
            except KeyError:
                pass

        pts = (box.points() * scale).astype(np.int32)
        cv2.polylines(disp, [pts], True, color, 3)
        cv2.circle(disp, (int(box.cx * scale), int(box.cy * scale)), 4, color, -1)
        if drag["active"] and drag["start"] and drag["cur"]:
            cv2.rectangle(disp, drag["start"], drag["cur"], WHITE, 1)

        bar = [
            f"[{letter}] {zone_key}   angle={box.angle:+.1f} deg   "
            f"size={int(box.w)}x{int(box.h)}px",
            "drag=draw  wheel=rotate  shift+wheel=5deg  Rclick=move  ENTER=ok  ESC=skip  q=quit",
        ]
        cv2.rectangle(disp, (0, 0), (disp.shape[1], 16 + 26 * len(bar)), (0, 0, 0), -1)
        for i, text in enumerate(bar):
            cv2.putText(disp, text, (10, 26 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        color if i == 0 else WHITE, 1, cv2.LINE_AA)
        cv2.imshow(window, disp)

        key = cv2.waitKeyEx(20)
        if key == -1:
            continue
        low = key & 0xFF

        if low in (13, 10):                       # ENTER
            cv2.destroyWindow(window)
            return box, False
        if low == 27:                             # ESC
            cv2.destroyWindow(window)
            return None, False
        if low == ord("q"):
            cv2.destroyWindow(window)
            return None, True
        if low == ord(","):
            box.angle -= 1
        elif low == ord("."):
            box.angle += 1
        elif low == ord("<"):
            box.angle -= 5
        elif low == ord(">"):
            box.angle += 5
        elif low == ord("r"):
            box = Box.from_zone(zone_key, w, h)
        elif low == ord("a"):
            box.w = max(10, box.w - 4)
        elif low == ord("d"):
            box.w += 4
        elif low == ord("w"):
            box.h = max(10, box.h - 4)
        elif low == ord("s"):
            box.h += 4
        elif key in (2424832, 65361):             # ←
            box.cx -= 2
        elif key in (2555904, 65363):             # →
            box.cx += 2
        elif key in (2490368, 65362):             # ↑
            box.cy -= 2
        elif key in (2621440, 65364):             # ↓
            box.cy += 2


def apply_to_config(results):
    """zone_config.yaml에 rotated_rect_relative 줄을 넣거나 갱신한다 (주석 보존을 위해 줄 단위 편집)."""
    with open(ZONE_CONFIG, encoding="utf-8") as f:
        lines = f.readlines()

    zone_names = {z for z, _, _, _ in ZONES}

    def zone_of(lines_):
        """각 줄이 어느 zone 블록에 속하는지 훑어준다."""
        current = None
        for line in lines_:
            head = re.match(r"^(\s*)([A-Za-z_]+):\s*(#.*)?$", line.rstrip("\n"))
            if head and head.group(2) in zone_names:
                current = head.group(2)
            yield current, line

    # 이미 rotated 줄이 있는 zone은 '교체', 없는 zone만 bbox 뒤에 '삽입'한다.
    # (bbox 줄이 rotated 줄보다 앞에 있어서, 구분하지 않으면 삽입과 교체가 둘 다 일어나 중복된다)
    has_rot = {z for z, line in zone_of(lines)
               if z and re.match(r"^\s*rotated_rect_relative:", line)}

    out, inserted = [], set()
    for current, line in zone_of(lines):
        if current in results and re.match(r"^\s*rotated_rect_relative:", line):
            out.append(_rot_line(line[:len(line) - len(line.lstrip())], results[current]))
            inserted.add(current)
            continue

        out.append(line)

        m = re.match(r"^(\s*)bbox_relative(_fallback)?:", line)
        if m and current in results and current not in has_rot and current not in inserted:
            out.append(_rot_line(m.group(1), results[current]))
            inserted.add(current)

    missing = set(results) - inserted
    if missing:
        raise RuntimeError(f"zone_config.yaml에 기록할 위치를 못 찾았습니다: {sorted(missing)}")

    with open(ZONE_CONFIG, "w", encoding="utf-8") as f:
        f.writelines(out)


def _rot_line(indent, rel):
    return (f"{indent}rotated_rect_relative: {{center: {rel['center']}, size: {rel['size']}, "
            f"angle_deg: {rel['angle_deg']}}}  # 사용자 직접 지정 (13_define_zones_rotated.py)\n")


def main():
    base, source = load_background()
    h, w = base.shape[:2]
    scale = min(1.0, DISPLAY_MAX_WIDTH / w)
    print(f"배경: {source}  ({w}x{h}, 표시 배율 {scale:.2f})")

    results = {}
    for zone_key, letter, color, desc in ZONES:
        box, quit_all = pick_zone(base, zone_key, letter, color, desc, scale)
        if box is not None:
            results[zone_key] = box.to_relative(w, h)
            print(f"  -> {zone_key}: angle={box.angle:+.1f}도, {results[zone_key]}")
            if zone_key == "C_outlet":
                print("     주의: Zone C를 바꾸면 기존 crop 985장과 v6 모델이 무효가 됩니다. "
                      "06/12 재실행 + 07 재학습이 필요합니다.")
        else:
            print(f"  -> {zone_key}: 건너뜀 (기존 정의 유지)")
        if quit_all:
            break

    cv2.destroyAllWindows()
    if not results:
        print("\n변경된 zone이 없어 zone_config.yaml을 수정하지 않았습니다.")
        return

    apply_to_config(results)
    print(f"\nzone_config.yaml 업데이트 완료: {', '.join(sorted(results))}")


if __name__ == "__main__":
    main()
